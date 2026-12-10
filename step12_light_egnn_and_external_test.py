import os
import json
import time
import copy
import urllib.request
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import matplotlib.pyplot as plt

from Bio.Align import PairwiseAligner, substitution_matrices

from qmasif_core import QMaSIFSiteModel, canonical_sort_batch
from step2_build_pdb_dataset import (
    parse_pdb_chains,
    compute_unbound_surface_fields,
    extract_surface_patch,
)
from step3_train_and_benchmark import ClassicalEGNN, FairClassicalMLP
from step7_priority1_cluster_cv import (
    load_all_60_complexes_per_complex,
    cluster_complexes_and_make_5folds,
    concat_records,
    train_fold_model,
    safe_wilcoxon,
    cluster_bootstrap_ci,
    cluster_bootstrap_diff_ci,
)
from step9_final_reviewer_checks import SharedParamClassicalGNN, holm_bonferroni


# ==============================================================================
# 1. Exact Additional Classical Baselines (for Self-Contained External Benchmark)
# ==============================================================================
class CenterOnlyLogistic(nn.Module):
    """4-parameter logistic regression on central target residue (q0, h0, s0)."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, pos, feats, center_pos=None):
        _, feats_s = canonical_sort_batch(pos, feats, center_pos=center_pos)
        return self.linear(feats_s[:, 0, :]).squeeze(-1)


class SharedParamFourierGNN(nn.Module):
    """Exact 23-parameter trigonometric mirror (Fourier-GNN or Fourier-Ising GNN)."""
    def __init__(self, num_nodes: int = 4, num_layers: int = 3,
                 bilinear_ising: bool = False, eps: float = 1e-5):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        self.bilinear_ising = bilinear_ising
        self.eps = eps

        self.omega = nn.Parameter(torch.tensor([[1.0, 1.5, 1.2]], dtype=torch.float32).repeat(num_layers, 1))
        self.gamma = nn.Parameter(torch.linspace(0.3, 0.6, num_layers))
        self.beta = nn.Parameter(torch.tensor([[0.8, 0.0]], dtype=torch.float32).repeat(num_layers, 1))
        self.readout = nn.Linear(num_nodes, 1)

    def forward(self, pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None):
        pos_s, feats_s = canonical_sort_batch(pos, feats, center_pos=center_pos)
        B, k, _ = pos_s.shape
        dist_mat = torch.cdist(pos_s, pos_s, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        off_diag = (~torch.eye(k, dtype=torch.bool, device=pos.device)).unsqueeze(0)
        inv_d = torch.where(off_diag, 1.0 / (dist_mat + self.eps), torch.zeros_like(dist_mat))

        q_f = feats_s[:, :, 0]
        h_f = feats_s[:, :, 1] - 0.5
        s_f = feats_s[:, :, 2] - 0.5

        h = torch.zeros((B, k), dtype=torch.float32, device=pos.device)
        for l in range(self.num_layers):
            a = torch.sin(h + self.omega[l, 0] * q_f + self.omega[l, 1] * h_f + self.omega[l, 2] * s_f)
            if self.bilinear_ising:
                sin_w = torch.where(off_diag, torch.sin(self.gamma[l] * inv_d), torch.zeros_like(inv_d))
                msg = a * torch.bmm(sin_w, a.unsqueeze(-1)).squeeze(-1)
            else:
                msg = self.gamma[l] * torch.bmm(inv_d, a.unsqueeze(-1)).squeeze(-1)
            h = torch.sin(self.beta[l, 0] * a + msg + self.beta[l, 1])

        return self.readout(h).squeeze(-1)


# ==============================================================================
# 2. Biopython BLOSUM62 Local Smith-Waterman Identity (Strict <=30% Filtering)
# ==============================================================================
def make_blosum62_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    return aligner


def blosum62_seq_identity_pct(aligner, seq1: str, seq2: str, min_score: float = 50.0) -> float:
    """Returns conservative local Smith-Waterman sequence identity (%) or 0.0 if score < min_score."""
    if not seq1 or not seq2:
        return 0.0
    score = aligner.score(seq1, seq2)
    if score < min_score:
        return 0.0
    alns = aligner.align(seq1, seq2)
    aln = alns[0]
    matches = 0
    for (s1, e1), (s2, e2) in zip(aln.aligned[0], aln.aligned[1]):
        seg1 = seq1[s1:e1]
        seg2 = seq2[s2:e2]
        matches += sum(c1 == c2 for c1, c2 in zip(seg1, seg2))
    denom = float(min(len(seq1), len(seq2)))
    return 100.0 * matches / max(1.0, denom)


def cluster_records_blosum62(aligner, records, identity_thresh: float = 30.0):
    M = len(records)
    parent = list(range(M))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(M):
        for j in range(i + 1, M):
            linked = False
            for s1 in records[i]["sequences"]:
                for s2 in records[j]["sequences"]:
                    if blosum62_seq_identity_pct(aligner, s1, s2) >= identity_thresh:
                        linked = True
                        break
                if linked:
                    break
            if linked:
                union(i, j)

    groups = {}
    for i in range(M):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# ==============================================================================
# 3. External DB5.5 Candidate Pool (100% Disjoint PDB IDs from Original 60)
# ==============================================================================
EXTERNAL_DB55_CANDIDATES = [
    "1Y64", "1Z0K", "1Z5Y", "1ZHH", "1ZHI", "2A1A", "2A5T", "2A9K", "2ABZ", "2AJF",
    "2AYO", "2B42", "2B4J", "2BTF", "2C0L", "2CFH", "2FD6", "2FJU", "2G77", "2GAF",
    "2H7V", "2HLE", "2HQS", "2HRK", "2I25", "2I9B", "2IDO", "2J0T", "2J7P", "2MTA",
    "2NZ8", "2O3B", "2O8V", "2OOB", "2OT3", "2OUL", "2OZA", "2PCC", "2SIC", "2SNI",
    "2UUY", "2VDB", "2YVJ", "2Z0E", "3A4S", "3BIW", "3BP8", "3CPH", "3D5S", "3F1P",
    "3FN1", "3H11", "3H2V", "3K75", "3LVK", "3PC8", "3R9A", "3S9D", "3SGQ", "3SZK",
]


def download_pdb_ext(pdb_id: str, cache_dir: str = "pdb_cache_ext") -> str:
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, f"{pdb_id.lower()}.pdb")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return out_path
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, open(out_path, "wb") as f:
            f.write(resp.read())
        return out_path
    except Exception as e:
        print(f"    [WARN] Download failed for {pdb_id}: {e}")
        return ""


def compute_exact_heavy_dists(chain_a, chain_b):
    atoms_b = np.vstack(chain_b["heavy_coords"])
    tree_b = cKDTree(atoms_b)
    min_a = np.array([float(np.min(tree_b.query(res_atoms, k=1)[0])) for res_atoms in chain_a["heavy_coords"]], dtype=np.float32)

    atoms_a = np.vstack(chain_a["heavy_coords"])
    tree_a = cKDTree(atoms_a)
    min_b = np.array([float(np.min(tree_a.query(res_atoms, k=1)[0])) for res_atoms in chain_b["heavy_coords"]], dtype=np.float32)
    return min_a, min_b


def select_best_heterodimer(chains, aligner):
    cids = sorted(chains.keys())
    if len(cids) < 2:
        return None
    best_hetero, best_any = None, None
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            c1, c2 = chains[cids[i]], chains[cids[j]]
            # Quick CA pre-screen
            if cdist(c1["ca_coords"], c2["ca_coords"]).min() > 10.0:
                continue
            min_a, min_b = compute_exact_heavy_dists(c1, c2)
            n_contacts = int(np.sum(min_a <= 5.0))
            if n_contacts < 10 or int(np.sum(min_b <= 5.0)) < 10:
                continue
            pid = blosum62_seq_identity_pct(aligner, c1["sequence"], c2["sequence"])
            entry = (n_contacts, cids[i], cids[j], min_a, min_b)
            if best_any is None or n_contacts > best_any[0]:
                best_any = entry
            if pid < 95.0 and (best_hetero is None or n_contacts > best_hetero[0]):
                best_hetero = entry
    return best_hetero if best_hetero is not None else best_any


def build_external_complex_records(orig_records, aligner, k: int = 4, radius: float = 8.0,
                                   identity_thresh: float = 30.0, seed: int = 2026):
    print("\n" + "=" * 96)
    print("BUILDING EXTERNAL INDEPENDENT DB5.5 TEST SET (STRICT < 30% BLOSUM62 VS ALL 60 ORIG COMPLEXES)")
    print("=" * 96)

    orig_pdb_ids = set(r["pdb_id"].split("_")[0].upper() for r in orig_records)
    orig_seqs = [s for r in orig_records for s in r["sequences"]]
    rng = np.random.default_rng(seed)

    ext_records = []
    rejected_homology = []
    skipped_structure = []
    max_cross_pid_overall = 0.0

    for idx, pdb_id in enumerate(EXTERNAL_DB55_CANDIDATES, 1):
        if pdb_id.upper() in orig_pdb_ids:
            continue
        pdb_path = download_pdb_ext(pdb_id)
        if not pdb_path:
            skipped_structure.append((pdb_id, "download_failed"))
            continue

        try:
            chains = parse_pdb_chains(pdb_path)
            pair = select_best_heterodimer(chains, aligner)
            if pair is None:
                skipped_structure.append((pdb_id, "no_valid_pair"))
                continue

            _, cid_a, cid_b, min_a, min_b = pair
            ch_a, ch_b = chains[cid_a], chains[cid_b]

            # Strict zero-leakage check against ALL 120 chains in the original 60 complexes
            max_pid = 0.0
            for s_ext in (ch_a["sequence"], ch_b["sequence"]):
                for s_orig in orig_seqs:
                    pid = blosum62_seq_identity_pct(aligner, s_ext, s_orig)
                    if pid > max_pid:
                        max_pid = pid
                    if max_pid >= identity_thresh:
                        break
                if max_pid >= identity_thresh:
                    break

            if max_pid >= identity_thresh:
                rejected_homology.append((pdb_id, round(max_pid, 2)))
                print(f"  [{idx:02d}/{len(EXTERNAL_DB55_CANDIDATES)}] {pdb_id} ({cid_a}-{cid_b}) -> REJECTED (homology {max_pid:.1f}% >= 30%)")
                continue

            # Extract unbound surface fields identically to Step 2 / Step 7
            chain_a = compute_unbound_surface_fields(ch_a)
            chain_b = compute_unbound_surface_fields(ch_b)

            pos_pos_l, pos_feat_l, pos_ctr_l = [], [], []
            neg_pos_l, neg_feat_l, neg_ctr_l = [], [], []
            full_pos_l, full_feat_l, full_ctr_l, full_lbl_l = [], [], [], []

            for ch, dists in [(chain_a, min_a), (chain_b, min_b)]:
                surf_idx = np.where(ch["surf_mask"])[0]
                for r_i in surf_idx:
                    patch = extract_surface_patch(ch, int(r_i), k_max=max(k, 8), radius=radius)
                    if patch is None:
                        continue
                    p_pos, p_feat, p_ctr = patch
                    p_pos, p_feat = p_pos[:k], p_feat[:k]
                    d_val = float(dists[r_i])

                    full_pos_l.append(p_pos)
                    full_feat_l.append(p_feat)
                    full_ctr_l.append(p_ctr)
                    full_lbl_l.append(1.0 if d_val <= 5.0 else 0.0)

                    if d_val <= 5.0:
                        pos_pos_l.append(p_pos)
                        pos_feat_l.append(p_feat)
                        pos_ctr_l.append(p_ctr)
                    elif d_val > 10.0:
                        neg_pos_l.append(p_pos)
                        neg_feat_l.append(p_feat)
                        neg_ctr_l.append(p_ctr)

            n_pos, n_neg = len(pos_pos_l), len(neg_pos_l)
            if n_pos < 8 or n_neg < 8:
                skipped_structure.append((pdb_id, f"few_patches({n_pos}/{n_neg})"))
                continue

            # Balanced 1:1 sampling per complex (matching Step 2 / Step 7 protocol)
            n_bal = min(n_pos, n_neg, 50)
            p_sel = rng.choice(n_pos, size=n_bal, replace=False)
            n_sel = rng.choice(n_neg, size=n_bal, replace=False)

            bal_pos = np.concatenate([[pos_pos_l[i] for i in p_sel], [neg_pos_l[i] for i in n_sel]], axis=0)
            bal_feats = np.concatenate([[pos_feat_l[i] for i in p_sel], [neg_feat_l[i] for i in n_sel]], axis=0)
            bal_ctr = np.concatenate([[pos_ctr_l[i] for i in p_sel], [neg_ctr_l[i] for i in n_sel]], axis=0)
            bal_labels = np.concatenate([np.ones(n_bal), np.zeros(n_bal)], axis=0)

            max_cross_pid_overall = max(max_cross_pid_overall, max_pid)
            ext_records.append({
                "pdb_id": f"{pdb_id}_{cid_a}_{cid_b}",
                "sequences": [ch_a["sequence"], ch_b["sequence"]],
                "max_pid_vs_train": float(max_pid),
                "bal_pos": torch.tensor(bal_pos, dtype=torch.float32),
                "bal_feats": torch.tensor(bal_feats, dtype=torch.float32),
                "bal_ctr": torch.tensor(bal_ctr, dtype=torch.float32),
                "bal_labels": torch.tensor(bal_labels, dtype=torch.float32),
                "full_pos": torch.tensor(np.array(full_pos_l), dtype=torch.float32),
                "full_feats": torch.tensor(np.array(full_feat_l), dtype=torch.float32),
                "full_ctr": torch.tensor(np.array(full_ctr_l), dtype=torch.float32),
                "full_labels": torch.tensor(np.array(full_lbl_l), dtype=torch.float32),
            })
            print(
                f"  [{idx:02d}/{len(EXTERNAL_DB55_CANDIDATES)}] {pdb_id} ({cid_a}-{cid_b}) -> ACCEPTED | "
                f"Bal: {2*n_bal:3d} | Full: {len(full_lbl_l):4d} | MaxPID vs Orig60: {max_pid:4.1f}%"
            )
        except Exception as e:
            skipped_structure.append((pdb_id, f"error:{e}"))
            continue

    ext_clusters = cluster_records_blosum62(aligner, ext_records, identity_thresh=identity_thresh)
    total_bal = sum(len(r["bal_labels"]) for r in ext_records)
    total_full = sum(len(r["full_labels"]) for r in ext_records)

    print("\n" + "-" * 96)
    print(f"[EXTERNAL SET VERIFIED] Accepted: {len(ext_records)} complexes ({len(ext_clusters)} independent clusters)")
    print(f"  Rejected for >=30% homology vs Orig60 : {len(rejected_homology)} ({[x[0] for x in rejected_homology]})")
    print(f"  Skipped for structure/download        : {len(skipped_structure)}")
    print(f"  Max Sequence Identity vs Orig 60      : {max_cross_pid_overall:.2f}% (< 30% ZERO-LEAKAGE PASS!)")
    print(f"  Total External Patches                : {total_bal} balanced | {total_full} full-surface residues")
    print("-" * 96)
    return ext_records, ext_clusters, max_cross_pid_overall, rejected_homology


# ==============================================================================
# 4. Main Pipeline: Part 1 (Lightweight EGNNs on Protocol A) + Part 2 (External Eval)
# ==============================================================================
def run_5fold_and_save_models(records, clusters, fold_clusters, model_specs):
    """Train exact 5-fold Protocol A models, collect OOF metrics, and retain all 5 fold models."""
    n_complexes = len(records)
    oof_results = {}
    trained_ensembles = {}

    for name, spec in model_specs.items():
        n_params = sum(p.numel() for p in spec["fn"]().parameters() if p.requires_grad)
        print(f"\n>>> Training 5-Fold Protocol A: {name} | Params: {n_params}")

        oof_bal_probs = [None] * n_complexes
        oof_full_probs = [None] * n_complexes
        per_complex_bal_auc = np.zeros(n_complexes, dtype=np.float64)
        fold_bal_aucs = []
        fold_models = []
        t0 = time.time()

        for f in range(5):
            test_idx = [idx for _, grp in fold_clusters[f] for idx in grp]
            rem_clusters = [grp for f_other in range(5) if f_other != f for _, grp in fold_clusters[f_other]]
            n_val_c = max(4, len(rem_clusters) // 5)
            shift = (f * n_val_c) % len(rem_clusters)
            rem_rot = rem_clusters[shift:] + rem_clusters[:shift]
            val_idx = [idx for grp in rem_rot[:n_val_c] for idx in grp]
            train_idx = [idx for grp in rem_rot[n_val_c:] for idx in grp]

            train_t = concat_records(records, train_idx)
            val_t = concat_records(records, val_idx)

            model = train_fold_model(
                spec["fn"], train_t, val_t,
                seed=42 + f * 100, epochs=65, batch_size=128,
                lr=spec["lr"], wd=spec["wd"],
            )
            fold_models.append(copy.deepcopy(model).eval())

            f_p, f_y = [], []
            with torch.no_grad():
                for c_idx in test_idx:
                    rec = records[c_idx]
                    bp = torch.sigmoid(model(rec["bal_pos"], rec["bal_feats"], center_pos=rec["bal_ctr"])).numpy()
                    by = rec["bal_labels"].numpy().astype(int)
                    oof_bal_probs[c_idx] = bp
                    per_complex_bal_auc[c_idx] = roc_auc_score(by, bp) * 100.0
                    f_p.append(bp)
                    f_y.append(by)

                    fp = torch.sigmoid(model(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])).numpy()
                    oof_full_probs[c_idx] = fp

            fold_auc = roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0
            fold_bal_aucs.append(float(fold_auc))
            print(f"    Fold {f+1}/5 | Balanced OOF ROC-AUC: {fold_auc:5.2f}%")

        all_bal_p = np.concatenate(oof_bal_probs)
        all_bal_y = np.concatenate([r["bal_labels"].numpy().astype(int) for r in records])
        all_full_p = np.concatenate(oof_full_probs)
        all_full_y = np.concatenate([r["full_labels"].numpy().astype(int) for r in records])

        per_cluster_bal_auc = np.array([
            float(np.mean([per_complex_bal_auc[idx] for idx in grp])) for grp in clusters
        ], dtype=np.float64)
        cl_mean, cl_lo, cl_hi = cluster_bootstrap_ci(per_cluster_bal_auc, n_boot=2000, seed=42)

        oof_results[name] = {
            "params": int(n_params),
            "time_s": float(time.time() - t0),
            "fold_bal_aucs": fold_bal_aucs,
            "fold_mean_std": [float(np.mean(fold_bal_aucs)), float(np.std(fold_bal_aucs, ddof=1))],
            "pooled_bal_roc_auc": float(roc_auc_score(all_bal_y, all_bal_p) * 100.0),
            "pooled_bal_pr_auc": float(average_precision_score(all_bal_y, all_bal_p) * 100.0),
            "pooled_full_roc_auc": float(roc_auc_score(all_full_y, all_full_p) * 100.0),
            "brier": float(brier_score_loss(all_bal_y, all_bal_p)),
            "nll": float(log_loss(all_bal_y, np.clip(all_bal_p, 1e-6, 1 - 1e-6))),
            "cluster_bal_mean_ci95": [cl_mean, cl_lo, cl_hi],
            "per_complex_bal_aucs": per_complex_bal_auc.tolist(),
            "per_cluster_bal_aucs": per_cluster_bal_auc.tolist(),
        }
        trained_ensembles[name] = fold_models

    return oof_results, trained_ensembles


@torch.no_grad()
def evaluate_ensemble_on_external(trained_ensembles, model_specs, ext_records, ext_clusters):
    ext_results = {}
    n_ext = len(ext_records)

    for name, fold_models in trained_ensembles.items():
        n_params = sum(p.numel() for p in fold_models[0].parameters() if p.requires_grad)
        all_bal_p, all_bal_y = [], []
        all_full_p, all_full_y = [], []
        per_comp_bal = np.zeros(n_ext, dtype=np.float64)
        per_comp_full = np.zeros(n_ext, dtype=np.float64)

        for c_idx, rec in enumerate(ext_records):
            # Zero-shot 5-fold probability ensemble (trained strictly on original 60 DB5.5 complexes)
            bp_folds = [
                torch.sigmoid(m(rec["bal_pos"], rec["bal_feats"], center_pos=rec["bal_ctr"])).numpy()
                for m in fold_models
            ]
            bp = np.mean(bp_folds, axis=0)
            by = rec["bal_labels"].numpy().astype(int)

            fp_folds = [
                torch.sigmoid(m(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])).numpy()
                for m in fold_models
            ]
            fp = np.mean(fp_folds, axis=0)
            fy = rec["full_labels"].numpy().astype(int)

            all_bal_p.append(bp)
            all_bal_y.append(by)
            all_full_p.append(fp)
            all_full_y.append(fy)

            per_comp_bal[c_idx] = roc_auc_score(by, bp) * 100.0
            per_comp_full[c_idx] = roc_auc_score(fy, fp) * 100.0

        bal_p = np.concatenate(all_bal_p)
        bal_y = np.concatenate(all_bal_y)
        full_p = np.concatenate(all_full_p)
        full_y = np.concatenate(all_full_y)

        per_clus_bal = np.array([
            float(np.mean([per_comp_bal[idx] for idx in grp])) for grp in ext_clusters
        ], dtype=np.float64)
        comp_mean, comp_lo, comp_hi = cluster_bootstrap_ci(per_comp_bal, n_boot=2000, seed=42)
        clus_mean, clus_lo, clus_hi = cluster_bootstrap_ci(per_clus_bal, n_boot=2000, seed=42)

        ext_results[name] = {
            "params": int(n_params),
            "pooled_bal_roc_auc": float(roc_auc_score(bal_y, bal_p) * 100.0),
            "pooled_bal_pr_auc": float(average_precision_score(bal_y, bal_p) * 100.0),
            "pooled_full_roc_auc": float(roc_auc_score(full_y, full_p) * 100.0),
            "brier": float(brier_score_loss(bal_y, bal_p)),
            "nll": float(log_loss(bal_y, np.clip(bal_p, 1e-6, 1 - 1e-6))),
            "complex_mean_ci95": [comp_mean, comp_lo, comp_hi],
            "cluster_mean_ci95": [clus_mean, clus_lo, clus_hi],
            "per_complex_bal_aucs": per_comp_bal.tolist(),
            "per_complex_full_aucs": per_comp_full.tolist(),
            "per_cluster_bal_aucs": per_clus_bal.tolist(),
        }
    return ext_results


def plot_summary_figure(proto_a_res, ext_res, n_ext_comp, n_ext_clus):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Panel A: Protocol A — QMaSIF vs Lightweight-to-Standard EGNN Spectrum & 23p Mirrors
    order_a = [
        "QMaSIF (L=3, 23p)",
        "Ultra-Light EGNN (49p)",
        "Lightweight EGNN (83p)",
        "Compact EGNN (261p)",
        "Classical EGNN (3345p)",
        "Shared-Param GNN (23p)",
        "Shared-Param Fourier-GNN (23p)",
    ]
    labels_a = [
        "QMaSIF\n(23p)",
        "Ultra-Light\nEGNN (49p)",
        "Light\nEGNN (83p)",
        "Compact\nEGNN (261p)",
        "Standard\nEGNN (3345p)",
        "Mirror\nGNN (23p)",
        "Fourier\nGNN (23p)",
    ]
    vals_a_bal = [proto_a_res[k]["pooled_bal_roc_auc"] for k in order_a]
    vals_a_full = [proto_a_res[k]["pooled_full_roc_auc"] for k in order_a]

    x = np.arange(len(order_a))
    w = 0.36
    b1 = ax1.bar(x - w / 2, vals_a_bal, w, color="#0284C7", label="Balanced OOF ROC-AUC")
    b2 = ax1.bar(x + w / 2, vals_a_full, w, color="#0F766E", alpha=0.88, label="Full-Surface OOF ROC-AUC")
    b1[0].set_color("#E11D48")
    b2[0].set_color("#9F1239")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.2, fontweight="bold")
    ax1.set_ylim(54, 71)
    ax1.set_ylabel("ROC-AUC (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Protocol A (60 Complexes): QMaSIF vs. Lightweight EGNNs", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.3)

    # Panel B: Zero-Shot Independent External Benchmark (Pooled Balanced + Full Surface)
    order_b = [
        "QMaSIF (L=3, 23p)",
        "Ultra-Light EGNN (49p)",
        "Lightweight EGNN (83p)",
        "Compact EGNN (261p)",
        "Classical EGNN (3345p)",
        "Shared-Param GNN (23p)",
        "Shared-Param Fourier-GNN (23p)",
        "Center-Only Logistic (4p)",
    ]
    labels_b = [
        "QMaSIF\n(23p)",
        "Ultra-Light\nEGNN (49p)",
        "Light\nEGNN (83p)",
        "Compact\nEGNN (261p)",
        "Standard\nEGNN (3345p)",
        "Mirror\nGNN (23p)",
        "Fourier\nGNN (23p)",
        "Center\nLog. (4p)",
    ]
    vals_b_bal = [ext_res[k]["pooled_bal_roc_auc"] for k in order_b]
    vals_b_full = [ext_res[k]["pooled_full_roc_auc"] for k in order_b]

    x2 = np.arange(len(order_b))
    c1 = ax2.bar(x2 - w / 2, vals_b_bal, w, color="#2563EB", label="External Balanced ROC-AUC")
    c2 = ax2.bar(x2 + w / 2, vals_b_full, w, color="#14B8A6", alpha=0.88, label="External Full-Surface ROC-AUC")
    c1[0].set_color("#E11D48")
    c2[0].set_color("#9F1239")

    for bar in list(c1) + list(c2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=7.8, fontweight="bold")
    ymin_b = max(48, min(vals_b_bal + vals_b_full) - 4)
    ymax_b = max(vals_b_bal + vals_b_full) + 5
    ax2.set_ylim(ymin_b, ymax_b)
    ax2.set_ylabel("Zero-Shot External ROC-AUC (%)", fontsize=10, fontweight="bold")
    ax2.set_title(f"(b) Independent External Test ({n_ext_comp} PDBs, {n_ext_clus} Clusters, <30% SeqID)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.3)

    plt.tight_layout()
    plt.savefig("Fig_External_and_LightEGNN.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\n  [OK] Saved figure -> 'Fig_External_and_LightEGNN.png'")


def main():
    t_start = time.time()
    print("=" * 96)
    print("STEP 12: LIGHTWEIGHT EGNN SPECTRUM + INDEPENDENT ZERO-SHOT EXTERNAL DB5.5 BENCHMARK")
    print("=" * 96)

    # 1. Load original 60 complexes & exact 5-fold Protocol A cluster split
    orig_records = load_all_60_complexes_per_complex(k=4, radius=8.0)
    orig_clusters, fold_clusters, max_cross_pid = cluster_complexes_and_make_5folds(
        orig_records, identity_thresh=30.0, n_folds=5
    )

    # 2. Define comprehensive model suite (Flagship QMaSIF + Lightweight/Compact/Standard EGNNs + Key Mirrors)
    model_specs = {
        "QMaSIF (L=3, 23p)": {
            "fn": lambda: QMaSIFSiteModel(num_qubits=4, num_layers=3, use_canonical_sort=True),
            "lr": 0.03, "wd": 0.0,
        },
        "Ultra-Light EGNN (49p)": {
            "fn": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=1),
            "lr": 0.015, "wd": 1e-4,
        },
        "Lightweight EGNN (83p)": {
            "fn": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=2),
            "lr": 0.015, "wd": 1e-4,
        },
        "Compact EGNN (261p)": {
            "fn": lambda: ClassicalEGNN(in_dim=3, hidden_dim=4, num_layers=2),
            "lr": 0.01, "wd": 1e-4,
        },
        "Classical EGNN (3345p)": {
            "fn": lambda: ClassicalEGNN(in_dim=3, hidden_dim=16, num_layers=2),
            "lr": 0.005, "wd": 1e-4,
        },
        "Shared-Param GNN (23p)": {
            "fn": lambda: SharedParamClassicalGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
            "lr": 0.03, "wd": 0.0,
        },
        "Shared-Param Ising-GNN (23p)": {
            "fn": lambda: SharedParamClassicalGNN(num_nodes=4, num_layers=3, bilinear_ising=True),
            "lr": 0.03, "wd": 0.0,
        },
        "Shared-Param Fourier-GNN (23p)": {
            "fn": lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
            "lr": 0.03, "wd": 0.0,
        },
        "Shared-Param Fourier-Ising (23p)": {
            "fn": lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, bilinear_ising=True),
            "lr": 0.03, "wd": 0.0,
        },
        "Fair Classical MLP (321p)": {
            "fn": lambda: FairClassicalMLP(num_nodes=4),
            "lr": 0.01, "wd": 1e-4,
        },
        "Center-Only Logistic (4p)": {
            "fn": lambda: CenterOnlyLogistic(),
            "lr": 0.03, "wd": 0.0,
        },
    }

    # 3. Train exact Protocol A 5-fold models (strictly on original 60 complexes)
    proto_a_res, trained_ensembles = run_5fold_and_save_models(
        orig_records, orig_clusters, fold_clusters, model_specs
    )

    # Save checkpoints so re-evaluation never needs retraining
    torch.save(
        {name: [m.state_dict() for m in ms] for name, ms in trained_ensembles.items()},
        "step12_protocolA_5fold_ensembles.pt",
    )

    # Print Protocol A Summary (highlighting the new Lightweight EGNNs vs QMaSIF)
    print("\n" + "=" * 116)
    print("PART 1 SUMMARY: PROTOCOL A (60 COMPLEXES, 37 CLUSTERS) — INCLUDING LIGHTWEIGHT GEOMETRIC EGNNs")
    print("=" * 116)
    hdr = f"{'Model Architecture':<33} | {'Params':>6} | {'Pooled OOF':>10} | {'5-Fold Mean±SD':>14} | {'Cluster Mean [95% CI]':>23} | {'Full-Surf':>9} | {'Brier':>6}"
    print(hdr)
    print("-" * len(hdr))
    for name in model_specs.keys():
        r = proto_a_res[name]
        cm, clo, chi = r["cluster_bal_mean_ci95"]
        print(
            f"{name:<33} | {r['params']:>6d} | {r['pooled_bal_roc_auc']:9.2f}% | "
            f"{r['fold_mean_std'][0]:5.2f} ± {r['fold_mean_std'][1]:4.2f}% | "
            f"{cm:5.2f}% [{clo:5.2f}, {chi:5.2f}] | {r['pooled_full_roc_auc']:8.2f}% | {r['brier']:.4f}"
        )

    # Paired Wilcoxon on Protocol A vs new Lightweight EGNNs
    q_a_comp = np.array(proto_a_res["QMaSIF (L=3, 23p)"]["per_complex_bal_aucs"])
    q_a_clus = np.array(proto_a_res["QMaSIF (L=3, 23p)"]["per_cluster_bal_aucs"])
    proto_a_stats = {}
    print("\n[PROTOCOL A PAIRED TESTS: QMaSIF (L=3, 23p) vs LIGHTWEIGHT & STANDARD EGNNs]")
    for b_name in ["Ultra-Light EGNN (49p)", "Lightweight EGNN (83p)", "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
        b_comp = np.array(proto_a_res[b_name]["per_complex_bal_aucs"])
        b_clus = np.array(proto_a_res[b_name]["per_cluster_bal_aucs"])
        _, p60 = safe_wilcoxon(q_a_comp, b_comp)
        _, p37 = safe_wilcoxon(q_a_clus, b_clus)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_a_clus, b_clus, n_boot=2000, seed=42)
        wins = int(np.sum(q_a_comp > b_comp))
        proto_a_stats[b_name] = {"delta_cluster_ci95": [dm, dlo, dhi], "p60": p60, "p37": p37, "wins_60": wins}
        print(f"  vs {b_name:<25} | ΔCluster: {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | p60={p60:.4f} | p37={p37:.4f} | Wins={wins}/60")

    # 4. Build External Independent Benchmark & Run Zero-Shot Evaluation
    aligner = make_blosum62_aligner()
    ext_records, ext_clusters, max_ext_pid, rejected_hom = build_external_complex_records(
        orig_records, aligner, k=4, radius=8.0, identity_thresh=30.0, seed=2026
    )

    ext_res = evaluate_ensemble_on_external(trained_ensembles, model_specs, ext_records, ext_clusters)

    n_ext_comp = len(ext_records)
    n_ext_clus = len(ext_clusters)
    print("\n" + "=" * 120)
    print(f"PART 2 SUMMARY: ZERO-SHOT EXTERNAL BENCHMARK ({n_ext_comp} UNSEEN DB5.5 COMPLEXES, {n_ext_clus} CLUSTERS, MAX SEQ-ID {max_ext_pid:.1f}%)")
    print("=" * 120)
    hdr2 = f"{'Model Architecture':<33} | {'Params':>6} | {'Bal ROC':>8} | {'Bal PR':>7} | {'Full-Surf':>9} | {'Complex Mean [95% CI]':>23} | {'Brier':>6}"
    print(hdr2)
    print("-" * len(hdr2))
    for name in model_specs.keys():
        r = ext_res[name]
        cm, clo, chi = r["complex_mean_ci95"]
        print(
            f"{name:<33} | {r['params']:>6d} | {r['pooled_bal_roc_auc']:7.2f}% | "
            f"{r['pooled_bal_pr_auc']:6.2f}% | {r['pooled_full_roc_auc']:8.2f}% | "
            f"{cm:5.2f}% [{clo:5.2f}, {chi:5.2f}] | {r['brier']:.4f}"
        )

    # Paired Statistical Tests on External Set
    q_ext_comp = np.array(ext_res["QMaSIF (L=3, 23p)"]["per_complex_bal_aucs"])
    q_ext_clus = np.array(ext_res["QMaSIF (L=3, 23p)"]["per_cluster_bal_aucs"])
    ext_baselines = [k for k in model_specs.keys() if k != "QMaSIF (L=3, 23p)"]

    raw_p_comp, raw_p_clus, ext_stats = [], [], {}
    for b_name in ext_baselines:
        b_comp = np.array(ext_res[b_name]["per_complex_bal_aucs"])
        b_clus = np.array(ext_res[b_name]["per_cluster_bal_aucs"])
        _, pc = safe_wilcoxon(q_ext_comp, b_comp)
        _, pcl = safe_wilcoxon(q_ext_clus, b_clus)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_ext_comp, b_comp, n_boot=2000, seed=42)
        dm_cl, dlo_cl, dhi_cl = cluster_bootstrap_diff_ci(q_ext_clus, b_clus, n_boot=2000, seed=42)
        wins = int(np.sum(q_ext_comp > b_comp))
        raw_p_comp.append(pc)
        raw_p_clus.append(pcl)
        ext_stats[b_name] = {
            "delta_complex_ci95": [dm, dlo, dhi],
            "delta_cluster_ci95": [dm_cl, dlo_cl, dhi_cl],
            "p_comp_raw": pc,
            "p_clus_raw": pcl,
            "wins": wins,
            "n_ext": n_ext_comp,
        }

    holm_pc = holm_bonferroni(raw_p_comp)
    holm_pcl = holm_bonferroni(raw_p_clus)
    for b_name, hpc, hpcl in zip(ext_baselines, holm_pc, holm_pcl):
        ext_stats[b_name]["p_comp_holm"] = hpc
        ext_stats[b_name]["p_clus_holm"] = hpcl

    print(f"\n[EXTERNAL PAIRED WILCOXON + HOLM-BONFERRONI (m={len(ext_baselines)}): QMaSIF (L=3, 23p) vs ALL CLASSICAL BASELINES]")
    print(f"{'Baseline':<33} | {'ΔComplex [95% CI]':>22} | {'p_comp (Holm)':>16} | {'p_clus (Holm)':>16} | {'Wins':>7}")
    print("-" * 106)
    for b_name in ext_baselines:
        sr = ext_stats[b_name]
        dm, dlo, dhi = sr["delta_complex_ci95"]
        sc = "*" if sr["p_comp_holm"] < 0.05 else " "
        scl = "*" if sr["p_clus_holm"] < 0.05 else " "
        print(
            f"{b_name:<33} | {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | "
            f"{sr['p_comp_raw']:.4f} ({sr['p_comp_holm']:.4f}{sc}) | "
            f"{sr['p_clus_raw']:.4f} ({sr['p_clus_holm']:.4f}{scl}) | {sr['wins']:2d}/{n_ext_comp}"
        )

    # 5. Also compute Combined 90+ Complex Diagnostic (Original 60 OOF + External Zero-Shot)
    print("\n[COMBINED ZERO-LEAKAGE DIAGNOSTIC: ORIGINAL 60 OOF + EXTERNAL ZERO-SHOT]")
    combined_stats = {}
    q_all = np.concatenate([q_a_comp, q_ext_comp])
    for b_name in ext_baselines:
        b_all = np.concatenate([
            np.array(proto_a_res[b_name]["per_complex_bal_aucs"]),
            np.array(ext_res[b_name]["per_complex_bal_aucs"]),
        ])
        _, p_all = safe_wilcoxon(q_all, b_all)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_all, b_all, n_boot=2000, seed=42)
        wins = int(np.sum(q_all > b_all))
        combined_stats[b_name] = {
            "n_total": int(len(q_all)),
            "delta_ci95": [dm, dlo, dhi],
            "p_raw": p_all,
            "wins": wins,
        }
        print(f"  vs {b_name:<31} (N={len(q_all)}) | Δ={dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | p={p_all:.4e} | Wins={wins}/{len(q_all)}")

    # 6. Plot & Save JSON
    plot_summary_figure(proto_a_res, ext_res, n_ext_comp, n_ext_clus)

    out_payload = {
        "protocol_a_results": proto_a_res,
        "protocol_a_light_egnn_stats": proto_a_stats,
        "external_metadata": {
            "n_complexes": n_ext_comp,
            "n_clusters": n_ext_clus,
            "max_seq_id_vs_orig60_pct": float(max_ext_pid),
            "accepted_pdb_ids": [r["pdb_id"] for r in ext_records],
            "rejected_for_homology": rejected_hom,
            "total_balanced_patches": int(sum(len(r["bal_labels"]) for r in ext_records)),
            "total_full_surface_residues": int(sum(len(r["full_labels"]) for r in ext_records)),
        },
        "external_results": ext_res,
        "external_paired_stats": ext_stats,
        "combined_zero_leakage_stats": combined_stats,
    }
    with open("step12_external_and_light_egnn_results.json", "w") as f:
        json.dump(out_payload, f, indent=2)

    print(f"\n✅ STEP 12 COMPLETED in {time.time() - t_start:.1f}s!")
    print("   Saved: 'step12_external_and_light_egnn_results.json', 'step12_protocolA_5fold_ensembles.pt', and 'Fig_External_and_LightEGNN.png'")


if __name__ == "__main__":
    main()