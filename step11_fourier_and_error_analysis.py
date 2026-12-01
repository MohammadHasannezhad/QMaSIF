"""
Step 11: Classical 23-Parameter Fourier-Graph Mirrors (5-Fold Cluster CV),
         Probability Calibration (Brier / ECE / NLL), Inference Latency,
         and 60-Complex Mechanistic Biophysical Error-Mode Analysis.

Reuses exact 60-complex / 37-cluster splits and training utilities from Step 7 & Step 9.
"""

import inspect
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import matplotlib.pyplot as plt

from qmasif_core import QMaSIFSiteModel, canonical_sort_batch
import step7_priority1_cluster_cv as s7_mod
from step7_priority1_cluster_cv import (
    load_all_60_complexes_per_complex,
    cluster_complexes_and_make_5folds,
    concat_records,
    train_fold_model,
    safe_wilcoxon,
    cluster_bootstrap_ci,
    cluster_bootstrap_diff_ci,
)


# ==============================================================================
# 1. Structurally Matched 23-Parameter Classical Fourier-Graph Mirrors
# ==============================================================================
class SharedParamFourierGNN(nn.Module):
    """
    Exact 23-parameter classical trigonometric (Fourier re-uploading) mirror of
    flagship QMaSIF (k=4, L=3):
      - Same 4 canonically sorted nodes & 3 features (q, h, s)
      - Same L=3 layers of periodic data re-uploading via sin(...) (omega: 3x3 = 9 params)
      - Same all-to-all distance-conditioned coupling (gamma: 3 params):
          * periodic_ising=False: additive 1/(d_ij + eps) message passing
          * periodic_ising=True : periodic Ising-like sin(gamma_l / (d_ij + eps)) * (a_i * a_j)
      - Same shared global sinusoidal node mixing (beta: 3x2 = 6 params)
      - Same 5-parameter canonical linear readout (4 weights + 1 bias)
      Total trainable parameters: 9 + 3 + 6 + 5 = 23 (EXACT 1:1 parity with QMaSIF L=3).
    """

    def __init__(self, num_nodes: int = 4, num_layers: int = 3,
                 periodic_ising: bool = False, eps: float = 1e-5):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_layers = num_layers
        self.periodic_ising = periodic_ising
        self.eps = eps

        self.omega = nn.Parameter(torch.tensor([[1.2, 2.0, 1.5]], dtype=torch.float32).repeat(num_layers, 1))
        self.gamma = nn.Parameter(torch.linspace(0.5, 1.0, num_layers))
        self.beta = nn.Parameter(torch.tensor([[0.5, 0.3]], dtype=torch.float32).repeat(num_layers, 1))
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
            # 1. Shared-scale trigonometric (Fourier) data re-uploading
            phase = h + 0.5 * np.pi + self.omega[l, 0] * q_f + self.omega[l, 1] * h_f + self.omega[l, 2] * s_f
            a = torch.sin(phase)

            # 2. All-to-all distance-conditioned geometric coupling
            if self.periodic_ising:
                sin_coup = torch.where(
                    off_diag,
                    torch.sin(self.gamma[l] / (dist_mat + self.eps)),
                    torch.zeros_like(dist_mat),
                )
                msg = a * torch.bmm(sin_coup, a.unsqueeze(-1)).squeeze(-1)
            else:
                msg = self.gamma[l] * torch.bmm(inv_d, a.unsqueeze(-1)).squeeze(-1)

            # 3. Shared global sinusoidal mixing
            h = torch.sin(self.beta[l, 0] * a + msg + self.beta[l, 1])

        return self.readout(h).squeeze(-1)


# ==============================================================================
# 2. Utilities: Holm-Bonferroni, Calibration (ECE/Brier/NLL), EGNN Resolver
# ==============================================================================
def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, pvals[idx] * (m - rank))
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Computes Expected Calibration Error (ECE) and bin statistics for reliability diagrams."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc, bin_cnt = [], [], []
    N = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            conf = float(np.mean(y_prob[mask]))
            acc = float(np.mean(y_true[mask]))
            ece += (cnt / N) * abs(acc - conf)
            bin_conf.append(conf)
            bin_acc.append(acc)
            bin_cnt.append(cnt)
    return float(ece), bin_conf, bin_acc, bin_cnt


def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    ece, b_conf, b_acc, b_cnt = compute_ece(y_true, p_clip, n_bins=n_bins)
    return {
        "roc_auc": float(roc_auc_score(y_true, p_clip) * 100.0),
        "pr_auc": float(average_precision_score(y_true, p_clip) * 100.0),
        "brier": float(brier_score_loss(y_true, p_clip)),
        "ece_10bin": ece,
        "nll": float(log_loss(y_true, p_clip)),
        "rel_conf": b_conf,
        "rel_acc": b_acc,
        "rel_cnt": b_cnt,
    }


def resolve_egnn_factory():
    """Finds the exact Classical EGNN class from step7 or step3 without brittle name assumptions."""
    candidates = [s7_mod]
    try:
        import step3_train_and_benchmark as s3_mod
        candidates.append(s3_mod)
    except Exception:
        pass

    for mod in candidates:
        for attr_name, obj in vars(mod).items():
            if inspect.isclass(obj) and issubclass(obj, nn.Module) and "egnn" in attr_name.lower():
                sig = inspect.signature(obj.__init__)
                params = list(sig.parameters.keys())[1:]
                try:
                    _ = obj()
                    return lambda cls=obj: cls(), attr_name
                except TypeError:
                    if "in_dim" in params:
                        return lambda cls=obj: cls(in_dim=3), attr_name
    return None, None


def get_record_pdb_id(rec: dict, fallback_idx: int) -> str:
    for key in ["pdb_id", "complex_id", "name", "id", "pdb"]:
        if key in rec and rec[key]:
            return str(rec[key])
    return f"Complex_{fallback_idx:02d}"


def run_cv_model(model_fn, records, clusters, fold_clusters, name: str,
                 lr: float = 0.03, wd: float = 0.0, epochs: int = 65, batch_size: int = 128):
    n_complexes = len(records)
    n_params = sum(p.numel() for p in model_fn().parameters() if p.requires_grad)
    print(f"\n>>> Running 5-Fold Cluster-Level CV: {name} | Exact Params: {n_params}")

    oof_bal_probs = [None] * n_complexes
    oof_full_probs = [None] * n_complexes
    per_complex_bal_auc = np.zeros(n_complexes, dtype=np.float64)
    per_complex_full_auc = np.zeros(n_complexes, dtype=np.float64)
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
            model_fn, train_t, val_t,
            seed=42 + f * 100, epochs=epochs, batch_size=batch_size,
            lr=lr, wd=wd,
        )
        model.eval()
        fold_models.append(model)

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
                fy = rec["full_labels"].numpy().astype(int)
                oof_full_probs[c_idx] = fp
                per_complex_full_auc[c_idx] = roc_auc_score(fy, fp) * 100.0

        fold_auc = roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0
        fold_bal_aucs.append(float(fold_auc))
        print(f"    Fold {f+1}/5 | Fold Balanced ROC-AUC: {fold_auc:5.2f}%")

    all_bal_p = np.concatenate(oof_bal_probs)
    all_bal_y = np.concatenate([r["bal_labels"].numpy().astype(int) for r in records])
    all_full_p = np.concatenate(oof_full_probs)
    all_full_y = np.concatenate([r["full_labels"].numpy().astype(int) for r in records])

    per_cluster_bal_auc = np.array([
        float(np.mean([per_complex_bal_auc[idx] for idx in grp])) for grp in clusters
    ], dtype=np.float64)
    cl_mean, cl_lo, cl_hi = cluster_bootstrap_ci(per_cluster_bal_auc, n_boot=2000, seed=42)

    # Benchmark CPU inference latency across all 60 full-surface complexes (17,416 patches)
    ref_model = fold_models[0]
    with torch.no_grad():
        _ = ref_model(records[0]["full_pos"], records[0]["full_feats"], center_pos=records[0]["full_ctr"])
        t_inf0 = time.perf_counter()
        n_repeats = 3
        for _ in range(n_repeats):
            for rec in records:
                _ = ref_model(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])
        elapsed_inf = (time.perf_counter() - t_inf0) / n_repeats

    ms_per_complex = (elapsed_inf / n_complexes) * 1000.0
    us_per_residue = (elapsed_inf / len(all_full_y)) * 1e6

    res = {
        "params": n_params,
        "time_s": float(time.time() - t0),
        "fold_bal_aucs": fold_bal_aucs,
        "fold_mean_std": [float(np.mean(fold_bal_aucs)), float(np.std(fold_bal_aucs, ddof=1))],
        "pooled_bal_roc_auc": float(roc_auc_score(all_bal_y, all_bal_p) * 100.0),
        "pooled_bal_pr_auc": float(average_precision_score(all_bal_y, all_bal_p) * 100.0),
        "pooled_full_roc_auc": float(roc_auc_score(all_full_y, all_full_p) * 100.0),
        "cluster_bal_mean_ci95": [cl_mean, cl_lo, cl_hi],
        "per_complex_bal_aucs": per_complex_bal_auc.tolist(),
        "per_complex_full_aucs": per_complex_full_auc.tolist(),
        "per_cluster_bal_aucs": per_cluster_bal_auc.tolist(),
        "calibration_bal": compute_calibration_metrics(all_bal_y, all_bal_p, n_bins=10),
        "calibration_full": compute_calibration_metrics(all_full_y, all_full_p, n_bins=10),
        "latency_ms_per_complex": float(ms_per_complex),
        "latency_us_per_residue": float(us_per_residue),
    }
    return res, fold_models


# ==============================================================================
# 3. Mechanistic Parameter Extraction & 60-Complex Biophysical Error Analysis
# ==============================================================================
def analyze_learned_parameters(q_models: list):
    """Aggregates learned QMaSIF (L=3, 23p) parameters across all 5 CV folds."""
    omegas = np.stack([m.quantum_layer.omega.detach().cpu().numpy() for m in q_models], axis=0)
    gammas = np.stack([m.quantum_layer.gamma.detach().cpu().numpy() for m in q_models], axis=0)
    betas = np.stack([m.quantum_layer.beta.detach().cpu().numpy() for m in q_models], axis=0)
    w_out = np.stack([m.readout.weight.detach().cpu().numpy().reshape(-1) for m in q_models], axis=0)
    b_out = np.array([float(m.readout.bias.detach().cpu().item()) for m in q_models])

    print("\n" + "=" * 94)
    print("PART 3A: MECHANISTIC LEARNED QMaSIF PARAMETERS (5-FOLD CV MEAN ± SD)")
    print("=" * 94)
    for l in range(omegas.shape[1]):
        print(
            f"  Layer {l+1} | "
            f"ω_q (Elec): {omegas[:, l, 0].mean():+.3f} ± {omegas[:, l, 0].std(ddof=1):.3f} | "
            f"ω_h (Hydro): {omegas[:, l, 1].mean():+.3f} ± {omegas[:, l, 1].std(ddof=1):.3f} | "
            f"ω_s (Expo): {omegas[:, l, 2].mean():+.3f} ± {omegas[:, l, 2].std(ddof=1):.3f} | "
            f"γ (ZZ): {gammas[:, l].mean():+.3f} ± {gammas[:, l].std(ddof=1):.3f}"
        )
    print(
        "  Readout | "
        + " | ".join([f"w_{i}: {w_out[:, i].mean():+.3f}±{w_out[:, i].std(ddof=1):.3f}" for i in range(4)])
        + f" | b: {b_out.mean():+.3f}±{b_out.std(ddof=1):.3f}"
    )

    return {
        "omega_abs_mean": np.abs(omegas).mean(axis=0).tolist(),
        "omega_abs_std": np.abs(omegas).std(axis=0, ddof=1).tolist(),
        "omega_mean": omegas.mean(axis=0).tolist(),
        "omega_std": omegas.std(axis=0, ddof=1).tolist(),
        "gamma_abs_mean": np.abs(gammas).mean(axis=0).tolist(),
        "gamma_abs_std": np.abs(gammas).std(axis=0, ddof=1).tolist(),
        "gamma_mean": gammas.mean(axis=0).tolist(),
        "gamma_std": gammas.std(axis=0, ddof=1).tolist(),
        "beta_mean": betas.mean(axis=0).tolist(),
        "readout_w_mean": w_out.mean(axis=0).tolist(),
        "readout_w_std": w_out.std(axis=0, ddof=1).tolist(),
        "readout_b_mean": float(b_out.mean()),
    }


def analyze_biophysical_error_modes(records: list, per_complex_bal_aucs: list, per_complex_full_aucs: list):
    """
    Correlates per-complex QMaSIF ROC-AUC (N=60) against each complex's biophysical
    interface contrasts (Δh hydrophobicity, Δ|q| electrostatics, Δs exposure).
    """
    rows = []
    for idx, rec in enumerate(records):
        # Canonical sort guarantees index 0 is the exact center surface residue
        _, feats_s = canonical_sort_batch(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])
        feats_c = feats_s[:, 0, :].numpy()  # [N_res, 3] -> (q, h, s)
        lbl = rec["full_labels"].numpy().astype(int)
        pos_m = lbl == 1
        neg_m = lbl == 0

        q_abs = np.abs(feats_c[:, 0])
        h_val = feats_c[:, 1]
        s_val = feats_c[:, 2]

        delta_h = float(h_val[pos_m].mean() - h_val[neg_m].mean())
        delta_q_abs = float(q_abs[pos_m].mean() - q_abs[neg_m].mean())
        delta_s = float(s_val[pos_m].mean() - s_val[neg_m].mean())
        mean_h_iface = float(h_val[pos_m].mean())
        mean_qabs_iface = float(q_abs[pos_m].mean())

        rows.append({
            "idx": idx,
            "pdb_id": get_record_pdb_id(rec, idx),
            "n_surf": int(len(lbl)),
            "n_iface": int(pos_m.sum()),
            "bal_auc": float(per_complex_bal_aucs[idx]),
            "full_auc": float(per_complex_full_aucs[idx]),
            "delta_h": delta_h,
            "delta_q_abs": delta_q_abs,
            "delta_s": delta_s,
            "mean_h_iface": mean_h_iface,
            "mean_qabs_iface": mean_qabs_iface,
        })

    full_aucs = np.array([r["full_auc"] for r in rows])
    bal_aucs = np.array([r["bal_auc"] for r in rows])

    print("\n" + "=" * 94)
    print("PART 3B: 60-COMPLEX BIOPHYSICAL ERROR-MODE CORRELATIONS (QMaSIF L=3 FULL-SURFACE AUC)")
    print("=" * 94)
    corrs = {}
    for metric_key, label in [
        ("delta_h", "Interface Hydrophobicity Contrast (Δh = h_iface - h_non)"),
        ("mean_h_iface", "Mean Interface Hydrophobicity (h_iface)"),
        ("delta_q_abs", "Interface Charge Magnitude Contrast (Δ|q|)"),
        ("delta_s", "Interface Exposure/Flatness Contrast (Δs)"),
    ]:
        vals = np.array([r[metric_key] for r in rows])
        pr, pp = pearsonr(vals, full_aucs)
        sr, sp = spearmanr(vals, full_aucs)
        pr_b, pp_b = pearsonr(vals, bal_aucs)
        corrs[metric_key] = {
            "pearson_r_full": float(pr), "pearson_p_full": float(pp),
            "spearman_rho_full": float(sr), "spearman_p_full": float(sp),
            "pearson_r_bal": float(pr_b), "pearson_p_bal": float(pp_b),
        }
        print(f"  {label:<58} | r={pr:+.3f} (p={pp:.2e}) | ρ={sr:+.3f} (p={sp:.2e})")

    hydro_aucs = [r["full_auc"] for r in rows if r["delta_h"] > 0]
    polar_aucs = [r["full_auc"] for r in rows if r["delta_h"] <= 0]
    print(
        f"\n  Stratified Full-Surface ROC-AUC -> "
        f"Hydrophobic-Enriched (Δh > 0, n={len(hydro_aucs)}): {np.mean(hydro_aucs):.2f}% ± {np.std(hydro_aucs, ddof=1):.2f}% | "
        f"Polar/Inverted (Δh <= 0, n={len(polar_aucs)}): {np.mean(polar_aucs):.2f}% ± {np.std(polar_aucs, ddof=1):.2f}%"
    )

    sorted_rows = sorted(rows, key=lambda r: r["full_auc"])
    print("\n  --- Bottom-5 Hardest Complexes (Error Modes) ---")
    for r in sorted_rows[:5]:
        print(
            f"    {r['pdb_id']:<12} | Full AUC: {r['full_auc']:5.2f}% | Bal AUC: {r['bal_auc']:5.2f}% | "
            f"Δh: {r['delta_h']:+.3f} | Δ|q|: {r['delta_q_abs']:+.3f} | Δs: {r['delta_s']:+.3f}"
        )
    print("  --- Top-5 Best Localized Complexes ---")
    for r in sorted_rows[-5:][::-1]:
        print(
            f"    {r['pdb_id']:<12} | Full AUC: {r['full_auc']:5.2f}% | Bal AUC: {r['bal_auc']:5.2f}% | "
            f"Δh: {r['delta_h']:+.3f} | Δ|q|: {r['delta_q_abs']:+.3f} | Δs: {r['delta_s']:+.3f}"
        )

    return {
        "correlations": corrs,
        "hydrophobic_enriched_subset": {
            "n": len(hydro_aucs),
            "mean_full_auc": float(np.mean(hydro_aucs)),
            "std_full_auc": float(np.std(hydro_aucs, ddof=1)),
        },
        "polar_inverted_subset": {
            "n": len(polar_aucs),
            "mean_full_auc": float(np.mean(polar_aucs)),
            "std_full_auc": float(np.std(polar_aucs, ddof=1)),
        },
        "per_complex_details": rows,
    }


# ==============================================================================
# 4. Main Execution
# ==============================================================================
def main():
    t_total = time.time()
    print("=" * 94)
    print("STEP 11: 23p FOURIER MIRRORS, PROBABILITY CALIBRATION & BIOPHYSICAL ERROR-MODE ANALYSIS")
    print("=" * 94)

    records = load_all_60_complexes_per_complex(k=4, radius=8.0)
    clusters, fold_clusters, max_cross_pid = cluster_complexes_and_make_5folds(
        records, identity_thresh=30.0, n_folds=5
    )

    # 1. Run 5-Fold CV for the two 23-param Classical Fourier Mirrors
    fourier_add_res, _ = run_cv_model(
        lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, periodic_ising=False),
        records, clusters, fold_clusters,
        name="Shared-Param Fourier-GNN (23p)", lr=0.03, wd=0.0,
    )
    fourier_ising_res, _ = run_cv_model(
        lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, periodic_ising=True),
        records, clusters, fold_clusters,
        name="Shared-Param Fourier-Ising GNN (23p)", lr=0.03, wd=0.0,
    )

    # 2. Run 5-Fold CV for Flagship QMaSIF (L=3, 23p) & Classical EGNN for OOF calibration, latency & weights
    qmasif_L3_res, q_fold_models = run_cv_model(
        lambda: QMaSIFSiteModel(num_qubits=4, num_layers=3),
        records, clusters, fold_clusters,
        name="QMaSIF (L=3, 23p) [OOF Calibration, Latency & Weights]", lr=0.03, wd=0.0,
    )

    egnn_factory, egnn_cls_name = resolve_egnn_factory()
    egnn_res = None
    if egnn_factory is not None:
        egnn_res, _ = run_cv_model(
            egnn_factory, records, clusters, fold_clusters,
            name=f"Classical EGNN ({egnn_cls_name}) [Calibration & Latency]",
            lr=0.005, wd=1e-4,
        )
    else:
        print("[WARN] Could not auto-resolve EGNN class; skipping EGNN calibration curve.")

    # 3. Merge with saved Step 7 & Step 9 results for unified Holm-Bonferroni comparison (m=9)
    with open("step7_cluster_cv_results.json", "r") as f:
        s7 = json.load(f)
    all_models = dict(s7["models"])
    if os.path.exists("step9_final_reviewer_results.json"):
        with open("step9_final_reviewer_results.json", "r") as f:
            s9 = json.load(f)
        all_models.update(s9.get("matched_23p_classical_models", {}))

    all_models["Shared-Param Fourier-GNN (23p)"] = fourier_add_res
    all_models["Shared-Param Fourier-Ising GNN (23p)"] = fourier_ising_res

    q_anchor_name = "QMaSIF (L=3, 23p)"
    q_comp = np.array(all_models[q_anchor_name]["per_complex_bal_aucs"])
    q_clus = np.array(all_models[q_anchor_name]["per_cluster_bal_aucs"])

    baselines_order = [
        "Center-Only Logistic (4p)",
        "Iso-Param Linear (19p)",
        "Iso-Param Tiny MLP (17p)",
        "Shared-Param Classical GNN (23p)",
        "Shared-Param Ising-GNN (23p)",
        "Shared-Param Fourier-GNN (23p)",
        "Shared-Param Fourier-Ising GNN (23p)",
        "Fair Classical MLP (321p)",
        "Classical EGNN (3345p)",
    ]
    baselines_present = [b for b in baselines_order if b in all_models]

    print("\n" + "=" * 114)
    print("PART 1 SUMMARY: 5-FOLD CLUSTER CV INCLUDING 23-PARAM CLASSICAL FOURIER MIRRORS")
    print("=" * 114)
    hdr = f"{'Model Architecture':<38} | {'Params':>6} | {'Pooled OOF':>10} | {'5-Fold Mean±SD':>14} | {'Cluster Mean [95% CI]':>23} | {'Full-Surf OOF':>13}"
    print(hdr)
    print("-" * len(hdr))
    for m_name in ["QMaSIF (L=3, 23p)"] + baselines_present:
        r = all_models[m_name]
        cm, clo, chi = r["cluster_bal_mean_ci95"]
        print(
            f"{m_name:<38} | {r['params']:>6d} | {r['pooled_bal_roc_auc']:9.2f}% | "
            f"{r['fold_mean_std'][0]:5.2f} ± {r['fold_mean_std'][1]:4.2f}% | "
            f"{cm:5.2f}% [{clo:5.2f}, {chi:5.2f}] | {r['pooled_full_roc_auc']:12.2f}%"
        )

    raw_p60, raw_p37, stats_rows = [], [], {}
    for b_name in baselines_present:
        b_comp = np.array(all_models[b_name]["per_complex_bal_aucs"])
        b_clus = np.array(all_models[b_name]["per_cluster_bal_aucs"])
        _, p60 = safe_wilcoxon(q_comp, b_comp)
        _, p37 = safe_wilcoxon(q_clus, b_clus)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_clus, b_clus, n_boot=2000, seed=42)
        wins = int(np.sum(q_comp > b_comp))
        raw_p60.append(p60)
        raw_p37.append(p37)
        stats_rows[b_name] = {
            "cluster_delta_ci95": [dm, dlo, dhi],
            "p60_raw": p60,
            "p37_raw": p37,
            "wins_60": wins,
        }

    for b_name, hp60, hp37 in zip(baselines_present, holm_bonferroni(raw_p60), holm_bonferroni(raw_p37)):
        stats_rows[b_name]["p60_holm"] = hp60
        stats_rows[b_name]["p37_holm"] = hp37

    print(f"\n[PAIRED WILCOXON + HOLM-BONFERRONI (m={len(baselines_present)}): Flagship QMaSIF (L=3, 23p) vs ALL CLASSICAL BASELINES]")
    print(f"{'Baseline':<38} | {'ΔCluster [95% CI]':>22} | {'p60 (Holm)':>16} | {'p37 (Holm)':>16} | {'Wins':>6}")
    print("-" * 112)
    for b_name in baselines_present:
        sr = stats_rows[b_name]
        dm, dlo, dhi = sr["cluster_delta_ci95"]
        s60 = "*" if sr["p60_holm"] < 0.05 else " "
        s37 = "*" if sr["p37_holm"] < 0.05 else " "
        print(
            f"{b_name:<38} | {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | "
            f"{sr['p60_raw']:.4f} ({sr['p60_holm']:.4f}{s60}) | "
            f"{sr['p37_raw']:.4f} ({sr['p37_holm']:.4f}{s37}) | {sr['wins_60']:2d}/60"
        )

    # 4. Print Calibration & Latency Summary
    print("\n" + "=" * 102)
    print("PART 2 SUMMARY: PROBABILITY CALIBRATION (BALANCED OOF N=5,154) & CPU INFERENCE LATENCY")
    print("=" * 102)
    print(f"{'Model Architecture':<36} | {'Brier':>7} | {'ECE(10)':>8} | {'NLL':>7} | {'ms/Complex':>11} | {'µs/Residue':>11}")
    print("-" * 102)
    cal_models = [
        ("QMaSIF (L=3, 23p)", qmasif_L3_res),
        ("Shared-Param Fourier-GNN (23p)", fourier_add_res),
        ("Shared-Param Fourier-Ising GNN (23p)", fourier_ising_res),
    ]
    if egnn_res is not None:
        cal_models.append(("Classical EGNN (3345p)", egnn_res))
    for m_label, r in cal_models:
        cb = r["calibration_bal"]
        print(
            f"{m_label:<36} | {cb['brier']:7.4f} | {cb['ece_10bin']:8.4f} | {cb['nll']:7.4f} | "
            f"{r['latency_ms_per_complex']:9.2f}ms | {r['latency_us_per_residue']:9.1f}µs"
        )

    # 5. Part 3: Mechanistic Parameter Inspection & 60-Complex Biophysical Error Modes
    param_summary = analyze_learned_parameters(q_fold_models)
    error_summary = analyze_biophysical_error_modes(
        records, qmasif_L3_res["per_complex_bal_aucs"], qmasif_L3_res["per_complex_full_aucs"]
    )

    # 6. Publication-Grade 3-Panel Figure
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.1), dpi=300)

    # Panel (a): Reliability Diagram
    ax1.plot([0, 1], [0, 1], "--", color="#0F172A", lw=1.2, label="Perfect Calibration")
    palette = [
        ("QMaSIF (L=3, 23p)", qmasif_L3_res, "#0D9488", "o"),
        ("Fourier-GNN (23p)", fourier_add_res, "#D97706", "s"),
    ]
    if egnn_res is not None:
        palette.append(("Classical EGNN (3345p)", egnn_res, "#2563EB", "^"))
    for lbl, r, col, mk in palette:
        cb = r["calibration_bal"]
        ax1.plot(
            cb["rel_conf"], cb["rel_acc"], f"-{mk}", color=col, lw=2.0, markersize=5.5,
            label=f"{lbl}\n(Brier={cb['brier']:.3f}, ECE={cb['ece_10bin']:.3f})"
        )
    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(0.05, 0.95)
    ax1.set_xlabel("Mean Predicted Probability", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Observed Interface Fraction", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) OOF Probability Calibration (Reliability)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel (b): Learned |omega| & |gamma| Across Layers (5-Fold Mean ± SD)
    layers = np.arange(3)
    w_bar = 0.20
    om_m = np.array(param_summary["omega_abs_mean"])
    om_s = np.array(param_summary["omega_abs_std"])
    gm_m = np.array(param_summary["gamma_abs_mean"])
    gm_s = np.array(param_summary["gamma_abs_std"])

    ax2.bar(layers - 1.5*w_bar, om_m[:, 0], width=w_bar, yerr=om_s[:, 0], capsize=2.5, color="#0284C7", label=r"$|\omega_q|$ (Electrostatics)")
    ax2.bar(layers - 0.5*w_bar, om_m[:, 1], width=w_bar, yerr=om_s[:, 1], capsize=2.5, color="#E11D48", label=r"$|\omega_h|$ (Hydrophobicity)")
    ax2.bar(layers + 0.5*w_bar, om_m[:, 2], width=w_bar, yerr=om_s[:, 2], capsize=2.5, color="#16A34A", label=r"$|\omega_s|$ (Exposure)")
    ax2.bar(layers + 1.5*w_bar, gm_m, width=w_bar, yerr=gm_s, capsize=2.5, color="#9333EA", label=r"$|\gamma|$ (Ising-ZZ $1/d_{ij}$)")
    ax2.set_xticks(layers)
    ax2.set_xticklabels(["Layer 1", "Layer 2", "Layer 3"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Learned Parameter Magnitude (5-Fold Mean ± SD)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Mechanistic QMaSIF Layer Weights", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel (c): 60-Complex Biophysical Error-Mode Scatter (Δh vs. Full-Surface ROC-AUC)
    det = error_summary["per_complex_details"]
    dh_arr = np.array([r["delta_h"] for r in det])
    auc_arr = np.array([r["full_auc"] for r in det])
    colors_c = ["#0D9488" if dh > 0 else "#E11D48" for dh in dh_arr]
    ax3.scatter(dh_arr, auc_arr, c=colors_c, s=36, alpha=0.80, edgecolors="#0F172A", linewidths=0.4)
    ax3.axvline(0.0, color="#64748B", ls=":", lw=1.1)
    ax3.axhline(50.0, color="#E11D48", ls="--", lw=1.1, alpha=0.7)

    slope, intercept = np.polyfit(dh_arr, auc_arr, 1)
    xs = np.linspace(dh_arr.min() - 0.01, dh_arr.max() + 0.01, 100)
    c_dh = error_summary["correlations"]["delta_h"]
    ax3.plot(xs, slope * xs + intercept, "-", color="#0F172A", lw=1.6,
             label=f"OLS Trend ($r={c_dh['pearson_r_full']:+.3f}$, $p={c_dh['pearson_p_full']:.1e}$)")

    det_sorted = sorted(det, key=lambda r: r["full_auc"])
    for r in det_sorted[:2] + det_sorted[-2:]:
        ax3.annotate(
            r["pdb_id"][:4], (r["delta_h"], r["full_auc"]),
            textcoords="offset points", xytext=(5, 3), fontsize=7.8, fontweight="bold", color="#0F172A"
        )

    ax3.set_xlabel(r"Interface Hydrophobicity Contrast ($\Delta \bar{h} = \bar{h}_{\mathrm{iface}} - \bar{h}_{\mathrm{non}}$)", fontsize=9.2, fontweight="bold")
    ax3.set_ylabel("Per-Complex Full-Surface ROC-AUC (%)", fontsize=9.5, fontweight="bold")
    ax3.set_title("(c) 60-Complex Biophysical Error Modes", fontsize=10.5, fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    plt.tight_layout()
    plt.savefig("Fig_Fourier_Calibration_ErrorModes.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save JSON report
    report = {
        "fourier_23p_mirrors": {
            "Shared-Param Fourier-GNN (23p)": fourier_add_res,
            "Shared-Param Fourier-Ising GNN (23p)": fourier_ising_res,
        },
        "qmasif_L3_calibration_and_latency": qmasif_L3_res,
        "egnn_calibration_and_latency": egnn_res,
        "unified_wilcoxon_holm_m9": stats_rows,
        "learned_parameters_5fold": param_summary,
        "biophysical_error_modes_60complexes": error_summary,
        "runtime_s": float(time.time() - t_total),
    }
    with open("step11_fourier_and_error_analysis.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ STEP 11 COMPLETED in {(time.time() - t_total) / 60.0:.1f} min!")
    print("   Saved: 'step11_fourier_and_error_analysis.json' and 'Fig_Fourier_Calibration_ErrorModes.png'")


if __name__ == "__main__":
    main()