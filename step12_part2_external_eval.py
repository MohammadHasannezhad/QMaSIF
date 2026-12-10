import os
import json
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

from qmasif_core import QMaSIFSiteModel
from step2_build_pdb_dataset import parse_pdb_chains
from step3_train_and_benchmark import ClassicalEGNN, FairClassicalMLP
from step7_priority1_cluster_cv import (
    load_all_60_complexes_per_complex,
    cluster_complexes_and_make_5folds,
    safe_wilcoxon,
    cluster_bootstrap_ci,
    cluster_bootstrap_diff_ci,
)
from step9_final_reviewer_checks import SharedParamClassicalGNN, holm_bonferroni
from step12_light_egnn_and_external_test import (
    CenterOnlyLogistic,
    SharedParamFourierGNN,
    make_blosum62_aligner,
    build_external_complex_records,
    evaluate_ensemble_on_external,
    plot_summary_figure,
)


def normalize_orig_records(orig_records):
    """Ensure every record has standard 'pdb_id' and 'sequences' keys regardless of Step 7 naming."""
    print(f"[INFO] Detected Step 7 record keys: {list(orig_records[0].keys())}")
    normalized = []
    for rec in orig_records:
        r = dict(rec)
        # 1. Detect complex/pdb identifier
        pdb_tag = None
        for k in ("pdb_id", "complex", "name", "entry", "id", "pdb"):
            if k in r and isinstance(r[k], str):
                pdb_tag = r[k]
                break
        if pdb_tag is None:
            for v in r.values():
                if isinstance(v, str) and len(v) >= 4:
                    pdb_tag = v
                    break
        r["pdb_id"] = pdb_tag

        # 2. Detect or load sequences
        seqs = None
        for k in ("sequences", "seqs", "seq"):
            if k in r and isinstance(r[k], (list, tuple)) and len(r[k]) > 0:
                seqs = list(r[k])
                break
        if seqs is None:
            parts = pdb_tag.split("_")
            pid = parts[0].lower()
            pdb_path = os.path.join("pdb_cache", f"{pid}.pdb")
            chains = parse_pdb_chains(pdb_path)
            if len(parts) >= 3 and parts[1] in chains and parts[2] in chains:
                seqs = [chains[parts[1]]["sequence"], chains[parts[2]]["sequence"]]
            else:
                seqs = [ch["sequence"] for ch in chains.values()]
        r["sequences"] = seqs
        normalized.append(r)
    return normalized


@torch.no_grad()
def recompute_proto_a_oof_from_saved(records, clusters, fold_clusters, trained_ensembles):
    """Fast inference-only OOF reconstruction from saved 5-fold checkpoints (~3 seconds)."""
    n_complexes = len(records)
    oof_results = {}
    for name, fold_models in trained_ensembles.items():
        n_params = sum(p.numel() for p in fold_models[0].parameters() if p.requires_grad)
        oof_bal_probs = [None] * n_complexes
        oof_full_probs = [None] * n_complexes
        per_complex_bal_auc = np.zeros(n_complexes, dtype=np.float64)
        fold_bal_aucs = []

        for f in range(5):
            test_idx = [idx for _, grp in fold_clusters[f] for idx in grp]
            model = fold_models[f].eval()
            f_p, f_y = [], []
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
            fold_bal_aucs.append(float(roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0))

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
    return oof_results


def main():
    t0 = time.time()
    print("=" * 96)
    print("STEP 12 (PART 2): LOADING SAVED 5-FOLD ENSEMBLES + ZERO-SHOT EXTERNAL DB5.5 BENCHMARK")
    print("=" * 96)

    orig_records_raw = load_all_60_complexes_per_complex(k=4, radius=8.0)
    orig_clusters, fold_clusters, _ = cluster_complexes_and_make_5folds(
        orig_records_raw, identity_thresh=30.0, n_folds=5
    )
    orig_records = normalize_orig_records(orig_records_raw)

    model_specs = {
        "QMaSIF (L=3, 23p)": lambda: QMaSIFSiteModel(num_qubits=4, num_layers=3, use_canonical_sort=True),
        "Ultra-Light EGNN (49p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=1),
        "Lightweight EGNN (83p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=2),
        "Compact EGNN (261p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=4, num_layers=2),
        "Classical EGNN (3345p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=16, num_layers=2),
        "Shared-Param GNN (23p)": lambda: SharedParamClassicalGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
        "Shared-Param Ising-GNN (23p)": lambda: SharedParamClassicalGNN(num_nodes=4, num_layers=3, bilinear_ising=True),
        "Shared-Param Fourier-GNN (23p)": lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
        "Shared-Param Fourier-Ising (23p)": lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, bilinear_ising=True),
        "Fair Classical MLP (321p)": lambda: FairClassicalMLP(num_nodes=4),
        "Center-Only Logistic (4p)": lambda: CenterOnlyLogistic(),
    }

    saved = torch.load("step12_protocolA_5fold_ensembles.pt", weights_only=False)
    trained_ensembles = {}
    for name, fn in model_specs.items():
        ms = []
        for sd in saved[name]:
            m = fn()
            m.load_state_dict(sd)
            m.eval()
            ms.append(m)
        trained_ensembles[name] = ms
    print(f"[OK] Loaded saved 5-fold ensembles for {len(trained_ensembles)} models (0s retraining!).")

    proto_a_res = recompute_proto_a_oof_from_saved(orig_records, orig_clusters, fold_clusters, trained_ensembles)

    # Re-record Protocol A paired stats for Lightweight EGNNs
    q_a_comp = np.array(proto_a_res["QMaSIF (L=3, 23p)"]["per_complex_bal_aucs"])
    q_a_clus = np.array(proto_a_res["QMaSIF (L=3, 23p)"]["per_cluster_bal_aucs"])
    proto_a_stats = {}
    for b_name in ["Ultra-Light EGNN (49p)", "Lightweight EGNN (83p)", "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
        b_comp = np.array(proto_a_res[b_name]["per_complex_bal_aucs"])
        b_clus = np.array(proto_a_res[b_name]["per_cluster_bal_aucs"])
        _, p60 = safe_wilcoxon(q_a_comp, b_comp)
        _, p37 = safe_wilcoxon(q_a_clus, b_clus)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_a_clus, b_clus, n_boot=2000, seed=42)
        proto_a_stats[b_name] = {
            "delta_cluster_ci95": [dm, dlo, dhi], "p60": p60, "p37": p37,
            "wins_60": int(np.sum(q_a_comp > b_comp)),
        }

    # Build External Independent DB5.5 Test Set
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

    # External Paired Statistical Tests
    q_ext_comp = np.array(ext_res["QMaSIF (L=3, 23p)"]["per_complex_bal_aucs"])
    q_ext_clus = np.array(ext_res["QMaSIF (L=3, 23p)"]["per_cluster_bal_aucs"])
    ext_baselines = [k for k in model_specs.keys() if k != "QMaSIF (L=3, 23p)"]

    raw_pc, raw_pcl, ext_stats = [], [], {}
    for b_name in ext_baselines:
        b_comp = np.array(ext_res[b_name]["per_complex_bal_aucs"])
        b_clus = np.array(ext_res[b_name]["per_cluster_bal_aucs"])
        _, pc = safe_wilcoxon(q_ext_comp, b_comp)
        _, pcl = safe_wilcoxon(q_ext_clus, b_clus)
        dm, dlo, dhi = cluster_bootstrap_diff_ci(q_ext_comp, b_comp, n_boot=2000, seed=42)
        dm_cl, dlo_cl, dhi_cl = cluster_bootstrap_diff_ci(q_ext_clus, b_clus, n_boot=2000, seed=42)
        raw_pc.append(pc)
        raw_pcl.append(pcl)
        ext_stats[b_name] = {
            "delta_complex_ci95": [dm, dlo, dhi],
            "delta_cluster_ci95": [dm_cl, dlo_cl, dhi_cl],
            "p_comp_raw": pc, "p_clus_raw": pcl,
            "wins": int(np.sum(q_ext_comp > b_comp)), "n_ext": n_ext_comp,
        }

    for b_name, hpc, hpcl in zip(ext_baselines, holm_bonferroni(raw_pc), holm_bonferroni(raw_pcl)):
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

    # Combined Zero-Leakage Diagnostic (Original 60 OOF + External Zero-Shot, both complex & cluster level!)
    q_all_comp = np.concatenate([q_a_comp, q_ext_comp])
    q_all_clus = np.concatenate([q_a_clus, q_ext_clus])
    n_tot_comp = len(q_all_comp)
    n_tot_clus = len(q_all_clus)

    print(f"\n[COMBINED ZERO-LEAKAGE DIAGNOSTIC: {n_tot_comp} COMPLEXES / {n_tot_clus} INDEPENDENT CLUSTERS]")
    comb_raw_c, comb_raw_cl, combined_stats = [], [], {}
    for b_name in ext_baselines:
        b_all_comp = np.concatenate([np.array(proto_a_res[b_name]["per_complex_bal_aucs"]),
                                     np.array(ext_res[b_name]["per_complex_bal_aucs"])])
        b_all_clus = np.concatenate([np.array(proto_a_res[b_name]["per_cluster_bal_aucs"]),
                                     np.array(ext_res[b_name]["per_cluster_bal_aucs"])])
        _, p_c = safe_wilcoxon(q_all_comp, b_all_comp)
        _, p_cl = safe_wilcoxon(q_all_clus, b_all_clus)
        dm_cl, dlo_cl, dhi_cl = cluster_bootstrap_diff_ci(q_all_clus, b_all_clus, n_boot=2000, seed=42)
        comb_raw_c.append(p_c)
        comb_raw_cl.append(p_cl)
        combined_stats[b_name] = {
            "n_total_complexes": int(n_tot_comp),
            "n_total_clusters": int(n_tot_clus),
            "delta_cluster_ci95": [dm_cl, dlo_cl, dhi_cl],
            "p_comp_raw": p_c, "p_clus_raw": p_cl,
            "wins": int(np.sum(q_all_comp > b_all_comp)),
        }

    for b_name, hpc, hpcl in zip(ext_baselines, holm_bonferroni(comb_raw_c), holm_bonferroni(comb_raw_cl)):
        combined_stats[b_name]["p_comp_holm"] = hpc
        combined_stats[b_name]["p_clus_holm"] = hpcl
        sr = combined_stats[b_name]
        dm, dlo, dhi = sr["delta_cluster_ci95"]
        sc = "*" if hpc < 0.05 else " "
        scl = "*" if hpcl < 0.05 else " "
        print(
            f"  vs {b_name:<31} | ΔClus: {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | "
            f"p_comp={sr['p_comp_raw']:.4f} ({hpc:.4f}{sc}) | p_clus={sr['p_clus_raw']:.4f} ({hpcl:.4f}{scl}) | "
            f"Wins={sr['wins']}/{n_tot_comp}"
        )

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

    print(f"\n✅ STEP 12 PART 2 COMPLETED in {time.time() - t0:.1f}s!")
    print("   Saved: 'step12_external_and_light_egnn_results.json' and 'Fig_External_and_LightEGNN.png'")


if __name__ == "__main__":
    main()