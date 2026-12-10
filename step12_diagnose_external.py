import os
import json
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

from qmasif_core import QMaSIFSiteModel
from step3_train_and_benchmark import ClassicalEGNN, FairClassicalMLP
from step7_priority1_cluster_cv import load_all_60_complexes_per_complex
from step9_final_reviewer_checks import SharedParamClassicalGNN
from step12_light_egnn_and_external_test import (
    CenterOnlyLogistic,
    SharedParamFourierGNN,
    make_blosum62_aligner,
    build_external_complex_records,
)
from step12_part2_external_eval import normalize_orig_records


def compute_hydrophobicity_contrast(records):
    deltas = []
    for r in records:
        h_ctr = r["bal_feats"][:, 0, 1].numpy()
        y = r["bal_labels"].numpy().astype(int)
        deltas.append(float(h_ctr[y == 1].mean() - h_ctr[y == 0].mean()))
    return np.array(deltas)


def main():
    orig_raw = load_all_60_complexes_per_complex(k=4, radius=8.0)
    orig_records = normalize_orig_records(orig_raw)
    aligner = make_blosum62_aligner()
    ext_records, ext_clusters, _, _ = build_external_complex_records(
        orig_records, aligner, k=4, radius=8.0, identity_thresh=30.0, seed=2026
    )

    # 1. Biophysical distribution shift check (Original 60 vs External 39)
    dh_orig = compute_hydrophobicity_contrast(orig_records)
    dh_ext = compute_hydrophobicity_contrast(ext_records)
    print("\n" + "=" * 88)
    print("DIAGNOSTIC 1: BIOPHYSICAL HYDROPHOBICITY CONTRAST (Orig 60 vs External 39)")
    print("=" * 88)
    print(f"  Original 60  -> mean Δh = {dh_orig.mean():+.4f} | polar/inverted (Δh<=0): {np.sum(dh_orig <= 0)}/60 ({np.mean(dh_orig <= 0)*100:.1f}%)")
    print(f"  External 39  -> mean Δh = {dh_ext.mean():+.4f} | polar/inverted (Δh<=0): {np.sum(dh_ext <= 0)}/39 ({np.mean(dh_ext <= 0)*100:.1f}%)")

    # 2. Single-Fold Mean vs 5-Fold Ensemble on External 39
    model_specs = {
        "QMaSIF (L=3, 23p)": lambda: QMaSIFSiteModel(num_qubits=4, num_layers=3, use_canonical_sort=True),
        "Ultra-Light EGNN (49p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=1),
        "Lightweight EGNN (83p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=2, num_layers=2),
        "Compact EGNN (261p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=4, num_layers=2),
        "Classical EGNN (3345p)": lambda: ClassicalEGNN(in_dim=3, hidden_dim=16, num_layers=2),
        "Shared-Param GNN (23p)": lambda: SharedParamClassicalGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
        "Shared-Param Fourier-GNN (23p)": lambda: SharedParamFourierGNN(num_nodes=4, num_layers=3, bilinear_ising=False),
        "Center-Only Logistic (4p)": lambda: CenterOnlyLogistic(),
    }

    saved = torch.load("step12_protocolA_5fold_ensembles.pt", weights_only=False)
    all_ext_pos = torch.cat([r["bal_pos"] for r in ext_records], dim=0)
    all_ext_feats = torch.cat([r["bal_feats"] for r in ext_records], dim=0)
    all_ext_ctr = torch.cat([r["bal_ctr"] for r in ext_records], dim=0)
    all_ext_y = torch.cat([r["bal_labels"] for r in ext_records], dim=0).numpy().astype(int)

    print("\n" + "=" * 88)
    print("DIAGNOSTIC 2: SINGLE-FOLD MEAN ± SD vs 5-FOLD ENSEMBLE ON EXTERNAL 39 (N=3104)")
    print("=" * 88)
    print(f"{'Model':<32} | {'Single-Fold Mean±SD':>20} | {'5-Fold Ensemble':>15} | {'Ens Gain':>9} | {'Per-Fold AUCs'}")
    print("-" * 112)

    q_ens_per_comp = None
    egnn_ens_per_comp = None

    with torch.no_grad():
        for name, fn in model_specs.items():
            fold_aucs = []
            fold_probs = []
            for f_idx, sd in enumerate(saved[name]):
                m = fn()
                m.load_state_dict(sd)
                m.eval()
                p = torch.sigmoid(m(all_ext_pos, all_ext_feats, center_pos=all_ext_ctr)).numpy()
                fold_probs.append(p)
                fold_aucs.append(roc_auc_score(all_ext_y, p) * 100.0)
            ens_p = np.mean(fold_probs, axis=0)
            ens_auc = roc_auc_score(all_ext_y, ens_p) * 100.0
            sf_mean, sf_std = float(np.mean(fold_aucs)), float(np.std(fold_aucs, ddof=1))
            f_str = ", ".join(f"{a:.1f}" for a in fold_aucs)
            print(f"{name:<32} | {sf_mean:6.2f}% ± {sf_std:4.2f}%     | {ens_auc:14.2f}% | {ens_auc - sf_mean:+8.2f}% | [{f_str}]")

            if name == "QMaSIF (L=3, 23p)":
                q_ens_per_comp = []
                for r in ext_records:
                    ps = [torch.sigmoid(fn_load(fn, sd)(r["bal_pos"], r["bal_feats"], center_pos=r["bal_ctr"])).numpy()
                          for sd in saved[name]]
                    q_ens_per_comp.append(roc_auc_score(r["bal_labels"].numpy().astype(int), np.mean(ps, axis=0)) * 100.0)
                q_ens_per_comp = np.array(q_ens_per_comp)
            if name == "Compact EGNN (261p)":
                egnn_ens_per_comp = []
                for r in ext_records:
                    ps = [torch.sigmoid(fn_load(fn, sd)(r["bal_pos"], r["bal_feats"], center_pos=r["bal_ctr"])).numpy()
                          for sd in saved[name]]
                    egnn_ens_per_comp.append(roc_auc_score(r["bal_labels"].numpy().astype(int), np.mean(ps, axis=0)) * 100.0)
                egnn_ens_per_comp = np.array(egnn_ens_per_comp)

    # 3. Correlation with Δh on External 39 + Worst/Best gap complexes
    r_q, p_q = stats.pearsonr(dh_ext, q_ens_per_comp)
    r_e, p_e = stats.pearsonr(dh_ext, egnn_ens_per_comp)
    diff = q_ens_per_comp - egnn_ens_per_comp
    print("\n" + "=" * 88)
    print("DIAGNOSTIC 3: EXTERNAL ERROR ANALYSIS (QMaSIF vs Compact EGNN)")
    print("=" * 88)
    print(f"  External Δh correlation -> QMaSIF: r={r_q:+.3f} (p={p_q:.2e}) | Compact EGNN: r={r_e:+.3f} (p={p_e:.2e})")
    print(f"  External Hydrophobic (Δh>0, n={np.sum(dh_ext>0)}): QMaSIF={q_ens_per_comp[dh_ext>0].mean():.2f}% vs Compact EGNN={egnn_ens_per_comp[dh_ext>0].mean():.2f}%")
    print(f"  External Polar (Δh<=0, n={np.sum(dh_ext<=0)}):      QMaSIF={q_ens_per_comp[dh_ext<=0].mean():.2f}% vs Compact EGNN={egnn_ens_per_comp[dh_ext<=0].mean():.2f}%")
    print("\n  Largest drops (QMaSIF - Compact EGNN):")
    order = np.argsort(diff)
    for idx in order[:8]:
        print(f"    {ext_records[idx]['pdb_id']:<10} | Δh={dh_ext[idx]:+.3f} | QMaSIF={q_ens_per_comp[idx]:5.2f}% | EGNN={egnn_ens_per_comp[idx]:5.2f}% | Diff={diff[idx]:+6.2f}%")


def fn_load(fn, sd):
    m = fn()
    m.load_state_dict(sd)
    m.eval()
    return m


if __name__ == "__main__":
    main()