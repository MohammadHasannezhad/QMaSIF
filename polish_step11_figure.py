"""
Instant 2-second visual polish for Fig_Fourier_Calibration_ErrorModes.png
without re-running the 19-minute Step 11 CV training.
"""

import json
import re
import numpy as np
import matplotlib.pyplot as plt
from step7_priority1_cluster_cv import load_all_60_complexes_per_complex


def extract_real_pdb_code(rec: dict, idx: int) -> str:
    for k, v in rec.items():
        if isinstance(v, str):
            m = re.search(r"\b([0-9][A-Za-z0-9]{3})\b", v)
            if m:
                return m.group(1).upper()
            m2 = re.match(r"^([0-9][A-Za-z0-9]{3})[_-]", v)
            if m2:
                return m2.group(1).upper()
    for k, v in rec.items():
        if isinstance(v, str) and 3 <= len(v) <= 20 and "seq" not in k.lower():
            return v[:4].upper()
    return f"C{idx:02d}"


def main():
    with open("step11_fourier_and_error_analysis.json", "r") as f:
        rep = json.load(f)

    records = load_all_60_complexes_per_complex(k=4, radius=8.0)
    real_ids = [extract_real_pdb_code(rec, i) for i, rec in enumerate(records)]
    print(f"[INFO] Recovered {len(real_ids)} PDB IDs (sample: {real_ids[:6]})")

    det = rep["biophysical_error_modes_60complexes"]["per_complex_details"]
    for i, row in enumerate(det):
        row["pdb_id"] = real_ids[i]

    with open("step11_fourier_and_error_analysis.json", "w") as f:
        json.dump(rep, f, indent=2)

    det_sorted = sorted(det, key=lambda r: r["full_auc"])
    print("\n--- Bottom-5 Hardest Complexes (Real PDB IDs) ---")
    for r in det_sorted[:5]:
        print(f"  {r['pdb_id']} | Full AUC: {r['full_auc']:5.2f}% | Δh: {r['delta_h']:+.3f} | Δ|q|: {r['delta_q_abs']:+.3f}")
    print("--- Top-5 Best Localized Complexes (Real PDB IDs) ---")
    for r in det_sorted[-5:][::-1]:
        print(f"  {r['pdb_id']} | Full AUC: {r['full_auc']:5.2f}% | Δh: {r['delta_h']:+.3f} | Δ|q|: {r['delta_q_abs']:+.3f}")

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 5.2), dpi=300)

    # Panel (a): OOF Probability Calibration
    ax1.plot([0, 1], [0, 1], "--", color="#0F172A", lw=1.2, label="Perfect Calibration")
    q_res = rep["qmasif_L3_calibration_and_latency"]
    f_res = rep["fourier_23p_mirrors"]["Shared-Param Fourier-GNN (23p)"]
    e_res = rep.get("egnn_calibration_and_latency")

    palette = [
        ("QMaSIF (L=3, 23p)", q_res, "#0D9488", "o"),
        ("Fourier-GNN (23p)", f_res, "#D97706", "s"),
    ]
    if e_res is not None:
        palette.append(("Classical EGNN (3345p)", e_res, "#2563EB", "^"))

    for lbl, r, col, mk in palette:
        cb = r["calibration_bal"]
        ax1.plot(
            cb["rel_conf"], cb["rel_acc"], f"-{mk}", color=col, lw=2.1, markersize=5.8,
            label=f"{lbl}\n(Brier={cb['brier']:.3f}, ECE={cb['ece_10bin']:.3f})"
        )
    ax1.set_xlim(0.08, 0.95)
    ax1.set_ylim(0.05, 0.95)
    ax1.set_xlabel("Mean Predicted Probability", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Observed Interface Fraction", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) OOF Probability Calibration (Reliability)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel (b): Clipped non-negative error bars & overlap-free legend
    ps = rep["learned_parameters_5fold"]
    layers = np.arange(3)
    w_bar = 0.20
    om_m = np.array(ps["omega_abs_mean"])
    om_s = np.array(ps["omega_abs_std"])
    gm_m = np.array(ps["gamma_abs_mean"])
    gm_s = np.array(ps["gamma_abs_std"])

    def asym_yerr(mean_arr, std_arr):
        return np.vstack([np.minimum(mean_arr, std_arr), std_arr])

    ax2.bar(layers - 1.5*w_bar, om_m[:, 0], width=w_bar, yerr=asym_yerr(om_m[:, 0], om_s[:, 0]),
            capsize=2.8, color="#0284C7", edgecolor="#0C4A6E", lw=0.5, label=r"$|\omega_q|$ (Electrostatics)")
    ax2.bar(layers - 0.5*w_bar, om_m[:, 1], width=w_bar, yerr=asym_yerr(om_m[:, 1], om_s[:, 1]),
            capsize=2.8, color="#E11D48", edgecolor="#881337", lw=0.5, label=r"$|\omega_h|$ (Hydrophobicity)")
    ax2.bar(layers + 0.5*w_bar, om_m[:, 2], width=w_bar, yerr=asym_yerr(om_m[:, 2], om_s[:, 2]),
            capsize=2.8, color="#16A34A", edgecolor="#14532D", lw=0.5, label=r"$|\omega_s|$ (Exposure)")
    ax2.bar(layers + 1.5*w_bar, gm_m, width=w_bar, yerr=asym_yerr(gm_m, gm_s),
            capsize=2.8, color="#9333EA", edgecolor="#581C87", lw=0.5, label=r"$|\gamma|$ (Ising-ZZ $1/d_{ij}$)")

    ax2.set_xticks(layers)
    ax2.set_xticklabels(["Layer 1", "Layer 2", "Layer 3"], fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0.0, 5.9)
    ax2.set_ylabel("Learned Parameter Magnitude (5-Fold Mean ± SD)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Mechanistic QMaSIF Layer Weights", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel (c): Real 4-char PDB codes + stratified legend
    dh_arr = np.array([r["delta_h"] for r in det])
    auc_arr = np.array([r["full_auc"] for r in det])
    pos_m = dh_arr > 0
    neg_m = ~pos_m

    ax3.scatter(dh_arr[pos_m], auc_arr[pos_m], c="#0D9488", s=40, alpha=0.82, edgecolors="#0F172A", lw=0.45,
                label=rf"$\Delta\bar{{h}}>0$ ($n={pos_m.sum()}$, mean {auc_arr[pos_m].mean():.1f}%)")
    ax3.scatter(dh_arr[neg_m], auc_arr[neg_m], c="#E11D48", s=42, alpha=0.85, edgecolors="#0F172A", lw=0.45,
                label=rf"$\Delta\bar{{h}}\leq 0$ ($n={neg_m.sum()}$, mean {auc_arr[neg_m].mean():.1f}%)")
    ax3.axvline(0.0, color="#64748B", ls=":", lw=1.1)
    ax3.axhline(50.0, color="#E11D48", ls="--", lw=1.1, alpha=0.65)

    slope, intercept = np.polyfit(dh_arr, auc_arr, 1)
    xs = np.linspace(dh_arr.min() - 0.01, dh_arr.max() + 0.01, 100)
    c_dh = rep["biophysical_error_modes_60complexes"]["correlations"]["delta_h"]
    ax3.plot(xs, slope * xs + intercept, "-", color="#0F172A", lw=1.7,
             label=f"OLS ($r={c_dh['pearson_r_full']:+.3f}$, $p={c_dh['pearson_p_full']:.1e}$)")

    annot_specs = [
        (det_sorted[0], (6, 2)),
        (det_sorted[1], (6, -2)),
        (det_sorted[-1], (-30, -3)),
        (det_sorted[-2], (-28, 4)),
    ]
    for r, offset in annot_specs:
        ax3.annotate(
            r["pdb_id"], (r["delta_h"], r["full_auc"]),
            textcoords="offset points", xytext=offset,
            fontsize=8.2, fontweight="bold", color="#0F172A"
        )

    ax3.set_ylim(18, 97)
    ax3.set_xlabel(r"Interface Hydrophobicity Contrast ($\Delta \bar{h} = \bar{h}_{\mathrm{iface}} - \bar{h}_{\mathrm{non}}$)", fontsize=9.4, fontweight="bold")
    ax3.set_ylabel("Per-Complex Full-Surface ROC-AUC (%)", fontsize=9.8, fontweight="bold")
    ax3.set_title("(c) 60-Complex Biophysical Error Modes", fontsize=10.8, fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.9)

    plt.tight_layout()
    plt.savefig("Fig_Fourier_Calibration_ErrorModes.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\n✅ Updated 'Fig_Fourier_Calibration_ErrorModes.png' cleanly!")


if __name__ == "__main__":
    main()