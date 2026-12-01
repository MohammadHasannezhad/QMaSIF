"""
Master Reproducibility Runner for QMaSIF
(E(3)-Invariant Geometric Quantum Learning for Protein Interface Site Prediction)

Usage:
    python run_all.py --check         # Audit repository files, checkpoints, and folders
    python run_all.py --quick         # Fast smoke test: Steps 1, 2, 6 (uses saved checkpoint)
    python run_all.py --step 10       # Run a single pipeline step (1..13)
    python run_all.py --from-step 10  # Resume pipeline from Step N through Step 13
    python run_all.py --full          # Full end-to-end reproduction (Steps 1..13)
"""

import argparse
import os
import subprocess
import sys
import time

PIPELINE = [
    (1,  "step1_verify_core.py",                       "Mathematical & PennyLane parameter-shift verification (Table 1)"),
    (2,  "step2_build_pdb_dataset.py",                 "DB5.5 PDB download, surface fields & <=30% BLOSUM62 clustering (Table 2)"),
    (3,  "step3_train_and_benchmark.py",               "Protocol B 5-seed holdout benchmark & SO(3)+50A stress test (Table 7, Figs. 4-6)"),
    (4,  "step4_ablations.py",                         "Protocol B qubit width (k) & depth (L) scaling sweeps (Table 8, Fig. 7)"),
    (5,  "step5_nisq_and_bp.py",                       "Vectorized density-matrix depolarizing noise & finite-shot stability (Fig. 8)"),
    (6,  "step6_pymol_interpretability.py",            "Protocol B full-surface inference (2,855 residues) & 1AK4 PyMOL export (Fig. 10)"),
    (7,  "step7_priority1_cluster_cv.py",              "Protocol A 5-fold cluster-level CV across 60 PDBs / 37 clusters (Tables 3-4)"),
    (8,  "step8_priority2_3_ablation_and_symmetry.py", "Adversarial 24-perm tie test & fair L=3 5-fold CV ablations (Table 1, Table 6, Fig. 3)"),
    (9,  "step9_final_reviewer_checks.py",             "23p GNN/Ising mirrors & 10-patch gradient trainability (Tables 3-4, Fig. 12)"),
    (10, "step10_qiskit_fake_brisbane.py",             "Qiskit parity, Heavy-Hex audit & IBM FakeBrisbane/FakeTorino noise (Table 1, Table 9, Fig. 9)"),
    (11, "step11_fourier_and_error_analysis.py",       "23p Fourier mirrors, Holm m=9, Brier/ECE/latency & 60-complex error modes (Tables 3-5, Fig. 11)"),
    (12, "polish_step11_figure.py",                    "Recover 4-char PDB IDs & polish Fig. 11 (Fig_Fourier_Calibration_ErrorModes.png)"),
    (13, "update_fig2_for_overleaf.py",                "Generate publication-grade Fig. 2 (Fig_Priority1_ClusterCV_IsoParam.png)"),
]


def resolve_script(script_name: str):
    if os.path.exists(script_name):
        return script_name
    alt = os.path.join("scripts", script_name)
    if os.path.exists(alt):
        return alt
    return None


def run_check():
    print("=" * 90)
    print("QMaSIF REPOSITORY INTEGRITY CHECK (STEPS 1-13)")
    print("=" * 90)
    missing = []
    core_files = [
        "qmasif_core.py",
        "qmasif_best_model.pt",
        "qmasif_best_model_L3.pt",
        "README.md",
        "requirements.txt",
    ]
    for fname in core_files:
        ok = os.path.exists(fname)
        print(f"  [{'OK' if ok else 'MISSING':>7}] {fname}")
        if not ok:
            missing.append(fname)

    for step_num, script_name, _ in PIPELINE:
        found = resolve_script(script_name)
        status = "OK" if found else "MISSING"
        extra = f" (found as {found})" if found and found != script_name else ""
        print(f"  [{status:>7}] Step {step_num:02d}: {script_name}{extra}")
        if not found:
            missing.append(script_name)

    for folder in ["docs", "figures", "results", "pymol"]:
        ok = os.path.isdir(folder)
        n_items = len([f for f in os.listdir(folder) if not f.startswith(".")]) if ok else 0
        print(f"  [{'OK' if ok else 'MISSING':>7}] {folder}/ ({n_items} files)")

    if missing:
        print(f"\n[WARN] Missing {len(missing)} item(s): {missing}")
        sys.exit(1)
    print("\n[PASS] All core modules, checkpoints, and pipeline scripts (Steps 1-13) are ready!")


def main():
    parser = argparse.ArgumentParser(description="Reproduce all QMaSIF manuscript experiments.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify all scripts, checkpoints, and folders exist")
    group.add_argument("--quick", action="store_true", help="Fast smoke test: Steps 1, 2, and 6 (using saved checkpoint)")
    group.add_argument("--full", action="store_true", help="Run full pipeline from scratch (Steps 1 through 13)")
    group.add_argument("--step", type=int, choices=range(1, 14), metavar="N", help="Run only Step N (1..13)")
    group.add_argument("--from-step", type=int, choices=range(1, 14), metavar="N", help="Run Steps N through 13")
    args = parser.parse_args()

    if args.check:
        run_check()
        return

    if args.quick:
        selected = [s for s in PIPELINE if s[0] in (1, 2, 6)]
    elif args.full:
        selected = PIPELINE
    elif args.step is not None:
        selected = [s for s in PIPELINE if s[0] == args.step]
    else:
        selected = [s for s in PIPELINE if s[0] >= args.from_step]

    t_total = time.time()
    for step_num, script_name, desc in selected:
        script_path = resolve_script(script_name)
        if script_path is None:
            raise FileNotFoundError(f"Required script not found: '{script_name}'")
        print("=" * 90)
        print(f"[STEP {step_num:02d}] {desc}")
        print(f"          Running: {sys.executable} {script_path}")
        print("=" * 90)
        t0 = time.time()
        subprocess.run([sys.executable, script_path], check=True)
        print(f"[DONE] Step {step_num:02d} finished in {time.time() - t0:.1f}s\n")

    print("=" * 90)
    print(f"All selected QMaSIF steps completed in {(time.time() - t_total) / 60.0:.1f} min.")
    print("=" * 90)


if __name__ == "__main__":
    main()