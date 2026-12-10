"""
QMaSIF Master Reproducibility Runner
------------------------------------
Supports running either the core pipeline or the expanded Steps 12-13
(Lightweight EGNN spectrum, 40-complex zero-shot external DB5.5 benchmark,
external error diagnostics, and QMaSIF-v2 architectural controls).

Usage:
    python run_all.py                  # Run full available pipeline
    python run_all.py --external-only  # Run Steps 12-13 only (uses saved ensembles if present)
    python run_all.py --skip-v2        # Run without Step 13 QMaSIF-v2 diagnostics (~50 min on CPU)
"""

import os
import sys
import time
import argparse
import subprocess


CORE_STEPS = [
    ("Step 7: Protocol A 5-Fold Cluster-Level CV (60 Complexes, 37 Clusters)", "step7_priority1_cluster_cv.py"),
    ("Step 9: 23p Classical Mirrors & Adversarial Symmetry Verification", "step9_final_reviewer_checks.py"),
]

EXTERNAL_STEPS = [
    ("Step 12 (Part 1): Protocol A 5-Fold Ensembles incl. Lightweight EGNNs (49p, 83p, 261p)", "step12_light_egnn_and_external_test.py"),
    ("Step 12 (Part 2): Zero-Shot 40-Complex External DB5.5 Benchmark & 100-Complex Stats", "step12_part2_external_eval.py"),
    ("Step 12 (Diagnostics): Single-Fold Variance & External Hydrophobicity Analysis", "step12_diagnose_external.py"),
]

V2_DIAGNOSTIC_STEP = (
    "Step 13: QMaSIF-v2 Controls (Bounded Angles, Free <Z_0 Z_j>, Gaussian Kernel, Radial d_0i)",
    "step13_test_qmasif_v2.py",
)


def run_script(title: str, script_path: str) -> None:
    if not os.path.exists(script_path):
        print(f"[SKIP] {script_path} not found in current directory.")
        return

    print("\n" + "=" * 96)
    print(f"RUNNING: {title}")
    print(f"SCRIPT : {script_path}")
    print("=" * 96)
    t0 = time.time()
    result = subprocess.run([sys.executable, script_path], check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        raise RuntimeError(f"{script_path} exited with status {result.returncode} after {elapsed:.1f}s.")
    print(f"[DONE] {script_path} completed in {elapsed:.1f}s.")


def main():
    parser = argparse.ArgumentParser(description="Run QMaSIF reproducible benchmark pipeline.")
    parser.add_argument(
        "--external-only",
        action="store_true",
        help="Run only Steps 12-13 (Lightweight EGNNs, 40-complex external test, and v2 diagnostics).",
    )
    parser.add_argument(
        "--skip-v2",
        action="store_true",
        help="Skip Step 13 (QMaSIF-v2 architectural control diagnostics).",
    )
    args = parser.parse_args()

    t_total = time.time()
    steps_to_run = []

    if not args.external_only:
        steps_to_run.extend(CORE_STEPS)

    # If saved 5-fold ensembles already exist, Part 1 can be skipped automatically when running --external-only
    for title, script in EXTERNAL_STEPS:
        if args.external_only and script == "step12_light_egnn_and_external_test.py" and os.path.exists("step12_protocolA_5fold_ensembles.pt"):
            print("[INFO] Found saved 'step12_protocolA_5fold_ensembles.pt' — skipping Part 1 retraining.")
            continue
        steps_to_run.append((title, script))

    if not args.skip_v2:
        steps_to_run.append(V2_DIAGNOSTIC_STEP)

    for title, script in steps_to_run:
        run_script(title, script)

    print("\n" + "=" * 96)
    print(f"ALL SELECTED QMaSIF PIPELINE STEPS COMPLETED in {time.time() - t_total:.1f}s.")
    print("=" * 96)


if __name__ == "__main__":
    main()