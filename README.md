# QMaSIF: E(3)-Invariant Geometric Quantum Learning for Protein Interface Site Prediction

Official reproducible codebase for the manuscript:

> **QMaSIF: $\text{E}(3)$-Invariant Geometric Quantum Learning via Data Re-uploading $SU(2)$ Rotations and Distance-Conditioned Ising-$ZZ$ Entanglement for Protein Interface Site Prediction**  
> Mohammad Hasannezhad Soufyani — Department of Computer Science, University of Tabriz

---

## Overview

**QMaSIF** is an ultra-lightweight, $\text{E}(3)$-invariant hybrid quantum-classical architecture for predicting protein–protein interaction (PPI) interface sites directly from unbound monomer surface patches.

- **Unbound Monomer Descriptors:** Deterministic farthest-point sampling (FPS, $R_{\text{cut}}=8.0\,\text{\AA}$, $k=4$ default) over three Gaussian-smoothed $\text{E}(3)$-invariant surface fields: Debye–Hückel screened electrostatics ($q$), Wimley–White/Kyte–Doolittle interfacial hydrophobicity ($h$), and half-sphere exposure/packing ($s$).
- **Quantum Ansatz ($k=4$ qubits, $L=3$ layers):** Shared-scale $SU(2)$ data re-uploading, all-to-all Euclidean distance-conditioned Ising-$ZZ$ entanglement ($\theta_{ij}^{(l)} = \gamma_l / (d_{ij}+\epsilon)$), and shared global $SU(2)$ mixing layers.
- **Dual Readout Variants:**
  - **Flagship Pseudo-Canonical Readout (23 params at $L=3$):** Practically permutation-invariant on generic continuous coordinates.
  - **Sorting-Free Symmetric Readout (21 params at $L=3$):** Analytically $S_k$-permutation-invariant across all $4!=24$ permutations even under adversarial exact feature ties ($\max|\Delta\text{logit}| = 2.98\times 10^{-7}$).

---

## Key Quantitative Results (Manuscript Summary)

### Protocol A — Primary 5-Fold Cluster-Level CV (60 DB5.5 Complexes, 37 Independent Clusters, $\le 30\%$ BLOSUM62 Identity)

| Model Architecture | Params | Pooled OOF | 5-Fold Mean ± SD | Cluster Mean [95% CI] | Full-Surf OOF ($N=17{,}416$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **QMaSIF ($L=3$, Flagship)** | **23** | **65.37%** | **65.60 ± 1.83%** | **64.19% [59.26, 68.90]** | **66.20%** |
| QMaSIF ($L=2$, Shallow) | 17 | 64.37% | 64.34 ± 4.54% | 62.22% [57.58, 66.80] | 64.63% |
| QMaSIF Symmetric Readout (Exact $S_k$) | 21 | 63.80% | 64.37 ± 3.06% | 62.71% [58.13, 67.07] | 64.46% |
| Classical EGNN ($\text{E}(3)$-inv.) | 3,345 | 63.30% | 63.48 ± 1.58% | 61.52% [56.92, 65.80] | 64.39% |
| Fair Classical MLP (18-dim) | 321 | 61.64% | 61.78 ± 3.85% | 61.35% [57.04, 65.47] | 61.83% |
| Shared-Param Classical GNN | 23 | 61.64% | 61.87 ± 2.87% | 61.11% [56.70, 65.17] | 62.08% |
| Iso-Param Tiny DeepSet MLP | 17 | 61.63% | 62.71 ± 1.98% | 61.39% [57.05, 65.39] | 64.08% |
| Iso-Param Linear (18-dim) | 19 | 61.10% | 62.07 ± 3.00% | 60.81% [56.18, 65.13] | 62.57% |
| Shared-Param Ising-GNN | 23 | 60.71% | 61.33 ± 0.87% | 61.13% [56.81, 64.99] | 60.99% |
| Shared-Param Fourier-GNN | 23 | 60.49% | 61.47 ± 1.61% | 61.92% [57.23, 66.40] | 60.09% |
| Shared-Param Fourier-Ising GNN | 23 | 59.36% | 60.42 ± 3.63% | 59.48% [55.50, 63.21] | 59.84% |
| Center-Only Logistic | 4 | 59.21% | 60.17 ± 1.64% | 59.85% [55.87, 63.74] | 59.56% |

- **Statistical Rigor ($m=9$ baselines):** Primary independent 37-cluster tests yield unadjusted gains across 8/9 baselines ($p_{37} \le 0.0423$; 6 strictly positive 95% cluster bootstrap CIs) that become conservative under family-wise Holm–Bonferroni correction ($p_{37}^{\text{Holm}} = 0.0617$ vs. Center-Only Logistic; $0.0885$ vs. EGNN). Secondary complex-level paired Wilcoxon tests remain significant across all 9 baselines ($p_{60}^{\text{Holm}} \le 0.0333$).
- **Calibration & Latency (Balanced OOF $N=5{,}154$):** Lowest OOF **Brier score (`0.2342`)** and **NLL (`0.6625`)** with low **ECE (`0.0264`)** vs. Classical EGNN (`0.2386` / `0.6721`), running at **33.71 ms/complex** (`116.1 µs/residue`) on CPU.
- **Mechanistic Error Modes ($N=60$):** Per-complex full-surface ROC-AUC correlates strongly with interface hydrophobicity contrast $\Delta\bar{h}$ (Pearson $r = +0.543$, $p = 7.54\times 10^{-6}$): **67.58% ± 10.65%** on 51 hydrophobic-enriched interfaces (`1XD3`: 91.61%, `1CLV`: 81.74%) vs. **50.37% ± 16.31%** on 9 polar/inverted interfaces (`1QA9`: 23.62%, `1KAC`: 33.07%).
- **Hardware-Realistic Noise Benchmarks (Protocol B, $N=848$ unseen patches, 2,048 shots):** Offline Qiskit transpilation (`opt_level=3`, statevector parity $\le 3.99\times 10^{-7}$) compiles both $L=2$ and $L=3$ onto **4 adjacent physical qubits** on IBM `FakeBrisbane` (Eagle r3, native ECR) and `FakeTorino` (Heron r1, native CZ) with **$\le 0.57\%$ ROC-AUC degradation** and score fidelity **$r \ge 0.9971$** (`FakeTorino` $L=3$: $-0.34\%$, $r=0.9983$).
- **3D PyMOL Localization (Protocol B):** Unseen complex `1AK4` achieves **83.09%** full-surface ROC-AUC ($r = -0.483, p = 5.40\times 10^{-8}$).

---

## Installation

```bash
pip install -r requirements.txt
# Additional Qiskit packages required for Step 10 (IBM FakeBrisbane / FakeTorino benchmarks):
pip install qiskit qiskit-aer qiskit-ibm-runtime
```

---

## Step-by-Step Mapping to Manuscript Artifacts

| Step | Script | Manuscript Tables / Figures | Key Outputs | Approx. CPU Time |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `step1_verify_core.py` | **Table 1** (PennyLane parameter-shift parity, non-zero gradients, physical sensitivity, $\text{E}(3)$ & generic perm) | Console verification report | ~5 s |
| **2** | `step2_build_pdb_dataset.py` | **Table 2** (60 DB5.5 PDBs, 37 BLOSUM62 $\le 30\%$ clusters, zero-leakage check) | `qmasif_real_pdb_site_dataset.pt`, `pdb_cache/` | ~15 s (cached) |
| **3** | `step3_train_and_benchmark.py` | **Table 7**, **Figs. 4–6** (Protocol B 5-seed holdout & $SO(3)+50\,\text{\AA}$ stress test) | `qmasif_best_model.pt`, `step3_benchmark_results.json`, `Fig2–Fig4a` | ~8 min |
| **4** | `step4_ablations.py` | **Table 8**, **Fig. 7** (Protocol B qubit width $k$ & depth $L$ scaling sweeps) | `step4_ablation_results.json`, `Fig4b_Ablations_and_Scaling.png` | ~12 min |
| **5** | `step5_nisq_and_bp.py` | **Fig. 8** (Vectorized density-matrix depolarizing noise $p\in[0\%,15\%]$ & finite-shot stability) | `step5_nisq_bp_results.json`, `Fig5a_NISQ_Noise_and_Shots.png` | ~3 min |
| **6** | `step6_pymol_interpretability.py` | **Fig. 10** (Full-surface inference on 2,855 residues, 3-zone enrichment, `1AK4` PyMOL export) | `step6_interpretability_results.json`, `Fig5bc_*`, `pymol/` | ~20 s |
| **7** | `step7_priority1_cluster_cv.py` | **Tables 3–4** (Protocol A 5-fold cluster CV across 60 PDBs / 37 clusters + iso-param baselines) | `step7_cluster_cv_results.json`, `Fig_Priority1_*` | ~20 min |
| **8** | `step8_priority2_3_ablation_and_symmetry.py` | **Table 1** (24-perm tie test), **Table 6**, **Fig. 3** (Fair $L=3$ 5-fold ablations & Symmetric Readout) | `step8_ablation_cv_results.json`, `Fig_Priority2_*` | ~45 min |
| **9** | `step9_final_reviewer_checks.py` | **Tables 3–4** (23p GNN/Ising mirrors), **Fig. 12** (10-patch gradient trainability) | `step9_final_reviewer_results.json`, `Fig6_Barren_Plateaus.png` | ~12 min |
| **10** | `step10_qiskit_fake_brisbane.py` | **Table 1** (Qiskit parity), **Table 9**, **Fig. 9** (IBM `FakeBrisbane` & `FakeTorino` $L=2, L=3$ noise + REM) | `qmasif_best_model_L3.pt`, `step10_ibm_fake_brisbane_results.json`, `Fig_Hardware_FakeBrisbane.png` | ~15 min |
| **11** | `step11_fourier_and_error_analysis.py` | **Tables 3–5** (23p Fourier mirrors, Holm $m=9$, Brier/ECE/latency), **Fig. 11** (weights & 60-complex error modes) | `step11_fourier_and_error_analysis.json`, `Fig_Fourier_Calibration_ErrorModes.png` | ~19 min |
| **12** | `polish_step11_figure.py` | **Fig. 11** (Recover 4-char PDB codes & non-negative error-bar polish without retraining) | Updates `step11_*.json` & `Fig_Fourier_Calibration_ErrorModes.png` | ~2 s |
| **13** | `update_fig2_for_overleaf.py` | **Fig. 2** (Parameter efficiency frontier & paired cluster bootstrap CI plot) | `Fig_Priority1_ClusterCV_IsoParam.png` | ~2 s |

---

## Reproducing Experiments

```bash
# 1. Verify all scripts, checkpoints, and directories
python run_all.py --check

# 2. Fast smoke test (Steps 1, 2, 6 using saved checkpoint)
python run_all.py --quick

# 3. Run a single step (e.g., Step 10 IBM hardware benchmark or Step 11 Fourier/error analysis)
python run_all.py --step 10
python run_all.py --step 11

# 4. Resume from Step 10 through Step 13
python run_all.py --from-step 10

# 5. Full reproduction from scratch (Steps 1 through 13)
python run_all.py --full
```

Pre-computed raw JSON outputs for every experiment are archived in `results/`, publication figures in `figures/`, trained Protocol B checkpoints in `qmasif_best_model.pt` ($L=2$) and `qmasif_best_model_L3.pt` ($L=3$), and PyMOL visualization files in `pymol/`.