# QMaSIF: $\mathrm{E}(3)$-Invariant Geometric Quantum Learning for Protein Interface Site Prediction

Official reproducible codebase for **QMaSIF**, an $\mathrm{E}(3)$-invariant hybrid quantum-classical architecture combining shared-scale $SU(2)$ data re-uploading, Euclidean distance-conditioned Ising-$ZZ$ entanglement ($\propto 1/d_{ij}$), and global $SU(2)$ mixing for unbound protein--protein interaction (PPI) interface site prediction.

## Key Highlights & Benchmark Summary

Without claiming quantum computational speedup, this repository implements a controlled iso-feature and iso-parameter evaluation across **100 experimental DB5.5 complexes** (**76 homology-independent clusters** at $\le 30\%$ BLOSUM62 Smith--Waterman sequence identity; **28,787 exposed surface residues**) against **12 classical baselines**:

* **Dual Symmetry Readouts:**
  * *Flagship Pseudo-Canonical Readout* ($L=3$, **23 parameters**): deterministic quantized lexicographic ordering (`0.00` deviation on generic continuous patches).
  * *Sorting-Free Symmetric Readout* ($L=3$, **21 parameters**): exact analytic $S_k$-invariance verified across all $4! = 24$ permutations ($\le 2.98 \times 10^{-7}$) even under adversarial exact feature ties.
* **Multi-Framework Parity:** Float32 numerical parity verified against PennyLane Parameter-Shift Rule ($\le 3.58 \times 10^{-7}$) and Qiskit `AerSimulator` statevector ($\le 3.99 \times 10^{-7}$).
* **Protocol A (60 Complexes, 37 Clusters, 5-Fold Cluster-Level CV; Max Cross-Fold ID 26.67%):**
  * Flagship **QMaSIF (23p)** achieves **65.37%** pooled balanced OOF and **66.20%** full-surface OOF ROC-AUC with the lowest Brier score (**0.2342**), outperforming all 12 classical baselines—including lightweight-to-standard EGNNs (49p: 61.03%, 83p: 61.46%, 261p: 62.97%, 3,345p: 63.30%) and four exact 23-parameter structural/Fourier mirrors (59.36%--61.64%).
* **Zero-Shot Independent External Cohort (40 Unseen DB5.5 Complexes, 39 Clusters; Max ID vs. Protocol A: 26.79%):**
  * Evaluated strictly zero-shot using locked Protocol A 5-fold ensembles. **QMaSIF (23p)** attains **63.14%** balanced (**64.06%** full-surface; single-fold $62.49 \pm 0.91\%$), trailing lightweight/compact EGNNs (**64.97%--65.20%** balanced; Compact EGNN $p_{39}^{\text{Holm}} = 0.0495$), while retaining $3\text{--}5\times$ lower single-fold variance than 23-parameter classical mirrors ($\pm 0.91\%$ vs. $\pm 2.95\%\text{--}4.52\%$).
  * Across all **100 complexes (76 independent clusters)**, QMaSIF reaches **statistical parity** with lightweight-to-standard EGNNs ($\Delta_{\text{cluster}} \le +0.59\%$, $p_{76} \ge 0.3844$).
* **Mechanistic Diagnostics (`step12_diagnose_external.py` & `step13_test_qmasif_v2.py`):**
  * Links error modes to interface hydrophobicity contrast ($r = +0.543$ internal; $+0.618$ vs. $+0.734$ external), an external shift in single-residue linear separability (Center-Only Logistic: $59.17\% \to 63.99\%$) favoring EGNN residual skip connections, and periodic phase wrapping.
  * Follow-up `QMaSIF-v2` controls (bounded angles, free $\langle Z_0 Z_j \rangle$ correlators, Gaussian distance kernel, radial $d_{0i}$ channel) remain in the **62.28%--63.33%** external ROC-AUC range.
* **Hardware-Realistic Noise & 3D Interpretability:**
  * Calibrated IBM `FakeBrisbane` (Eagle r3) and `FakeTorino` (Heron r1) heavy-hex transpilation benchmarks confirm strong noise resilience ($\le 0.57\%$ ROC-AUC loss, Pearson $r \ge 0.9971$).
  * Multi-patch gradient trainability ($k, L \le 8$) across 10 diverse unseen PDB patches and PyMOL 3D hotspot localization on unseen complex `1AK4` (**83.09%** full-surface ROC-AUC).

---

## Repository Structure

```text
QMaSIF/
├── qmasif_core.py                              # Vectorized PyTorch statevector & density-matrix VQC engine
├── step2_build_pdb_dataset.py                  # Unbound monomer surface fields & deterministic FPS patch extraction
├── step3_train_and_benchmark.py                # Protocol B holdout training, EGNN/MLP baselines & rotational stress tests
├── step7_priority1_cluster_cv.py               # Protocol A 5-fold BLOSUM62 cluster-level CV (60 complexes, 37 clusters)
├── step9_final_reviewer_checks.py              # 23p classical mirrors, Holm-Bonferroni & adversarial symmetry checks
├── step12_light_egnn_and_external_test.py      # Lightweight EGNN spectrum (49p, 83p, 261p) & 5-fold ensemble training
├── step12_part2_external_eval.py               # Zero-shot 40-complex external DB5.5 evaluation & 100-complex stats
├── step12_diagnose_external.py                 # Single-fold vs. ensemble variance & external hydrophobicity diagnostics
├── step13_test_qmasif_v2.py                    # QMaSIF-v2 controls (bounded angles, <Z_0 Z_j>, Gaussian kernel, d_0i)
├── run_all.py                                  # Unified pipeline runner (supports full run or Steps 12-13 only)
├── figures/                                    # Publication-ready figures (incl. Fig_External_and_LightEGNN.png)
└── results/                                    # Saved JSON benchmark outputs & summary tables
```

---

## Quick Start

### 1. Environment Setup
```bash
pip install torch numpy scipy scikit-learn matplotlib biopython pennylane qiskit qiskit-aer qiskit-ibm-runtime
```

### 2. Reproducing Key Experiments

Run the lightweight EGNN spectrum and 40-complex zero-shot external benchmark (Steps 12--13):
```bash
python run_all.py --external-only
```

Or execute individual scripts directly:
```bash
# Train Protocol A 5-fold ensembles (QMaSIF + Lightweight-to-Standard EGNNs + 23p Mirrors)
python step12_light_egnn_and_external_test.py

# Zero-shot evaluation on 40 unseen DB5.5 complexes (39 clusters) & 100-complex combined stats
python step12_part2_external_eval.py

# Single-fold vs. ensemble variance & external hydrophobicity contrast diagnostics
python step12_diagnose_external.py

# QMaSIF-v2 architectural control diagnostics (bounded angles, free <Z_0 Z_j>, Gaussian kernel, radial d_0i)
python step13_test_qmasif_v2.py
```

---

## Citation

If you use this code or benchmark in your research, please cite:

```bibtex
@article{hasannezhad2026qmasif,
  title   = {QMaSIF: E(3)-Invariant Geometric Quantum Learning via Data Re-uploading SU(2) Rotations and Distance-Conditioned Ising-ZZ Entanglement for Protein Interface Site Prediction},
  author  = {Hasannezhad Soufyani, Mohammad},
  year    = {2026},
  note    = {Department of Computer Science, University of Tabriz}
}
```