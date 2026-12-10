import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

from qmasif_core import canonical_sort_batch, QMaSIFQuantumLayer
from step7_priority1_cluster_cv import (
    load_all_60_complexes_per_complex,
    cluster_complexes_and_make_5folds,
    concat_records,
    train_fold_model,
    safe_wilcoxon,
    cluster_bootstrap_diff_ci,
)
from step12_light_egnn_and_external_test import (
    make_blosum62_aligner,
    build_external_complex_records,
)
from step12_part2_external_eval import normalize_orig_records


# ==============================================================================
# 1. Strictly E(3)- and S_k-Invariant Classical Patch Summary (7 scalars)
# ==============================================================================
def extract_invariant_summary(pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None) -> torch.Tensor:
    """
    Returns [B, 7]: [q_ctr, h_ctr, s_ctr, mean(q_nbr), mean(h_nbr), mean(s_nbr), mean(d_nbr)/10]
    Strictly E(3)-invariant and analytically S_k-invariant (zero sorting).
    """
    B, k, _ = pos.shape
    if center_pos is None:
        center_pos = pos.mean(dim=1)
    d_ctr = torch.norm(pos - center_pos.unsqueeze(1), dim=-1)  # [B, k]
    ctr_idx = torch.argmin(d_ctr, dim=1)                       # [B]
    batch_idx = torch.arange(B, device=pos.device)

    f_ctr = feats[batch_idx, ctr_idx, :]                       # [B, 3]
    f_nbr = (feats.sum(dim=1) - f_ctr) / max(1, k - 1)         # [B, 3]
    d_nbr_mean = (d_ctr.sum(dim=1) - d_ctr[batch_idx, ctr_idx]) / max(1, k - 1) / 10.0
    return torch.cat([f_ctr, f_nbr, d_nbr_mean.unsqueeze(-1)], dim=-1)


def extract_rich_classical_patch_vec(pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None) -> torch.Tensor:
    """
    Strictly E(3)- and S_k-invariant classical feature vector (14 dims) for fair RBF Kernel baseline:
      [f_ctr(3), f_nbr_mean(3), f_nbr_std(3), f_ctr - f_nbr_mean(3), d_nbr_mean(1), d_pair_mean(1)]
    """
    B, k, _ = pos.shape
    if center_pos is None:
        center_pos = pos.mean(dim=1)
    d_ctr = torch.norm(pos - center_pos.unsqueeze(1), dim=-1)
    ctr_idx = torch.argmin(d_ctr, dim=1)
    batch_idx = torch.arange(B, device=pos.device)

    f_ctr = feats[batch_idx, ctr_idx, :]
    mask = torch.ones((B, k), dtype=torch.bool, device=pos.device)
    mask[batch_idx, ctr_idx] = False
    f_nbrs = feats[mask].view(B, k - 1, 3)

    f_nbr_mean = f_nbrs.mean(dim=1)
    f_nbr_std = f_nbrs.std(dim=1, unbiased=False)
    f_diff = f_ctr - f_nbr_mean

    d_nbr_mean = (d_ctr.sum(dim=1) - d_ctr[batch_idx, ctr_idx]) / max(1, k - 1) / 10.0
    dist_mat = torch.cdist(pos, pos, p=2)
    d_pair_mean = dist_mat.sum(dim=(1, 2)) / (k * (k - 1)) / 10.0

    return torch.cat([f_ctr, f_nbr_mean, f_nbr_std, f_diff, d_nbr_mean.unsqueeze(-1), d_pair_mean.unsqueeze(-1)], dim=-1)


# ==============================================================================
# 2. Heisenberg Projected Quantum Kernel (PQK) Feature Map (Huang et al., Nat. Comm.)
#    H = sum_i (a_q q_i X_i + a_h (h_i-0.5) Z_i + a_s (s_i-0.5) Y_i)
#        + sum_{i<j} (J / (d_ij + 1.0)) * (X_i X_j + 0.5 Y_i Y_j - Z_i Z_j)
#    Strictly E(3)-invariant, analytically S_k-invariant, zero training, convex downstream!
# ==============================================================================
class HeisenbergPQKExtractor:
    def __init__(self, num_qubits: int = 4, times=(0.6, 1.3, 2.2), J_scale: float = 2.5):
        self.k = num_qubits
        self.dim = 1 << num_qubits
        self.times = times
        self.J_scale = J_scale

        I2 = np.eye(2, dtype=np.complex64)
        X = np.array([[0, 1], [1, 0]], dtype=np.complex64)
        Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
        Z = np.array([[1, 0], [0, -1]], dtype=np.complex64)

        def op_on(op, idx):
            mats = [I2] * num_qubits
            mats[idx] = op
            out = mats[0]
            for m in mats[1:]:
                out = np.kron(out, m)
            return out

        self.X_ops = torch.tensor(np.stack([op_on(X, i) for i in range(num_qubits)]), dtype=torch.complex64)
        self.Y_ops = torch.tensor(np.stack([op_on(Y, i) for i in range(num_qubits)]), dtype=torch.complex64)
        self.Z_ops = torch.tensor(np.stack([op_on(Z, i) for i in range(num_qubits)]), dtype=torch.complex64)

        self.pairs = []
        xx_list, yy_list, zz_list, heis_list = [], [], [], []
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                self.pairs.append((i, j))
                xx = self.X_ops[i] @ self.X_ops[j]
                yy = self.Y_ops[i] @ self.Y_ops[j]
                zz = self.Z_ops[i] @ self.Z_ops[j]
                xx_list.append(xx)
                yy_list.append(yy)
                zz_list.append(zz)
                heis_list.append(xx + 0.5 * yy - zz)

        self.XX_ops = torch.stack(xx_list, dim=0)     # [P, 16, 16]
        self.YY_ops = torch.stack(yy_list, dim=0)
        self.ZZ_ops = torch.stack(zz_list, dim=0)
        self.H_pairs = torch.stack(heis_list, dim=0)  # [P, 16, 16]

    @torch.no_grad()
    def transform(self, pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None, batch_size: int = 512) -> np.ndarray:
        N = pos.shape[0]
        k = self.k
        if center_pos is None:
            center_pos = pos.mean(dim=1)
        out_chunks = []

        for s in range(0, N, batch_size):
            p_b = pos[s:s + batch_size]
            f_b = feats[s:s + batch_size]
            c_b = center_pos[s:s + batch_size]
            B = p_b.shape[0]

            d_ctr = torch.norm(p_b - c_b.unsqueeze(1), dim=-1)  # [B, k]
            ctr_idx = torch.argmin(d_ctr, dim=1)                # [B]
            b_arange = torch.arange(B)
            dist_mat = torch.cdist(p_b, p_b, p=2)               # [B, k, k]

            # Build batched Hermitian Heisenberg Hamiltonian H [B, 16, 16]
            q_val = (1.5 * f_b[:, :, 0]).to(torch.complex64)
            h_val = (2.2 * (f_b[:, :, 1] - 0.5)).to(torch.complex64)
            s_val = (1.8 * (f_b[:, :, 2] - 0.5)).to(torch.complex64)

            H = (
                torch.einsum("bk,kij->bij", q_val, self.X_ops)
                + torch.einsum("bk,kij->bij", h_val, self.Z_ops)
                + torch.einsum("bk,kij->bij", s_val, self.Y_ops)
            )

            pair_w = []
            for i, j in self.pairs:
                pair_w.append(self.J_scale / (dist_mat[:, i, j] + 1.0))
            pair_w = torch.stack(pair_w, dim=1).to(torch.complex64)  # [B, P]
            H = H + torch.einsum("bp,pij->bij", pair_w, self.H_pairs)

            # Exact eigendecomposition of batched Hermitian H
            evals, evecs = torch.linalg.eigh(H)  # evals: [B, 16], evecs: [B, 16, 16]
            # Initial state |0>^k -> V^H |0> = conj(V[:, 0, :])
            v0_conj = evecs[:, 0, :].conj()      # [B, 16]

            mask_nbr = torch.ones((B, k), dtype=torch.bool)
            mask_nbr[b_arange, ctr_idx] = False

            # Precompute center-pair mask [B, P]
            ctr_pair_mask = torch.zeros((B, len(self.pairs)), dtype=torch.float32)
            for p_idx, (i, j) in enumerate(self.pairs):
                ctr_pair_mask[:, p_idx] = ((ctr_idx == i) | (ctr_idx == j)).float()
            ctr_pair_mask = ctr_pair_mask / max(1, k - 1)

            t_feats = []
            for t in self.times:
                phases = torch.exp(-1j * float(t) * evals)                 # [B, 16]
                psi = torch.einsum("bja,ba->bj", evecs, phases * v0_conj)  # [B, 16]

                # 1-RDM Bloch expectations <X_m>, <Y_m>, <Z_m> [B, k]
                ex = torch.einsum("bi,kij,bj->bk", psi.conj(), self.X_ops, psi).real
                ey = torch.einsum("bi,kij,bj->bk", psi.conj(), self.Y_ops, psi).real
                ez = torch.einsum("bi,kij,bj->bk", psi.conj(), self.Z_ops, psi).real
                bloch = torch.stack([ex, ey, ez], dim=-1)  # [B, k, 3]

                b_ctr = bloch[b_arange, ctr_idx, :]                  # [B, 3]
                b_nbrs = bloch[mask_nbr].view(B, k - 1, 3)
                b_nbr_mean = b_nbrs.mean(dim=1)                      # [B, 3]
                b_nbr_std = b_nbrs.std(dim=1, unbiased=False)        # [B, 3]

                # 2-body center-neighbor spin correlations
                exx = torch.einsum("bi,pij,bj->bp", psi.conj(), self.XX_ops, psi).real
                eyy = torch.einsum("bi,pij,bj->bp", psi.conj(), self.YY_ops, psi).real
                ezz = torch.einsum("bi,pij,bj->bp", psi.conj(), self.ZZ_ops, psi).real

                c_xx = (exx * ctr_pair_mask).sum(dim=1, keepdim=True)
                c_yy = (eyy * ctr_pair_mask).sum(dim=1, keepdim=True)
                c_zz = (ezz * ctr_pair_mask).sum(dim=1, keepdim=True)

                t_feats.append(torch.cat([b_ctr, b_nbr_mean, b_nbr_std, c_xx, c_yy, c_zz], dim=-1))

            out_chunks.append(torch.cat(t_feats, dim=-1).numpy())

        return np.concatenate(out_chunks, axis=0)


# ==============================================================================
# 3. Exact Convex Kernel Ridge (RBF / Linear) + Huang et al. Geometric Difference g_CQ
# ==============================================================================
def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, a2 + b2 - 2.0 * (A @ B.T))
    return np.exp(-gamma * d2)


def fit_predict_krr(X_tr, y_tr, X_val, y_val, X_te_list, mode="rbf"):
    """
    Strictly convex Kernel Ridge Regression with hyperparameters selected ONLY on internal val fold.
    """
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_val = (X_val - mu) / sd
    Z_te_list = [(X - mu) / sd for X in X_te_list]

    y_signed = (2.0 * y_tr - 1.0).astype(np.float64)
    N = Z_tr.shape[0]
    eye_N = np.eye(N, dtype=np.float64)

    best_auc = -1.0
    best_cfg = None
    best_alpha = None

    if mode == "linear":
        K_tr = (Z_tr @ Z_tr.T).astype(np.float64)
        K_val = (Z_val @ Z_tr.T).astype(np.float64)
        for lam in [1e-1, 1.0, 10.0, 100.0, 500.0]:
            alpha = np.linalg.solve(K_tr + lam * eye_N, y_signed)
            val_auc = roc_auc_score(y_val, K_val @ alpha)
            if val_auc > best_auc:
                best_auc = val_auc
                best_cfg = ("linear", lam)
                best_alpha = alpha
        preds = [(Z_te @ Z_tr.T) @ best_alpha for Z_te in Z_te_list]
        return preds, best_cfg

    # Median squared distance heuristic on subsample
    sub = Z_tr[:min(600, N)]
    d2_sub = np.sum(sub * sub, axis=1, keepdims=True) + np.sum(sub * sub, axis=1, keepdims=True).T - 2.0 * (sub @ sub.T)
    med_d2 = float(np.median(d2_sub[d2_sub > 1e-8])) + 1e-6

    for g_mult in [0.15, 0.35, 0.75, 1.5]:
        gamma = g_mult / med_d2
        K_tr = rbf_kernel(Z_tr, Z_tr, gamma).astype(np.float64)
        K_val = rbf_kernel(Z_val, Z_tr, gamma).astype(np.float64)
        for lam in [0.05, 0.25, 1.0, 5.0, 20.0]:
            alpha = np.linalg.solve(K_tr + lam * eye_N, y_signed)
            val_auc = roc_auc_score(y_val, K_val @ alpha)
            if val_auc > best_auc:
                best_auc = val_auc
                best_cfg = (gamma, lam)
                best_alpha = alpha

    gamma_star = best_cfg[0]
    preds = [rbf_kernel(Z_te, Z_tr, gamma_star) @ best_alpha for Z_te in Z_te_list]
    return preds, best_cfg


def compute_geometric_difference(X_c: np.ndarray, X_q: np.ndarray, lam: float = 0.1) -> float:
    """
    Huang et al. (Nature Communications 2021) geometric difference g_CQ = sqrt(|| K_Q^{1/2} (K_C + lam I)^{-1} K_Q^{1/2} ||_inf).
    Measures whether quantum kernel geometry differs meaningfully from classical RBF kernel.
    """
    def norm_rbf(X):
        Z = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        d2 = np.sum(Z * Z, axis=1, keepdims=True) + np.sum(Z * Z, axis=1, keepdims=True).T - 2.0 * (Z @ Z.T)
        gamma = 0.5 / (float(np.median(d2[d2 > 1e-8])) + 1e-6)
        K = np.exp(-gamma * np.maximum(0.0, d2))
        return K / (np.trace(K) / K.shape[0])

    Kc = norm_rbf(X_c)
    Kq = norm_rbf(X_q)
    N = Kc.shape[0]
    ev_q, V_q = np.linalg.eigh(Kq)
    ev_q = np.maximum(ev_q, 0.0)
    Kq_half = V_q @ np.diag(np.sqrt(ev_q)) @ V_q.T
    M = Kq_half @ np.linalg.solve(Kc + lam * np.eye(N), Kq_half)
    eig_max = float(np.max(np.linalg.eigvalsh(M)))
    return float(np.sqrt(max(eig_max, 0.0)))


# ==============================================================================
# 4. Residual Quantum-Geometric Model (Res-QMaSIF, 30p) vs Exact Classical Skip Mirror (30p)
# ==============================================================================
class ResQMaSIFModel(nn.Module):
    """
    30 trainable parameters total (still smaller than Ultra-Light EGNN's 49p):
      - Strictly E(3)/S_k-invariant linear skip pathway: 8 params (7 weights + 1 bias)
      - 4-qubit L=3 QMaSIF non-linear correction core : 18 quantum + 4 readout = 22 params
    """
    def __init__(self, num_qubits: int = 4, num_layers: int = 3):
        super().__init__()
        self.skip = nn.Linear(7, 1)
        self.quantum_layer = QMaSIFQuantumLayer(num_qubits=num_qubits, num_layers=num_layers)
        self.q_head = nn.Linear(num_qubits, 1, bias=False)
        # Initialize quantum branch modestly so optimization starts near linear solution
        nn.init.normal_(self.q_head.weight, mean=0.0, std=0.1)

    def forward(self, pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None):
        x_lin = extract_invariant_summary(pos, feats, center_pos=center_pos)
        s_pos, s_feats = canonical_sort_batch(pos, feats, center_pos=center_pos)
        dist_mat = torch.cdist(s_pos, s_pos, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        q_out = self.quantum_layer(s_feats, dist_mat)
        return (self.skip(x_lin) + self.q_head(q_out)).squeeze(-1)


class ResClassicalMirrorModel(nn.Module):
    """
    Exact 30-parameter classical control:
      - Identical 8-param linear skip pathway
      - Exact 22-param shared-weight 1/d_ij 3-layer GNN non-linear correction core
    """
    def __init__(self, num_qubits: int = 4, num_layers: int = 3, eps: float = 1e-5):
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.eps = eps
        self.skip = nn.Linear(7, 1)
        self.omega = nn.Parameter(torch.tensor([[1.2, 2.0, 1.5]], dtype=torch.float32).repeat(num_layers, 1))
        self.gamma = nn.Parameter(torch.linspace(0.5, 1.0, num_layers))
        self.beta = nn.Parameter(torch.tensor([[0.5, 0.3]], dtype=torch.float32).repeat(num_layers, 1))
        self.c_head = nn.Linear(num_qubits, 1, bias=False)
        nn.init.normal_(self.c_head.weight, mean=0.0, std=0.1)

    def forward(self, pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None):
        x_lin = extract_invariant_summary(pos, feats, center_pos=center_pos)
        s_pos, s_feats = canonical_sort_batch(pos, feats, center_pos=center_pos)
        dist_mat = torch.cdist(s_pos, s_pos, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        inv_d = 1.0 / (dist_mat + self.eps)
        inv_d = inv_d * (1.0 - torch.eye(self.num_qubits, device=pos.device).unsqueeze(0))

        h_state = torch.zeros((pos.shape[0], self.num_qubits), dtype=torch.float32, device=pos.device)
        x_centered = torch.stack([s_feats[:, :, 0], s_feats[:, :, 1] - 0.5, s_feats[:, :, 2] - 0.5], dim=-1)
        for l in range(self.num_layers):
            enc = torch.tanh(torch.einsum("bkf,f->bk", x_centered, self.omega[l]))
            h_state = h_state + enc
            msg = torch.bmm(inv_d, h_state.unsqueeze(-1)).squeeze(-1)
            h_state = torch.tanh(self.beta[l, 0] * h_state + self.gamma[l] * msg + self.beta[l, 1])

        return (self.skip(x_lin) + self.c_head(h_state)).squeeze(-1)


# ==============================================================================
# 5. Unified Evaluation Helpers
# ==============================================================================
def eval_kernel_family(name, orig_X_list, ext_X_list, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters, mode="rbf"):
    n_orig, n_ext = len(orig_records), len(ext_records)
    oof_bal = [None] * n_orig
    orig_per_comp = np.zeros(n_orig, dtype=np.float64)
    fold_aucs = []

    ext_y_all = np.concatenate([r["bal_labels"].numpy().astype(int) for r in ext_records])
    ext_X_cat = np.concatenate(ext_X_list, axis=0)
    ext_fold_preds = []
    sf_ext_aucs = []

    t0 = time.time()
    for f in range(5):
        test_idx = [idx for _, grp in fold_clusters[f] for idx in grp]
        rem_clusters = [grp for f_o in range(5) if f_o != f for _, grp in fold_clusters[f_o]]
        n_val_c = max(4, len(rem_clusters) // 5)
        shift = (f * n_val_c) % len(rem_clusters)
        rem_rot = rem_clusters[shift:] + rem_clusters[:shift]
        val_idx = [idx for grp in rem_rot[:n_val_c] for idx in grp]
        train_idx = [idx for grp in rem_rot[n_val_c:] for idx in grp]

        X_tr = np.concatenate([orig_X_list[i] for i in train_idx], axis=0)
        y_tr = np.concatenate([orig_records[i]["bal_labels"].numpy().astype(int) for i in train_idx])
        X_val = np.concatenate([orig_X_list[i] for i in val_idx], axis=0)
        y_val = np.concatenate([orig_records[i]["bal_labels"].numpy().astype(int) for i in val_idx])

        te_list = [orig_X_list[i] for i in test_idx] + [ext_X_cat]
        preds, _ = fit_predict_krr(X_tr, y_tr, X_val, y_val, te_list, mode=mode)

        f_p, f_y = [], []
        for local_k, c_idx in enumerate(test_idx):
            p = preds[local_k]
            y = orig_records[c_idx]["bal_labels"].numpy().astype(int)
            oof_bal[c_idx] = p
            orig_per_comp[c_idx] = roc_auc_score(y, p) * 100.0
            f_p.append(p)
            f_y.append(y)
        fold_aucs.append(float(roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0))

        ep = preds[-1]
        ext_fold_preds.append(ep)
        sf_ext_aucs.append(float(roc_auc_score(ext_y_all, ep) * 100.0))

    a_bal_p = np.concatenate(oof_bal)
    a_bal_y = np.concatenate([r["bal_labels"].numpy().astype(int) for r in orig_records])
    orig_per_clus = np.array([float(np.mean([orig_per_comp[i] for i in grp])) for grp in orig_clusters])

    # Z-score each fold's score before ensembling so scale differences don't skew averaging
    ext_ens_p = np.mean([(p - p.mean()) / (p.std() + 1e-6) for p in ext_fold_preds], axis=0)
    ext_per_comp = np.zeros(n_ext, dtype=np.float64)
    offset = 0
    for c_idx, rec in enumerate(ext_records):
        m = rec["bal_labels"].shape[0]
        ext_per_comp[c_idx] = roc_auc_score(rec["bal_labels"].numpy().astype(int), ext_ens_p[offset:offset + m]) * 100.0
        offset += m
    ext_per_clus = np.array([float(np.mean([ext_per_comp[i] for i in grp])) for grp in ext_clusters])

    return {
        "params": f"KRR({orig_X_list[0].shape[1]}d)",
        "time_s": float(time.time() - t0),
        "protoA_bal": float(roc_auc_score(a_bal_y, a_bal_p) * 100.0),
        "protoA_fold_sd": float(np.std(fold_aucs, ddof=1)),
        "ext_sf_mean": float(np.mean(sf_ext_aucs)),
        "ext_sf_sd": float(np.std(sf_ext_aucs, ddof=1)),
        "ext_ens_bal": float(roc_auc_score(ext_y_all, ext_ens_p) * 100.0),
        "orig_per_comp": orig_per_comp.tolist(),
        "orig_per_clus": orig_per_clus.tolist(),
        "ext_per_comp": ext_per_comp.tolist(),
        "ext_per_clus": ext_per_clus.tolist(),
    }


def eval_neural_family(name, fn, lr, wd, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters):
    n_params = sum(p.numel() for p in fn().parameters() if p.requires_grad)
    n_orig, n_ext = len(orig_records), len(ext_records)
    oof_bal = [None] * n_orig
    orig_per_comp = np.zeros(n_orig, dtype=np.float64)
    fold_models, fold_aucs = [], []

    t0 = time.time()
    for f in range(5):
        test_idx = [idx for _, grp in fold_clusters[f] for idx in grp]
        rem_clusters = [grp for f_o in range(5) if f_o != f for _, grp in fold_clusters[f_o]]
        n_val_c = max(4, len(rem_clusters) // 5)
        shift = (f * n_val_c) % len(rem_clusters)
        rem_rot = rem_clusters[shift:] + rem_clusters[:shift]
        val_idx = [idx for grp in rem_rot[:n_val_c] for idx in grp]
        train_idx = [idx for grp in rem_rot[n_val_c:] for idx in grp]

        model = train_fold_model(
            fn, concat_records(orig_records, train_idx), concat_records(orig_records, val_idx),
            seed=42 + f * 100, epochs=65, batch_size=128, lr=lr, wd=wd,
        )
        fold_models.append(copy.deepcopy(model).eval())
        f_p, f_y = [], []
        with torch.no_grad():
            for c_idx in test_idx:
                rec = orig_records[c_idx]
                p = torch.sigmoid(model(rec["bal_pos"], rec["bal_feats"], center_pos=rec["bal_ctr"])).numpy()
                y = rec["bal_labels"].numpy().astype(int)
                oof_bal[c_idx] = p
                orig_per_comp[c_idx] = roc_auc_score(y, p) * 100.0
                f_p.append(p)
                f_y.append(y)
        fold_aucs.append(float(roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0))

    a_bal_p = np.concatenate(oof_bal)
    a_bal_y = np.concatenate([r["bal_labels"].numpy().astype(int) for r in orig_records])
    orig_per_clus = np.array([float(np.mean([orig_per_comp[i] for i in grp])) for grp in orig_clusters])

    ext_y_all = np.concatenate([r["bal_labels"].numpy().astype(int) for r in ext_records])
    sf_ext_aucs, per_fold_ext = [], [[] for _ in range(5)]
    with torch.no_grad():
        for f_idx, m in enumerate(fold_models):
            fp = [torch.sigmoid(m(r["bal_pos"], r["bal_feats"], center_pos=r["bal_ctr"])).numpy() for r in ext_records]
            per_fold_ext[f_idx] = fp
            sf_ext_aucs.append(float(roc_auc_score(ext_y_all, np.concatenate(fp)) * 100.0))

    ext_ens_list = []
    ext_per_comp = np.zeros(n_ext, dtype=np.float64)
    for c_idx, rec in enumerate(ext_records):
        p = np.mean([per_fold_ext[f][c_idx] for f in range(5)], axis=0)
        ext_ens_list.append(p)
        ext_per_comp[c_idx] = roc_auc_score(rec["bal_labels"].numpy().astype(int), p) * 100.0
    ext_ens_p = np.concatenate(ext_ens_list)
    ext_per_clus = np.array([float(np.mean([ext_per_comp[i] for i in grp])) for grp in ext_clusters])

    return {
        "params": str(n_params),
        "time_s": float(time.time() - t0),
        "protoA_bal": float(roc_auc_score(a_bal_y, a_bal_p) * 100.0),
        "protoA_fold_sd": float(np.std(fold_aucs, ddof=1)),
        "ext_sf_mean": float(np.mean(sf_ext_aucs)),
        "ext_sf_sd": float(np.std(sf_ext_aucs, ddof=1)),
        "ext_ens_bal": float(roc_auc_score(ext_y_all, ext_ens_p) * 100.0),
        "orig_per_comp": orig_per_comp.tolist(),
        "orig_per_clus": orig_per_clus.tolist(),
        "ext_per_comp": ext_per_comp.tolist(),
        "ext_per_clus": ext_per_clus.tolist(),
    }


def main():
    t_all = time.time()
    print("=" * 106)
    print("PILOT 1: ARCHITECTURE BAKE-OFF (HEISENBERG-PQK vs RES-QMaSIF vs CLASSICAL KERNELS & EGNNs)")
    print("=" * 106)

    orig_raw = load_all_60_complexes_per_complex(k=4, radius=8.0)
    orig_clusters, fold_clusters, _ = cluster_complexes_and_make_5folds(orig_raw, identity_thresh=30.0, n_folds=5)
    orig_records = normalize_orig_records(orig_raw)

    aligner = make_blosum62_aligner()
    ext_records, ext_clusters, _, _ = build_external_complex_records(
        orig_records, aligner, k=4, radius=8.0, identity_thresh=30.0, seed=2026
    )

    # Extract classical 14d invariant features and Heisenberg PQK 36d quantum features
    print("\n[1/3] Computing exact Heisenberg-PQK quantum observables (k=4, 3 evolution times)...")
    t_q = time.time()
    pqk = HeisenbergPQKExtractor(num_qubits=4, times=(0.6, 1.3, 2.2), J_scale=2.5)
    orig_Xc = [extract_rich_classical_patch_vec(r["bal_pos"], r["bal_feats"], r["bal_ctr"]).numpy() for r in orig_records]
    ext_Xc = [extract_rich_classical_patch_vec(r["bal_pos"], r["bal_feats"], r["bal_ctr"]).numpy() for r in ext_records]
    orig_Xq = [pqk.transform(r["bal_pos"], r["bal_feats"], r["bal_ctr"]) for r in orig_records]
    ext_Xq = [pqk.transform(r["bal_pos"], r["bal_feats"], r["bal_ctr"]) for r in ext_records]
    orig_Xhyb = [np.concatenate([c, q], axis=1) for c, q in zip(orig_Xc, orig_Xq)]
    ext_Xhyb = [np.concatenate([c, q], axis=1) for c, q in zip(ext_Xc, ext_Xq)]
    print(f"      Done in {time.time() - t_q:.1f}s | Classical: 14d | Heisenberg-PQK: 36d | Hybrid: 50d")

    # Geometric difference g_CQ (Huang et al., 2021)
    rng = np.random.default_rng(42)
    all_Xc = np.concatenate(orig_Xc, axis=0)
    all_Xq = np.concatenate(orig_Xq, axis=0)
    sub_idx = rng.choice(all_Xc.shape[0], size=500, replace=False)
    g_cq = compute_geometric_difference(all_Xc[sub_idx], all_Xq[sub_idx], lam=0.1)
    print(f"      Geometric Difference g_CQ (Quantum PQK vs Classical RBF, N=500): {g_cq:.3f}")

    print("\n[2/3] Running strictly convex Kernel benchmarks (Linear, Classical RBF, Heisenberg-PQK, Hybrid-PQK)...")
    results = {}
    for name, oX, eX, mode in [
        ("Classical Linear Ridge (14d)", orig_Xc, ext_Xc, "linear"),
        ("Classical RBF Kernel (14d)", orig_Xc, ext_Xc, "rbf"),
        ("Heisenberg-PQK Linear (36d)", orig_Xq, ext_Xq, "linear"),
        ("Heisenberg-PQK RBF (36d)", orig_Xq, ext_Xq, "rbf"),
        ("Hybrid Classical+PQK RBF (50d)", orig_Xhyb, ext_Xhyb, "rbf"),
    ]:
        r = eval_kernel_family(name, oX, eX, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters, mode=mode)
        results[name] = r
        print(f"  {name:<32} | ProtoA: {r['protoA_bal']:.2f}% (±{r['protoA_fold_sd']:.2f}%) | Ext40 Single: {r['ext_sf_mean']:.2f}±{r['ext_sf_sd']:.2f}% | Ext40 Ens: {r['ext_ens_bal']:.2f}% | {r['time_s']:.1f}s")

    print("\n[3/3] Training Residual Quantum vs Matched Residual Classical Mirror (30p each)...")
    for name, fn, lr, wd in [
        ("Res-Classical-Mirror (30p)", lambda: ResClassicalMirrorModel(4, 3), 0.02, 1e-4),
        ("Res-QMaSIF (30p)", lambda: ResQMaSIFModel(4, 3), 0.02, 1e-4),
    ]:
        r = eval_neural_family(name, fn, lr, wd, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters)
        results[name] = r
        print(f"  {name:<32} | ProtoA: {r['protoA_bal']:.2f}% (±{r['protoA_fold_sd']:.2f}%) | Ext40 Single: {r['ext_sf_mean']:.2f}±{r['ext_sf_sd']:.2f}% | Ext40 Ens: {r['ext_ens_bal']:.2f}% | {r['time_s']:.1f}s")

    # Summary table vs saved Step 12 EGNN references
    s12 = json.load(open("step12_external_and_light_egnn_results.json")) if os.path.exists("step12_external_and_light_egnn_results.json") else None

    print("\n" + "=" * 108)
    print("PILOT 1 SUMMARY: NEW CANDIDATES vs STEP 12 REFERENCES (60 INTERNAL + 40 EXTERNAL)")
    print("=" * 108)
    hdr = f"{'Model Architecture':<34} | {'Params':>9} | {'ProtoA Bal':>10} | {'Ext40 Single':>13} | {'Ext40 Ens':>9} | {'Avg(A,Ext)':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        avg_score = 0.5 * (r["protoA_bal"] + r["ext_ens_bal"])
        print(f"{name:<34} | {r['params']:>9} | {r['protoA_bal']:9.2f}% | {r['ext_sf_mean']:5.2f}±{r['ext_sf_sd']:4.2f}%  | {r['ext_ens_bal']:8.2f}% | {avg_score:9.2f}%")

    if s12 is not None:
        print("-" * len(hdr))
        for ref in ["QMaSIF (L=3, 23p)", "Ultra-Light EGNN (49p)", "Lightweight EGNN (83p)", "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
            ra = s12["protocol_a_results"][ref]
            re = s12["external_results"][ref]
            avg_s = 0.5 * (ra["pooled_bal_roc_auc"] + re["pooled_bal_roc_auc"])
            print(f"{ref:<34} | {str(ra['params']):>9} | {ra['pooled_bal_roc_auc']:9.2f}% | {'(ref)':>13} | {re['pooled_bal_roc_auc']:8.2f}% | {avg_s:9.2f}%")

        # Paired 100-complex (76-cluster) test of top quantum candidate vs Lightweight & Compact EGNN
        q_candidates = ["Heisenberg-PQK RBF (36d)", "Hybrid Classical+PQK RBF (50d)", "Res-QMaSIF (30p)"]
        best_q = max(q_candidates, key=lambda k: 0.5 * (results[k]["protoA_bal"] + results[k]["ext_ens_bal"]))
        print(f"\n[TOP QUANTUM CANDIDATE: '{best_q}'] Paired 100-Complex (76-Cluster) Check:")
        q_c100 = np.concatenate([results[best_q]["orig_per_comp"], results[best_q]["ext_per_comp"]])
        q_cl76 = np.concatenate([results[best_q]["orig_per_clus"], results[best_q]["ext_per_clus"]])
        for ref in ["Lightweight EGNN (83p)", "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
            b_c100 = np.concatenate([s12["protocol_a_results"][ref]["per_complex_bal_aucs"],
                                     s12["external_results"][ref]["per_complex_bal_aucs"]])
            b_cl76 = np.concatenate([s12["protocol_a_results"][ref]["per_cluster_bal_aucs"],
                                     s12["external_results"][ref]["per_cluster_bal_aucs"]])
            _, p100 = safe_wilcoxon(q_c100, b_c100)
            _, p76 = safe_wilcoxon(q_cl76, b_cl76)
            dm, dlo, dhi = cluster_bootstrap_diff_ci(q_cl76, b_cl76, n_boot=2000, seed=42)
            print(f"  vs {ref:<24} | ΔClus76: {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | p100={p100:.4f} | p76={p76:.4f} | Wins={int(np.sum(q_c100 > b_c100))}/100")

    with open("pilot1_architecture_bakeoff_results.json", "w") as f:
        json.dump({"g_CQ": g_cq, "results": results}, f, indent=2)
    print(f"\n✅ PILOT 1 COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()

