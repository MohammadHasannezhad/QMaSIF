import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from qmasif_core import canonical_sort_batch
from step7_priority1_cluster_cv import (
    load_all_60_complexes_per_complex,
    cluster_complexes_and_make_5folds,
    concat_records,
    train_fold_model,
    safe_wilcoxon,
    cluster_bootstrap_ci,
    cluster_bootstrap_diff_ci,
)
from step12_light_egnn_and_external_test import (
    make_blosum62_aligner,
    build_external_complex_records,
)
from step12_part2_external_eval import normalize_orig_records


# ==============================================================================
# Principled QMaSIF-v2 Quantum Layer
#   1) Smooth bounded encoding angles: omega_eff = omega_max * tanh(omega_raw)
#      (prevents Bloch-sphere periodic phase wrapping under OOD shifts)
#   2) Free zero-gate, zero-shot two-qubit correlator readout <Z_i Z_j> from the
#      exact same Z-basis projective bitstrings
#   3) Optional smooth Gaussian distance kernel exp(-d_ij^2 / (2*sigma^2))
#   4) Optional center-distance radial channel d_0i/10 (matching EGNN input)
# ==============================================================================
class QMaSIFv2QuantumLayer(nn.Module):
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 3,
        omega_max: float = 0.5 * np.pi,
        gamma_max: float = np.pi,
        distance_kernel: str = "inv",   # "inv" or "gaussian"
        sigma: float = 6.0,
        use_radial_d0: bool = False,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.omega_max = float(omega_max)
        self.gamma_max = float(gamma_max)
        self.distance_kernel = distance_kernel
        self.sigma = float(sigma)
        self.use_radial_d0 = use_radial_d0
        self.eps = eps

        n_enc = 4 if use_radial_d0 else 3
        init_enc = [0.6, 0.8, 0.7, 0.3] if use_radial_d0 else [0.6, 0.8, 0.7]
        self.omega_raw = nn.Parameter(
            torch.tensor([init_enc], dtype=torch.float32).repeat(num_layers, 1)
        )
        self.gamma_raw = nn.Parameter(torch.linspace(0.25, 0.50, num_layers))
        self.beta = nn.Parameter(
            torch.tensor([[0.4, 0.3]], dtype=torch.float32).repeat(num_layers, 1)
        )

        dim = 1 << num_qubits
        indices = torch.arange(dim, dtype=torch.long)

        z_signs = torch.empty((num_qubits, dim), dtype=torch.float32)
        for q in range(num_qubits):
            bit = (indices >> (num_qubits - 1 - q)) & 1
            z_signs[q] = torch.where(bit == 0, 1.0, -1.0)
        self.register_buffer("z_signs", z_signs)

        pairs, pair_signs = [], []
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                pairs.append((i, j))
                pair_signs.append(z_signs[i] * z_signs[j])
        self.pairs = pairs
        self.register_buffer("pair_signs", torch.stack(pair_signs, dim=0))

    def _apply_1q_batched(self, state: torch.Tensor, U: torch.Tensor, q_idx: int) -> torch.Tensor:
        B = state.shape[0]
        k = self.num_qubits
        s = state.view([B] + [2] * k)
        dims = [0, q_idx + 1] + [d + 1 for d in range(k) if d != q_idx]
        s_perm = s.permute(dims)
        perm_shape = s_perm.shape
        s_flat = s_perm.reshape(B, 2, -1)
        if U.dim() == 2:
            s_out = torch.einsum("ij,bjn->bin", U, s_flat)
        else:
            s_out = torch.bmm(U, s_flat)
        s_out = s_out.reshape(perm_shape)
        inv_dims = [0] * (k + 1)
        for new_d, old_d in enumerate(dims):
            inv_dims[old_d] = new_d
        return s_out.permute(inv_dims).reshape(B, -1)

    def get_effective_scales(self):
        omega = self.omega_max * torch.tanh(self.omega_raw)
        gamma = self.gamma_max * torch.tanh(self.gamma_raw)
        return omega, gamma

    def forward(self, feats: torch.Tensor, dist_mat: torch.Tensor, d_ctr_norm: torch.Tensor = None):
        B = feats.shape[0]
        dim = 1 << self.num_qubits
        device = feats.device

        omega, gamma = self.get_effective_scales()

        state = torch.zeros((B, dim), dtype=torch.complex64, device=device)
        state[:, 0] = 1.0 + 0.0j

        for l in range(self.num_layers):
            # 1. Bounded-angle SU(2) Data Re-uploading
            for i in range(self.num_qubits):
                q_val = feats[:, i, 0]
                h_val = feats[:, i, 1] - 0.5
                s_val = feats[:, i, 2] - 0.5

                zeros = torch.zeros_like(q_val)
                zero_c = torch.complex(zeros, zeros)

                ry_angle = 0.5 * np.pi + omega[l, 0] * q_val
                if self.use_radial_d0 and d_ctr_norm is not None:
                    ry_angle = ry_angle + omega[l, 3] * (d_ctr_norm[:, i] - 0.5)

                ry_h = 0.5 * ry_angle
                cy, sy = torch.cos(ry_h), torch.sin(ry_h)
                ry_mat = torch.stack([
                    torch.stack([torch.complex(cy, zeros), torch.complex(-sy, zeros)], dim=-1),
                    torch.stack([torch.complex(sy, zeros), torch.complex(cy, zeros)], dim=-1),
                ], dim=-2)
                state = self._apply_1q_batched(state, ry_mat, i)

                rz_h = 0.5 * (omega[l, 1] * h_val)
                cz, sz = torch.cos(rz_h), torch.sin(rz_h)
                rz_mat = torch.stack([
                    torch.stack([torch.complex(cz, -sz), zero_c], dim=-1),
                    torch.stack([zero_c, torch.complex(cz, sz)], dim=-1),
                ], dim=-2)
                state = self._apply_1q_batched(state, rz_mat, i)

                rx_h = 0.5 * (omega[l, 2] * s_val)
                cx, sx = torch.cos(rx_h), torch.sin(rx_h)
                rx_mat = torch.stack([
                    torch.stack([torch.complex(cx, zeros), torch.complex(zeros, -sx)], dim=-1),
                    torch.stack([torch.complex(zeros, -sx), torch.complex(cx, zeros)], dim=-1),
                ], dim=-2)
                state = self._apply_1q_batched(state, rx_mat, i)

            # 2. Distance-Conditioned Ising-ZZ Entanglement
            total_half_phase = torch.zeros((B, dim), dtype=torch.float32, device=device)
            for p_idx, (i, j) in enumerate(self.pairs):
                d_ij = dist_mat[:, i, j]
                if self.distance_kernel == "gaussian":
                    w_ij = torch.exp(-(d_ij ** 2) / (2.0 * self.sigma ** 2))
                    theta_ij = gamma[l] * w_ij
                else:
                    theta_ij = gamma[l] / (d_ij + self.eps)
                total_half_phase = total_half_phase + 0.5 * theta_ij.unsqueeze(1) * self.pair_signs[p_idx].unsqueeze(0)

            zz_phase = torch.complex(torch.cos(total_half_phase), -torch.sin(total_half_phase))
            state = state * zz_phase

            # 3. Shared Global SU(2) Mixing
            rx_h = 0.5 * self.beta[l, 0]
            cx, sx = torch.cos(rx_h), torch.sin(rx_h)
            z0 = torch.zeros_like(cx)
            rx_mix = torch.stack([
                torch.stack([torch.complex(cx, z0), torch.complex(z0, -sx)], dim=-1),
                torch.stack([torch.complex(z0, -sx), torch.complex(cx, z0)], dim=-1),
            ], dim=-2)

            ry_h = 0.5 * self.beta[l, 1]
            cy, sy = torch.cos(ry_h), torch.sin(ry_h)
            ry_mix = torch.stack([
                torch.stack([torch.complex(cy, z0), torch.complex(-sy, z0)], dim=-1),
                torch.stack([torch.complex(sy, z0), torch.complex(cy, z0)], dim=-1),
            ], dim=-2)

            mix_mat = torch.matmul(ry_mix, rx_mix)
            for i in range(self.num_qubits):
                state = self._apply_1q_batched(state, mix_mat, i)

        # Free Z-basis projective probabilities -> both 1-qubit <Z_m> AND 2-qubit <Z_i Z_j>
        probs = state.real ** 2 + state.imag ** 2
        z1 = torch.matmul(probs, self.z_signs.t())       # [B, k]
        zz = torch.matmul(probs, self.pair_signs.t())    # [B, k*(k-1)/2]
        return z1, zz


class QMaSIFv2SiteModel(nn.Module):
    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 3,
        omega_max: float = 0.5 * np.pi,
        distance_kernel: str = "inv",
        use_zz_readout: bool = False,
        symmetric_readout: bool = False,
        use_radial_d0: bool = False,
    ):
        super().__init__()
        self.num_qubits = num_qubits
        self.use_zz_readout = use_zz_readout
        self.symmetric_readout = symmetric_readout

        self.quantum_layer = QMaSIFv2QuantumLayer(
            num_qubits=num_qubits,
            num_layers=num_layers,
            omega_max=omega_max,
            distance_kernel=distance_kernel,
            use_radial_d0=use_radial_d0,
        )

        if symmetric_readout:
            # Analytic S_k-invariant readout: [e_ctr, mean(e_nbr), mean(ZZ_ctr_nbr)]
            in_dim = 3 if use_zz_readout else 2
            self.readout = nn.Linear(in_dim, 1)
        else:
            # Canonical readout: 4 single-qubit <Z_m> + optional 3 center-neighbor <Z_0 Z_j>
            in_dim = (num_qubits + (num_qubits - 1)) if use_zz_readout else num_qubits
            self.readout = nn.Linear(in_dim, 1)

    def forward(self, pos: torch.Tensor, feats: torch.Tensor, center_pos: torch.Tensor = None):
        B, k, _ = pos.shape
        if center_pos is None:
            center_pos = pos.mean(dim=1)

        if not self.symmetric_readout:
            pos, feats = canonical_sort_batch(pos, feats, center_pos=center_pos)

        d_ctr = torch.norm(pos - center_pos.unsqueeze(1), dim=-1)  # [B, k]
        d_ctr_norm = d_ctr / 10.0
        dist_mat = torch.cdist(pos, pos, p=2, compute_mode="donot_use_mm_for_euclid_dist")

        z1, zz = self.quantum_layer(feats, dist_mat, d_ctr_norm=d_ctr_norm)

        if self.symmetric_readout:
            ctr_idx = torch.argmin(d_ctr, dim=1)  # [B]
            e_ctr = z1[torch.arange(B, device=pos.device), ctr_idx]
            e_nbr = (z1.sum(dim=1) - e_ctr) / max(1, k - 1)
            if self.use_zz_readout:
                # Average <Z_ctr Z_j> over all j != ctr
                zz_ctr_sum = torch.zeros(B, dtype=torch.float32, device=pos.device)
                for p_idx, (i, j) in enumerate(self.quantum_layer.pairs):
                    m = ((ctr_idx == i) | (ctr_idx == j)).float()
                    zz_ctr_sum = zz_ctr_sum + m * zz[:, p_idx]
                zz_ctr_mean = zz_ctr_sum / max(1, k - 1)
                x_read = torch.stack([e_ctr, e_nbr, zz_ctr_mean], dim=-1)
            else:
                x_read = torch.stack([e_ctr, e_nbr], dim=-1)
            return self.readout(x_read).squeeze(-1)
        else:
            if self.use_zz_readout:
                # Since node 0 is canonically the center, pairs[:k-1] are (0,1), (0,2), (0,3)
                x_read = torch.cat([z1, zz[:, :k - 1]], dim=-1)
            else:
                x_read = z1
            return self.readout(x_read).squeeze(-1)


def evaluate_variant(name, spec, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters):
    n_params = sum(p.numel() for p in spec["fn"]().parameters() if p.requires_grad)
    n_orig = len(orig_records)
    n_ext = len(ext_records)

    print(f"\n>>> Testing {name} | Params: {n_params} | lr={spec['lr']} | wd={spec['wd']}")
    oof_bal_p = [None] * n_orig
    oof_full_p = [None] * n_orig
    orig_per_comp = np.zeros(n_orig, dtype=np.float64)
    fold_models = []
    fold_aucs = []

    t0 = time.time()
    for f in range(5):
        test_idx = [idx for _, grp in fold_clusters[f] for idx in grp]
        rem_clusters = [grp for f_other in range(5) if f_other != f for _, grp in fold_clusters[f_other]]
        n_val_c = max(4, len(rem_clusters) // 5)
        shift = (f * n_val_c) % len(rem_clusters)
        rem_rot = rem_clusters[shift:] + rem_clusters[:shift]
        val_idx = [idx for grp in rem_rot[:n_val_c] for idx in grp]
        train_idx = [idx for grp in rem_rot[n_val_c:] for idx in grp]

        train_t = concat_records(orig_records, train_idx)
        val_t = concat_records(orig_records, val_idx)

        model = train_fold_model(
            spec["fn"], train_t, val_t,
            seed=42 + f * 100, epochs=65, batch_size=128,
            lr=spec["lr"], wd=spec["wd"],
        )
        fold_models.append(copy.deepcopy(model).eval())

        f_p, f_y = [], []
        with torch.no_grad():
            for c_idx in test_idx:
                rec = orig_records[c_idx]
                bp = torch.sigmoid(model(rec["bal_pos"], rec["bal_feats"], center_pos=rec["bal_ctr"])).numpy()
                by = rec["bal_labels"].numpy().astype(int)
                oof_bal_p[c_idx] = bp
                orig_per_comp[c_idx] = roc_auc_score(by, bp) * 100.0
                f_p.append(bp)
                f_y.append(by)

                fp = torch.sigmoid(model(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])).numpy()
                oof_full_p[c_idx] = fp
        fold_aucs.append(float(roc_auc_score(np.concatenate(f_y), np.concatenate(f_p)) * 100.0))

    # Protocol A metrics
    a_bal_p = np.concatenate(oof_bal_p)
    a_bal_y = np.concatenate([r["bal_labels"].numpy().astype(int) for r in orig_records])
    a_full_p = np.concatenate(oof_full_p)
    a_full_y = np.concatenate([r["full_labels"].numpy().astype(int) for r in orig_records])

    orig_per_clus = np.array([
        float(np.mean([orig_per_comp[idx] for idx in grp])) for grp in orig_clusters
    ], dtype=np.float64)

    # Zero-shot External 40 evaluation (Single-Fold Mean + 5-Fold Ensemble)
    ext_bal_y_all = np.concatenate([r["bal_labels"].numpy().astype(int) for r in ext_records])
    ext_full_y_all = np.concatenate([r["full_labels"].numpy().astype(int) for r in ext_records])

    sf_ext_aucs = []
    per_fold_ext_probs = [[] for _ in range(5)]
    per_fold_ext_full = [[] for _ in range(5)]

    with torch.no_grad():
        for f_idx, m in enumerate(fold_models):
            fp_list, ff_list = [], []
            for rec in ext_records:
                bp = torch.sigmoid(m(rec["bal_pos"], rec["bal_feats"], center_pos=rec["bal_ctr"])).numpy()
                ff = torch.sigmoid(m(rec["full_pos"], rec["full_feats"], center_pos=rec["full_ctr"])).numpy()
                fp_list.append(bp)
                ff_list.append(ff)
            per_fold_ext_probs[f_idx] = fp_list
            per_fold_ext_full[f_idx] = ff_list
            sf_ext_aucs.append(float(roc_auc_score(ext_bal_y_all, np.concatenate(fp_list)) * 100.0))

    ext_ens_bal_list, ext_ens_full_list = [], []
    ext_per_comp = np.zeros(n_ext, dtype=np.float64)
    for c_idx, rec in enumerate(ext_records):
        bp = np.mean([per_fold_ext_probs[f][c_idx] for f in range(5)], axis=0)
        ff = np.mean([per_fold_ext_full[f][c_idx] for f in range(5)], axis=0)
        ext_ens_bal_list.append(bp)
        ext_ens_full_list.append(ff)
        ext_per_comp[c_idx] = roc_auc_score(rec["bal_labels"].numpy().astype(int), bp) * 100.0

    ext_ens_bal_p = np.concatenate(ext_ens_bal_list)
    ext_ens_full_p = np.concatenate(ext_ens_full_list)
    ext_per_clus = np.array([
        float(np.mean([ext_per_comp[idx] for idx in grp])) for grp in ext_clusters
    ], dtype=np.float64)

    # Check learned max |omega_eff|
    max_omega = max(
        float(m.quantum_layer.get_effective_scales()[0].abs().max().item()) for m in fold_models
    )

    res = {
        "params": int(n_params),
        "time_s": float(time.time() - t0),
        "max_abs_omega": max_omega,
        "protoA_bal": float(roc_auc_score(a_bal_y, a_bal_p) * 100.0),
        "protoA_full": float(roc_auc_score(a_full_y, a_full_p) * 100.0),
        "protoA_fold_sd": float(np.std(fold_aucs, ddof=1)),
        "protoA_brier": float(brier_score_loss(a_bal_y, a_bal_p)),
        "ext_sf_mean": float(np.mean(sf_ext_aucs)),
        "ext_sf_sd": float(np.std(sf_ext_aucs, ddof=1)),
        "ext_ens_bal": float(roc_auc_score(ext_bal_y_all, ext_ens_bal_p) * 100.0),
        "ext_ens_full": float(roc_auc_score(ext_full_y_all, ext_ens_full_p) * 100.0),
        "ext_brier": float(brier_score_loss(ext_bal_y_all, ext_ens_bal_p)),
        "orig_per_comp": orig_per_comp.tolist(),
        "orig_per_clus": orig_per_clus.tolist(),
        "ext_per_comp": ext_per_comp.tolist(),
        "ext_per_clus": ext_per_clus.tolist(),
    }
    print(
        f"    ProtoA Bal: {res['protoA_bal']:.2f}% (Full: {res['protoA_full']:.2f}%, SD: ±{res['protoA_fold_sd']:.2f}%) | "
        f"Ext40 Single: {res['ext_sf_mean']:.2f}±{res['ext_sf_sd']:.2f}% | "
        f"Ext40 Ens: {res['ext_ens_bal']:.2f}% (Full: {res['ext_ens_full']:.2f}%) | "
        f"max|ω|={max_omega:.2f} | {res['time_s']:.1f}s"
    )
    return res, fold_models


def main():
    t_all = time.time()
    print("=" * 104)
    print("STEP 13: PRINCIPLED QMaSIF-v2 DIAGNOSTIC (BOUNDED ANGLES + FREE <Z_0 Z_j> CORRELATORS)")
    print("=" * 104)

    orig_raw = load_all_60_complexes_per_complex(k=4, radius=8.0)
    orig_clusters, fold_clusters, _ = cluster_complexes_and_make_5folds(
        orig_raw, identity_thresh=30.0, n_folds=5
    )
    orig_records = normalize_orig_records(orig_raw)

    aligner = make_blosum62_aligner()
    ext_records, ext_clusters, _, _ = build_external_complex_records(
        orig_records, aligner, k=4, radius=8.0, identity_thresh=30.0, seed=2026
    )

    variants = {
        "v2-A: Bounded-Angle (23p)": {
            "fn": lambda: QMaSIFv2SiteModel(4, 3, omega_max=0.5 * np.pi, distance_kernel="inv",
                                           use_zz_readout=False, symmetric_readout=False, use_radial_d0=False),
            "lr": 0.02, "wd": 1e-4,
        },
        "v2-B: Bounded + Free ZZ (26p)": {
            "fn": lambda: QMaSIFv2SiteModel(4, 3, omega_max=0.5 * np.pi, distance_kernel="inv",
                                           use_zz_readout=True, symmetric_readout=False, use_radial_d0=False),
            "lr": 0.02, "wd": 1e-4,
        },
        "v2-Bsym: Bounded+ZZ Sym (22p)": {
            "fn": lambda: QMaSIFv2SiteModel(4, 3, omega_max=0.5 * np.pi, distance_kernel="inv",
                                           use_zz_readout=True, symmetric_readout=True, use_radial_d0=False),
            "lr": 0.02, "wd": 1e-4,
        },
        "v2-C: Bounded+Gauss+ZZ (26p)": {
            "fn": lambda: QMaSIFv2SiteModel(4, 3, omega_max=0.5 * np.pi, distance_kernel="gaussian",
                                           use_zz_readout=True, symmetric_readout=False, use_radial_d0=False),
            "lr": 0.02, "wd": 1e-4,
        },
        "v2-D: Bounded+RadD0+ZZ (29p)": {
            "fn": lambda: QMaSIFv2SiteModel(4, 3, omega_max=0.5 * np.pi, distance_kernel="inv",
                                           use_zz_readout=True, symmetric_readout=False, use_radial_d0=True),
            "lr": 0.02, "wd": 1e-4,
        },
    }

    results = {}
    saved_models = {}
    for name, spec in variants.items():
        res, ms = evaluate_variant(name, spec, orig_records, orig_clusters, fold_clusters, ext_records, ext_clusters)
        results[name] = res
        saved_models[name] = [m.state_dict() for m in ms]

    # Load saved Step 12 references for direct comparison
    s12 = None
    if os.path.exists("step12_external_and_light_egnn_results.json"):
        with open("step12_external_and_light_egnn_results.json", "r") as f:
            s12 = json.load(f)

    print("\n" + "=" * 116)
    print("HEAD-TO-HEAD SUMMARY: QMaSIF-v2 VARIANTS vs QMaSIF-v1 & LIGHTWEIGHT/STANDARD EGNNs")
    print("=" * 116)
    hdr = f"{'Model':<32} | {'Params':>6} | {'ProtoA Bal':>10} | {'ProtoA Full':>11} | {'Ext40 Single':>13} | {'Ext40 Ens':>9} | {'Ext40 Full':>10} | {'Ext Brier':>9}"
    print(hdr)
    print("-" * len(hdr))

    for name, r in results.items():
        print(
            f"{name:<32} | {r['params']:>6d} | {r['protoA_bal']:9.2f}% | {r['protoA_full']:10.2f}% | "
            f"{r['ext_sf_mean']:5.2f}±{r['ext_sf_sd']:4.2f}%  | {r['ext_ens_bal']:8.2f}% | "
            f"{r['ext_ens_full']:9.2f}% | {r['ext_brier']:9.4f}"
        )

    if s12 is not None:
        print("-" * len(hdr))
        for ref_name in ["QMaSIF (L=3, 23p)", "Ultra-Light EGNN (49p)", "Lightweight EGNN (83p)",
                         "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
            ra = s12["protocol_a_results"][ref_name]
            re = s12["external_results"][ref_name]
            print(
                f"{ref_name:<32} | {ra['params']:>6d} | {ra['pooled_bal_roc_auc']:9.2f}% | {ra['pooled_full_roc_auc']:10.2f}% | "
                f"{'(ref)':>13} | {re['pooled_bal_roc_auc']:8.2f}% | "
                f"{re['pooled_full_roc_auc']:9.2f}% | {re['brier']:9.4f}"
            )

        # Paired 100-complex (76-cluster) check for best QMaSIF-v2 variant vs EGNNs
        best_v2 = max(results.keys(), key=lambda k: 0.5 * (results[k]["protoA_bal"] + results[k]["ext_ens_bal"]))
        print(f"\n[BEST QMaSIF-v2 = '{best_v2}'] Paired Combined 100-Complex (76-Cluster) Check vs EGNNs:")
        q_c100 = np.concatenate([results[best_v2]["orig_per_comp"], results[best_v2]["ext_per_comp"]])
        q_cl76 = np.concatenate([results[best_v2]["orig_per_clus"], results[best_v2]["ext_per_clus"]])
        for ref_name in ["Ultra-Light EGNN (49p)", "Lightweight EGNN (83p)", "Compact EGNN (261p)", "Classical EGNN (3345p)"]:
            b_c100 = np.concatenate([s12["protocol_a_results"][ref_name]["per_complex_bal_aucs"],
                                     s12["external_results"][ref_name]["per_complex_bal_aucs"]])
            b_cl76 = np.concatenate([s12["protocol_a_results"][ref_name]["per_cluster_bal_aucs"],
                                     s12["external_results"][ref_name]["per_cluster_bal_aucs"]])
            _, p100 = safe_wilcoxon(q_c100, b_c100)
            _, p76 = safe_wilcoxon(q_cl76, b_cl76)
            dm, dlo, dhi = cluster_bootstrap_diff_ci(q_cl76, b_cl76, n_boot=2000, seed=42)
            wins = int(np.sum(q_c100 > b_c100))
            print(f"  vs {ref_name:<25} | ΔClus76: {dm:+5.2f}% [{dlo:+5.2f}, {dhi:+5.2f}] | p100={p100:.4f} | p76={p76:.4f} | Wins={wins}/100")

    torch.save(saved_models, "step13_qmasif_v2_ensembles.pt")
    with open("step13_qmasif_v2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ STEP 13 COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
    