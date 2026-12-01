"""
Step 10 (v2): Offline Hardware-Realistic Benchmarking of QMaSIF (L=2 & Flagship L=3)
              Across Two Generations of IBM Heavy-Hex Processors:
                1) IBM FakeBrisbane (127-qubit Eagle r3, native 2Q gate: ECR)
                2) IBM FakeTorino   (133-qubit Heron r1, native 2Q gate: CZ)

Includes:
  - Automatic training/caching of Protocol B Flagship L=3 checkpoint (23 params)
  - Exact Qiskit-vs-PyTorch statevector parity check for both L=2 and L=3
  - Optimization-level-3 heavy-hex transpilation resource audit
  - Calibrated device-noise simulation (T1/T2 thermal relaxation + 1Q/2Q + Readout)
  - 16x16 confusion-matrix Readout Error Mitigation (REM)
  - Clean, overlap-free publication figure + JSON report

No IBM Cloud account or internet connection required.
"""

import copy
import json
import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeTorino
from qmasif_core import QMaSIFQuantumLayer, QMaSIFSiteModel, canonical_sort_batch


# ==============================================================================
# 1. Checkpoint Loading & Flagship L=3 Training (Protocol B)
# ==============================================================================
def extract_model_params(state_dict: dict, label: str = ""):
    def find_tensor(suffixes):
        for s in suffixes:
            for k, v in state_dict.items():
                if k == s or k.endswith("." + s):
                    return v.detach().cpu().float()
        raise KeyError(f"Could not find {suffixes} in keys: {list(state_dict.keys())}")

    omega = find_tensor(["omega"])
    gamma = find_tensor(["gamma"])
    beta = find_tensor(["beta"])
    w_out = find_tensor(["readout.weight", "head.weight", "linear.weight", "weight"]).view(-1)
    b_out = find_tensor(["readout.bias", "head.bias", "linear.bias", "bias"]).view(-1)[0]

    L = int(omega.shape[0])
    k = int(w_out.numel())
    print(f"[MODEL] {label:<22} -> k={k} qubits, L={L} layers, Total params={6*L + k + 1}")
    return {
        "k": k,
        "L": L,
        "omega": omega.numpy(),
        "gamma": gamma.numpy(),
        "beta": beta.numpy(),
        "w_out": w_out.numpy(),
        "b_out": float(b_out.item()),
        "omega_t": omega,
        "gamma_t": gamma,
        "beta_t": beta,
    }


def load_checkpoint_params(ckpt_path: str, label: str):
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        if "model_state_dict" in raw:
            sd = raw["model_state_dict"]
        elif "state_dict" in raw:
            sd = raw["state_dict"]
        else:
            sd = raw
    else:
        sd = raw.state_dict()
    return extract_model_params(sd, label=label)


def train_or_load_flagship_L3(data: dict, ckpt_path: str = "qmasif_best_model_L3.pt",
                              k: int = 4, L: int = 3):
    """
    Loads cached Flagship L=3 checkpoint if present; otherwise trains QMaSIFSiteModel(k=4, L=3)
    on the exact Protocol B Train/Val split across 3 seeds and saves the validation-selected best model.
    """
    if os.path.exists(ckpt_path):
        print(f"[CKPT] Found cached Flagship L=3 checkpoint: '{ckpt_path}'")
        return load_checkpoint_params(ckpt_path, label="Flagship L=3 (23p)")

    print(f"[TRAIN] Training Flagship QMaSIF (k={k}, L={L}, 23 params) on Protocol B Train/Val...")
    tr, va, te = data["train"], data["val"], data["test"]
    tr_pos, tr_feats, tr_c, tr_y = tr["pos"][:, :k, :], tr["feats"][:, :k, :], tr["center"], tr["labels"].float()
    va_pos, va_feats, va_c, va_y = va["pos"][:, :k, :], va["feats"][:, :k, :], va["center"], va["labels"].numpy().astype(int)
    te_pos, te_feats, te_c, te_y = te["pos"][:, :k, :], te["feats"][:, :k, :], te["center"], te["labels"].numpy().astype(int)

    best_val_auc = -1.0
    best_sd = None
    best_seed = None

    for seed in [42, 101, 303]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = QMaSIFSiteModel(num_qubits=k, num_layers=L)
        opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        loss_fn = nn.BCEWithLogitsLoss()

        n_tr = len(tr_y)
        batch_size = 64
        seed_best_val = -1.0
        seed_best_sd = None

        for epoch in range(60):
            model.train()
            perm = torch.randperm(n_tr)
            for start in range(0, n_tr, batch_size):
                idx = perm[start:start + batch_size]
                opt.zero_grad()
                logits = model(tr_pos[idx], tr_feats[idx], center_pos=tr_c[idx])
                loss = loss_fn(logits, tr_y[idx])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_probs = torch.sigmoid(model(va_pos, va_feats, center_pos=va_c)).numpy()
                va_auc = roc_auc_score(va_y, va_probs) * 100.0
                if va_auc > seed_best_val:
                    seed_best_val = va_auc
                    seed_best_sd = copy.deepcopy(model.state_dict())

        model.load_state_dict(seed_best_sd)
        model.eval()
        with torch.no_grad():
            te_probs = torch.sigmoid(model(te_pos, te_feats, center_pos=te_c)).numpy()
            te_auc = roc_auc_score(te_y, te_probs) * 100.0
        print(f"        Seed {seed:3d} | Best Val AUC: {seed_best_val:.2f}% | Unseen Test AUC: {te_auc:.2f}%")

        if seed_best_val > best_val_auc:
            best_val_auc = seed_best_val
            best_sd = seed_best_sd
            best_seed = seed

    torch.save({"model_state_dict": best_sd, "val_auc": best_val_auc, "seed": best_seed, "k": k, "L": L}, ckpt_path)
    print(f"[SAVED] Validation-selected Flagship L=3 checkpoint (Seed {best_seed}, Val AUC {best_val_auc:.2f}%) -> '{ckpt_path}'")
    return extract_model_params(best_sd, label="Flagship L=3 (23p)")


# ==============================================================================
# 2. Parameterized Qiskit QMaSIF Circuit (Exact Match to qmasif_core.py)
# ==============================================================================
def build_parameterized_qmasif(k: int, L: int, with_measurements: bool = True):
    n_pairs = k * (k - 1) // 2
    enc_p = ParameterVector("enc", L * k * 3)
    zz_p = ParameterVector("zz", L * n_pairs)
    mix_p = ParameterVector("mix", L * 2)

    qc = QuantumCircuit(k, k if with_measurements else 0)
    pair_list = [(i, j) for i in range(k) for j in range(i + 1, k)]

    for l in range(L):
        for i in range(k):
            base = (l * k + i) * 3
            qc.ry(enc_p[base + 0], i)
            qc.rz(enc_p[base + 1], i)
            qc.rx(enc_p[base + 2], i)
        for p_idx, (i, j) in enumerate(pair_list):
            qc.rzz(zz_p[l * n_pairs + p_idx], i, j)
        for i in range(k):
            qc.rx(mix_p[l * 2 + 0], i)
            qc.ry(mix_p[l * 2 + 1], i)

    if with_measurements:
        qc.measure(range(k), range(k))

    return qc, enc_p, zz_p, mix_p, pair_list


def make_param_dict(feats_np, dist_np, omega, gamma, beta, enc_p, zz_p, mix_p, pair_list, eps=1e-5):
    L, k = omega.shape[0], feats_np.shape[0]
    n_pairs = len(pair_list)
    bind = {}
    for l in range(L):
        for i in range(k):
            base = (l * k + i) * 3
            q_i, h_i, s_i = float(feats_np[i, 0]), float(feats_np[i, 1]), float(feats_np[i, 2])
            bind[enc_p[base + 0]] = float(np.pi / 2.0 + omega[l, 0] * q_i)
            bind[enc_p[base + 1]] = float(omega[l, 1] * (h_i - 0.5))
            bind[enc_p[base + 2]] = float(omega[l, 2] * (s_i - 0.5))
        for p_idx, (i, j) in enumerate(pair_list):
            bind[zz_p[l * n_pairs + p_idx]] = float(gamma[l] / (float(dist_np[i, j]) + eps))
        bind[mix_p[l * 2 + 0]] = float(beta[l, 0])
        bind[mix_p[l * 2 + 1]] = float(beta[l, 1])
    return bind


# ==============================================================================
# 3. Heavy-Hex Transpilation, Active Subgraph Noise & Calibration Helpers
# ==============================================================================
def get_calibration_stats(backend, active_phys: list):
    """Extracts median T1, T2 (µs), and readout error (%) cleanly for Qiskit 2.x Target/Properties."""
    t1_us, t2_us, ro_pct = [], [], []
    target = getattr(backend, "target", None)
    if target is not None and getattr(target, "qubit_properties", None) is not None:
        for q in active_phys:
            qp = target.qubit_properties[q]
            if qp is not None:
                if getattr(qp, "t1", None) is not None:
                    t1_us.append(qp.t1 * 1e6)
                if getattr(qp, "t2", None) is not None:
                    t2_us.append(qp.t2 * 1e6)
            if "measure" in target and (q,) in target["measure"]:
                mp = target["measure"][(q,)]
                if mp is not None and getattr(mp, "error", None) is not None:
                    ro_pct.append(mp.error * 100.0)

    if not t1_us:
        props = backend.properties()
        if props is not None:
            for q in active_phys:
                t1_us.append(props.t1(q) * 1e6)
                t2_us.append(props.t2(q) * 1e6)
                ro_pct.append(props.readout_error(q) * 100.0)

    return {
        "median_t1_us": float(np.median(t1_us)) if t1_us else None,
        "median_t2_us": float(np.median(t2_us)) if t2_us else None,
        "median_readout_error_pct": float(np.median(ro_pct)) if ro_pct else None,
    }


def compact_transpiled_circuit_and_noise(qc_t: QuantumCircuit, backend):
    """Compacts a 127/133-qubit transpiled circuit onto its active physical qubits with exact calibrated noise."""
    active_phys = sorted({qc_t.find_bit(q).index for inst in qc_t.data for q in inst.qubits})
    phys_to_local = {p: idx for idx, p in enumerate(active_phys)}
    n_active = len(active_phys)
    n_clbits = qc_t.num_clbits

    qc_compact = QuantumCircuit(n_active, n_clbits)
    for inst in qc_t.data:
        qargs = [qc_compact.qubits[phys_to_local[qc_t.find_bit(q).index]] for q in inst.qubits]
        cargs = [qc_compact.clbits[qc_t.find_bit(c).index] for c in inst.clbits]
        qc_compact.append(inst.operation, qargs, cargs)

    full_nm = NoiseModel.from_backend(backend)
    full_dict = full_nm.to_dict()
    filtered_errors = []
    for err in full_dict.get("errors", []):
        gqs = err.get("gate_qubits", [])
        if not gqs:
            filtered_errors.append(err)
            continue
        remapped = [
            [phys_to_local[q] for q in qb_list]
            for qb_list in gqs
            if all(q in phys_to_local for q in qb_list)
        ]
        if remapped:
            new_err = dict(err)
            new_err["gate_qubits"] = remapped
            filtered_errors.append(new_err)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sub_nm = NoiseModel.from_dict({"errors": filtered_errors})

    return qc_compact, sub_nm, active_phys, phys_to_local


def counts_to_z_expectations(counts: dict, k: int) -> np.ndarray:
    total = sum(counts.values())
    exp_z = np.zeros(k, dtype=np.float64)
    for bitstr, cnt in counts.items():
        bs = bitstr.replace(" ", "")
        for m in range(k):
            bit = bs[len(bs) - 1 - m]
            exp_z[m] += cnt if bit == "0" else -cnt
    return exp_z / max(total, 1)


def probs_to_z_expectations(probs_vec: np.ndarray, k: int) -> np.ndarray:
    exp_z = np.zeros(k, dtype=np.float64)
    for state_idx, p in enumerate(probs_vec):
        for m in range(k):
            bit = (state_idx >> m) & 1
            exp_z[m] += p if bit == 0 else -p
    return exp_z


def calibrate_readout_matrix(sim_noisy: AerSimulator, k: int, logical_to_local: list,
                             shots: int = 8192, seed: int = 42) -> np.ndarray:
    n_states = 1 << k
    n_active = max(logical_to_local) + 1
    cal_circuits = []
    for j in range(n_states):
        qc = QuantumCircuit(n_active, k)
        for m in range(k):
            if (j >> m) & 1:
                qc.x(logical_to_local[m])
        for m in range(k):
            qc.measure(logical_to_local[m], m)
        cal_circuits.append(qc)

    res = sim_noisy.run(cal_circuits, shots=shots, seed_simulator=seed).result()
    M = np.zeros((n_states, n_states), dtype=np.float64)
    for j in range(n_states):
        counts = res.get_counts(j)
        total = sum(counts.values())
        for bitstr, cnt in counts.items():
            M[int(bitstr.replace(" ", ""), 2), j] = cnt / total
    return M


def evaluate_model_on_backends(model_cfg: dict, model_tag: str, feats_s: torch.Tensor,
                               dist_s: torch.Tensor, y_true: np.ndarray,
                               backends: list, shots: int = 2048):
    k, L = model_cfg["k"], model_cfg["L"]
    N = len(y_true)

    # 1. Exact PyTorch statevector baseline
    qlayer = QMaSIFQuantumLayer(num_qubits=k, num_layers=L)
    with torch.no_grad():
        qlayer.omega.copy_(model_cfg["omega_t"])
        qlayer.gamma.copy_(model_cfg["gamma_t"])
        qlayer.beta.copy_(model_cfg["beta_t"])
        e_torch = qlayer(feats_s, dist_s).numpy()

    probs_exact = 1.0 / (1.0 + np.exp(-(e_torch @ model_cfg["w_out"] + model_cfg["b_out"])))
    auc_exact = roc_auc_score(y_true, probs_exact) * 100.0
    pr_exact = average_precision_score(y_true, probs_exact) * 100.0
    margin_fn = lambda p: float(np.mean(p[y_true == 1]) - np.mean(p[y_true == 0]))

    # 2. Exact Qiskit statevector parity verification (first 5 patches)
    qc_sv, enc_sv, zz_sv, mix_sv, pairs_sv = build_parameterized_qmasif(k, L, with_measurements=False)
    qc_sv.save_statevector()
    sim_sv = AerSimulator(method="statevector")
    max_sv_diff = 0.0
    for idx in range(5):
        bd = make_param_dict(
            feats_s[idx].numpy(), dist_s[idx].numpy(),
            model_cfg["omega"], model_cfg["gamma"], model_cfg["beta"],
            enc_sv, zz_sv, mix_sv, pairs_sv
        )
        sv = np.asarray(sim_sv.run(qc_sv.assign_parameters(bd)).result().get_statevector())
        e_qk = probs_to_z_expectations(np.abs(sv) ** 2, k)
        max_sv_diff = max(max_sv_diff, float(np.max(np.abs(e_qk - e_torch[idx]))))

    print(f"\n[VERIFY] {model_tag}: Qiskit vs. PyTorch max |Δe| = {max_sv_diff:.2e} -> {'PASS' if max_sv_diff < 1e-5 else 'FAIL'}")
    assert max_sv_diff < 1e-5, f"Parity mismatch for {model_tag}: {max_sv_diff}"

    # 3. Ideal finite-shot simulation (once per model)
    qc_meas, enc_m, zz_m, mix_m, pairs_m = build_parameterized_qmasif(k, L, with_measurements=True)
    bound_ideal = [
        qc_meas.assign_parameters(make_param_dict(
            feats_s[i].numpy(), dist_s[i].numpy(),
            model_cfg["omega"], model_cfg["gamma"], model_cfg["beta"],
            enc_m, zz_m, mix_m, pairs_m
        ))
        for i in range(N)
    ]
    res_ideal = AerSimulator().run(bound_ideal, shots=shots, seed_simulator=42).result()
    e_ideal = np.array([counts_to_z_expectations(res_ideal.get_counts(i), k) for i in range(N)])
    probs_ideal = 1.0 / (1.0 + np.exp(-(e_ideal @ model_cfg["w_out"] + model_cfg["b_out"])))

    out = {
        "k": k,
        "L": L,
        "params": 6 * L + k + 1,
        "qiskit_pytorch_max_sv_diff": max_sv_diff,
        "exact": {
            "roc_auc": auc_exact,
            "pr_auc": pr_exact,
            "margin": margin_fn(probs_exact),
            "probs": probs_exact,
        },
        "ideal_shots": {
            "roc_auc": roc_auc_score(y_true, probs_ideal) * 100.0,
            "pr_auc": average_precision_score(y_true, probs_ideal) * 100.0,
            "margin": margin_fn(probs_ideal),
            "pearson_vs_exact": float(np.corrcoef(probs_exact, probs_ideal)[0, 1]),
        },
        "backends": {},
    }

    # 4. Evaluate on each IBM Heavy-Hex FakeBackend
    for b_label, backend in backends:
        qc_sym, enc_p, zz_p, mix_p, pair_list = build_parameterized_qmasif(k, L, with_measurements=True)
        qc_t = transpile(qc_sym, backend=backend, optimization_level=3, seed_transpiler=42)
        ops = dict(qc_t.count_ops())
        two_q_name = "ecr" if ops.get("ecr", 0) > 0 else ("cz" if ops.get("cz", 0) > 0 else "cx")
        two_q_cnt = int(ops.get("ecr", 0) + ops.get("cz", 0) + ops.get("cx", 0))
        one_q_cnt = int(ops.get("rz", 0) + ops.get("sx", 0) + ops.get("x", 0))

        logical_meas_phys = [None] * k
        for inst in qc_t.data:
            if inst.operation.name == "measure":
                logical_meas_phys[qc_t.find_bit(inst.clbits[0]).index] = qc_t.find_bit(inst.qubits[0]).index

        qc_compact, sub_nm, active_phys, phys_to_local = compact_transpiled_circuit_and_noise(qc_t, backend)
        logical_to_local = [phys_to_local[p] for p in logical_meas_phys]
        cal = get_calibration_stats(backend, active_phys)

        bound_hw = [
            qc_compact.assign_parameters(make_param_dict(
                feats_s[i].numpy(), dist_s[i].numpy(),
                model_cfg["omega"], model_cfg["gamma"], model_cfg["beta"],
                enc_p, zz_p, mix_p, pair_list
            ))
            for i in range(N)
        ]

        sim_noisy = AerSimulator(noise_model=sub_nm)
        res_noisy = sim_noisy.run(bound_hw, shots=shots, seed_simulator=42).result()

        # Readout Error Mitigation (16x16 assignment matrix inversion)
        M_ro = calibrate_readout_matrix(sim_noisy, k=k, logical_to_local=logical_to_local, shots=8192, seed=42)
        M_inv = np.linalg.pinv(M_ro)

        n_states = 1 << k
        e_raw = np.zeros((N, k), dtype=np.float64)
        e_rem = np.zeros((N, k), dtype=np.float64)
        for i in range(N):
            cnts = res_noisy.get_counts(i)
            e_raw[i] = counts_to_z_expectations(cnts, k)
            p_raw = np.zeros(n_states, dtype=np.float64)
            tot = sum(cnts.values())
            for bitstr, cnt in cnts.items():
                p_raw[int(bitstr.replace(" ", ""), 2)] = cnt / tot
            p_mit = np.clip(M_inv @ p_raw, 0.0, None)
            p_mit = p_mit / np.sum(p_mit) if np.sum(p_mit) > 0 else p_raw
            e_rem[i] = probs_to_z_expectations(p_mit, k)

        probs_raw = 1.0 / (1.0 + np.exp(-(e_raw @ model_cfg["w_out"] + model_cfg["b_out"])))
        probs_rem = 1.0 / (1.0 + np.exp(-(e_rem @ model_cfg["w_out"] + model_cfg["b_out"])))

        out["backends"][b_label] = {
            "backend_name": backend.name,
            "num_backend_qubits": backend.num_qubits,
            "active_physical_qubits": active_phys,
            "transpiled_depth": int(qc_t.depth()),
            "two_qubit_gate_type": two_q_name.upper(),
            "two_qubit_gate_count": two_q_cnt,
            "single_qubit_gate_count": one_q_cnt,
            "calibration": cal,
            "raw": {
                "roc_auc": roc_auc_score(y_true, probs_raw) * 100.0,
                "pr_auc": average_precision_score(y_true, probs_raw) * 100.0,
                "margin": margin_fn(probs_raw),
                "pearson_vs_exact": float(np.corrcoef(probs_exact, probs_raw)[0, 1]),
            },
            "rem": {
                "roc_auc": roc_auc_score(y_true, probs_rem) * 100.0,
                "pr_auc": average_precision_score(y_true, probs_rem) * 100.0,
                "margin": margin_fn(probs_rem),
                "pearson_vs_exact": float(np.corrcoef(probs_exact, probs_rem)[0, 1]),
                "probs": probs_rem,
            },
        }
        print(
            f"  [{b_label:<12}] Phys={active_phys} | Depth={qc_t.depth():3d} | "
            f"2Q({two_q_name.upper()})={two_q_cnt:2d} | "
            f"Raw AUC={out['backends'][b_label]['raw']['roc_auc']:.2f}% | "
            f"+REM AUC={out['backends'][b_label]['rem']['roc_auc']:.2f}% "
            f"(r={out['backends'][b_label]['rem']['pearson_vs_exact']:.4f})"
        )

    return out


# ==============================================================================
# 4. Main Execution & Publication Figure (Overlap-Free Layout)
# ==============================================================================
def main():
    t0 = time.time()
    print("=" * 94)
    print("STEP 10 (v2): QMaSIF (L=2 & FLAGSHIP L=3) ON IBM FAKEBRISBANE (EAGLE) & FAKETORINO (HERON)")
    print("=" * 94)

    data = torch.load("qmasif_real_pdb_site_dataset.pt", weights_only=False)
    test = data["test"]
    k = 4
    pos_s, feats_s = canonical_sort_batch(test["pos"][:, :k, :], test["feats"][:, :k, :], center_pos=test["center"])
    dist_s = torch.cdist(pos_s, pos_s, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    y_true = test["labels"].numpy().astype(int)
    print(f"[DATA] Protocol B unseen test set: N={len(y_true)} patches (Pos={y_true.sum()}, Neg={(y_true==0).sum()})")

    cfg_L2 = load_checkpoint_params("qmasif_best_model.pt", label="Shallow L=2 (17p)")
    cfg_L3 = train_or_load_flagship_L3(data, ckpt_path="qmasif_best_model_L3.pt", k=4, L=3)

    backends = [
        ("FakeBrisbane", FakeBrisbane()),
        ("FakeTorino", FakeTorino()),
    ]
    shots = 2048

    res_L2 = evaluate_model_on_backends(cfg_L2, "Shallow L=2 (17p)", feats_s, dist_s, y_true, backends, shots=shots)
    res_L3 = evaluate_model_on_backends(cfg_L3, "Flagship L=3 (23p)", feats_s, dist_s, y_true, backends, shots=shots)

    # Print comprehensive manuscript tables
    print("\n" + "=" * 94)
    print("TABLE A: HEAVY-HEX TRANSPILATION & CALIBRATION AUDIT (OPT LEVEL 3)")
    print("=" * 94)
    print(f"{'Model':<18} | {'Backend':<13} | {'Phys Qubits':<18} | {'Depth':>5} | {'2Q Gate':>9} | {'1Q':>4} | {'T1/T2 (µs)':>13} | {'RO Err':>6}")
    print("-" * 94)
    for m_name, res in [("Shallow L=2 (17p)", res_L2), ("Flagship L=3 (23p)", res_L3)]:
        for b_name in ["FakeBrisbane", "FakeTorino"]:
            b = res["backends"][b_name]
            c = b["calibration"]
            t_str = f"{c['median_t1_us']:.0f}/{c['median_t2_us']:.0f}" if c["median_t1_us"] else "N/A"
            r_str = f"{c['median_readout_error_pct']:.2f}%" if c["median_readout_error_pct"] else "N/A"
            print(
                f"{m_name:<18} | {b_name:<13} | {str(b['active_physical_qubits']):<18} | "
                f"{b['transpiled_depth']:5d} | {b['two_qubit_gate_count']:3d} ({b['two_qubit_gate_type']:>3}) | "
                f"{b['single_qubit_gate_count']:4d} | {t_str:>13} | {r_str:>6}"
            )

    print("\n" + "=" * 94)
    print(f"TABLE B: HARDWARE-REALISTIC INFERENCE BENCHMARK (N={len(y_true)} UNSEEN PATCHES, {shots} SHOTS)")
    print("=" * 94)
    print(f"{'Model & Execution Regime':<44} | {'ROC-AUC':>8} | {'PR-AUC':>8} | {'ΔROC':>7} | {'Margin Δ':>9} | {'Pearson r':>9}")
    print("-" * 94)
    for m_name, res in [("L=2 (17p)", res_L2), ("L=3 (23p)", res_L3)]:
        ex = res["exact"]
        id_s = res["ideal_shots"]
        rows = [
            (f"{m_name} | Exact Statevector", ex["roc_auc"], ex["pr_auc"], 0.0, ex["margin"], 1.0000),
            (f"{m_name} | Ideal ({shots} shots)", id_s["roc_auc"], id_s["pr_auc"], id_s["roc_auc"] - ex["roc_auc"], id_s["margin"], id_s["pearson_vs_exact"]),
        ]
        for b_name in ["FakeBrisbane", "FakeTorino"]:
            b = res["backends"][b_name]
            rows.append((f"{m_name} | {b_name} Raw", b["raw"]["roc_auc"], b["raw"]["pr_auc"], b["raw"]["roc_auc"] - ex["roc_auc"], b["raw"]["margin"], b["raw"]["pearson_vs_exact"]))
            rows.append((f"{m_name} | {b_name} + REM", b["rem"]["roc_auc"], b["rem"]["pr_auc"], b["rem"]["roc_auc"] - ex["roc_auc"], b["rem"]["margin"], b["rem"]["pearson_vs_exact"]))
        for label, r_auc, p_auc, droc, marg, corr in rows:
            print(f"{label:<44} | {r_auc:7.2f}% | {p_auc:7.2f}% | {droc:+6.2f}% | {marg:+9.4f} | {corr:9.4f}")
        print("-" * 94)

    # Publication-grade 2-panel figure with clean, zero-overlap legend placement
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=300)

    categories = [
        "Exact\nStatevector",
        f"Ideal\n({shots} Shots)",
        "FakeBrisbane\n(Raw)",
        "FakeBrisbane\n(+ REM)",
        "FakeTorino\n(Raw)",
        "FakeTorino\n(+ REM)",
    ]
    aucs_L2 = [
        res_L2["exact"]["roc_auc"],
        res_L2["ideal_shots"]["roc_auc"],
        res_L2["backends"]["FakeBrisbane"]["raw"]["roc_auc"],
        res_L2["backends"]["FakeBrisbane"]["rem"]["roc_auc"],
        res_L2["backends"]["FakeTorino"]["raw"]["roc_auc"],
        res_L2["backends"]["FakeTorino"]["rem"]["roc_auc"],
    ]
    aucs_L3 = [
        res_L3["exact"]["roc_auc"],
        res_L3["ideal_shots"]["roc_auc"],
        res_L3["backends"]["FakeBrisbane"]["raw"]["roc_auc"],
        res_L3["backends"]["FakeBrisbane"]["rem"]["roc_auc"],
        res_L3["backends"]["FakeTorino"]["raw"]["roc_auc"],
        res_L3["backends"]["FakeTorino"]["rem"]["roc_auc"],
    ]

    x = np.arange(len(categories))
    w = 0.36
    b_l2 = ax1.bar(x - w / 2, aucs_L2, width=w, color="#0284C7", edgecolor="#0C4A6E", lw=0.6, label="Shallow QMaSIF ($L=2$, 17p)")
    b_l3 = ax1.bar(x + w / 2, aucs_L3, width=w, color="#0D9488", edgecolor="#134E4A", lw=0.6, label="Flagship QMaSIF ($L=3$, 23p)")
    ax1.axhline(50.0, color="#E11D48", ls="--", lw=1.2, label="Random Chance (50%)")

    for bars in (b_l2, b_l3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    y_top = max(max(aucs_L2), max(aucs_L3)) + 5.5
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(48.0, y_top)
    ax1.set_ylabel("Unseen PDB Test ROC-AUC (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Calibrated IBM Heavy-Hex Noise Robustness ($L=2$ vs. $L=3$)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.3)

    # Panel (b): Flagship L=3 Score Fidelity on FakeBrisbane vs. FakeTorino (+ REM)
    p_ex = res_L3["exact"]["probs"]
    p_bris = res_L3["backends"]["FakeBrisbane"]["rem"]["probs"]
    p_tor = res_L3["backends"]["FakeTorino"]["rem"]["probs"]
    r_bris = res_L3["backends"]["FakeBrisbane"]["rem"]["pearson_vs_exact"]
    r_tor = res_L3["backends"]["FakeTorino"]["rem"]["pearson_vs_exact"]

    ax2.scatter(p_ex, p_bris, s=16, alpha=0.50, color="#D97706", marker="o",
                label=f"FakeBrisbane Eagle r3 + REM ($r = {r_bris:.4f}$)")
    ax2.scatter(p_ex, p_tor, s=16, alpha=0.50, color="#0D9488", marker="^",
                label=f"FakeTorino Heron r1 + REM ($r = {r_tor:.4f}$)")
    lo = min(p_ex.min(), p_bris.min(), p_tor.min()) - 0.02
    hi = max(p_ex.max(), p_bris.max(), p_tor.max()) + 0.02
    ax2.plot([lo, hi], [lo, hi], "--", color="#0F172A", lw=1.3, label="Ideal Parity ($y = x$)")
    ax2.set_xlabel("Exact Statevector Predicted Probability (Flagship $L=3$)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Calibrated Backend (+ REM) Probability", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Flagship $L=3$ Hardware-to-Ideal Score Fidelity", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.5)

    plt.tight_layout()
    plt.savefig("Fig_Hardware_FakeBrisbane.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Strip numpy arrays before JSON serialization
    def strip_probs(d):
        out_d = copy.deepcopy(d)
        out_d["exact"].pop("probs", None)
        for b_name in out_d["backends"]:
            out_d["backends"][b_name]["rem"].pop("probs", None)
        return out_d

    report = {
        "shots": shots,
        "test_patches": int(len(y_true)),
        "shallow_L2": strip_probs(res_L2),
        "flagship_L3": strip_probs(res_L3),
        "runtime_s": float(time.time() - t0),
    }
    with open("step10_ibm_fake_brisbane_results.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ STEP 10 (v2) COMPLETED in {time.time() - t0:.1f}s!")
    print("   Saved: 'step10_ibm_fake_brisbane_results.json', 'qmasif_best_model_L3.pt', and 'Fig_Hardware_FakeBrisbane.png'")


if __name__ == "__main__":
    main()