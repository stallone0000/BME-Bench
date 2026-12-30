"""Exact local Cramér-Rao unit-noise responses and hard-check evaluation."""

import math
import numpy as np


READOUT_NAMES = (
    "missing_voltage",
    "fast_changes",
    "source_components",
    "nuisance_separation",
    "clean_neural_telemetry",
)


def compute_crlb_denominators(
    A: np.ndarray,
    B: np.ndarray,
    basis_neural: np.ndarray,
    mask0: np.ndarray,
    support: list,
    D_dirs: list,
    W_act: np.ndarray,
    healthy_idx: list,
):
    """Compute exact ||L J^+||_F for all five linear readouts on the rank-1 tangent space.

    Uses the exact orthogonal decomposition of R^K into span(W_act) (dim S) and
    its orthogonal complement (dim K - S), which agrees with the full flattened
    tangent-space Jacobian pseudoinverse to machine precision.
    """
    M, _ = A.shape
    H = B.shape[1]
    S = len(support)
    K = W_act.shape[1]
    MR = len(healthy_idx)

    # Orthonormal basis U_perp[i] (3, 2) of d_i^perp
    U_perp = []
    for i in range(S):
        d_i = np.asarray(D_dirs[i], dtype=np.float64)
        d_i = d_i / np.linalg.norm(d_i)
        _, _, Vt = np.linalg.svd(d_i.reshape(1, 3))
        U_perp.append(Vt[1:].T)

    W_norms = np.linalg.norm(W_act, axis=1, keepdims=True)
    W_hat = W_act / W_norms  # (S, K)
    Q_W, _ = np.linalg.qr(W_hat.T)  # (K, S)
    W_tilde = W_hat @ Q_W  # (S, S)

    A_H = A[healthy_idx]
    B_H = B[healthy_idx]
    C_H = np.column_stack(
        [A_H[:, 3 * g : 3 * g + 3] @ D_dirs[i] for i, g in enumerate(support)] + [B_H]
    )
    s_CH = np.linalg.svd(C_H, compute_uv=False)
    if s_CH[-1] <= 1e-10 * s_CH[0]:
        raise RuntimeError(f"Degenerate C_H: smin={s_CH[-1]}, smax={s_CH[0]}")
    C_H_pinv = np.linalg.pinv(C_H, rcond=1e-12)

    # Coupled tangent Jacobian on span(W_act)
    J_W = np.zeros((MR * S, (S + H) * S + 2 * S), dtype=np.float64)
    for j in range(S):
        J_W[j * MR : (j + 1) * MR, j * (S + H) : (j + 1) * (S + H)] = C_H
    base = (S + H) * S
    for i, g in enumerate(support):
        AU_i = A_H[:, 3 * g : 3 * g + 3] @ U_perp[i]
        for j in range(S):
            J_W[j * MR : (j + 1) * MR, base + 2 * i : base + 2 * i + 2] = AU_i * W_tilde[i, j]
    s_JW = np.linalg.svd(J_W, compute_uv=False)
    if s_JW[-1] <= 1e-10 * s_JW[0]:
        raise RuntimeError(f"Degenerate J_W: smin={s_JW[-1]}, smax={s_JW[0]}")
    J_W_pinv = np.linalg.pinv(J_W, rcond=1e-12)

    E0 = np.zeros((3 * S + H, S + H), dtype=np.float64)
    for i in range(S):
        E0[3 * i : 3 * i + 3, i] = D_dirs[i]
    E0[3 * S :, S:] = np.eye(H)

    def eval_readout(M_Z: np.ndarray, M_V: np.ndarray) -> float:
        M_all = np.hstack([M_Z, M_V])
        _, R_L = np.linalg.qr(M_all, mode="reduced")
        q = R_L.shape[0]
        L_perp = R_L @ E0
        term_perp = (K - S) * (float(np.linalg.norm(L_perp @ C_H_pinv, "fro")) ** 2)

        L_W = np.zeros((q * S, (S + H) * S + 2 * S), dtype=np.float64)
        for j in range(S):
            L_W[j * q : (j + 1) * q, j * (S + H) : (j + 1) * (S + H)] = L_perp
        for i in range(S):
            RU_i = R_L[:, 3 * i : 3 * i + 3] @ U_perp[i]
            for j in range(S):
                L_W[j * q : (j + 1) * q, base + 2 * i : base + 2 * i + 2] = RU_i * W_tilde[i, j]
        term_W = float(np.linalg.norm(L_W @ J_W_pinv, "fro")) ** 2
        val = math.sqrt(term_perp + term_W)
        if not math.isfinite(val) or val <= 0.0:
            raise RuntimeError(f"Invalid CRLB denominator: {val}")
        return val

    act_cols = [3 * g + ax for g in support for ax in range(3)]
    b_miss = basis_neural[act_cols][:, mask0, :].astype(np.float64)  # (3S, Q, 200)
    Phi_W = b_miss.reshape(3 * S, -1).T
    Phi_dW = np.diff(b_miss, axis=-1).reshape(3 * S, -1).T
    A_act = A[:, act_cols]

    denoms = {
        "missing_voltage": eval_readout(Phi_W, np.zeros((Phi_W.shape[0], H))),
        "fast_changes": eval_readout(Phi_dW, np.zeros((Phi_dW.shape[0], H))),
        "source_components": eval_readout(np.eye(3 * S), np.zeros((3 * S, H))),
        "nuisance_separation": eval_readout(np.zeros((M, 3 * S)), B),
        "clean_neural_telemetry": eval_readout(A_act, np.zeros((M, H))),
    }
    return denoms


def evaluate_recovery(
    A: np.ndarray,
    B: np.ndarray,
    data: np.ndarray,
    sigma: float,
    G: int,
    S: int,
    R: int,
    basis_neural: np.ndarray,
    mask0: np.ndarray,
    X_true: np.ndarray,
    U_true: np.ndarray,
    fault_idx: list,
    denoms: dict,
    Xhat: np.ndarray,
    Uhat: np.ndarray,
):
    """Evaluate all three hard checks and all five noise-normalized error ratios."""
    # Hard check 1: exact S active blocks, rank-1 <= 1e-6, coefficient bounds
    nz_blocks = []
    max_s2_ratio = 0.0
    for g in range(G):
        blk = Xhat[3 * g : 3 * g + 3]
        if np.any(blk != 0.0):
            nz_blocks.append(g)
            sv = np.linalg.svd(blk, compute_uv=False)
            ratio = float(sv[1] / sv[0]) if sv[0] > 0.0 else float("inf")
            if ratio > max_s2_ratio:
                max_s2_ratio = ratio

    max_abs_x = float(np.max(np.abs(Xhat))) if Xhat.size else 0.0
    max_abs_u = float(np.max(np.abs(Uhat))) if Uhat.size else 0.0
    hc1_ok = (
        len(nz_blocks) == S
        and max_s2_ratio <= 1e-6
        and max_abs_x <= 25.0
        and max_abs_u <= 40.0
    )

    # Hard check 2: missing neural voltage |W(Xhat)| <= 100 uV
    b_miss = basis_neural[:, mask0, :].astype(np.float64)  # (3G, Q, 200)
    if nz_blocks:
        nz_cols = [3 * g + ax for g in nz_blocks for ax in range(3)]
        W_hat = np.tensordot(b_miss[nz_cols], Xhat[nz_cols], axes=([0], [0]))
        max_abs_v = float(np.max(np.abs(W_hat)))
    else:
        max_abs_v = 0.0
    hc2_ok = max_abs_v <= 100.0

    # Hard check 3: top-R residual row norms of data - A Xhat - B Uhat equal true fault set
    res = data - A @ Xhat - B @ Uhat
    row_norms = np.linalg.norm(res, axis=1)
    ranked = sorted(range(len(row_norms)), key=lambda i: (-float(row_norms[i]), i))
    est_faults = set(ranked[:R])
    hc3_ok = est_faults == set(fault_idx)

    # Five noise-normalized error ratios
    dX = Xhat - X_true
    dU = Uhat - U_true
    d_nz = [g for g in range(G) if np.any(dX[3 * g : 3 * g + 3] != 0.0)]
    if d_nz:
        d_cols = [3 * g + ax for g in d_nz for ax in range(3)]
        W_err = np.tensordot(b_miss[d_cols], dX[d_cols], axes=([0], [0]))
        dW_err = np.diff(W_err, axis=1)
        norm_W = float(np.linalg.norm(W_err))
        norm_dW = float(np.linalg.norm(dW_err))
    else:
        norm_W = 0.0
        norm_dW = 0.0

    ratios = {
        "missing_voltage": norm_W / (sigma * denoms["missing_voltage"]),
        "fast_changes": norm_dW / (sigma * denoms["fast_changes"]),
        "source_components": float(np.linalg.norm(dX)) / (sigma * denoms["source_components"]),
        "nuisance_separation": float(np.linalg.norm(B @ dU)) / (sigma * denoms["nuisance_separation"]),
        "clean_neural_telemetry": float(np.linalg.norm(A @ dX)) / (sigma * denoms["clean_neural_telemetry"]),
    }

    return {
        "hc1_ok": hc1_ok,
        "hc2_ok": hc2_ok,
        "hc3_ok": hc3_ok,
        "active_count": len(nz_blocks),
        "max_s2_ratio": max_s2_ratio,
        "max_abs_x": max_abs_x,
        "max_abs_u": max_abs_u,
        "max_abs_v": max_abs_v,
        "fault_overlap": len(est_faults & set(fault_idx)),
        "ratios": ratios,
        "max_ratio": max(ratios.values()),
    }
