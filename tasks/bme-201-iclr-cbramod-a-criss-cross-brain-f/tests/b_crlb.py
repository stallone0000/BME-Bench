"""Independent exact prefix Cramér-Rao / local noise scale calculator (Role B).

Implements ||L' J^+||_F for all five contract readouts at trigger e over the
prefix j = 0..e using the exact block-arrow / Schur-complement factorization
of J^T J. Verified against brute-force dense pinv(J).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


READOUT_NAMES = (
    "missing_voltage",
    "fast_changes",
    "source_components",
    "nuisance_separation",
    "clean_neural_telemetry",
)


def p_car(fields: np.ndarray) -> np.ndarray:
    """Common-average reference along electrode axis -3 of [..., C, P, 200]."""
    return fields - np.mean(fields, axis=-3, keepdims=True)


def apply_contact(fields: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply D_e(z) = z + P_car(h_e * z) along electrode axis -3."""
    if h is None or h.size == 0 or np.all(h == 0.0):
        return fields
    shape = (1,) * (fields.ndim - 3) + (h.shape[0], 1, 1)
    return fields + p_car(fields * h.reshape(shape))


def tangent_basis_3d(d_unit: np.ndarray) -> np.ndarray:
    """Return [3, 2] orthonormal basis E_g spanning d_g^perp."""
    d = np.asarray(d_unit, dtype=np.float64)
    d = d / np.linalg.norm(d)
    # Pick coordinate axis least aligned with d
    e_min = np.zeros(3, dtype=np.float64)
    e_min[int(np.argmin(np.abs(d)))] = 1.0
    u1 = e_min - np.dot(e_min, d) * d
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(d, u1)
    u2 = u2 / np.linalg.norm(u2)
    return np.stack([u1, u2], axis=1)  # [3, 2]


def contract_vgrad(vgrad64: np.ndarray, fields64: np.ndarray) -> np.ndarray:
    """Contract voltage gradient [M, C, P, 200] with fields [N, C, P, 200] -> [M, N]."""
    M = vgrad64.shape[0]
    N = fields64.shape[0]
    return vgrad64.reshape(M, -1) @ fields64.reshape(N, -1).T


def compute_readout_grams(
    B_active64: np.ndarray,   # [3S, C, P, 200]
    O64: np.ndarray,          # [H, C, P, 200]
    vgrad64_e: np.ndarray,    # [M_e, C, P, 200]
    mask_e: np.ndarray,       # [C, P] bool
) -> dict[str, np.ndarray]:
    """Build (3S+H, 3S+H) Gram matrices P_r = F_r^T F_r for the 5 nominal readouts."""
    n3s = B_active64.shape[0]
    H = O64.shape[0]
    dim = n3s + H

    # Missing patches: [3S, N_miss, 200]
    B_miss = B_active64[:, mask_e, :]
    B_miss_flat = B_miss.reshape(n3s, -1)
    dB_miss_flat = np.diff(B_miss, axis=-1).reshape(n3s, -1)

    T_B = contract_vgrad(vgrad64_e, B_active64)  # [M_e, 3S]
    T_O = contract_vgrad(vgrad64_e, O64)         # [M_e, H]

    grams: dict[str, np.ndarray] = {}

    P1 = np.zeros((dim, dim), dtype=np.float64)
    P1[:n3s, :n3s] = B_miss_flat @ B_miss_flat.T
    grams["missing_voltage"] = P1

    P2 = np.zeros((dim, dim), dtype=np.float64)
    P2[:n3s, :n3s] = dB_miss_flat @ dB_miss_flat.T
    grams["fast_changes"] = P2

    P3 = np.zeros((dim, dim), dtype=np.float64)
    P3[:n3s, :n3s] = np.eye(n3s, dtype=np.float64)
    grams["source_components"] = P3

    P4 = np.zeros((dim, dim), dtype=np.float64)
    P4[n3s:, n3s:] = T_O.T @ T_O
    grams["nuisance_separation"] = P4

    P5 = np.zeros((dim, dim), dtype=np.float64)
    P5[:n3s, :n3s] = T_B.T @ T_B
    grams["clean_neural_telemetry"] = P5

    return grams


def precompute_trigger_crlb_blocks(
    B_active64: np.ndarray,    # [3S, C, P, 200]
    O64: np.ndarray,           # [H, C, P, 200]
    TAIL64: np.ndarray,        # [H, C, P, 200]
    d_active: np.ndarray,      # [S, 3]
    W_active: np.ndarray,      # [S, K]
    tr: dict,
) -> dict:
    """Precompute whitened transfer blocks for a single trigger j (cached across e >= j)."""
    if "_crlb_cache" in tr:
        return tr["_crlb_cache"]
    S, K = W_active.shape
    H = O64.shape[0]
    n3s = 3 * S
    I_j = np.asarray(tr["healthy_idx"], dtype=np.int64)
    m_j = len(I_j)
    vgrad_I = tr["vgrad64"][I_j]  # [m_j, C, P, 200]
    Sigma_II = tr["Sigma"][np.ix_(I_j, I_j)]
    L_cov = sla.cholesky(Sigma_II, lower=True)

    Q_j = tr["Q"]
    beta_j = tr["beta"]
    L_j = Q_j.shape[1]
    C = Q_j.shape[0]
    h_j = Q_j @ beta_j if L_j > 0 else np.zeros(C, dtype=np.float64)

    # Concatenate fields once: [3S + 2H, C*P*200]
    fields_flat = np.concatenate(
        [B_active64.reshape(n3s, -1), O64.reshape(H, -1), TAIL64.reshape(H, -1)],
        axis=0,
    )
    # Adjoint of D_j(z) = z + P_car(h_j * z) is D_j^*(g) = g + h_j * P_car(g)
    vg_car = p_car(vgrad_I)
    if L_j > 0:
        vg_D = vgrad_I + vg_car * h_j.reshape(1, C, 1, 1)
    else:
        vg_D = vgrad_I
    T_D_all = vg_D.reshape(m_j, -1) @ fields_flat.T  # [m_j, 3S + 2H]
    WT_D_all = sla.solve_triangular(L_cov, T_D_all, lower=True)
    WT_DB = WT_D_all[:, :n3s]
    WT_DO = WT_D_all[:, n3s : n3s + H]
    WT_DT = WT_D_all[:, n3s + H :]

    beta_cols = None
    if L_j > 0:
        a_j = tr["a_active"]
        X_j_act = np.zeros((n3s, K), dtype=np.float64)
        for s in range(S):
            X_j_act[3 * s : 3 * s + 3, :] = (
                a_j[s] * d_active[s][:, None] * W_active[s][None, :]
            )
        coeff_all = np.concatenate([X_j_act, tr["U"], tr["V_prev"]], axis=0)  # [3S+2H, K]
        # [K, m_j, L_j]
        beta_cols = np.empty((K, m_j, L_j), dtype=np.float64)
        for l in range(L_j):
            vg_ql = (vg_car * Q_j[:, l].reshape(1, C, 1, 1)).reshape(m_j, -1)
            T_Q_all = vg_ql @ fields_flat.T  # [m_j, 3S + 2H]
            WT_Q_all = sla.solve_triangular(L_cov, T_Q_all, lower=True)
            beta_cols[:, :, l] = (WT_Q_all @ coeff_all).T

    cache = {
        "m_j": m_j,
        "L_j": L_j,
        "WT_DB": WT_DB,
        "WT_DO": WT_DO,
        "WT_DT": WT_DT,
        "beta_cols": beta_cols,
    }
    tr["_crlb_cache"] = cache
    return cache


def compute_prefix_crlb_norms(
    B_active64: np.ndarray,    # [3S, C, P, 200]
    O64: np.ndarray,           # [H, C, P, 200]
    TAIL64: np.ndarray,        # [H, C, P, 200]
    d_active: np.ndarray,      # [S, 3] unit vectors
    W_active: np.ndarray,      # [S, K]
    prefix_triggers: list[dict],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact ||L'_r J^+||_F for all 5 readouts at trigger e = len(prefix_triggers)-1.

    Each entry in prefix_triggers (for j = 0..e) has keys:
      - vgrad64: [M_j, C, P, 200] float64
      - mask: [C, P] bool
      - a_active: [S] float64
      - rho: float
      - Q: [C, L_j] float64
      - beta: [L_j] float64
      - Sigma: [M_j, M_j] float64
      - healthy_idx: 1D int array of length m_j = M_j - R
      - U: [H, K] float64
      - V_prev: [H, K] float64
    Returns:
      (norms_dict, diag_dict)
    """
    e = len(prefix_triggers) - 1
    S, K = W_active.shape
    H = O64.shape[0]
    n3s = 3 * S
    dim_v = n3s + H

    # Orthonormal tangent bases E_g: [S, 3, 2]
    E_active = np.stack([tangent_basis_3d(d_active[s]) for s in range(S)], axis=0)

    caches = [
        precompute_trigger_crlb_blocks(B_active64, O64, TAIL64, d_active, W_active, tr)
        for tr in prefix_triggers
    ]

    p_slot = S + (e + 1) * H
    L_list = [c["L_j"] for c in caches]
    beta_offsets = []
    cur = 2 * S
    for L_j in L_list:
        beta_offsets.append((cur, cur + L_j))
        cur += L_j
    p_glob = cur

    m_list = [c["m_j"] for c in caches]
    m_tot = sum(m_list)

    A_e = np.zeros((m_tot, p_slot), dtype=np.float64)
    # B_all: [K, m_tot, p_glob]
    B_all = np.zeros((K, m_tot, p_glob), dtype=np.float64)

    rhos = [float(tr["rho"]) for tr in prefix_triggers]

    row_off = 0
    for j, (tr, c) in enumerate(zip(prefix_triggers, caches)):
        m_j = c["m_j"]
        L_j = c["L_j"]
        WT_DB = c["WT_DB"]
        WT_DO = c["WT_DO"]
        WT_DT = c["WT_DT"]
        a_j = tr["a_active"]

        for s in range(S):
            blk = WT_DB[:, 3 * s : 3 * s + 3]  # [m_j, 3]
            A_e[row_off : row_off + m_j, s] = a_j[s] * (blk @ d_active[s])
            blk_E = a_j[s] * (blk @ E_active[s])  # [m_j, 2]
            B_all[:, row_off : row_off + m_j, 2 * s : 2 * s + 2] = (
                W_active[s][:, None, None] * blk_E[None, :, :]
            )

        u_col_j = S + j * H
        A_e[row_off : row_off + m_j, u_col_j : u_col_j + H] = WT_DO

        gamma = 1.0
        for r in range(j - 1, -1, -1):
            u_col_r = S + r * H
            A_e[row_off : row_off + m_j, u_col_r : u_col_r + H] = gamma * WT_DT
            gamma *= rhos[r]

        if L_j > 0:
            b0, b1 = beta_offsets[j]
            B_all[:, row_off : row_off + m_j, b0:b1] = c["beta_cols"]

        row_off += m_j

    # Thin QR of A_e: A_e = Q_A R_A
    Q_A, R_A = sla.qr(A_e, mode="economic")
    s_A = sla.svdvals(R_A)
    if s_A[-1] <= 1e-12 * s_A[0]:
        raise RuntimeError(f"Prefix A_e rank-deficient at e={e}: min_sv={s_A[-1]}, max_sv={s_A[0]}")

    # Fast BLAS projection: reshape B_all [K, m_tot, p_glob] -> [m_tot, K*p_glob]
    B_2d = B_all.transpose(1, 0, 2).reshape(m_tot, K * p_glob)
    QtB_2d = Q_A.T @ B_2d  # [p_slot, K*p_glob]
    B_perp_2d = B_2d - Q_A @ QtB_2d  # [m_tot, K*p_glob]
    # Reshape B_perp_2d -> [m_tot*K, p_glob] for single BLAS GEMM!
    B_perp_mat = B_perp_2d.reshape(m_tot, K, p_glob).reshape(m_tot * K, p_glob)
    S_glob = B_perp_mat.T @ B_perp_mat
    S_glob = 0.5 * (S_glob + S_glob.T)
    eigs_S = sla.eigvalsh(S_glob)
    if eigs_S[0] <= 1e-12 * eigs_S[-1]:
        raise RuntimeError(f"Prefix Schur S_glob rank-deficient at e={e}: min_eig={eigs_S[0]}")
    L_S = sla.cholesky(S_glob, lower=True)

    # Solve R_A^{-1} QtB -> [p_slot, K*p_glob]
    Rinv_QtB_2d = sla.solve_triangular(R_A, QtB_2d, lower=False)

    # Build C_A [(3S+H), p_slot] and C_B [K, (3S+H), p_glob] for trigger e
    a_e = prefix_triggers[e]["a_active"]
    C_A = np.zeros((dim_v, p_slot), dtype=np.float64)
    for s in range(S):
        C_A[3 * s : 3 * s + 3, s] = a_e[s] * d_active[s]
    C_A[n3s:, S + e * H : S + (e + 1) * H] = np.eye(H, dtype=np.float64)

    C_B = np.zeros((K, dim_v, p_glob), dtype=np.float64)
    for s in range(S):
        C_B[:, 3 * s : 3 * s + 3, 2 * s : 2 * s + 2] = (
            a_e[s] * W_active[s][:, None, None] * E_active[s][None, :, :]
        )

    # Term 1: K * C_A (R_A^T R_A)^{-1} C_A^T
    Y_slot = sla.solve_triangular(R_A.T, C_A.T, lower=True)  # [p_slot, dim_v]
    Sigma_v_slot = K * (Y_slot.T @ Y_slot)

    # Term 2: sum_k N_k S_glob^{-1} N_k^T where N_k = C_B[k] - C_A @ Rinv_QtB[k]
    CA_Rinv_QtB = (C_A @ Rinv_QtB_2d).reshape(dim_v, K, p_glob).transpose(1, 0, 2)
    N_all = C_B - CA_Rinv_QtB  # [K, dim_v, p_glob]
    N_2d = N_all.transpose(2, 0, 1).reshape(p_glob, K * dim_v)
    Z_glob = sla.solve_triangular(L_S, N_2d, lower=True).reshape(p_glob * K, dim_v)
    Sigma_v_glob = Z_glob.T @ Z_glob

    Sigma_v_total = Sigma_v_slot + Sigma_v_glob

    grams = compute_readout_grams(
        B_active64=B_active64,
        O64=O64,
        vgrad64_e=prefix_triggers[e]["vgrad64"],
        mask_e=prefix_triggers[e]["mask"],
    )

    norms: dict[str, float] = {}
    for name in READOUT_NAMES:
        val = float(np.sum(grams[name] * Sigma_v_total))
        if val <= 0.0 or not np.isfinite(val):
            raise RuntimeError(f"Non-positive CRLB norm squared for {name} at e={e}: {val}")
        norms[name] = float(np.sqrt(val))

    diag = {
        "cond_A": float(s_A[0] / s_A[-1]),
        "cond_S_glob": float(np.sqrt(eigs_S[-1] / eigs_S[0])),
        "p_slot": p_slot,
        "p_glob": p_glob,
        "m_tot": m_tot,
    }
    return norms, diag
