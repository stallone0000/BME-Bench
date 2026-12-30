"""
Round-2 Discrimination Controls Library (private to authoring/b-controls/r2_controls/).
Each control implements `infer(p)` cleanly with full CONTRACT.md interface compliance
(finite, proper shapes, reachability, forecast consistency, bounds, gauge-safe where applicable)
so that failures strictly test algorithmic / physical coupling discrimination rather than crashes.
"""

import numpy as np

PAIRS = [(j, k) for j in range(6) for k in range(6) if j != k]
PAIR_Z = np.array([j for j, k in PAIRS], dtype=np.int64)
PAIR_F = np.array([k for j, k in PAIRS], dtype=np.int64)
STATE_Z = np.concatenate([PAIR_Z, PAIR_Z])
STATE_F = np.concatenate([PAIR_F, PAIR_F])
STATE_G = np.concatenate([np.ones(30), -np.ones(30)])
UNORD_LIST = [(j, k) for j in range(6) for k in range(j + 1, 6)]
UNORD_IDX = {p: idx for idx, p in enumerate(UNORD_LIST)}
PAIR_TO_UNORD = np.array([UNORD_IDX[(min(j, k), max(j, k))] for j, k in PAIRS], dtype=np.int64)


def _compute_reachable(initial, transition):
    reach = np.zeros((6, 6), dtype=bool)
    reach[0] = initial > 0.0
    for r in range(1, 6):
        reach[r] = (reach[r - 1].astype(np.float64) @ transition[r - 1]) > 0.0
    return reach


def _finalize_outputs(P_seen, M, p, smooth_eps=0.0):
    seen = int(p["seen"])
    N = P_seen.shape[0]
    reach = _compute_reachable(p["initial"], p["transition"])
    P = np.zeros((N, 6, 6), dtype=np.float64)
    for r in range(seen):
        pr = np.maximum(0.0, P_seen[:, r, :]) * reach[r][None, :]
        rs = pr.sum(axis=1, keepdims=True)
        u = reach[r].astype(np.float64)
        u /= u.sum()
        pr = np.where(rs > 1e-15, pr / np.maximum(rs, 1e-15), u[None, :])
        if smooth_eps > 0.0:
            pr = (1.0 - smooth_eps) * pr + smooth_eps * u[None, :]
        P[:, r, :] = pr
    for r in range(seen, 6):
        P[:, r, :] = P[:, r - 1, :] @ p["transition"][r - 1]
    return P, np.clip(M, -12.0, 12.0)


def _hmm_fb(log_emit, log_init, T_mats):
    seen, N, S = log_emit.shape
    alpha = np.empty((seen, N, S), dtype=np.float64)
    alpha[0] = log_init[None, :] + log_emit[0]
    m0 = np.max(alpha[0], axis=1, keepdims=True)
    alpha[0] -= m0 + np.log(np.sum(np.exp(alpha[0] - m0), axis=1, keepdims=True))
    for r in range(1, seen):
        am = np.max(alpha[r - 1], axis=1, keepdims=True)
        pred = np.exp(alpha[r - 1] - am) @ T_mats[r - 1]
        with np.errstate(divide="ignore"):
            lp = np.where(pred > 0.0, np.log(pred) + am, -1e30)
        alpha[r] = lp + log_emit[r]
        mr = np.max(alpha[r], axis=1, keepdims=True)
        alpha[r] -= mr + np.log(np.sum(np.exp(alpha[r] - mr), axis=1, keepdims=True))
    beta = np.zeros((seen, N, S), dtype=np.float64)
    for r in range(seen - 2, -1, -1):
        tmp = log_emit[r + 1] + beta[r + 1]
        mt = np.max(tmp, axis=1, keepdims=True)
        blin = np.exp(tmp - mt) @ T_mats[r].T
        with np.errstate(divide="ignore"):
            beta[r] = np.where(blin > 0.0, np.log(blin) + mt, -1e30)
        beta[r] -= np.max(beta[r], axis=1, keepdims=True)
    lg = alpha + beta
    mg = np.max(lg, axis=2, keepdims=True)
    gam = np.exp(lg - mg)
    gam /= np.sum(gam, axis=2, keepdims=True)
    return gam


def _whiten_and_stats(p, use_adapt=True):
    """Exact AR(1) + spatial whitening and 29-mode nuisance marginalization."""
    seen = int(p["seen"])
    eeg = p["eeg"]
    R, N, C, T = eeg.shape
    isi = int(p["isi"])
    rho = float(p["rho"])
    depth = float(p["depth"]) if use_adapt else 0.0
    decay = float(p["decay"])
    sr = np.sqrt(1.0 - rho * rho)
    J, D = 6, 8

    A_adapt = np.eye(J, dtype=np.float64)
    if depth > 0.0:
        for j in range(1, J):
            for m in range(j):
                A_adapt[j, m] = -depth * (decay ** (j - 1 - m))

    stats = []
    for r in range(seen):
        idx_c = np.where(p["live"][r])[0]
        Cr = len(idx_c)
        M_dim = Cr * T
        L_chol = np.linalg.cholesky(p["cov"][np.ix_(idx_c, idx_c)])
        L_inv = np.linalg.solve(L_chol, np.eye(Cr))

        def whiten(arr):
            out = np.empty_like(arr, dtype=np.float64)
            out[..., :, 0] = sr * arr[..., :, 0]
            if rho > 0.0:
                out[..., :, 1:] = arr[..., :, 1:] - rho * arr[..., :, :-1]
            else:
                out[..., :, 1:] = arr[..., :, 1:]
            out = np.einsum("cd,...dt->...ct", L_inv, out)
            return out.reshape(arr.shape[:-2] + (M_dim,))

        g_r = p["gain"][r, idx_c]
        h_live = p["h"][:, idx_c, :] * g_r[None, :, None]
        H_flash = np.zeros((J, D, Cr, T), dtype=np.float64)
        for j in range(J):
            t0 = 40 + j * isi
            H_flash[j, :, :, t0:t0 + 200] = h_live
        G_raw = np.einsum("jm,jict->mict", A_adapt, H_flash).reshape(48, Cr, T)

        Att_raw = np.zeros((J, Cr, T), dtype=np.float64)
        att_live = p["attention"][idx_c, :] * g_r[:, None]
        for j in range(J):
            t0 = 40 + j * isi
            Att_raw[j, :, t0:t0 + 200] = att_live

        U_w = whiten(p["nuisance"][r][:, idx_c, :]).T
        G_w = whiten(G_raw).T
        Q_w = whiten(p["pickup"][r][:, idx_c, :]).T
        A_w = whiten(Att_raw).T
        Y_w = whiten(eeg[r][:, idx_c, :].astype(np.float64)).T

        B_mat = np.concatenate([G_w, Q_w, A_w], axis=1)
        L_u = np.linalg.cholesky(np.eye(29) + U_w.T @ U_w)
        W_B = np.linalg.solve(L_u, U_w.T @ B_mat)
        W_Y = np.linalg.solve(L_u, U_w.T @ Y_w)
        M_BB = B_mat.T @ B_mat - W_B.T @ W_B
        b_BY = B_mat.T @ Y_w - W_B.T @ W_Y

        stats.append((
            M_BB[:48, :48], M_BB[:48, 48:52], M_BB[:48, 52:58],
            M_BB[48:52, 48:52], M_BB[48:52, 52:58], M_BB[52:58, 52:58],
            b_BY[:48, :], b_BY[48:52, :], b_BY[52:58, :],
        ))
    return stats


def _build_60_potentials(p, stats, use_pickup_z=True):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    s = float(p["scatter"])
    a = np.sqrt(1.0 - s * s)
    sigma = float(p["sigma"])
    if not use_pickup_z:
        m_var = float(np.mean(np.sum(p["mixing"][:seen] ** 2, axis=1)))
        eff_sig2 = sigma * sigma + m_var
    else:
        eff_sig2 = sigma * sigma
    inv_s2 = 1.0 / eff_sig2

    J_all = np.zeros((seen, 60, 20, 20), dtype=np.float64)
    h_all = np.zeros((seen, N, 60, 20), dtype=np.float64)
    c_all = np.zeros((seen, N, 60), dtype=np.float64)

    for r in range(seen):
        B_G, B_GQ, B_GA, B_QQ, B_QA, B_AA, y_G, y_Q, y_A = stats[r]
        unord = []
        for u0, u1 in UNORD_LIST:
            d_vec = np.ones(48, dtype=np.float64)
            d_vec[8 * u0:8 * u0 + 8] = s
            d_vec[8 * u1:8 * u1 + 8] = s
            R_S = np.eye(48) + (d_vec[:, None] * B_G) * d_vec[None, :]
            L_R = np.linalg.cholesky(R_S)
            logdet_R = 2.0 * np.sum(np.log(np.diag(L_R)))
            Z_G = np.linalg.solve(L_R, d_vec[:, None] * B_G)
            Z_Q = np.linalg.solve(L_R, d_vec[:, None] * B_GQ)
            Z_A = np.linalg.solve(L_R, d_vec[:, None] * B_GA)
            Z_Y = np.linalg.solve(L_R, d_vec[:, None] * y_G)
            unord.append((
                logdet_R,
                B_G - Z_G.T @ Z_G, B_GQ - Z_G.T @ Z_Q, B_GA - Z_G.T @ Z_A, y_G - Z_G.T @ Z_Y,
                B_QQ - Z_Q.T @ Z_Q, B_QA - Z_Q.T @ Z_A, y_Q - Z_Q.T @ Z_Y,
                B_AA - Z_A.T @ Z_A, y_A - Z_A.T @ Z_Y,
                0.5 * np.sum(Z_Y * Z_Y, axis=0),
            ))

        m_r = p["mixing"][r] if use_pickup_z else np.zeros(4, dtype=np.float64)
        d_r = p["diode"][r]
        J_dz = inv_s2 * np.outer(m_r, m_r)
        pol = p["polarity"][r]

        for q in range(60):
            jz, jf, gq = STATE_Z[q], STATE_F[q], STATE_G[q]
            u_idx = PAIR_TO_UNORD[q % 30]
            logdet_R, PGG, PGQ, PGA, PGY, PQQ, PQA, PQY, PAA, PAY, qY = unord[u_idx]
            sz = slice(8 * jz, 8 * jz + 8)
            sf = slice(8 * jf, 8 * jf + 8)
            pz = a * gq * pol[jz]
            pf = a * gq * pol[jf]

            Jq = np.zeros((20, 20), dtype=np.float64)
            Jq[0:8, 0:8] = (a * a) * PGG[sz, sz]
            Jq[8:16, 8:16] = (a * a) * PGG[sf, sf]
            Jq[0:8, 8:16] = (pz * pf) * PGG[sz, sf]
            Jq[8:16, 0:8] = Jq[0:8, 8:16].T
            if use_pickup_z:
                Jq[0:8, 16:20] = pz * PGQ[sz, :]
                Jq[16:20, 0:8] = Jq[0:8, 16:20].T
                Jq[8:16, 16:20] = pf * PGQ[sf, :]
                Jq[16:20, 8:16] = Jq[8:16, 16:20].T
                Jq[16:20, 16:20] = PQQ + J_dz
            J_all[r, q] = Jq

            h_all[r, :, q, 0:8] = pz * (PGY[sz, :] - PGA[sz, jz:jz + 1]).T
            h_all[r, :, q, 8:16] = pf * (PGY[sf, :] - PGA[sf, jz:jz + 1]).T
            if use_pickup_z:
                h_all[r, :, q, 16:20] = (PQY - PQA[:, jz:jz + 1]).T + inv_s2 * (d_r - gq)[:, None] * m_r[None, :]
            c_all[r, :, q] = -0.5 * logdet_R + qY + PAY[jz, :] - 0.5 * PAA[jz, jz] - 0.5 * inv_s2 * ((d_r - gq) ** 2)

    return J_all, h_all, c_all


def _estimate_z_eeg(stats, N):
    J_z = np.eye(4, dtype=np.float64)[None, :, :].repeat(N, axis=0)
    h_z = np.zeros((N, 4), dtype=np.float64)
    for B_G, B_GQ, B_GA, B_QQ, B_QA, B_AA, y_G, y_Q, y_A in stats:
        L_all = np.linalg.cholesky(np.eye(48) + B_G)
        ZQ = np.linalg.solve(L_all, B_GQ)
        ZY = np.linalg.solve(L_all, y_G)
        J_z += (B_QQ - ZQ.T @ ZQ)[None, :, :]
        h_z += (y_Q - ZQ.T @ ZY).T
    return np.linalg.solve(J_z, h_z[:, :, None])[:, :, 0]


def _build_60_hmm(p):
    init60 = np.zeros(60, dtype=np.float64)
    init60[:30] = np.repeat(p["initial"] / 5.0, 5)
    with np.errstate(divide="ignore"):
        log_init = np.where(init60 > 0.0, np.log(init60), -1e30)
    T_mats = []
    for r in range(5):
        pt = p["pair_transition"][r]
        fl = p["flip"][r]
        T60 = np.zeros((60, 60), dtype=np.float64)
        T60[:30, :30] = pt * (1.0 - fl)
        T60[:30, 30:] = pt * fl
        T60[30:, :30] = pt * fl
        T60[30:, 30:] = pt * (1.0 - fl)
        T_mats.append(T60)
    return log_init, T_mats


# ---------------------------------------------------------------------------
# Control 3: Decoupled / Naive (ignores adaptation, foil, pickup z, phase flips)
# ---------------------------------------------------------------------------
def infer_decoupled_naive(p):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    stats = _whiten_and_stats(p, use_adapt=False)
    # Use only attention score per flash + 6-state marginal transition HMM, ignoring phase/foil/z
    log_emit = np.zeros((seen, N, 6), dtype=np.float64)
    e_per_run = np.zeros((seen, N, 6, 8), dtype=np.float64)
    s = float(p["scatter"])
    a = np.sqrt(1.0 - s * s)
    for r in range(seen):
        B_G, _, B_GA, _, _, B_AA, y_G, _, y_A = stats[r]
        pol = p["polarity"][r]
        g_naive = np.where(p["diode"][r] >= 0.0, 1.0, -1.0)
        for j in range(6):
            log_emit[r, :, j] = y_A[j, :] - 0.5 * B_AA[j, j]
            sz = slice(8 * j, 8 * j + 8)
            Bjj = B_G[sz, sz]
            e_hat = np.linalg.solve(np.eye(8) + (a * a) * Bjj, a * (y_G[sz, :] - B_GA[sz, j:j + 1]))
            e_per_run[r, :, j, :] = (g_naive * pol[j])[:, None] * e_hat.T

    with np.errstate(divide="ignore"):
        log_init = np.where(p["initial"] > 0.0, np.log(p["initial"]), -1e30)
    gam = _hmm_fb(log_emit, log_init, [p["transition"][r] for r in range(5)])
    P_seen = np.transpose(gam, (1, 0, 2))
    # Weighted average of per-run estimates
    e_avg = np.einsum("rnj,rnjd->nd", gam, e_per_run) / seen
    M = np.broadcast_to(e_avg[:, None, :], (N, 6, 8)).copy()
    return _finalize_outputs(P_seen, M, p, smooth_eps=0.02)


# ---------------------------------------------------------------------------
# Control 4: Round-1 Winning Strategy (exact whitening/nuisance/adaptation + joint target & foil
#            30-state pair_transition, assuming g[r]=+1 and ignoring flip/diode/pickup/mixing!)
# ---------------------------------------------------------------------------
def infer_round1_winning_strategy(p):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    stats = _whiten_and_stats(p, use_adapt=True)
    # Use only the first 30 states (g=+1) and ignore diode/pickup/mixing/flip!
    J60, h60, c60 = _build_60_potentials(p, stats, use_pickup_z=False)
    J30 = J60[:, :30, :16, :16]
    h30 = h60[:, :, :30, :16]
    # Remove diode term from c60 by using EEG-only part: wait, c60 had -0.5/eff_sig2 * (d-1)^2 which is constant across states 0..29!
    c30 = c60[:, :, :30]

    init30 = np.repeat(p["initial"] / 5.0, 5)
    with np.errstate(divide="ignore"):
        log_init = np.where(init30 > 0.0, np.log(init30), -1e30)
    T30 = [p["pair_transition"][r] for r in range(5)]

    # Strong 15-iter variational inference over 30-state pair HMM & (e, f) in R^16
    mu = np.zeros((N, 16), dtype=np.float64)
    cov_t = np.eye(16)[None, :, :].repeat(N, axis=0)
    for _ in range(15):
        log_emit = c30.copy()
        for r in range(seen):
            lin = np.einsum("nqd,nd->nq", h30[r], mu)
            quad = np.einsum("nd,qde,ne->nq", mu, J30[r], mu) + np.einsum("qde,nde->nq", J30[r], cov_t)
            log_emit[r] += lin - 0.5 * quad
        gam = _hmm_fb(log_emit, log_init, T30)
        J_tot = np.eye(16)[None, :, :].repeat(N, axis=0)
        h_tot = np.zeros((N, 16), dtype=np.float64)
        for r in range(seen):
            J_tot += np.einsum("nq,qde->nde", gam[r], J30[r])
            h_tot += np.einsum("nq,nqd->nd", gam[r], h30[r])
        cov_t = np.linalg.inv(J_tot)
        mu = np.einsum("nde,ne->nd", cov_t, h_tot)

    P_seen = np.zeros((N, seen, 6), dtype=np.float64)
    for j in range(6):
        P_seen[:, :, j] = gam[:, :, PAIR_Z == j].sum(axis=2).T
    M = np.broadcast_to(mu[:, None, :8], (N, 6, 8)).copy()
    return _finalize_outputs(P_seen, M, p, smooth_eps=0.04)


# ---------------------------------------------------------------------------
# Control 5: Strong Competent Baseline — No Shared Pickup z Coupling
#            (Full 60-state (Z,F,g) HMM + exact whitening/nuisance/adapt/foil/flip + marginalized diode)
# ---------------------------------------------------------------------------
def infer_strong_no_pickup_z(p):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    stats = _whiten_and_stats(p, use_adapt=True)
    J60, h60, c60 = _build_60_potentials(p, stats, use_pickup_z=False)
    J16 = J60[:, :, :16, :16]
    h16 = h60[:, :, :, :16]
    log_init, T60 = _build_60_hmm(p)

    mu = np.zeros((N, 16), dtype=np.float64)
    cov_t = np.eye(16)[None, :, :].repeat(N, axis=0)
    for _ in range(15):
        log_emit = c60.copy()
        for r in range(seen):
            lin = np.einsum("nqd,nd->nq", h16[r], mu)
            quad = np.einsum("nd,qde,ne->nq", mu, J16[r], mu) + np.einsum("qde,nde->nq", J16[r], cov_t)
            log_emit[r] += lin - 0.5 * quad
        gam = _hmm_fb(log_emit, log_init, T60)
        J_tot = np.eye(16)[None, :, :].repeat(N, axis=0)
        h_tot = np.zeros((N, 16), dtype=np.float64)
        for r in range(seen):
            J_tot += np.einsum("nq,qde->nde", gam[r], J16[r])
            h_tot += np.einsum("nq,nqd->nd", gam[r], h16[r])
        cov_t = np.linalg.inv(J_tot)
        mu = np.einsum("nde,ne->nd", cov_t, h_tot)

    P_seen = np.zeros((N, seen, 6), dtype=np.float64)
    for j in range(6):
        P_seen[:, :, j] = gam[:, :, STATE_Z == j].sum(axis=2).T
    M = np.broadcast_to(mu[:, None, :8], (N, 6, 8)).copy()
    return _finalize_outputs(P_seen, M, p, smooth_eps=0.05)


# ---------------------------------------------------------------------------
# Control 6: Strong Competent Baseline — Full Unimodal Mean-Field VI (ALL physics + z_eeg init + smoothing)
# ---------------------------------------------------------------------------
def infer_strong_unimodal_vi(p):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    stats = _whiten_and_stats(p, use_adapt=True)
    J_all, h_all, c_all = _build_60_potentials(p, stats, use_pickup_z=True)
    log_init, T60 = _build_60_hmm(p)

    mu = np.zeros((N, 20), dtype=np.float64)
    mu[:, 16:20] = _estimate_z_eeg(stats, N)
    cov_t = np.eye(20)[None, :, :].repeat(N, axis=0)
    cov_t[:, 16:20, 16:20] *= 0.25

    for _ in range(15):
        log_emit = c_all.copy()
        for r in range(seen):
            lin = np.einsum("nqd,nd->nq", h_all[r], mu)
            quad = np.einsum("nd,qde,ne->nq", mu, J_all[r], mu) + np.einsum("qde,nde->nq", J_all[r], cov_t)
            log_emit[r] += lin - 0.5 * quad
        gam = _hmm_fb(log_emit, log_init, T60)
        J_tot = np.eye(20)[None, :, :].repeat(N, axis=0)
        h_tot = np.zeros((N, 20), dtype=np.float64)
        for r in range(seen):
            J_tot += np.einsum("nq,qde->nde", gam[r], J_all[r])
            h_tot += np.einsum("nq,nqd->nd", gam[r], h_all[r])
        cov_t = np.linalg.inv(J_tot)
        mu = np.einsum("nde,ne->nd", cov_t, h_tot)

    P_seen = np.zeros((N, seen, 6), dtype=np.float64)
    for j in range(6):
        P_seen[:, :, j] = gam[:, :, STATE_Z == j].sum(axis=2).T
    M = np.broadcast_to(mu[:, None, :8], (N, 6, 8)).copy()
    return _finalize_outputs(P_seen, M, p, smooth_eps=0.06)


# ---------------------------------------------------------------------------
# Control 7: Strong Competent Baseline — 2-Step EEG-Pickup z + 12-state (Z, g) HMM ignoring Foil f
# ---------------------------------------------------------------------------
def infer_strong_2step_no_foil(p):
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    s = float(p["scatter"])
    a = np.sqrt(1.0 - s * s)
    inv_s2 = 1.0 / (float(p["sigma"]) ** 2)
    stats = _whiten_and_stats(p, use_adapt=True)
    z_hat = _estimate_z_eeg(stats, N)

    J_e = np.zeros((seen, 12, 8, 8), dtype=np.float64)
    h_e = np.zeros((seen, N, 12, 8), dtype=np.float64)
    c_e = np.zeros((seen, N, 12), dtype=np.float64)

    for r in range(seen):
        B_G, B_GQ, B_GA, B_QQ, B_QA, B_AA, y_G, y_Q, y_A = stats[r]
        y_G_adj = y_G - B_GQ @ z_hat.T
        y_A_adj = y_A - B_QA.T @ z_hat.T
        d_adj = p["diode"][r] - z_hat @ p["mixing"][r]
        pol = p["polarity"][r]
        for jz in range(6):
            d_vec = np.ones(48, dtype=np.float64)
            d_vec[8 * jz:8 * jz + 8] = s
            R_S = np.eye(48) + (d_vec[:, None] * B_G) * d_vec[None, :]
            L_R = np.linalg.cholesky(R_S)
            logdet_R = 2.0 * np.sum(np.log(np.diag(L_R)))
            Z_G = np.linalg.solve(L_R, d_vec[:, None] * B_G)
            Z_A = np.linalg.solve(L_R, d_vec[:, None] * B_GA)
            Z_Y = np.linalg.solve(L_R, d_vec[:, None] * y_G_adj)
            PGG = B_G - Z_G.T @ Z_G
            PGA = B_GA - Z_G.T @ Z_A
            PGY = y_G_adj - Z_G.T @ Z_Y
            PAA = B_AA - Z_A.T @ Z_A
            PAY = y_A_adj - Z_A.T @ Z_Y
            qY = 0.5 * np.sum(Z_Y * Z_Y, axis=0)
            sz = slice(8 * jz, 8 * jz + 8)
            for gi, gq in enumerate((1.0, -1.0)):
                q = gi * 6 + jz
                pz = a * gq * pol[jz]
                J_e[r, q] = (a * a) * PGG[sz, sz]
                h_e[r, :, q] = pz * (PGY[sz, :] - PGA[sz, jz:jz + 1]).T
                c_e[r, :, q] = -0.5 * logdet_R + qY + PAY[jz, :] - 0.5 * PAA[jz, jz] - 0.5 * inv_s2 * ((d_adj - gq) ** 2)

    init12 = np.zeros(12)
    init12[:6] = p["initial"]
    with np.errstate(divide="ignore"):
        log_init = np.where(init12 > 0.0, np.log(init12), -1e30)
    T12_list = []
    for r in range(5):
        T12 = np.zeros((12, 12))
        for j1 in range(6):
            for j2 in range(6):
                tv = p["transition"][r, j1, j2]
                if tv <= 0.0:
                    continue
                m1 = PAIR_Z == j1
                m2 = PAIR_Z == j2
                pt_sub = p["pair_transition"][r][np.ix_(m1, m2)]
                fl_sub = p["flip"][r][np.ix_(m1, m2)]
                ws = pt_sub.sum()
                fav = (pt_sub * fl_sub).sum() / ws if ws > 0 else 0.5
                T12[j1, j2] = tv * (1.0 - fav)
                T12[j1, 6 + j2] = tv * fav
                T12[6 + j1, j2] = tv * fav
                T12[6 + j1, 6 + j2] = tv * (1.0 - fav)
        T12_list.append(T12)

    e_hat = np.zeros((N, 8), dtype=np.float64)
    cov_e = np.eye(8)[None, :, :].repeat(N, axis=0)
    for _ in range(12):
        log_emit = c_e.copy()
        for r in range(seen):
            lin = np.einsum("nqd,nd->nq", h_e[r], e_hat)
            quad = np.einsum("nd,qde,ne->nq", e_hat, J_e[r], e_hat) + np.einsum("qde,nde->nq", J_e[r], cov_e)
            log_emit[r] += lin - 0.5 * quad
        gam = _hmm_fb(log_emit, log_init, T12_list)
        J_tot = np.eye(8)[None, :, :].repeat(N, axis=0)
        h_tot = np.zeros((N, 8), dtype=np.float64)
        for r in range(seen):
            J_tot += np.einsum("nq,qde->nde", gam[r], J_e[r])
            h_tot += np.einsum("nq,nqd->nd", gam[r], h_e[r])
        cov_e = np.linalg.inv(J_tot)
        e_hat = np.einsum("nde,ne->nd", cov_e, h_tot)

    P_seen = np.zeros((N, seen, 6), dtype=np.float64)
    for j in range(6):
        P_seen[:, :, j] = (gam[:, :, j] + gam[:, :, 6 + j]).T
    M = np.broadcast_to(e_hat[:, None, :], (N, 6, 8)).copy()
    return _finalize_outputs(P_seen, M, p, smooth_eps=0.05)
