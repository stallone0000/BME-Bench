import math
import numpy as np

PAIRS = [(j, k) for j in range(6) for k in range(6) if j != k]
PAIR_Z = np.array([j for j, k in PAIRS], dtype=np.int64)


def _hmm_fb(log_emit, init_p, trans):
    R_obs = log_emit.shape[-2]
    S = log_emit.shape[-1]
    lead = log_emit.shape[:-2]
    log_init = np.where(init_p > 0, np.log(np.maximum(init_p, 1e-300)), -1e9)
    log_trans = np.where(trans > 0, np.log(np.maximum(trans, 1e-300)), -1e9)
    alpha = np.empty((*lead, R_obs, S), dtype=np.float64)
    alpha[..., 0, :] = log_init + log_emit[..., 0, :]
    for r in range(1, R_obs):
        m = alpha[..., r - 1, :, None] + log_trans[r - 1]
        mx = np.max(m, axis=-2, keepdims=True)
        alpha[..., r, :] = mx[..., 0, :] + np.log(np.sum(np.exp(m - mx), axis=-2)) + log_emit[..., r, :]
    mx_z = np.max(alpha[..., -1, :], axis=-1, keepdims=True)
    log_Z = mx_z[..., 0] + np.log(np.sum(np.exp(alpha[..., -1, :] - mx_z), axis=-1))
    beta = np.zeros((*lead, R_obs, S), dtype=np.float64)
    for r in range(R_obs - 2, -1, -1):
        m = log_trans[r] + (log_emit[..., r + 1, :] + beta[..., r + 1, :])[..., None, :]
        mx = np.max(m, axis=-1, keepdims=True)
        beta[..., r, :] = mx[..., 0] + np.log(np.sum(np.exp(m - mx), axis=-1))
    post = np.exp(np.clip(alpha + beta - log_Z[..., None, None], -700, 0))
    post /= np.sum(post, axis=-1, keepdims=True)
    return log_Z, post


def _extract_stats(p, use_adapt=True, need_pair=False):
    seen = int(p["seen"])
    eeg = p["eeg"]
    live = p["live"]
    isi = int(p["isi"])
    h = p["h"]
    gain = p["gain"]
    nuisance = p["nuisance"]
    cov = p["cov"]
    rho = float(p["rho"])
    scatter = float(p["scatter"])
    polarity = p["polarity"]
    attention = p["attention"]
    depth = float(p["depth"]) if use_adapt else 0.0
    decay = float(p["decay"]) if use_adapt else 0.0

    R, N, C, T = eeg.shape
    a = math.sqrt(1.0 - scatter ** 2)
    s2 = scatter ** 2
    s_inv2 = 1.0 / s2

    c_z = np.zeros((N, seen, 6), dtype=np.float64)
    h_z = np.zeros((N, seen, 6, 8), dtype=np.float64)
    J_z = np.zeros((seen, 6, 8, 8), dtype=np.float64)
    q_att = np.zeros((N, seen, 6), dtype=np.float64)

    c_p = np.zeros((N, seen, 30), dtype=np.float64) if need_pair else None
    h_p = np.zeros((N, seen, 30, 16), dtype=np.float64) if need_pair else None
    J_p = np.zeros((seen, 30, 16, 16), dtype=np.float64) if need_pair else None

    for r in range(seen):
        lv = np.where(live[r])[0]
        Cr = len(lv)
        L_c_inv = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(lv, lv)]))

        def whiten(arr):
            x1 = np.einsum("ab,...bt->...at", L_c_inv, arr)
            xw = np.empty_like(x1)
            xw[..., :, 0] = math.sqrt(1.0 - rho ** 2) * x1[..., :, 0]
            if T > 1:
                xw[..., :, 1:] = x1[..., :, 1:] - rho * x1[..., :, :-1]
            return xw.reshape(*arr.shape[:-2], Cr * T)

        Uw = whiten(nuisance[r][:, lv, :])
        L_u_inv = np.linalg.inv(np.linalg.cholesky(np.eye(Uw.shape[0]) + Uw @ Uw.T))
        Pu = L_u_inv @ Uw

        def ip(A, B):
            return A @ B.T - (A @ Pu.T) @ (B @ Pu.T).T

        A_pol = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            A_pol[j, j] = polarity[r, j]
            for k in range(j):
                A_pol[j, k] = -depth * (decay ** (j - 1 - k)) * polarity[r, k]

        W_raw = np.zeros((6, 8, Cr, T), dtype=np.float64)
        g_lv = gain[r, lv][:, None]
        h_lv = h[:, lv, :] * g_lv[None, :, :]
        for k in range(6):
            for j in range(k, 6):
                coef = A_pol[j, k]
                if coef != 0.0:
                    st = 40 + j * isi
                    W_raw[k, :, :, st:st + 200] += coef * h_lv
        Ww = whiten(W_raw.reshape(48, Cr, T))

        mu_raw = np.zeros((6, Cr, T), dtype=np.float64)
        att_lv = attention[lv, :] * g_lv
        for z in range(6):
            st = 40 + z * isi
            mu_raw[z, :, st:st + 200] = att_lv
        muw = whiten(mu_raw)

        yw = whiten(eeg[r][:, lv, :].astype(np.float64))
        G = ip(Ww, Ww)
        W_mu = ip(Ww, muw)
        mu_mu = np.diag(ip(muw, muw))
        W_y = ip(yw, Ww)
        mu_y = ip(yw, muw)

        u_nz = W_y[:, None, :] - W_mu.T[None, :, :]
        q_nz = mu_y - 0.5 * mu_mu[None, :]
        q_att[:, r, :] = q_nz

        for z in range(6):
            P_diag = np.ones(48)
            P_diag[z*8:(z+1)*8] = s_inv2
            K_mat = G + np.diag(P_diag)
            L_K = np.linalg.cholesky(K_mat)
            logdet = 2.0 * np.sum(np.log(np.diag(L_K)))
            K_inv = np.linalg.inv(K_mat)
            uz = u_nz[:, z, :]
            Kinv_u = uz @ K_inv
            c_z[:, r, z] = -0.5 * logdet + q_nz[:, z] + 0.5 * np.sum(uz * Kinv_u, axis=1)
            sl = slice(z*8, (z+1)*8)
            h_z[:, r, z, :] = (a * s_inv2) * Kinv_u[:, sl]
            J_z[r, z] = (a * a * s_inv2) * np.eye(8) - (a * a * s_inv2 * s_inv2) * K_inv[sl, sl]

        if need_pair:
            for s_idx, (z, k) in enumerate(PAIRS):
                P_diag = np.ones(48)
                P_diag[z*8:(z+1)*8] = s_inv2
                P_diag[k*8:(k+1)*8] = s_inv2
                K_mat = G + np.diag(P_diag)
                L_K = np.linalg.cholesky(K_mat)
                logdet = 2.0 * np.sum(np.log(np.diag(L_K)))
                K_inv = np.linalg.inv(K_mat)
                uz = u_nz[:, z, :]
                Kinv_u = uz @ K_inv
                c_p[:, r, s_idx] = -0.5 * logdet + q_nz[:, z] + 0.5 * np.sum(uz * Kinv_u, axis=1)
                idx16 = np.r_[z*8:(z+1)*8, k*8:(k+1)*8]
                h_p[:, r, s_idx, :] = (a * s_inv2) * Kinv_u[:, idx16]
                J_p[r, s_idx] = (a * a * s_inv2) * np.eye(16) - (a * a * s_inv2 * s_inv2) * K_inv[np.ix_(idx16, idx16)]

    return dict(c_z=c_z, h_z=h_z, J_z=J_z, q_att=q_att, c_p=c_p, h_p=h_p, J_p=J_p)


def infer_decoupled_attention_hmm(p):
    """Control 3: Decoupled Attention-only HMM + GLS (ignores visual-drive-to-slot coupling & foil)."""
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    st = _extract_stats(p, use_adapt=True, need_pair=False)
    init_p = p["initial"]
    trans = p["transition"]
    eye8 = np.eye(8)

    _, post = _hmm_fb(st["q_att"], init_p, trans)
    P = np.zeros((N, 6, 6), dtype=np.float64)
    P[:, :seen, :] = post
    if seen == 4:
        P[:, 4] = P[:, 3] @ trans[3]
        P[:, 5] = P[:, 4] @ trans[4]

    M = np.zeros((N, 6, 8), dtype=np.float64)
    for j0 in range(6):
        i0 = np.zeros(6)
        i0[j0] = 1.0
        _, pj = _hmm_fb(st["q_att"], i0, trans)
        Jt = eye8[None] + np.einsum("nrj,rjde->nde", pj, st["J_z"])
        ht = np.einsum("nrj,nrjd->nd", pj, st["h_z"])
        M[:, j0] = np.clip(np.linalg.solve(Jt, ht[..., None])[..., 0], -12.0, 12.0)
    return P, M


def infer_round0_target_only_vb(p):
    """Control 4 (Round-0 winning strategy generalized to Round 1): Full run physics + target-only
    marginal transition HMM + variational Bayes over e, ignoring foil recurrence f and pair_transition."""
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    st = _extract_stats(p, use_adapt=True, need_pair=False)
    init_p = p["initial"]
    trans = p["transition"]
    c_z, h_z, J_z = st["c_z"], st["h_z"], st["J_z"]
    eye8 = np.eye(8)

    mu = np.zeros((N, 8))
    Sigma = np.broadcast_to(eye8, (N, 8, 8)).copy()
    for _ in range(10):
        lin = np.einsum("nrjd,nd->nrj", h_z, mu)
        quad = np.einsum("nd,rjde,ne->nrj", mu, J_z, mu)
        tr = np.einsum("rjde,ned->nrj", J_z, Sigma)
        _, post = _hmm_fb(c_z + lin - 0.5 * (quad + tr), init_p, trans)
        Jt = eye8[None] + np.einsum("nrj,rjde->nde", post, J_z)
        ht = np.einsum("nrj,nrjd->nd", post, h_z)
        Sigma = np.linalg.inv(Jt)
        mu = np.einsum("nde,ne->nd", Sigma, ht)

    P = np.zeros((N, 6, 6), dtype=np.float64)
    P[:, :seen, :] = post
    if seen == 4:
        P[:, 4] = P[:, 3] @ trans[3]
        P[:, 5] = P[:, 4] @ trans[4]

    M = np.zeros((N, 6, 8), dtype=np.float64)
    for j0 in range(6):
        if init_p[j0] <= 0.0:
            continue
        i0 = np.zeros(6)
        i0[j0] = 1.0
        mu_j = mu.copy()
        Sig_j = Sigma.copy()
        for _ in range(6):
            lin = np.einsum("nrjd,nd->nrj", h_z, mu_j)
            quad = np.einsum("nd,rjde,ne->nrj", mu_j, J_z, mu_j)
            tr = np.einsum("rjde,ned->nrj", J_z, Sig_j)
            _, pj = _hmm_fb(c_z + lin - 0.5 * (quad + tr), i0, trans)
            Jt = eye8[None] + np.einsum("nrj,rjde->nde", pj, J_z)
            ht = np.einsum("nrj,nrjd->nd", pj, h_z)
            Sig_j = np.linalg.inv(Jt)
            mu_j = np.einsum("nde,ne->nd", Sig_j, ht)
        M[:, j0] = np.clip(mu_j, -12.0, 12.0)
    return P, M


def infer_strong_att_init_pair_vb(p, use_adapt=True):
    """Control 5 (Ultra-strong competent baseline): Full run physics + BOTH e and foil f + full 30-state
    pair_transition HMM + variational uncertainty tr(J Sigma), initialized from attention-only HMM."""
    seen = int(p["seen"])
    N = p["eeg"].shape[1]
    st = _extract_stats(p, use_adapt=use_adapt, need_pair=True)
    init_pair = np.array([p["initial"][j] / 5.0 for j, k in PAIRS], dtype=np.float64)
    trans = p["pair_transition"]
    c_p, h_p, J_p = st["c_p"], st["h_p"], st["J_p"]
    eye16 = np.eye(16)

    _, post = _hmm_fb(st["q_att"][:, :, PAIR_Z], init_pair, trans)
    Jt = eye16[None] + np.einsum("nrs,rsde->nde", post, J_p)
    ht = np.einsum("nrs,nrsd->nd", post, h_p)
    Sigma = np.linalg.inv(Jt)
    mu = np.einsum("nde,ne->nd", Sigma, ht)

    for _ in range(10):
        lin = np.einsum("nrsd,nd->nrs", h_p, mu)
        quad = np.einsum("nd,rsde,ne->nrs", mu, J_p, mu)
        tr = np.einsum("rsde,ned->nrs", J_p, Sigma)
        _, post = _hmm_fb(c_p + lin - 0.5 * (quad + tr), init_pair, trans)
        Jt = eye16[None] + np.einsum("nrs,rsde->nde", post, J_p)
        ht = np.einsum("nrs,nrsd->nd", post, h_p)
        Sigma = np.linalg.inv(Jt)
        mu = np.einsum("nde,ne->nd", Sigma, ht)

    P = np.zeros((N, 6, 6), dtype=np.float64)
    for j in range(6):
        P[:, :seen, j] = post[:, :, PAIR_Z == j].sum(axis=-1)
    if seen == 4:
        P[:, 4] = P[:, 3] @ p["transition"][3]
        P[:, 5] = P[:, 4] @ p["transition"][4]

    M = np.zeros((N, 6, 8), dtype=np.float64)
    for j0 in range(6):
        if p["initial"][j0] <= 0.0:
            continue
        i0 = np.where(PAIR_Z == j0, 0.2, 0.0)
        mu_j = mu.copy()
        Sig_j = Sigma.copy()
        for _ in range(6):
            lin = np.einsum("nrsd,nd->nrs", h_p, mu_j)
            quad = np.einsum("nd,rsde,ne->nrs", mu_j, J_p, mu_j)
            tr = np.einsum("rsde,ned->nrs", J_p, Sig_j)
            _, pj = _hmm_fb(c_p + lin - 0.5 * (quad + tr), i0, trans)
            Jt = eye16[None] + np.einsum("nrs,rsde->nde", pj, J_p)
            ht = np.einsum("nrs,nrsd->nd", pj, h_p)
            Sig_j = np.linalg.inv(Jt)
            mu_j = np.einsum("nde,ne->nd", Sig_j, ht)
        M[:, j0] = np.clip(mu_j[:, :8], -12.0, 12.0)
    return P, M


def infer_strong_no_adapt_pair_vb(p):
    return infer_strong_att_init_pair_vb(p, use_adapt=False)
