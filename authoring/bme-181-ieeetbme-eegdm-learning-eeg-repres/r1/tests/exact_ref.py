"""Independent exact semi-Markov Bayesian reference solver for verification."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def alphas_cumprod_schedule():
    betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
    return np.cumprod(1.0 - betas)


Q_TABLE = alphas_cumprod_schedule()

END_PAIRS = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (3, 1), (4, 1), (5, 1)]
PAIR_TO_RIDX = {pair: idx for idx, pair in enumerate(END_PAIRS)}

S_A = np.empty(800, dtype=np.int32)
S_B = np.empty(800, dtype=np.int32)
S_RA = np.empty(800, dtype=np.int32)
S_RB = np.empty(800, dtype=np.int32)
S_E = np.empty(800, dtype=np.int32)
S_D = np.empty(800, dtype=np.int32)
S_END_IDX = np.empty(800, dtype=np.int32)
END_TO_S = np.full((6, 288), -1, dtype=np.int32)

_idx = 0
for _a in range(4):
    for _b in range(4):
        for _ra in range(1, 6):
            for _rb in range(1, 6):
                for _e in range(2):
                    _d = min(_ra, _rb)
                    _ridx = PAIR_TO_RIDX[(_ra - _d + 1, _rb - _d + 1)]
                    _ei = ((_a * 4 + _b) * 9 + _ridx) * 2 + _e
                    S_A[_idx] = _a
                    S_B[_idx] = _b
                    S_RA[_idx] = _ra
                    S_RB[_idx] = _rb
                    S_E[_idx] = _e
                    S_D[_idx] = _d
                    S_END_IDX[_idx] = _ei
                    END_TO_S[_d, _ei] = _idx
                    _idx += 1


def build_psi_matrices(spec):
    B = spec["B"]
    basis = spec["basis"]
    gain = spec["gain"]
    mix = spec["mix"]
    delay = spec["delay"]
    artifact = spec["artifact"]
    color = spec["color"]

    C, K, D = B.shape
    V = len(gain)
    R = color.shape[-1]
    T_s = basis.shape[1]

    Phi = np.einsum("ckd,ki->cid", B, basis)
    Psi = np.zeros((4, V, C, T_s, D + R), dtype=np.float64)
    for b in range(4):
        for v in range(V):
            mixed = gain[v] * np.einsum("ce,eid->cid", mix[b, v], Phi)
            d_bv = int(delay[b, v])
            if d_bv == 0:
                Psi[b, v, :, :, :D] = mixed
            elif 0 < d_bv < T_s:
                Psi[b, v, :, d_bv:, :D] = mixed[:, :T_s - d_bv, :]
            elif -T_s < d_bv < 0:
                sh = -d_bv
                Psi[b, v, :, :T_s - sh, :D] = mixed[:, sh:, :]
            Psi[b, v, :, :, D:] = np.einsum("cir,rq->ciq", artifact[v], color[b])
    return Psi


def whiten_ar1_rows(X, idx, rho, sigma):
    sub = X[idx]
    if len(idx) == 0:
        return sub
    out = np.empty_like(sub, dtype=np.float64)
    inv_sig = 1.0 / sigma
    out[0] = sub[0] * inv_sig
    if len(idx) > 1:
        dt = np.diff(idx)
        a = rho ** dt
        scale = inv_sig / np.sqrt(1.0 - a * a)
        while a.ndim < sub.ndim:
            a = a[..., None]
            scale = scale[..., None]
        out[1:] = (sub[1:] - a * sub[:-1]) * scale
    return out


def compute_view_sufficient_stats(spec, views):
    Psi = build_psi_matrices(spec)
    masks = spec["masks"]
    pattern = spec["pattern"]
    rho = spec["rho"]
    sigma = spec["sigma"]

    P, V, C, _ = views.shape
    M = Psi.shape[-1]

    J_view = np.zeros((4, 4, M, M), dtype=np.float64)
    wpsi_cache = {}
    for pat in range(4):
        for v in range(V):
            for c in range(C):
                idx = np.flatnonzero(masks[pat, v, c])
                if len(idx) == 0:
                    continue
                r_vc = float(rho[v, c])
                s_vc = float(sigma[v, c])
                w_list = []
                for b in range(4):
                    w = whiten_ar1_rows(Psi[b, v, c], idx, r_vc, s_vc)
                    J_view[pat, b] += w.T @ w
                    w_list.append(w)
                wpsi_cache[(pat, v, c)] = (idx, r_vc, s_vc, np.stack(w_list, axis=0))

    eta_view = np.zeros((P, 4, M), dtype=np.float64)
    for p in range(P):
        pat = int(pattern[p])
        for v in range(V):
            for c in range(C):
                entry = wpsi_cache.get((pat, v, c))
                if entry is None:
                    continue
                idx, r_vc, s_vc, w_all = entry
                wy = whiten_ar1_rows(views[p, v, c], idx, r_vc, s_vc)
                eta_view[p] += np.einsum("bmi,m->bi", w_all, wy)
    return J_view, eta_view


def build_transition_tables(spec):
    start = spec["start"]
    duration = spec["duration"]
    jump = spec["jump"]
    relay = spec["relay"]
    flip = spec["flip"]

    pi0 = (
        start[:, :, None, None, None]
        * duration[0, :, :, :, None, None]
        * np.swapaxes(duration[1], 0, 1)[:, :, None, :, None]
        * relay[:, :, None, None, :]
    ).reshape(800)

    T = np.zeros((288, 4, 4, 5, 5, 2), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            for ridx, (ra_e, rb_e) in enumerate(END_PAIRS):
                for e in range(2):
                    row = ((a * 4 + b) * 9 + ridx) * 2 + e
                    if ra_e == 1 and rb_e > 1:
                        rb_new = rb_e - 1
                        for a2 in range(4):
                            pj = jump[0, a, b, a2]
                            if pj > 0:
                                T[row, a2, b, :, rb_new - 1, e] = pj * duration[0, a2, b, :]
                    elif ra_e > 1 and rb_e == 1:
                        ra_new = ra_e - 1
                        for b2 in range(4):
                            pj = jump[1, b, a, b2]
                            if pj > 0:
                                pf = flip[a, b, b2]
                                T[row, a, b2, ra_new - 1, :, e] = pj * duration[1, b2, a, :] * (1.0 - pf)
                                T[row, a, b2, ra_new - 1, :, 1 - e] = pj * duration[1, b2, a, :] * pf
                    else:
                        for a2 in range(4):
                            pja = jump[0, a, b, a2]
                            if pja == 0:
                                continue
                            da = pja * duration[0, a2, b, :]
                            for b2 in range(4):
                                pjb = jump[1, b, a, b2]
                                if pjb == 0:
                                    continue
                                db = pjb * duration[1, b2, a, :]
                                pf = flip[a, b, b2]
                                outer = np.outer(da, db)
                                T[row, a2, b2, :, :, e] = outer * (1.0 - pf)
                                T[row, a2, b2, :, :, 1 - e] = outer * pf
    return pi0, T.reshape(288, 800)


def exact_infer(spec, views, x, t):
    """Exact conditional posterior (m, S, L, H) under the recording model."""
    q = float(Q_TABLE[int(t)])
    P = len(views)
    C, K, D = spec["B"].shape
    R = spec["color"].shape[-1]
    M = D + R
    pattern = spec["pattern"]
    prior = spec["prior"]
    drift = spec["drift"]

    J_view, eta_view = compute_view_sufficient_stats(spec, views)
    F = spec["B"].reshape(C * K, D)
    x_proj = x.reshape(P, C * K) @ F
    tau_x = q / (1.0 - q)
    eta_x = (np.sqrt(q) / (1.0 - q)) * x_proj

    C_a = np.zeros((4, D, D), dtype=np.float64)
    T_a = np.zeros((4, M, M), dtype=np.float64)
    for a in range(4):
        C_a[a] = np.linalg.cholesky(prior[a])
        T_a[a, :D, :D] = C_a[a]
        T_a[a, D:, D:] = np.eye(R)

    signs = np.ones((2, M), dtype=np.float64)
    signs[1, :D] = -1.0

    J_h_pat = np.zeros((4, 4, 4, 2, M, M), dtype=np.float64)
    eye_s = np.zeros((M, M), dtype=np.float64)
    eye_s[:D, :D] = tau_x * np.eye(D)
    for pat in range(4):
        for b in range(4):
            J_base = J_view[pat, b]
            for e in range(2):
                sg = signs[e]
                J_obs = (sg[:, None] * J_base) * sg[None, :] + eye_s
                for a in range(4):
                    J_h_pat[pat, a, b, e] = T_a[a].T @ J_obs @ T_a[a]

    eta_h = np.zeros((P, 4, 4, 2, M), dtype=np.float64)
    for p in range(P):
        for b in range(4):
            ev = eta_view[p, b]
            for e in range(2):
                eta_obs = signs[e] * ev
                eta_obs[:D] += eta_x[p]
                for a in range(4):
                    eta_h[p, a, b, e] = T_a[a].T @ eta_obs

    max_L = min(5, P)
    P_prior = {}
    logdet_prior = {}
    for L in range(1, max_L + 1):
        PP = np.zeros((4, 4, M * L, M * L), dtype=np.float64)
        ld = np.zeros((4, 4), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                PP[a, b, :M, :M] = np.eye(M)
                logdet_Q_sum = 0.0
                for k in range(L - 1):
                    A = drift[a, b, k]
                    Q = np.eye(M) - A @ A.T
                    Q = 0.5 * (Q + Q.T)
                    cQ = cho_factor(Q, lower=True)
                    logdet_Q_sum += 2.0 * np.sum(np.log(np.diag(cQ[0])))
                    Qinv = cho_solve(cQ, np.eye(M))
                    QinvA = Qinv @ A
                    AtQinvA = A.T @ QinvA
                    i0, i1 = k * M, (k + 1) * M
                    j0, j1 = (k + 1) * M, (k + 2) * M
                    PP[a, b, i0:i1, i0:i1] += AtQinvA
                    PP[a, b, i0:i1, j0:j1] -= QinvA.T
                    PP[a, b, j0:j1, i0:i1] -= QinvA
                    PP[a, b, j0:j1, j0:j1] += Qinv
                ld[a, b] = -logdet_Q_sum
        P_prior[L] = PP
        logdet_prior[L] = ld

    logZ_ep, mu_s_ep, S_ep, L_ep = {}, {}, {}, {}
    for L in range(1, max_L + 1):
        n_t0 = P - L + 1
        dim = M * L
        Lam = np.broadcast_to(P_prior[L][None, :, :, None, :, :], (n_t0, 4, 4, 2, dim, dim)).copy()
        rhs = np.empty((n_t0, 4, 4, 2, dim), dtype=np.float64)
        for k in range(L):
            pats = pattern[k:k + n_t0]
            sl = slice(k * M, (k + 1) * M)
            Lam[:, :, :, :, sl, sl] += J_h_pat[pats]
            rhs[:, :, :, :, sl] = eta_h[k:k + n_t0]

        Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
        flat_Lam = Lam.reshape(-1, dim, dim)
        flat_rhs = rhs.reshape(-1, dim, 1)

        L_chol = np.linalg.cholesky(flat_Lam)
        diag_L = np.diagonal(L_chol, axis1=-2, axis2=-1)
        logdet_Lam = 2.0 * np.sum(np.log(diag_L), axis=-1).reshape(n_t0, 4, 4, 2)

        y_sol = np.linalg.solve(L_chol, flat_rhs)
        quad = np.sum(y_sol[..., 0] ** 2, axis=-1).reshape(n_t0, 4, 4, 2)
        logZ_ep[L] = 0.5 * (logdet_prior[L][None, :, :, None] - logdet_Lam + quad)

        eye_bat = np.broadcast_to(np.eye(dim), flat_Lam.shape)
        Linv = np.linalg.solve(L_chol, eye_bat)
        Linv_T = np.swapaxes(Linv, -1, -2)
        mu_H = (Linv_T @ y_sol)[..., 0].reshape(n_t0, 4, 4, 2, L, M)
        Cov_H = (Linv_T @ Linv).reshape(n_t0, 4, 4, 2, L, M, L, M)

        mu_s_ep[L] = np.einsum("aij,tabekj->tabeki", C_a, mu_H[..., :D])
        cov_diag = np.moveaxis(np.diagonal(Cov_H, axis1=4, axis2=6), -1, 4)[..., :D, :D]
        S_ep[L] = np.einsum("aip,tabekpq,ajq->tabekij", C_a, cov_diag, C_a)

        if L > 1:
            L_arr = np.empty((n_t0, 4, 4, 2, L - 1, D, D), dtype=np.float64)
            for k in range(L - 1):
                c_k = Cov_H[:, :, :, :, k, :D, k + 1, :D]
                L_arr[:, :, :, :, k] = np.einsum("aip,tabepq,ajq->tabeij", C_a, c_k, C_a)
            L_ep[L] = L_arr

    pi0, T = build_transition_tables(spec)
    NEG_INF = -np.inf
    log_alpha_start = np.full((P, 800), NEG_INF, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_alpha_start[0] = np.where(pi0 > 0, np.log(pi0), NEG_INF)
    log_alpha_end = np.full((P - 1, 288), NEG_INF, dtype=np.float64)

    for t1 in range(P - 1):
        L_max_here = min(5, t1 + 1)
        terms = np.full((L_max_here, 288), NEG_INF, dtype=np.float64)
        for L in range(1, L_max_here + 1):
            t0 = t1 - L + 1
            ss = END_TO_S[L]
            valid = ss >= 0
            sv = ss[valid]
            terms[L - 1, valid] = log_alpha_start[t0, sv] + logZ_ep[L][t0, S_A[sv], S_B[sv], S_E[sv]]
        m_t = np.max(terms, axis=0)
        finite = np.isfinite(m_t)
        if np.any(finite):
            log_alpha_end[t1, finite] = m_t[finite] + np.log(
                np.sum(np.exp(terms[:, finite] - m_t[None, finite]), axis=0)
            )
        m_row = np.max(log_alpha_end[t1])
        if np.isfinite(m_row):
            nxt = np.exp(log_alpha_end[t1] - m_row) @ T
            with np.errstate(divide="ignore"):
                log_alpha_start[t1 + 1] = np.where(nxt > 0, m_row + np.log(nxt), NEG_INF)

    log_beta_start = np.full((P, 800), NEG_INF, dtype=np.float64)
    log_beta_end = np.full((P - 1, 288), NEG_INF, dtype=np.float64)
    for t0 in range(P - 1, -1, -1):
        if t0 < P - 1:
            m_b = np.max(log_beta_start[t0 + 1])
            if np.isfinite(m_b):
                prev = T @ np.exp(log_beta_start[t0 + 1] - m_b)
                with np.errstate(divide="ignore"):
                    log_beta_end[t0] = np.where(prev > 0, m_b + np.log(prev), NEG_INF)
        rem = P - t0
        term_mask = S_D >= rem
        if np.any(term_mask):
            sv = np.flatnonzero(term_mask)
            log_beta_start[t0, sv] = logZ_ep[rem][t0, S_A[sv], S_B[sv], S_E[sv]]
        for L in range(1, min(6, rem)):
            sv = np.flatnonzero(S_D == L)
            t1 = t0 + L - 1
            log_beta_start[t0, sv] = (
                logZ_ep[L][t0, S_A[sv], S_B[sv], S_E[sv]] + log_beta_end[t1, S_END_IDX[sv]]
            )

    joint0 = log_alpha_start[0] + log_beta_start[0]
    m0 = np.max(joint0)
    logZ_total = m0 + np.log(np.sum(np.exp(joint0 - m0)))
    gamma_ep = np.exp(log_alpha_start + log_beta_start - logZ_total)

    H = np.zeros((P, 5, 5), dtype=np.float64)
    w_ep = {L: np.zeros((P - L + 1, 4, 4, 2), dtype=np.float64) for L in range(1, max_L + 1)}
    for t0 in range(P):
        g = gamma_ep[t0]
        rem = P - t0
        for s in np.flatnonzero(g > 0):
            w = g[s]
            L = min(int(S_D[s]), rem)
            w_ep[L][t0, S_A[s], S_B[s], S_E[s]] += w
            ra0, rb0 = int(S_RA[s]), int(S_RB[s])
            for k in range(L):
                H[t0 + k, ra0 - k - 1, rb0 - k - 1] += w

    m = np.zeros((P, D), dtype=np.float64)
    E_ss = np.zeros((P, D, D), dtype=np.float64)
    E_s_snext = np.zeros((P - 1, D, D), dtype=np.float64)
    for L in range(1, max_L + 1):
        w = w_ep[L]
        mu = mu_s_ep[L]
        S_loc = S_ep[L]
        n_t0 = P - L + 1
        for k in range(L):
            m[k:k + n_t0] += np.einsum("tabe,tabed->td", w, mu[:, :, :, :, k])
            sec = S_loc[:, :, :, :, k] + np.einsum(
                "tabed,tabef->tabedf", mu[:, :, :, :, k], mu[:, :, :, :, k]
            )
            E_ss[k:k + n_t0] += np.einsum("tabe,tabedf->tdf", w, sec)
        if L > 1:
            L_loc = L_ep[L]
            for k in range(L - 1):
                cross = L_loc[:, :, :, :, k] + np.einsum(
                    "tabed,tabef->tabedf", mu[:, :, :, :, k], mu[:, :, :, :, k + 1]
                )
                E_s_snext[k:k + n_t0] += np.einsum("tabe,tabedf->tdf", w, cross)

    for p in range(P - 1):
        m_p = np.max(log_alpha_end[p])
        m_b = np.max(log_beta_start[p + 1])
        if not (np.isfinite(m_p) and np.isfinite(m_b)):
            continue
        F_mean = np.zeros((288, D), dtype=np.float64)
        for L in range(1, min(5, p + 1) + 1):
            t0 = p - L + 1
            ss = END_TO_S[L]
            valid = ss >= 0
            sv = ss[valid]
            w_f = np.exp(log_alpha_start[t0, sv] + logZ_ep[L][t0, S_A[sv], S_B[sv], S_E[sv]] - m_p)
            F_mean[valid] += w_f[:, None] * mu_s_ep[L][t0, S_A[sv], S_B[sv], S_E[sv], L - 1]
        B_mean = np.zeros((800, D), dtype=np.float64)
        rem_next = P - (p + 1)
        w_b = np.exp(log_beta_start[p + 1] - m_b)
        for L in range(1, min(5, rem_next) + 1):
            sv = np.flatnonzero(S_D == L) if L < rem_next else np.flatnonzero(S_D >= rem_next)
            if len(sv) > 0:
                B_mean[sv] = w_b[sv, None] * mu_s_ep[L][p + 1, S_A[sv], S_B[sv], S_E[sv], 0]
        E_s_snext[p] += np.exp(m_p + m_b - logZ_total) * (F_mean.T @ (T @ B_mean))

    S = E_ss - np.einsum("pd,pf->pdf", m, m)
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    L_out = E_s_snext - np.einsum("pd,pf->pdf", m[:-1], m[1:])
    return m, S, L_out, H
