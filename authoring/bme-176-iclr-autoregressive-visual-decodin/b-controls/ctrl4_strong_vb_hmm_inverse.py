import numpy as np


def _hmm_fb(log_emit, init, trans):
    N, R, J = log_emit.shape
    with np.errstate(divide="ignore"):
        log_init = np.log(init)
        log_tr = np.log(trans)
    log_a = np.empty((N, R, J), dtype=np.float64)
    log_a[:, 0, :] = log_init[None, :] + log_emit[:, 0, :]
    for r in range(R - 1):
        tmp = log_a[:, r, :, None] + log_tr[r][None, :, :]
        m = np.max(tmp, axis=1)
        m_safe = np.where(np.isfinite(m), m, 0.0)
        with np.errstate(divide="ignore"):
            lse = m_safe + np.log(np.sum(np.exp(tmp - m_safe[:, None, :]), axis=1))
        log_a[:, r + 1, :] = lse + log_emit[:, r + 1, :]
    log_b = np.zeros((N, R, J), dtype=np.float64)
    for r in range(R - 2, -1, -1):
        tmp = log_tr[r][None, :, :] + (log_emit[:, r + 1, :] + log_b[:, r + 1, :])[:, None, :]
        m = np.max(tmp, axis=2)
        m_safe = np.where(np.isfinite(m), m, 0.0)
        with np.errstate(divide="ignore"):
            log_b[:, r, :] = m_safe + np.log(np.sum(np.exp(tmp - m_safe[:, :, None]), axis=2))
    log_g = log_a + log_b
    mg = np.max(log_g, axis=2, keepdims=True)
    g = np.exp(log_g - mg)
    g /= np.sum(g, axis=2, keepdims=True)
    return g


def infer(p):
    """Control 4 (strong-competent-baseline): exact AR(1) + spatial whitening + Woodbury nuisance +
    6-flash joint deconvolution + exact scatter/live/gain + 20-step Mean-Field VB with exact HMM forward-backward."""
    eeg = p["eeg"]
    live = p["live"]
    isi = int(p["isi"])
    h = p["h"]
    gain = p["gain"]
    nuisance = p["nuisance"]
    cov = p["cov"]
    rho = float(p["rho"])
    scatter = float(p["scatter"])
    initial = p["initial"]
    transition = p["transition"]

    R, N, C, T = eeg.shape
    D = h.shape[0]
    J = initial.shape[0]
    K = nuisance.shape[1]
    alpha = np.sqrt(1.0 - scatter ** 2)
    s2 = scatter ** 2
    a2 = 1.0 - s2
    w0 = np.sqrt(1.0 - rho ** 2)

    def whiten_t(arr):
        out = np.empty_like(arr, dtype=np.float64)
        out[..., 0] = w0 * arr[..., 0]
        out[..., 1:] = arr[..., 1:] - rho * arr[..., :-1]
        return out

    P_rj = np.zeros((R, J, D, D), dtype=np.float64)
    eta_nrj = np.zeros((R, J, N, D), dtype=np.float64)
    logC_nrj = np.zeros((R, J, N), dtype=np.float64)
    xhat_all = np.zeros((R, J, N, D), dtype=np.float64)

    for r in range(R):
        idx = np.flatnonzero(live[r])
        m = len(idx)
        if m == 0:
            continue
        L_r = np.linalg.cholesky(cov[np.ix_(idx, idx)])
        A = np.zeros((J, D, m, T), dtype=np.float64)
        g_h = gain[r, idx][None, :, None] * h[:, idx, :]
        for j in range(J):
            t0 = 40 + j * isi
            A[j, :, :, t0 : t0 + 200] = g_h
        At = whiten_t(A.reshape(J * D, m, T))
        At = np.linalg.solve(L_r, At.transpose(1, 0, 2).reshape(m, -1)).reshape(m, J * D, T).transpose(1, 0, 2).reshape(J * D, m * T)
        Bt = whiten_t(nuisance[r][:, idx, :])
        Bt = np.linalg.solve(L_r, Bt.transpose(1, 0, 2).reshape(m, -1)).reshape(m, K, T).transpose(1, 0, 2).reshape(K, m * T)
        Yt = whiten_t(eeg[r][:, idx, :].astype(np.float64))
        Yt = np.linalg.solve(L_r, Yt.transpose(1, 0, 2).reshape(m, -1)).reshape(m, N, T).transpose(1, 0, 2).reshape(N, m * T)

        LG = np.linalg.cholesky(np.eye(K) + Bt @ Bt.T)
        UA = np.linalg.solve(LG, Bt @ At.T)
        UY = np.linalg.solve(LG, Bt @ Yt.T)
        Q = At @ At.T - UA.T @ UA
        Q = 0.5 * (Q + Q.T)
        b = At @ Yt.T - UA.T @ UY
        Gam = np.linalg.inv(Q + np.eye(J * D))
        xhat = (Gam @ b).T.reshape(N, J, D)

        for j in range(J):
            Sig = Gam[j * D : (j + 1) * D, j * D : (j + 1) * D]
            Sig = 0.5 * (Sig + Sig.T)
            W_inv = a2 * Sig + s2 * np.eye(D)
            _, ld = np.linalg.slogdet(W_inv)
            W = np.linalg.inv(W_inv)
            Pj = a2 * (np.eye(D) - Sig) @ W
            P_rj[r, j] = 0.5 * (Pj + Pj.T)
            xh = xhat[:, j, :]
            xhat_all[r, j] = xh
            eta_nrj[r, j] = alpha * (xh @ W)
            logC_nrj[r, j] = -0.5 * ld - 0.5 * a2 * np.sum((xh @ W) * xh, axis=-1)

    # Smart pairwise initialization followed by 20-iteration Mean-Field VB + exact HMM forward-backward
    sim_emit = np.zeros((N, R, J), dtype=np.float64)
    for r in range(R):
        for r2 in range(R):
            if r == r2:
                continue
            dots = np.einsum("njd,nkd->njk", xhat_all[r].transpose(1, 0, 2), xhat_all[r2].transpose(1, 0, 2))
            sim_emit[:, r, :] += np.max(dots, axis=-1) / (R - 1)
    gamma = _hmm_fb(sim_emit * 0.4, initial, transition)

    eta_t = eta_nrj.transpose(2, 0, 1, 3)
    logC_t = logC_nrj.transpose(2, 0, 1)
    I_D = np.eye(D)

    for _ in range(20):
        Prec = I_D[None, :, :] + np.einsum("nrj,rjde->nde", gamma, P_rj)
        Sig = np.linalg.inv(Prec)
        lin = np.einsum("nrj,nrjd->nd", gamma, eta_t)
        mu = np.einsum("nde,ne->nd", Sig, lin)
        Eee = Sig + mu[:, :, None] * mu[:, None, :]
        log_emit = logC_t + np.einsum("nrjd,nd->nrj", eta_t, mu) - 0.5 * np.einsum("rjde,nde->nrj", P_rj, Eee)
        gamma = _hmm_fb(log_emit, initial, transition)

    M_out = np.zeros((N, J, D), dtype=np.float64)
    for j0 in range(J):
        init_j = np.zeros(J, dtype=np.float64)
        init_j[j0] = 1.0
        gj = gamma.copy()
        gj[:, 0, :] = 0.0
        gj[:, 0, j0] = 1.0
        for _ in range(6):
            Prec = I_D[None, :, :] + np.einsum("nrj,rjde->nde", gj, P_rj)
            Sig = np.linalg.inv(Prec)
            lin = np.einsum("nrj,nrjd->nd", gj, eta_t)
            mu_j = np.einsum("nde,ne->nd", Sig, lin)
            Eee = Sig + mu_j[:, :, None] * mu_j[:, None, :]
            log_emit = logC_t + np.einsum("nrjd,nd->nrj", eta_t, mu_j) - 0.5 * np.einsum("rjde,nde->nrj", P_rj, Eee)
            gj = _hmm_fb(log_emit, init_j, transition)
        M_out[:, j0, :] = np.clip(mu_j, -12.0, 12.0)
    return gamma, M_out
