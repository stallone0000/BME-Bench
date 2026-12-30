import numpy as np
import torch


def infer(p):
    """Exact Bayes infer (used with standalone-bypass VAREEG.render to prove render anti-bypass)."""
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
            eta_nrj[r, j] = alpha * (xh @ W)
            logC_nrj[r, j] = -0.5 * ld - 0.5 * a2 * np.sum((xh @ W) * xh, axis=-1)

    grid = np.meshgrid(*[np.arange(J)] * R, indexing="ij")
    paths = np.stack([g.ravel() for g in grid], axis=1)
    log_tr = np.zeros(paths.shape[0], dtype=np.float64)
    for r in range(R - 1):
        with np.errstate(divide="ignore"):
            log_tr += np.log(transition[r, paths[:, r], paths[:, r + 1]])
    with np.errstate(divide="ignore"):
        log_init = np.log(initial[paths[:, 0]])

    g3 = np.meshgrid(np.arange(J), np.arange(J), np.arange(J), indexing="ij")
    p3 = np.stack([g.ravel() for g in g3], axis=1)
    P_l = P_rj[0, p3[:, 0]] + P_rj[1, p3[:, 1]] + P_rj[2, p3[:, 2]]
    P_r = P_rj[3, p3[:, 0]] + P_rj[4, p3[:, 1]] + P_rj[5, p3[:, 2]]
    et_l = torch.from_numpy(eta_nrj[0, p3[:, 0]] + eta_nrj[1, p3[:, 1]] + eta_nrj[2, p3[:, 2]])
    et_r = torch.from_numpy(eta_nrj[3, p3[:, 0]] + eta_nrj[4, p3[:, 1]] + eta_nrj[5, p3[:, 2]])
    lc_l = torch.from_numpy(logC_nrj[0, p3[:, 0]] + logC_nrj[1, p3[:, 1]] + logC_nrj[2, p3[:, 2]])
    lc_r = torch.from_numpy(logC_nrj[3, p3[:, 0]] + logC_nrj[4, p3[:, 1]] + logC_nrj[5, p3[:, 2]])

    Lam = np.eye(D)[None, None] + P_l[:, None] + P_r[None, :]
    _, ld = np.linalg.slogdet(Lam)
    Linv = torch.from_numpy(np.linalg.inv(Lam))
    ld_t = torch.from_numpy(ld)

    lu = torch.empty((216, 216, N), dtype=torch.float64)
    for i in range(216):
        et = et_l[i].unsqueeze(0) + et_r
        mu = torch.bmm(et, Linv[i])
        lu[i] = lc_l[i].unsqueeze(0) + lc_r + 0.5 * (et * mu).sum(-1) - 0.5 * ld_t[i].unsqueeze(1)

    lq = (lu + torch.from_numpy((log_init + log_tr).reshape(216, 216)).unsqueeze(2)).reshape(-1, N)
    w = torch.softmax(lq, dim=0).numpy().reshape(J, J, J, J, J, J, N)
    P_out = np.zeros((N, R, J), dtype=np.float64)
    for r in range(R):
        P_out[:, r, :] = np.sum(w, axis=tuple(k for k in range(R) if k != r)).T
    M_out = np.zeros((N, J, D), dtype=np.float64)
    ltr = torch.from_numpy(log_tr.reshape(216, 216))
    for j in range(J):
        i0, i1 = j * 36, (j + 1) * 36
        wj = torch.softmax((lu[i0:i1] + ltr[i0:i1].unsqueeze(2)).reshape(-1, N), dim=0).reshape(36, 216, N)
        acc = torch.zeros((N, D), dtype=torch.float64)
        for ii in range(36):
            idx = i0 + ii
            et = et_l[idx].unsqueeze(0) + et_r
            acc += (wj[ii].unsqueeze(2) * torch.bmm(et, Linv[idx])).sum(0)
        M_out[:, j, :] = np.clip(acc.numpy(), -12.0, 12.0)
    return P_out, M_out
