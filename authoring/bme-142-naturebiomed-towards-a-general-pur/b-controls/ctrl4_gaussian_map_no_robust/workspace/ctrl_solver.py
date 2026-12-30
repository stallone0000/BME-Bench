
import numpy as np
import torch


def _trilin_maps(maps, delta_t):
    K, D, H, W = maps.shape
    gi = np.clip(np.arange(D, dtype=np.float64) + delta_t[0], 0.0, D - 1.0)
    gj = np.clip(np.arange(H, dtype=np.float64) + delta_t[1], 0.0, H - 1.0)
    gz = np.clip(np.arange(W, dtype=np.float64) + delta_t[2], 0.0, W - 1.0)
    i0 = np.floor(gi).astype(np.int64)
    j0 = np.floor(gj).astype(np.int64)
    z0 = np.floor(gz).astype(np.int64)
    i1 = np.minimum(i0 + 1, D - 1)
    j1 = np.minimum(j0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    wi, wj, wz = gi - i0, gj - j0, gz - z0
    m = maps[:, i0, :, :] * (1.0 - wi)[None, :, None, None] + maps[:, i1, :, :] * wi[None, :, None, None]
    m = m[:, :, j0, :] * (1.0 - wj)[None, None, :, None] + m[:, :, j1, :] * wj[None, None, :, None]
    m = m[:, :, :, z0] * (1.0 - wz)[None, None, None, :] + m[:, :, :, z1] * wz[None, None, None, :]
    return m


def _patchify_4d(vol_4d):
    D, H, W, T = vol_4d.shape
    x = vol_4d.reshape(D // 2, 2, H // 2, 2, W // 2, 2, T)
    return np.ascontiguousarray(x.transpose(0, 2, 4, 6, 1, 3, 5).reshape(D // 2, H // 2, W // 2, T, 8))


def solve_control(y_tensor, packet, mode):
    y_obs = y_tensor.numpy()
    D, H, W, T = map(int, packet["shape"])
    V = D * H * W
    maps = packet["maps"]
    K = maps.shape[0]
    M = int(packet["split"])
    te_scale = packet["te"] / 30.0
    sd = packet["sd"]
    inv_var = 1.0 / (sd ** 2)
    tr = float(packet["tr"])

    if mode == "decoupled_static_nodrift":
        delta = np.zeros_like(packet["delta"])
        timing = np.zeros_like(packet["timing"])
        use_drift = False
    else:
        delta = packet["delta"]
        timing = packet["timing"]
        use_drift = True

    coil = packet["coil"].reshape(packet["coil"].shape[0], V)
    drift = packet["drift"]
    J, P = coil.shape[0], drift.shape[0]
    JP = J * P if use_drift else 0

    W_maps = np.empty((T, K, V), dtype=np.float64)
    for t in range(T):
        W_maps[t] = _trilin_maps(maps, delta[t]).reshape(K, V)

    w_next = np.broadcast_to(timing[None, None, :], (D, H, W)).reshape(V)
    w_curr = 1.0 - w_next

    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    n_x = K * T
    n_tot = n_x + 3 * JP
    H_prior = np.zeros((n_tot, n_tot), dtype=np.float64)
    for k in range(K):
        Sigma = (packet["amp"][k] ** 2) * (np.exp(-0.5 * (dt / packet["tau"][k]) ** 2) + 1e-4 * np.eye(T))
        D_k = packet["design"][k]
        P_k = Sigma + D_k @ D_k.T
        sl = slice(k * T, (k + 1) * T)
        H_prior[sl, sl] = np.linalg.inv(P_k)
    if use_drift:
        for i in range(n_x, n_tot):
            H_prior[i, i] = 1.0

    y_flat = y_obs.reshape(3, V, T)
    obs_mask = np.isfinite(y_flat)
    y_zero = np.where(obs_mask, y_flat, 0.0)

    def assemble_and_solve(vox_w):
        H_mat = H_prior.copy()
        rhs = np.zeros(n_tot, dtype=np.float64)
        for t in range(T):
            tn = min(t + 1, T - 1)
            Wm = W_maps[t]
            idx_t = np.arange(K) * T + t
            idx_tn = np.arange(K) * T + tn
            for e in range(3):
                w_ev = vox_w[e, :, t] * inv_var[e]
                if not np.any(w_ev > 0):
                    continue
                y_ev = y_zero[e, :, t]
                a = np.empty(K, dtype=np.float64)
                a[:M] = te_scale[e]
                a[M:] = 1.0
                Ae = a[:, None] * Wm
                if t == tn:
                    Aw = Ae * w_ev[None, :]
                    H_mat[np.ix_(idx_t, idx_t)] += Aw @ Ae.T
                    rhs[idx_t] += Aw @ y_ev
                    if use_drift:
                        g_sl = slice(n_x + e * JP, n_x + (e + 1) * JP)
                        C_kjp = ((Aw @ coil.T)[:, :, None] * drift[None, None, :, t]).reshape(K, JP)
                        H_mat[idx_t, g_sl] += C_kjp
                        H_mat[g_sl, idx_t] += C_kjp.T
                        Cw = coil * w_ev[None, :]
                        D_jj = Cw @ coil.T
                        dd = np.outer(drift[:, t], drift[:, t])
                        H_mat[g_sl, g_sl] += np.einsum("ij,pq->ipjq", D_jj, dd).reshape(JP, JP)
                        rhs[g_sl] += np.outer(Cw @ y_ev, drift[:, t]).reshape(JP)
                else:
                    wc, wn = w_curr, w_next
                    H_mat[np.ix_(idx_t, idx_t)] += (Ae * (w_ev * wc * wc)[None, :]) @ Ae.T
                    H_mat[np.ix_(idx_tn, idx_tn)] += (Ae * (w_ev * wn * wn)[None, :]) @ Ae.T
                    G_cn = (Ae * (w_ev * wc * wn)[None, :]) @ Ae.T
                    H_mat[np.ix_(idx_t, idx_tn)] += G_cn
                    H_mat[np.ix_(idx_tn, idx_t)] += G_cn.T
                    A_c = Ae * (w_ev * wc)[None, :]
                    A_n = Ae * (w_ev * wn)[None, :]
                    rhs[idx_t] += A_c @ y_ev
                    rhs[idx_tn] += A_n @ y_ev
                    if use_drift:
                        g_sl = slice(n_x + e * JP, n_x + (e + 1) * JP)
                        C_c = ((A_c @ coil.T)[:, :, None] * drift[None, None, :, t]).reshape(K, JP)
                        C_n = ((A_n @ coil.T)[:, :, None] * drift[None, None, :, t]).reshape(K, JP)
                        H_mat[idx_t, g_sl] += C_c
                        H_mat[g_sl, idx_t] += C_c.T
                        H_mat[idx_tn, g_sl] += C_n
                        H_mat[g_sl, idx_tn] += C_n.T
                        Cw = coil * w_ev[None, :]
                        D_jj = Cw @ coil.T
                        dd = np.outer(drift[:, t], drift[:, t])
                        H_mat[g_sl, g_sl] += np.einsum("ij,pq->ipjq", D_jj, dd).reshape(JP, JP)
                        rhs[g_sl] += np.outer(Cw @ y_ev, drift[:, t]).reshape(JP)
        theta = np.linalg.solve(H_mat, rhs)
        return theta[:n_x].reshape(K, T), (theta[n_x:].reshape(3, J, P) if use_drift else None)

    def predict_y(X, G_est):
        y_hat = np.zeros((3, V, T), dtype=np.float64)
        for t in range(T):
            tn = min(t + 1, T - 1)
            Wm = W_maps[t]
            sB = w_curr * (X[:M, t] @ Wm[:M]) + w_next * (X[:M, tn] @ Wm[:M])
            sN = w_curr * (X[M:, t] @ Wm[M:]) + w_next * (X[M:, tn] @ Wm[M:])
            for e in range(3):
                y_hat[e, :, t] = sN + te_scale[e] * sB
                if use_drift:
                    y_hat[e, :, t] += (G_est[e] @ drift[:, t]) @ coil
        return y_hat

    w = obs_mask.astype(np.float64)
    X, G_est = assemble_and_solve(w)
    if mode in ("decoupled_static_nodrift", "strong_cauchy_irls"):
        c = 2.385
        for _ in range(12):
            r = (y_zero - predict_y(X, G_est)) / sd[:, None, None]
            w = np.where(obs_mask, 1.0 / (1.0 + (r / c) ** 2), 0.0)
            X, G_est = assemble_and_solve(w)

    pred_B = np.tensordot(maps[:M], X[:M], axes=(0, 0))
    pred_N = np.tensordot(maps[M:], X[M:], axes=(0, 0))
    out = np.stack([_patchify_4d(pred_B), _patchify_4d(pred_N)], axis=0)
    return torch.from_numpy(out)
