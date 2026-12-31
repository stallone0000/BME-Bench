# Control 4: strong-competent-baseline
# Full coupled lag-aligned Gauss-Newton trajectory smoother with:
# - exact integer lag search across [-3, 3]
# - robust constant bias initialization
# - joint state + drift + read-noise + jerk sparse linear-Gaussian smoother
# - Huber optical M-estimation
# Missing ONLY the non-Gaussian coupled adversarial mechanisms (jaw-swap Viterbi,
# shared-instant encoder jump changepoints, redescending single-cam bias rejection).
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _clip_bounds(x):
    y = np.asarray(x, dtype=np.float64).copy()
    y[:, 0] = np.clip(y[:, 0], -40.0, 40.0)
    y[:, 1] = np.clip(y[:, 1], -40.0, 40.0)
    y[:, 2] = np.clip(y[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(y[:, 3:6], axis=1, keepdims=True)
    y[:, 3:6] = np.where(rn > 2.5, y[:, 3:6] * (2.5 / np.maximum(rn, 1e-12)), y[:, 3:6])
    y[:, 6] = np.clip(y[:, 6], -1.2, 1.2)
    y[:, 7] = np.clip(y[:, 7], 0.0, 0.8)
    y[:, 8] = np.clip(y[:, 8], 0.0, 0.8)
    return y


def _stereo_jac(q, f, baseline):
    T = q.shape[0]
    uv0 = stereo(q, f, baseline)
    J = np.empty((T, 2, 9, 2, 9), dtype=np.float64)
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5])
    for k in range(9):
        qp = q.copy()
        qp[:, k] += eps[k]
        J[..., k] = (stereo(qp, f, baseline) - uv0) / eps[k]
    return uv0, J


def _detect_lag(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    core = [0, 1, 2, 5, 6, 7, 8]
    best_L, best_cost = 0, np.inf
    scale = max(2.5 * sigma, 1.5)
    for L in range(-3, 4):
        e = _clip_bounds(enc[3 + L : 3 + L + T])
        uv_e = stereo(e, f, baseline)
        cost, cnt = 0.0, 0
        for step in (1, 2, 3):
            if step >= T:
                continue
            duv_obs = pixels[step:, :, core, :] - pixels[:-step, :, core, :]
            duv_enc = uv_e[step:, :, core, :] - uv_e[:-step, :, core, :]
            valid = np.isfinite(duv_obs).all(axis=-1)
            if np.any(valid):
                err2 = np.sum((duv_obs[valid] - duv_enc[valid]) ** 2, axis=-1)
                cost += float(np.sum(np.log1p(err2 / (scale * scale))))
                cnt += int(valid.sum())
        score = cost / max(cnt, 1)
        if score < best_cost:
            best_cost, best_L = score, L
    return best_L


def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    L = _detect_lag(pixels, enc, f, baseline, sigma)
    e_raw = enc[3 + L : 3 + L + T].astype(np.float64, copy=True)
    valid_px = np.isfinite(pixels).all(axis=-1)

    b0 = np.zeros(9, dtype=np.float64)
    if np.any(valid_px):
        for _ in range(5):
            cand = e_raw - b0[None, :]
            cand[:, 2] = np.clip(cand[:, 2], 30.0, 180.0)
            uv, Juv = _stereo_jac(cand, f, baseline)
            res = uv - pixels
            z = np.where(valid_px, np.linalg.norm(res, axis=-1), 0.0) / max(sigma, 0.1)
            w = np.where(valid_px, np.minimum(1.0, 2.0 / np.maximum(z, 1e-9)), 0.0)
            Jm = -Juv[valid_px].reshape(-1, 9)
            rm = res[valid_px].reshape(-1)
            wm = np.repeat(w[valid_px], 2)
            JW = Jm * wm[:, None]
            b0 += np.clip(np.linalg.solve(Jm.T @ JW + 1e-4 * np.eye(9), -(JW.T @ rm)), -5.0, 5.0)

    q = _clip_bounds(e_raw - b0[None, :])
    d = np.tile(b0, (T, 1))
    drift_std = np.array([0.016, 0.016, 0.019, 0.0011, 0.0011, 0.0011, 0.0014, 0.0012, 0.0012], dtype=np.float64)
    read_std = np.array([0.0035, 0.0035, 0.0042, 0.00025, 0.00025, 0.00025, 0.0003, 0.00028, 0.00028], dtype=np.float64)
    jerk_std = np.array([0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018, 0.0028, 0.0032, 0.0032], dtype=np.float64)
    inv_read2 = 1.0 / (read_std ** 2)
    inv_drift2 = 1.0 / (drift_std ** 2)
    inv_jerk2 = 1.0 / (jerk_std ** 2)
    N = 18 * T

    rows, cols, vals = [], [], []
    t_idx = np.arange(T)
    k_idx = np.arange(9)
    q_i = (18 * t_idx[:, None] + k_idx[None, :]).ravel()
    d_i = (18 * t_idx[:, None] + 9 + k_idx[None, :]).ravel()
    w_r = np.broadcast_to(inv_read2[None, :], (T, 9)).ravel()
    rows.extend([q_i, d_i, q_i, d_i])
    cols.extend([q_i, d_i, d_i, q_i])
    vals.extend([w_r, w_r, w_r, w_r])
    if T > 3:
        jc = np.array([1.0, -3.0, 3.0, -1.0])
        tj = np.arange(T - 3)
        w_j = np.broadcast_to(inv_jerk2[None, :], (T - 3, 9)).ravel()
        for i in range(4):
            ri = (18 * (tj[:, None] + i) + k_idx[None, :]).ravel()
            for j in range(4):
                cj = (18 * (tj[:, None] + j) + k_idx[None, :]).ravel()
                rows.append(ri)
                cols.append(cj)
                vals.append((jc[i] * jc[j]) * w_j)
    if T > 1:
        td = np.arange(T - 1)
        d0_i = (18 * td[:, None] + 9 + k_idx[None, :]).ravel()
        d1_i = (18 * (td[:, None] + 1) + 9 + k_idx[None, :]).ravel()
        w_dr_f = np.broadcast_to(inv_drift2[None, :], (T - 1, 9)).ravel()
        rows.extend([d0_i, d1_i, d0_i, d1_i])
        cols.extend([d0_i, d1_i, d1_i, d0_i])
        vals.extend([w_dr_f, w_dr_f, -w_dr_f, -w_dr_f])
    diag_i = np.arange(N)
    rows.append(diag_i)
    cols.append(diag_i)
    vals.append(np.full(N, 1e-4))
    H_base = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsc()

    tt = np.arange(T)
    rr, cc = np.meshgrid(k_idx, k_idx, indexing="ij")
    opt_rows = (18 * tt[:, None, None] + rr[None, :, :]).ravel()
    opt_cols = (18 * tt[:, None, None] + cc[None, :, :]).ravel()
    inv_sig2 = 1.0 / max(sigma * sigma, 1e-4)

    for _ in range(6):
        uv_pred, J_uv = _stereo_jac(q, f, baseline)
        res_uv = uv_pred - pixels
        res_clean = np.where(valid_px[..., None], res_uv, 0.0)
        z = np.linalg.norm(res_clean, axis=-1) / max(sigma, 0.1)
        w_opt = np.where(valid_px, np.minimum(1.0, 2.0 / np.maximum(z, 1e-9)), 0.0)

        g = np.zeros((T, 18), dtype=np.float64)
        gr_enc = (q + d - e_raw) * inv_read2[None, :]
        g[:, :9] += gr_enc
        g[:, 9:] += gr_enc
        if T > 3:
            rk = q[:-3] - 3.0 * q[1:-2] + 3.0 * q[2:-1] - q[3:]
            gr_j = rk * inv_jerk2[None, :]
            g[:-3, :9] += gr_j
            g[1:-2, :9] -= 3.0 * gr_j
            g[2:-1, :9] += 3.0 * gr_j
            g[3:, :9] -= gr_j
        if T > 1:
            gd = (d[1:] - d[:-1]) * inv_drift2[None, :]
            g[:-1, 9:] -= gd
            g[1:, 9:] += gd

        J_flat = J_uv.reshape(T, 36, 9)
        r_flat = res_clean.reshape(T, 36)
        ww = np.repeat(w_opt.reshape(T, 18), 2, axis=1) * inv_sig2
        JW = J_flat * ww[:, :, None]
        H_blocks = np.einsum("tmi,tmj->tij", J_flat, JW)
        g[:, :9] += np.einsum("tmi,tm->ti", JW, r_flat)
        H_opt = coo_matrix((H_blocks.ravel(), (opt_rows, opt_cols)), shape=(N, N)).tocsc()
        delta = spsolve(H_base + H_opt, -g.ravel()).reshape(T, 18)
        q = _clip_bounds(q + delta[:, :9])
        d = d + delta[:, 9:]
    return _clip_bounds(q)
