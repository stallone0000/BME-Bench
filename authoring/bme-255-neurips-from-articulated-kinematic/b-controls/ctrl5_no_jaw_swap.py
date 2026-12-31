# Independent blind MAP reference solver (for Role B achievability verification only)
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
    core_mask = np.zeros(9, dtype=bool)
    core_mask[[0, 1, 2, 5, 6, 7, 8]] = True

    b0 = np.zeros(9, dtype=np.float64)
    m_core = valid_px & core_mask[None, None, :]
    if np.any(m_core):
        for _ in range(6):
            cand = e_raw - b0[None, :]
            cand[:, 2] = np.clip(cand[:, 2], 30.0, 180.0)
            uv, Juv = _stereo_jac(cand, f, baseline)
            res = uv - pixels
            z = np.where(m_core, np.linalg.norm(res, axis=-1), 0.0) / max(sigma, 0.1)
            w = np.where(m_core, 1.0 / (1.0 + (z / 3.0) ** 2), 0.0)
            Jm = -Juv[m_core].reshape(-1, 9)
            rm = res[m_core].reshape(-1)
            wm = np.repeat(w[m_core], 2)
            JW = Jm * wm[:, None]
            db = np.linalg.solve(Jm.T @ JW + 1e-4 * np.eye(9), -(JW.T @ rm))
            b0 += np.clip(db, [-5, -5, -5, -0.3, -0.3, -0.3, -0.3, -0.3, -0.3], [5, 5, 5, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3])

    q = _clip_bounds(e_raw - b0[None, :])
    d = np.tile(b0, (T, 1))
    drift_std = np.array([0.015, 0.015, 0.018, 0.0010, 0.0010, 0.0010, 0.0013, 0.0011, 0.0011], dtype=np.float64)
    read_std = np.array([0.0032, 0.0032, 0.0038, 0.00022, 0.00022, 0.00022, 0.00028, 0.00025, 0.00025], dtype=np.float64)
    jerk_std = np.array([0.030, 0.030, 0.030, 0.0017, 0.0017, 0.0017, 0.0026, 0.0030, 0.0030], dtype=np.float64)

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
    H_const = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsc()

    if T > 1:
        td = np.arange(T - 1)
        d0_i = (18 * td[:, None] + 9 + k_idx[None, :]).ravel()
        d1_i = (18 * (td[:, None] + 1) + 9 + k_idx[None, :]).ravel()
        drift_rows = np.concatenate([d0_i, d1_i, d0_i, d1_i])
        drift_cols = np.concatenate([d0_i, d1_i, d1_i, d0_i])

    tt = np.arange(T)
    rr, cc = np.meshgrid(k_idx, k_idx, indexing="ij")
    opt_rows = (18 * tt[:, None, None] + rr[None, :, :]).ravel()
    opt_cols = (18 * tt[:, None, None] + cc[None, :, :]).ravel()
    diag_i = np.arange(N)

    px_work = pixels.copy()
    swapped = np.zeros(T, dtype=bool)
    w_jump = np.ones(max(T - 1, 0), dtype=np.float64)
    inv_sig2 = 1.0 / max(sigma * sigma, 1e-4)

    for outer in range(7):
        uv_pred, J_uv = _stereo_jac(q, f, baseline)
        if False and outer >= 1 and T >= 2:
            s_jaw = max(2.0 * sigma, 1.5)
            p3, p4 = pixels[:, :, 3, :], pixels[:, :, 4, :]
            u3, u4 = uv_pred[:, :, 3, :], uv_pred[:, :, 4, :]
            v3, v4 = np.isfinite(p3).all(axis=-1), np.isfinite(p4).all(axis=-1)
            c_norm = (
                np.sum(np.where(v3, np.log1p(np.sum((p3 - u3) ** 2, axis=-1) / (s_jaw ** 2)), 0.0), axis=1)
                + np.sum(np.where(v4, np.log1p(np.sum((p4 - u4) ** 2, axis=-1) / (s_jaw ** 2)), 0.0), axis=1)
            )
            c_swap = (
                np.sum(np.where(v4, np.log1p(np.sum((p4 - u3) ** 2, axis=-1) / (s_jaw ** 2)), 0.0), axis=1)
                + np.sum(np.where(v3, np.log1p(np.sum((p3 - u4) ** 2, axis=-1) / (s_jaw ** 2)), 0.0), axis=1)
            )
            pen = 6.0
            dp = np.zeros((T, 2), dtype=np.float64)
            bt = np.zeros((T, 2), dtype=np.int32)
            dp[0, 0] = c_norm[0]
            dp[0, 1] = c_swap[0] + pen * 0.5
            for t in range(1, T):
                for st, em in ((0, c_norm[t]), (1, c_swap[t])):
                    stay = dp[t - 1, st]
                    chg = dp[t - 1, 1 - st] + pen
                    if stay <= chg:
                        dp[t, st] = stay + em
                        bt[t, st] = st
                    else:
                        dp[t, st] = chg + em
                        bt[t, st] = 1 - st
            st = int(np.argmin(dp[T - 1]))
            swapped[T - 1] = (st == 1)
            for t in range(T - 2, -1, -1):
                st = bt[t + 1, st]
                swapped[t] = (st == 1)
            px_work = pixels.copy()
            if np.any(swapped):
                px_work[swapped, :, 3, :] = pixels[swapped, :, 4, :]
                px_work[swapped, :, 4, :] = pixels[swapped, :, 3, :]

        res_uv = uv_pred - px_work
        valid = np.isfinite(px_work).all(axis=-1)
        res_clean = np.where(valid[..., None], res_uv, 0.0)
        z = np.linalg.norm(res_clean, axis=-1) / max(sigma, 0.1)
        k_hub = 4.0 if outer < 2 else 2.6
        if outer < 2:
            w_opt = np.where(valid, 1.0 / (1.0 + (z / k_hub) ** 2), 0.0)
        else:
            w_opt = np.where(valid, 1.0 / (1.0 + (z / k_hub) ** 2) ** 2, 0.0)
            w_opt = np.where(z > 5.5, 0.0, w_opt)

        if outer >= 1 and T > 1:
            dd = np.diff(d, axis=0)
            chi2_t = np.sum((dd / drift_std[None, :]) ** 2, axis=1)
            w_jump = np.where(chi2_t > 36.0, 9.0 / (chi2_t + 1e-6), 1.0)
            w_jump = np.where(chi2_t > 120.0, 1e-4, w_jump)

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
            w_dr = w_jump[:, None] * inv_drift2[None, :]
            gd = (d[1:] - d[:-1]) * w_dr
            g[:-1, 9:] -= gd
            g[1:, 9:] += gd
            w_dr_f = w_dr.ravel()
            H_drift = coo_matrix(
                (np.concatenate([w_dr_f, w_dr_f, -w_dr_f, -w_dr_f]), (drift_rows, drift_cols)),
                shape=(N, N),
            ).tocsc()
        else:
            H_drift = 0

        J_flat = J_uv.reshape(T, 36, 9)
        r_flat = res_clean.reshape(T, 36)
        ww = np.repeat(w_opt.reshape(T, 18), 2, axis=1) * inv_sig2
        JW = J_flat * ww[:, :, None]
        H_blocks = np.einsum("tmi,tmj->tij", J_flat, JW)
        g[:, :9] += np.einsum("tmi,tm->ti", JW, r_flat)
        H_opt = coo_matrix((H_blocks.ravel(), (opt_rows, opt_cols)), shape=(N, N)).tocsc()

        damp = 1e-4 if outer < 4 else 1e-6
        H_damp = coo_matrix((np.full(N, damp), (diag_i, diag_i)), shape=(N, N)).tocsc()
        delta = spsolve(H_const + H_drift + H_opt + H_damp, -g.ravel()).reshape(T, 18)
        dq, dd_u = delta[:, :9], delta[:, 9:]
        sc = 1.0
        mp = float(np.max(np.abs(dq[:, :3])))
        ma = float(np.max(np.abs(dq[:, 3:])))
        if mp > 10.0:
            sc = min(sc, 10.0 / mp)
        if ma > 0.5:
            sc = min(sc, 0.5 / ma)
        q = _clip_bounds(q + sc * dq)
        d = d + sc * dd_u
    return _clip_bounds(q)
