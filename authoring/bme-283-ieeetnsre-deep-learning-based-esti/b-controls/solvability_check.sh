#!/usr/bin/env bash
# Solvability sanity check (private Role B check): principled biomechanical sync + decomposed S/share reconstruction
python3 - <<'PY'
import pathlib

f = pathlib.Path("/workspace/frames.py")
f_raw = f.read_text()
prefix_f = f_raw[:f_raw.rfind("def synchronize(")]
new_f = prefix_f + '''def synchronize(x, stamps, lab, forces):
    """Cross-sensor biomechanical alignment fused with robust beacon anchors."""
    from scipy import ndimage, signal

    n = len(x)
    idx = np.arange(n, dtype=float)

    def prep(arr):
        m, d = arr.shape
        t = np.arange(m, dtype=float)
        out = arr.astype(float, copy=True)
        for c in range(d):
            ok = np.isfinite(out[:, c])
            if ok.any():
                out[:, c] = np.interp(t, t[ok], out[ok, c])
            else:
                out[:, c] = 0.0
        med = ndimage.median_filter(out, size=(7, 1), mode="nearest")
        mad = np.maximum(1.4826 * np.median(np.abs(out - med), axis=0, keepdims=True), 1e-3)
        out = np.where(np.abs(out - med) > 4.0 * mad, med, out)
        if m > 24:
            b, a = signal.butter(3, [0.4 / 50.0, 5.5 / 50.0], btype="band")
            pad = min(3 * max(len(a), len(b)), m - 1)
            out = signal.filtfilt(b, a, out, axis=0, padlen=pad)
        return out

    if n < 320:
        out = np.zeros((n, 2), dtype=float)
        for j in range(2):
            ok = np.isfinite(stamps[:, j])
            if ok.sum() >= 2:
                off = np.interp(idx, idx[ok], stamps[ok, j] - idx[ok])
            elif ok.sum() == 1:
                off = np.full(n, float(stamps[ok, j][0] - idx[ok][0]))
            else:
                off = np.zeros(n)
            t_est = idx + np.clip(off, -24.5, 24.5)
            dt = np.clip(np.diff(t_est), 0.76, 1.24)
            t_est = np.concatenate([[t_est[0]], t_est[0] + np.cumsum(dt)])
            out[:, j] = np.clip(t_est, idx - 24.9, idx + 24.9)
        return out

    lb = prep(lab[:, 0, :])
    fb = prep(x[:, 0, :])
    win = 260
    centers = np.arange(win // 2, n - win // 2 + 1, 80)
    lags = np.arange(-24, 25)
    out = np.zeros((n, 2), dtype=float)

    def flg(a):
        return np.hstack([a, np.roll(a, -3, 0), np.roll(a, 3, 0)])

    def basis(u):
        return np.column_stack([
            np.ones_like(u), u, u**2, u**3,
            np.sin(np.pi * u), np.cos(np.pi * u),
            np.sin(2.0 * np.pi * u), np.cos(2.0 * np.pi * u),
            np.sin(3.0 * np.pi * u), np.cos(3.0 * np.pi * u),
        ])

    u_full = (idx / max(n - 1, 1)) * 2.0 - 1.0
    Bf = basis(u_full)
    reg = np.diag([1e-6, 1e-4, 1e-3, 5e-3, 5e-3, 5e-3, 2e-2, 2e-2, 5e-2, 5e-2])

    for j in range(2):
        lf = prep(lab[:, j + 1, :])
        ff = prep(x[:, j + 1, :])
        Xl = flg(lf)[5:-5]
        Yl = lb[5:-5]
        mu = Xl.mean(0)
        sd = np.maximum(Xl.std(0), 1e-6)
        Xl = (Xl - mu) / sd
        W = np.linalg.solve(Xl.T @ Xl + 25.0 * np.eye(Xl.shape[1]), Xl.T @ Yl)
        pred_b = ((flg(ff) - mu) / sd) @ W
        bsd = np.maximum(Yl.std(0), 1e-6)
        pred_bn = pred_b / bsd
        fb_n = fb / bsd

        est_c, est_d = [], []
        for c in centers:
            s0, s1 = c - win // 2, c + win // 2
            if np.mean(np.isfinite(x[s0:s1, j + 1, 0])) < 0.5:
                continue
            errs = []
            for d in lags:
                i0 = max(s0, -d)
                i1 = min(s1, n - d)
                diff = pred_bn[i0:i1] - fb_n[i0 + d : i1 + d]
                errs.append(float(np.mean(diff * diff)))
            errs = np.array(errs)
            bi = int(np.argmin(errs))
            if 0 < bi < len(lags) - 1:
                y0, y1, y2 = errs[bi - 1], errs[bi], errs[bi + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                d_sub = float(lags[bi]) + float(np.clip(delta, -0.5, 0.5))
            else:
                d_sub = float(lags[bi])
            est_c.append(float(c))
            est_d.append(d_sub)

        est_c = np.array(est_c, dtype=float)
        est_d = np.array(est_d, dtype=float)
        ok_b = np.isfinite(stamps[:, j])
        b_idx = idx[ok_b]
        b_off = stamps[ok_b, j] - b_idx

        if len(est_c) >= 3:
            bio_at_b = np.interp(b_idx, est_c, est_d)
            good_b = np.abs(b_off - bio_at_b) < 2.2
            all_t = np.concatenate([est_c, b_idx[good_b]])
            all_y = np.concatenate([est_d, b_off[good_b]])
            all_w = np.concatenate([np.full(len(est_c), 0.7), np.full(int(good_b.sum()), 1.6)])
        else:
            all_t = b_idx
            all_y = b_off
            all_w = np.ones(len(b_idx))

        u_all = (all_t / max(n - 1, 1)) * 2.0 - 1.0
        Ba = basis(u_all)
        coef = np.linalg.solve((Ba * all_w[:, None]).T @ Ba + reg, (Ba * all_w[:, None]).T @ all_y)
        off = np.clip(Bf @ coef, -24.5, 24.5)
        t_est = idx + off
        dt = np.clip(np.diff(t_est), 0.76, 1.24)
        t_est = np.concatenate([[t_est[0]], t_est[0] + np.cumsum(dt)])
        out[:, j] = np.clip(t_est, idx - 24.9, idx + 24.9)
    return out
'''
f.write_text(new_f)

g = pathlib.Path("/workspace/gait.py")
g_raw = g.read_text()
prefix_g = g_raw[:g_raw.rfind("def reconstruct(")]
new_g = prefix_g + '''def reconstruct(aligned, prior, lab, forces, lab_prior):
    """Decomposed participant-calibrated total force + bilateral share reconstruction."""
    from scipy import ndimage, signal

    def clean_imu(arr, cutoff=8.0):
        n = len(arr)
        f = arr.reshape(n, 18).astype(float, copy=True)
        med = ndimage.median_filter(f, size=(5, 1), mode="nearest")
        mad = np.maximum(1.4826 * np.median(np.abs(f - med), axis=0, keepdims=True), 1e-3)
        f = np.where(np.abs(f - med) > 4.0 * mad, med, f)
        if n > 24:
            b, a = signal.butter(4, cutoff / 50.0)
            pad = min(3 * max(len(a), len(b)), n - 1)
            f = signal.filtfilt(b, a, f, axis=0, padlen=pad)
        return f

    def lag_matrix(base, lags):
        n = len(base)
        cols = [np.ones((n, 1))]
        for lag in lags:
            if lag < 0:
                c = np.vstack([np.repeat(base[:1], -lag, 0), base[: n + lag]])
            elif lag > 0:
                c = np.vstack([base[lag:], np.repeat(base[-1:], lag, 0)])
            else:
                c = base
            cols.append(c)
        return np.hstack(cols)

    def fit_ridge(Xl, Yl, Xf, alpha):
        mu = Xl.mean(0)
        sd = Xl.std(0)
        sd[sd < 1e-6] = 1.0
        mu[0] = 0.0
        sd[0] = 1.0
        A = (Xl - mu) / sd
        B = (Xf - mu) / sd
        reg = alpha * np.eye(A.shape[1])
        reg[0, 0] = 1e-6
        W = np.linalg.solve(A.T @ A + reg, A.T @ Yl)
        return B @ W

    f_lab = clean_imu(lab, cutoff=8.0)
    f_fld = clean_imu(aligned, cutoff=8.0)

    # 1. Total force S(Y) from vertical/pelvic accelerometers (back 0,1,2 + foot az 8,14) with broader bandwidth
    f_lab_s = clean_imu(lab, cutoff=10.5)
    f_fld_s = clean_imu(aligned, cutoff=10.5)
    acc_cols = [0, 1, 2, 8, 14]
    S_lab = forces.sum(axis=1)
    Xs_l = lag_matrix(f_lab_s[:, acc_cols], [-4, -2, -1, 0, 1, 2, 4])
    Xs_f = lag_matrix(f_fld_s[:, acc_cols], [-4, -2, -1, 0, 1, 2, 4])
    S_hat = fit_ridge(Xs_l, S_lab, Xs_f, alpha=3.0)
    S_hat = np.clip(S_hat, 0.46, 1.64)

    # 2. Bilateral share L/S from full cleaned IMU + prior
    p_lab = lab_prior.astype(float, copy=True)
    p_fld = prior.astype(float, copy=True)
    if len(p_fld) > 24:
        b, a = signal.butter(4, 8.0 / 50.0)
        p_lab = signal.filtfilt(b, a, p_lab, axis=0, padlen=min(3 * max(len(a), len(b)), len(p_lab) - 1))
        p_fld = signal.filtfilt(b, a, p_fld, axis=0, padlen=min(3 * max(len(a), len(b)), len(p_fld) - 1))
    sh_lab = forces[:, 0] / np.maximum(S_lab, 1e-6)
    base_l = np.hstack([f_lab, p_lab])
    base_f = np.hstack([f_fld, p_fld])
    Xq_l = lag_matrix(base_l, [-5, -3, -1, 0, 1, 3, 5])
    Xq_f = lag_matrix(base_f, [-5, -3, -1, 0, 1, 3, 5])
    sh_hat = fit_ridge(Xq_l, sh_lab, Xq_f, alpha=8.0)
    sh_hat = np.clip(sh_hat, 0.0, 1.0)

    P = np.column_stack([S_hat * sh_hat, S_hat * (1.0 - sh_hat)])
    P = np.maximum(P, 0.0)
    s = P.sum(axis=1)
    lo = s < 0.46
    if np.any(lo):
        P[lo] += ((0.46 - s[lo]) / 2.0)[:, None]
    hi = s > 1.64
    if np.any(hi):
        P[hi] *= (1.64 / s[hi])[:, None]
    return P - prior
'''
g.write_text(new_g)
PY
