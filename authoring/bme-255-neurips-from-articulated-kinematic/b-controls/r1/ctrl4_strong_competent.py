"""Control 4: Fast, vectorized, strong competent classical joint MAP baseline.

A genuinely strong, clean, bug-free classical tracker that:
- Batch-fits per-frame 9-DOF optical poses via vectorized robust Huber Gauss-Newton
  (resolving per-camera 3<->4 jaw swaps against the kinematic model),
- Searches separate integer lags Lw, Ld in [-3, 3],
- Estimates 3x3 distal coupling matrix M via Huber IRLS regression,
- Detects & removes encoder jumps independently per channel via MAD on local innovations,
- Solves a full-clip coupled Gauss-Newton + sparse MAP smoother fusing Huber-weighted stereo
  observations with the de-jumped, de-coupled encoder increments and 3rd-order smoothness.

What it omits (typical of a strong classical solver without full multi-mechanism coupling):
- Relies on Huber downweighting rather than explicit per-camera unmarked queue-delay burst
  recovery d(t, c) in {1, 2, 3},
- Detects encoder jumps independently per channel rather than jointly across shared row
  boundaries across wrist and distal buses.
"""
from pathlib import Path

EXT = r'''
from scipy.sparse import coo_matrix, bmat, diags
from scipy.sparse.linalg import spsolve

def _c4_clip(x):
    x = np.asarray(x, dtype=np.float64).copy()
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.499999 / np.maximum(rn, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x

def _c4_stereo_and_jac(q, f, b):
    uv0 = stereo(q, f, b)
    eps = 1e-5
    T = q.shape[0]
    J = np.empty((T, 2, 9, 2, 9), dtype=np.float64)
    for k in range(9):
        qp = q.copy()
        qp[:, k] += eps
        J[..., k] = (stereo(qp, f, b) - uv0) / eps
    return uv0, J

def _c4_dejump_channel(y, thresh_sigma=6.0, min_jump=0.25):
    d1 = np.diff(y)
    if len(d1) < 6:
        return y.copy()
    d2 = np.diff(d1)
    med = np.median(d2)
    mad = np.median(np.abs(d2 - med)) * 1.4826 + 1e-6
    out = y.copy()
    for i in range(1, len(d1) - 1):
        pred = 0.5 * (d1[i - 1] + d1[i + 1])
        innov = d1[i] - pred
        if abs(innov) > max(min_jump, thresh_sigma * mad):
            out[i + 1:] -= innov
    return out

def _c4_unswap_pixels(pixels, q_ref, f, b, sigma):
    pred = stereo(q_ref, f, b)
    out = pixels.copy()
    cap = (6.0 * sigma) ** 2
    for c in range(2):
        p3 = pixels[:, c, 3, :]
        p4 = pixels[:, c, 4, :]
        q3 = pred[:, c, 3, :]
        q4 = pred[:, c, 4, :]
        v3 = np.isfinite(p3[:, 0]) & np.isfinite(p3[:, 1])
        v4 = np.isfinite(p4[:, 0]) & np.isfinite(p4[:, 1])
        d33 = np.where(v3, np.minimum(np.sum((p3 - q3) ** 2, axis=1), cap), 0.0)
        d34 = np.where(v3, np.minimum(np.sum((p3 - q4) ** 2, axis=1), cap), 0.0)
        d44 = np.where(v4, np.minimum(np.sum((p4 - q4) ** 2, axis=1), cap), 0.0)
        d43 = np.where(v4, np.minimum(np.sum((p4 - q3) ** 2, axis=1), cap), 0.0)
        swap = (v3 | v4) & ((d34 + d43 + 1.5 * sigma * sigma) < (d33 + d44))
        out[swap, c, 3, :] = p4[swap]
        out[swap, c, 4, :] = p3[swap]
    return out

def _c4_batch_optical_fit(pixels, q_seed, f, b, sigma, n_iter=6):
    """Vectorized per-frame Huber Gauss-Newton across all T frames at once."""
    T = pixels.shape[0]
    q = _c4_clip(q_seed)
    reg = np.diag([1e-3]*3 + [1e-1]*6)
    inv_s2 = 1.0 / (sigma * sigma)
    for it in range(n_iter):
        pix_u = _c4_unswap_pixels(pixels, q, f, b, sigma) if it >= 1 else pixels
        uv0, J_st = _c4_stereo_and_jac(q, f, b)
        vis = np.isfinite(pix_u[:, :, :, 0]) & np.isfinite(pix_u[:, :, :, 1])
        res = np.where(vis[..., None], pix_u - uv0, 0.0).reshape(T, 36)
        J = np.where(vis[..., None, None], J_st, 0.0).reshape(T, 36, 9)
        ar = np.abs(res)
        hd = 3.0 * sigma if it > 1 else 6.0 * sigma
        w = np.where(ar <= hd, 1.0, hd / np.maximum(ar, 1e-9)) * inv_s2
        w *= np.repeat(vis.reshape(T, 18), 2, axis=1)
        # Batched H = J^T W J + reg, g = J^T (w * r)
        JW = J * w[:, :, None]
        H = np.einsum("tki,tkj->tij", JW, J) + reg[None, :, :]
        g = np.einsum("tki,tk->ti", JW, res)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        # Only update frames with >= 4 visible marker observations
        has_obs = np.sum(vis, axis=(1, 2)) >= 4
        q[has_obs] = _c4_clip(q[has_obs] + step[has_obs])
    return q

def _c4_build_static_prior(T, read_std, drift_std, jerk_std):
    """Build constant sparse matrices for encoder read, drift RW, and 3rd-order smoothness."""
    inv_r2 = 1.0 / (read_std ** 2)
    inv_d2 = 1.0 / (drift_std ** 2)
    inv_j2 = 1.0 / (jerk_std ** 2)

    # Diagonal read weights: (T*9,)
    w_r = np.tile(inv_r2, T)
    H_rr = diags(w_r, format="csc")

    # Drift RW on b: sum_{t=1}^{T-1} inv_d2 * (b_t - b_{t-1})^2 + prior on b_0
    rows, cols, vals = [], [], []
    # Prior on b_0
    for k in range(9):
        rows.append(k); cols.append(k); vals.append(1.0 / (25.0 if k < 3 else 0.25))
    if T > 1:
        t_idx = np.arange(1, T)
        for k in range(9):
            w = inv_d2[k]
            i1 = (t_idx - 1) * 9 + k
            i2 = t_idx * 9 + k
            rows.extend([i1, i2, i1, i2])
            cols.extend([i1, i2, i2, i1])
            vals.extend([np.full(T - 1, w), np.full(T - 1, w), np.full(T - 1, -w), np.full(T - 1, -w)])
    # Flatten arrays
    r_arr = np.concatenate([np.atleast_1d(x) for x in rows])
    c_arr = np.concatenate([np.atleast_1d(x) for x in cols])
    v_arr = np.concatenate([np.atleast_1d(x) for x in vals])
    H_bb_rw = coo_matrix((v_arr, (r_arr, c_arr)), shape=(T * 9, T * 9)).tocsc()

    # 3rd-order difference operator D3 on x: shape ((T-3)*9, T*9)
    if T >= 4:
        c3 = np.array([-1.0, 3.0, -3.0, 1.0])
        t_idx = np.arange(T - 3)
        dr, dc, dv = [], [], []
        for m in range(4):
            for k in range(9):
                rr = t_idx * 9 + k
                cc = (t_idx + m) * 9 + k
                dr.append(rr)
                dc.append(cc)
                dv.append(np.full(T - 3, c3[m] * np.sqrt(inv_j2[k])))
        D3 = coo_matrix(
            (np.concatenate(dv), (np.concatenate(dr), np.concatenate(dc))),
            shape=((T - 3) * 9, T * 9),
        ).tocsc()
        H_jerk = (D3.T @ D3).tocsc()
    else:
        D3 = None
        H_jerk = diags(np.zeros(T * 9), format="csc")

    return H_rr, H_bb_rw, D3, H_jerk, w_r

def _c4_solve_map(q_init, pix, enc_w, enc_d, f, b, sigma, M_est, n_iter=5):
    T = q_init.shape[0]
    q = _c4_clip(q_init)
    A_inv = np.linalg.inv(np.eye(3) + M_est)
    enc_all = np.empty((T, 9), dtype=np.float64)
    enc_all[:, :6] = enc_w
    enc_all[:, 6:9] = (enc_d - enc_d[0:1, :]) @ A_inv.T + enc_d[0:1, :]

    drift_std = np.array([0.022]*3 + [0.0011]*6)
    read_std = np.array([0.006]*3 + [0.00035]*6)
    jerk_std = np.array([0.015]*3 + [0.0010]*6)
    H_rr, H_bb_rw, D3, H_jerk, w_r = _c4_build_static_prior(T, read_std, drift_std, jerk_std)
    H_bb = (H_rr + H_bb_rw).tocsc()
    damp = diags(np.full(T * 9, 1e-4), format="csc")

    # Precompute block-diagonal row/col indices for optical H_opt (T blocks of 9x9)
    bi, bj = np.meshgrid(np.arange(9), np.arange(9), indexing="ij")
    base = np.arange(T)[:, None, None] * 9
    opt_rows = (base + bi[None, :, :]).ravel()
    opt_cols = (base + bj[None, :, :]).ravel()

    inv_s2 = 1.0 / (sigma * sigma)
    for it in range(n_iter):
        pix_u = _c4_unswap_pixels(pix, q, f, b, sigma)
        uv0, J_st = _c4_stereo_and_jac(q, f, b)
        vis = np.isfinite(pix_u[:, :, :, 0]) & np.isfinite(pix_u[:, :, :, 1])
        res = np.where(vis[..., None], pix_u - uv0, 0.0).reshape(T, 36)
        J = np.where(vis[..., None, None], J_st, 0.0).reshape(T, 36, 9)
        ar = np.abs(res)
        hd = 2.5 * sigma if it > 0 else 4.0 * sigma
        w = np.where(ar <= hd, 1.0, hd / np.maximum(ar, 1e-9)) * inv_s2
        w = np.where(ar > 10.0 * sigma, w * 0.05, w)
        w *= np.repeat(vis.reshape(T, 18), 2, axis=1)

        JW = J * w[:, :, None]
        H_blocks = np.einsum("tki,tkj->tij", JW, J)
        g_opt = np.einsum("tki,tk->ti", JW, res).ravel()

        H_opt = coo_matrix((H_blocks.ravel(), (opt_rows, opt_cols)), shape=(T * 9, T * 9)).tocsc()
        H_xx = H_opt + H_rr + H_jerk + damp
        H = bmat([[H_xx, H_rr], [H_rr, H_bb]], format="csc")

        diff_enc = (enc_all - q).ravel()
        g_enc = w_r * diff_enc
        g_jerk = -(H_jerk @ q.ravel()) if D3 is not None else 0.0
        g = np.concatenate([g_opt + g_enc + g_jerk, g_enc])

        sol = spsolve(H, g)
        dq = sol[:T * 9].reshape(T, 9)
        q = _c4_clip(q + dq)
        if np.max(np.abs(dq)) < 1e-4:
            break
    return q

def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    enc = np.asarray(enc, dtype=np.float64)
    # 1. Per-channel independent jump removal
    enc_clean = np.empty_like(enc)
    for k in range(9):
        min_j = 0.30 if k < 3 else 0.015
        enc_clean[:, k] = _c4_dejump_channel(enc[:, k], thresh_sigma=6.0, min_jump=min_j)

    # 2. Fast triangulated wrist seed + batch optical pose fit
    uL, vL = pixels[:, 0, :, 0], pixels[:, 0, :, 1]
    uR = pixels[:, 1, :, 0]
    disp = uL - uR
    valid = np.isfinite(disp) & (disp > 10.0) & (disp < 220.0) & np.isfinite(vL)
    Z = np.where(valid, f * baseline / np.where(valid, disp, 1.0), np.nan)
    X = np.where(valid, (uL - 320.0) * Z / f, np.nan)
    Y = np.where(valid, (vL - 240.0) * Z / f, np.nan)

    q_seed = _c4_clip(enc_clean[3:3+T])
    vis1 = np.isfinite(Z[:, 1]) & (Z[:, 1] >= 50.0) & (Z[:, 1] <= 125.0)
    if np.any(vis1):
        ts = np.arange(T, dtype=np.float64)
        q_seed[:, 0] = np.interp(ts, ts[vis1], np.clip(X[vis1, 1], -39.0, 39.0))
        q_seed[:, 1] = np.interp(ts, ts[vis1], np.clip(Y[vis1, 1], -39.0, 39.0))
        q_seed[:, 2] = np.interp(ts, ts[vis1], np.clip(Z[vis1, 1], 51.0, 124.0))

    q_opt = _c4_batch_optical_fit(pixels, q_seed, f, baseline, sigma, n_iter=6)
    good = np.sum(np.isfinite(pixels[:, :, :, 0]), axis=(1, 2)) >= 8
    if np.count_nonzero(good) < 4:
        return _c4_clip(enc_clean[3:3+T])

    ts = np.arange(T, dtype=np.float64)
    q_interp = np.empty((T, 9), dtype=np.float64)
    for k in range(9):
        q_interp[:, k] = np.interp(ts, ts[good], q_opt[good, k])

    # 3. Search wrist lag Lw in [-3, 3]
    best_lw, best_w_err = 0, np.inf
    for lw in range(-3, 4):
        s = 3 + lw
        ew = enc_clean[s:s+T, :6]
        err = 0.0
        for k in range(6):
            r = q_opt[good, k] - ew[good, k]
            med = np.median(r)
            scale = 1.0 if k < 3 else 0.03
            err += float(np.median(np.abs(r - med))) / scale
        if err < best_w_err:
            best_w_err = err
            best_lw = lw

    # 4. Search distal lag Ld in [-3, 3] and fit 3x3 coupling M via Huber IRLS
    best_ld, best_d_err, best_M = 0, np.inf, np.zeros((3, 3))
    for ld in range(-3, 4):
        s = 3 + ld
        ed = enc_clean[s:s+T, 6:9]
        if np.count_nonzero(good) >= 12:
            U = q_opt[good, 6:9]
            E = ed[good]
            U0 = U - U[0:1]
            Xmat = np.hstack([U0, np.ones((len(U), 1))])
            Ymat = E - U
            w = np.ones(len(U))
            for _ in range(4):
                W = w[:, None]
                coef = np.linalg.lstsq(Xmat * W, Ymat * W, rcond=None)[0]
                res = Ymat - Xmat @ coef
                nr = np.linalg.norm(res, axis=1)
                w = np.where(nr <= 0.025, 1.0, 0.025 / np.maximum(nr, 1e-9))
            M_cand = np.clip(coef[:3].T, -0.21, 0.21)
            res = Ymat - Xmat @ coef
            err = float(np.mean(np.minimum(np.sum(res * res, axis=1), 0.05 ** 2)))
        else:
            M_cand = np.zeros((3, 3))
            r = q_opt[good, 6:9] - ed[good]
            err = float(np.mean(np.abs(r - np.median(r, axis=0))))
        if err < best_d_err:
            best_d_err = err
            best_ld = ld
            best_M = M_cand

    enc_w = enc_clean[3 + best_lw : 3 + best_lw + T, :6]
    enc_d = enc_clean[3 + best_ld : 3 + best_ld + T, 6:9]

    # 5. Full-clip coupled MAP smoother
    q_sol = _c4_solve_map(q_interp, pixels, enc_w, enc_d, f, baseline, sigma, best_M, n_iter=5)
    return _c4_clip(q_sol)
'''

def install(target="/workspace/action_utils.py"):
    p = Path(target)
    marker = "# === TRACKING EXTENSION ===\n"
    head = p.read_text(encoding="utf-8").split(marker, 1)[0] + marker
    p.write_text(head + EXT, encoding="utf-8")

if __name__ == "__main__":
    install()
