"""Control 4: Fast, vectorized, genuinely competent classical multi-sensor fusion baseline.

Implements:
1) Vectorized per-frame Huber-IRLS Gauss-Newton stereo pose fitting across all T frames
   with per-camera jaw-swap (3<->4) resolution
2) Exhaustive search over separate integer lags Lw, Ld in [-3, 3]
3) Robust Huber regression for wrist orient offset+drift, lever arm h, position offset+drift,
   and distal coupling matrices (M, B) + offset+drift
4) Smooth quadratic MAP fusion combining calibrated encoder dynamics, optical anchors,
   and second-difference smoothness

Omits (classical/standard-solver blind spots):
- Per-view common-mode stabilization shift marginalization & vibration heteroscedasticity
- Unmarked camera queue-burst delay detection/alignment
- Shared encoder row-boundary jump detection/removal
"""
def patch_workspace(src_action_utils: str, dst_action_utils: str):
    with open(src_action_utils, "r", encoding="utf-8") as fh:
        txt = fh.read()
    addition = '''
def _clamp_rows(x):
    x = np.array(x, dtype=np.float64, copy=True)
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.499999 / np.maximum(rn, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x

def _huber_lstsq(A, y, delta, n_iter=8):
    w = np.ones(len(y), dtype=np.float64)
    beta = np.zeros(A.shape[1], dtype=np.float64)
    for _ in range(n_iter):
        Aw = A * w[:, None]
        yw = y * w
        beta, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        r = np.abs(y - A @ beta)
        w = np.where(r <= delta, 1.0, np.sqrt(delta / np.maximum(r, 1e-12)))
    return beta

def _vectorized_stereo_gn(pixels, q_init, f, baseline, sigma, n_iters=6):
    """Vectorized batched Huber-IRLS Gauss-Newton across all T frames."""
    T = pixels.shape[0]
    q = _clamp_rows(q_init)
    pix = pixels.copy()
    valid_m = np.isfinite(pix[..., 0]) & np.isfinite(pix[..., 1])  # (T, 2, 9)

    # Resolve per-camera jaw swaps (3 <-> 4) against current projection
    def _resolve_swaps(q_cur):
        proj = stereo(q_cur, f, baseline)
        p_out = pixels.copy()
        for c in (0, 1):
            v3 = valid_m[:, c, 3]
            v4 = valid_m[:, c, 4]
            d33 = np.where(v3, np.minimum(np.linalg.norm(pixels[:, c, 3] - proj[:, c, 3], axis=-1), 30.0), 0.0)
            d44 = np.where(v4, np.minimum(np.linalg.norm(pixels[:, c, 4] - proj[:, c, 4], axis=-1), 30.0), 0.0)
            d34 = np.where(v3, np.minimum(np.linalg.norm(pixels[:, c, 3] - proj[:, c, 4], axis=-1), 30.0), 0.0)
            d43 = np.where(v4, np.minimum(np.linalg.norm(pixels[:, c, 4] - proj[:, c, 3], axis=-1), 30.0), 0.0)
            swap = (v3 | v4) & ((d34 + d43 + 1.5) < (d33 + d44))
            if np.any(swap):
                p_out[swap, c, 3] = pixels[swap, c, 4]
                p_out[swap, c, 4] = pixels[swap, c, 3]
        return p_out

    eps_vec = np.array([1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
    prior_prec = np.diag(1.0 / (np.array([15.0, 15.0, 20.0, 0.7, 0.7, 0.7, 0.5, 0.4, 0.4]) ** 2))
    huber_c = 2.8 * max(sigma, 0.5)

    for it in range(n_iters):
        if it in (0, 2, 4):
            pix = _resolve_swaps(q)
        vm = np.isfinite(pix[..., 0]) & np.isfinite(pix[..., 1])  # (T, 2, 9)
        proj0 = stereo(q, f, baseline)  # (T, 2, 9, 2)
        res = np.where(vm[..., None], proj0 - pix, 0.0).reshape(T, 36)  # (T, 36)

        # Huber weights per 2D detection
        err2d = np.linalg.norm(res.reshape(T, 18, 2), axis=-1)  # (T, 18)
        w2d = np.where(vm.reshape(T, 18), np.where(err2d <= huber_c, 1.0, huber_c / np.maximum(err2d, 1e-9)), 0.0)
        w36 = np.repeat(w2d, 2, axis=1) / (max(sigma, 0.5) ** 2)  # (T, 36)

        # Batched finite-difference Jacobian (T, 36, 9)
        J = np.empty((T, 36, 9), dtype=np.float64)
        for k in range(9):
            qp = q.copy()
            qp[:, k] += eps_vec[k]
            pp = stereo(qp, f, baseline)
            J[:, :, k] = ((pp - proj0) / eps_vec[k]).reshape(T, 36)

        Jw = J * w36[:, :, None]
        H = np.einsum("tik,til->tkl", Jw, J) + prior_prec[None, :, :] + 1e-3 * np.eye(9)[None, :, :]
        g = np.einsum("tik,ti->tk", Jw, res) + np.einsum("kl,tl->tk", prior_prec, q - q_init)

        try:
            dq = np.linalg.solve(H, -g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dq = np.zeros_like(q)

        # Trust-region step clamp
        dq[:, :3] = np.clip(dq[:, :3], -8.0, 8.0)
        dq[:, 3:] = np.clip(dq[:, 3:], -0.35, 0.35)
        q = _clamp_rows(q + dq)

    # Confidence per frame from median inlier reprojection error and visible count
    pix = _resolve_swaps(q)
    vm = np.isfinite(pix[..., 0]) & np.isfinite(pix[..., 1])
    n_vis = np.sum(vm, axis=(1, 2))
    proj = stereo(q, f, baseline)
    errs = np.where(vm, np.linalg.norm(proj - pix, axis=-1), np.nan).reshape(T, 18)
    conf = np.zeros(T, dtype=np.float64)
    for t in range(T):
        if n_vis[t] >= 5:
            med = float(np.nanmedian(errs[t]))
            conf[t] = 1.0 / (1.0 + (med / 3.0) ** 2)
    return q, conf

def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    enc = np.asarray(enc, dtype=np.float64)

    # Stage 1: Batched Huber-IRLS stereo pose estimation
    enc0 = _clamp_rows(enc[3:3+T])
    q_opt, w_opt = _vectorized_stereo_gn(pixels, enc0, f, baseline, sigma, n_iters=6)

    valid = w_opt > 0.15
    if np.count_nonzero(valid) < 4:
        return np.ascontiguousarray(enc0, dtype=np.float64)

    idx_v = np.where(valid)[0]

    # Stage 2: Search separate integer lags Lw, Ld in [-3, 3]
    best_lw = 0
    best_w_err = np.inf
    for lw in range(-3, 4):
        e_w = enc[idx_v + 3 + lw, 0:6]
        diff = q_opt[idx_v, 0:6] - e_w
        med = np.median(diff, axis=0)
        err = float(np.median(np.abs((diff - med) / np.array([2.0, 2.0, 3.0, 0.08, 0.08, 0.08]))))
        if err < best_w_err:
            best_w_err = err
            best_lw = lw

    best_ld = 0
    best_d_err = np.inf
    for ld in range(-3, 4):
        e_d = enc[idx_v + 3 + ld, 6:9]
        diff = q_opt[idx_v, 6:9] - e_d
        med = np.median(diff, axis=0)
        err = float(np.median(np.abs(diff - med)))
        if err < best_d_err:
            best_d_err = err
            best_ld = ld

    t_int = np.arange(T, dtype=np.int64)
    e_pos = enc[t_int + 3 + best_lw, 0:3]
    e_ori = enc[t_int + 3 + best_lw, 3:6]
    e_dis = enc[t_int + 3 + best_ld, 6:9]

    # Stage 3: Calibrate orient offset+drift, lever h, pos offset+drift, and distal (M, B)
    x_enc = np.zeros((T, 9), dtype=np.float64)
    t_norm = (t_int.astype(np.float64) - 0.5 * T) / max(T, 1)
    nv = len(idx_v)

    A_lin = np.column_stack([np.ones(nv), t_norm[idx_v]])
    A_lin_all = np.column_stack([np.ones(T), t_norm])
    for k in range(3):
        b = _huber_lstsq(A_lin, q_opt[idx_v, 3 + k] - e_ori[idx_v, k], 0.03)
        x_enc[:, 3 + k] = e_ori[:, k] + A_lin_all @ b

    R_all = Rotation.from_rotvec(x_enc[:, 3:6]).as_matrix()
    R0 = Rotation.from_rotvec(enc[0, 3:6]).as_matrix()
    dR = R_all - R0[None, :, :]
    A_p = np.zeros((3 * nv, 9), dtype=np.float64)
    y_p = np.zeros(3 * nv, dtype=np.float64)
    for k in range(3):
        sl = slice(k * nv, (k + 1) * nv)
        A_p[sl, 0:3] = -dR[idx_v, k, :]
        A_p[sl, 3 + k] = 1.0
        A_p[sl, 6 + k] = t_norm[idx_v]
        y_p[sl] = q_opt[idx_v, k] - e_pos[idx_v, k]
    bp = _huber_lstsq(A_p, y_p, 1.5)
    h_est = bp[0:3]
    hn = float(np.linalg.norm(h_est))
    if hn > 12.0:
        h_est *= 12.0 / hn
    x_enc[:, 0:3] = e_pos - np.einsum("nij,j->ni", dR, h_est) + bp[3:6][None, :] + t_norm[:, None] * bp[6:9][None, :]

    # Distal calibration on distal clock
    v_d_all = enc[t_int + 3 + best_ld, 3:6]
    du = e_dis - enc[0, 6:9][None, :]
    dv = v_d_all - enc[0, 3:6][None, :]
    if nv >= 10:
        A_d = np.column_stack([du[idx_v], dv[idx_v], np.ones(nv), t_norm[idx_v]])
        A_d_all = np.column_stack([du, dv, np.ones(T), t_norm])
        for k in range(3):
            bd = _huber_lstsq(A_d, q_opt[idx_v, 6 + k] - e_dis[idx_v, k], 0.03)
            x_enc[:, 6 + k] = e_dis[:, k] + A_d_all @ bd
    else:
        for k in range(3):
            b = _huber_lstsq(A_lin, q_opt[idx_v, 6 + k] - e_dis[idx_v, k], 0.03)
            x_enc[:, 6 + k] = e_dis[:, k] + A_lin_all @ b

    # Refine stereo poses once initialized from calibrated encoder
    q_opt2, w_opt2 = _vectorized_stereo_gn(pixels, x_enc, f, baseline, sigma, n_iters=4)
    valid2 = w_opt2 > 0.15

    # Stage 4: Smooth quadratic MAP fusion
    out = np.zeros((T, 9), dtype=np.float64)
    w_opt_col = np.array([0.08, 0.08, 0.02, 0.4, 0.4, 0.4, 0.35, 0.35, 0.35])
    w_vel_col = np.array([8.0, 8.0, 8.0, 12.0, 12.0, 12.0, 10.0, 10.0, 10.0])
    w_acc_col = np.array([6.0, 6.0, 6.0, 8.0, 8.0, 8.0, 6.0, 6.0, 6.0])

    D1 = np.zeros((T - 1, T))
    for i in range(T - 1):
        D1[i, i] = -1.0
        D1[i, i + 1] = 1.0
    D2 = np.zeros((max(T - 2, 0), T))
    for i in range(T - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0

    for k in range(9):
        wt = np.where(valid2, w_opt2 * w_opt_col[k], 0.0)
        y_opt = np.where(valid2, q_opt2[:, k], 0.0)
        H = np.diag(wt + 1e-4) + w_vel_col[k] * (D1.T @ D1) + w_acc_col[k] * (D2.T @ D2)
        rhs = wt * y_opt + 1e-4 * x_enc[:, k] + w_vel_col[k] * (D1.T @ (D1 @ x_enc[:, k]))
        out[:, k] = np.linalg.solve(H, rhs)

    return np.ascontiguousarray(_clamp_rows(out), dtype=np.float64)
'''
    marker = "# === TRACKING EXTENSION ===\n"
    idx = txt.index(marker) + len(marker)
    with open(dst_action_utils, "w", encoding="utf-8") as fh:
        fh.write(txt[:idx] + addition)

if __name__ == "__main__":
    import sys
    patch_workspace(sys.argv[1], sys.argv[2])
