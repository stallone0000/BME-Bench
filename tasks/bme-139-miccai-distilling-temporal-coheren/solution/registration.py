
# Strictly causal multi-scale cubic B-spline registration with EM clutter rejection.
_GRID_CACHE = {}


def _bspline_basis_1d(n, n_ctrl):
    k = max(n_ctrl - 3, 1)
    t = np.linspace(0.0, float(k), n, dtype=np.float64)
    knots = np.concatenate([
        np.zeros(3),
        np.linspace(0.0, float(k), k + 1),
        np.full(3, float(k)),
    ])
    m = len(knots) - 1
    B0 = np.zeros((n, m), dtype=np.float64)
    for i in range(m):
        if i == m - 4:
            B0[:, i] = ((t >= knots[i]) & (t <= knots[i + 1])).astype(np.float64)
        else:
            B0[:, i] = ((t >= knots[i]) & (t < knots[i + 1])).astype(np.float64)

    def step(Bp, p):
        Bn = np.zeros((n, m - p), dtype=np.float64)
        for i in range(m - p):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            if d1 > 0:
                Bn[:, i] += ((t - knots[i]) / d1) * Bp[:, i]
            if d2 > 0:
                Bn[:, i] += ((knots[i + p + 1] - t) / d2) * Bp[:, i + 1]
        return Bn

    B1 = step(B0, 1)
    B2 = step(B1, 2)
    B3 = step(B2, 3)

    scale = float(k) / max(n - 1, 1)
    dB2 = np.zeros_like(B2)
    dB3 = np.zeros_like(B3)
    d2B3 = np.zeros_like(B3)
    for i in range(B2.shape[1]):
        d1 = knots[i + 2] - knots[i]
        d2 = knots[i + 3] - knots[i + 1]
        if d1 > 0:
            dB2[:, i] += (2.0 / d1) * B1[:, i]
        if d2 > 0:
            dB2[:, i] -= (2.0 / d2) * B1[:, i + 1]
    for i in range(B3.shape[1]):
        d1 = knots[i + 3] - knots[i]
        d2 = knots[i + 4] - knots[i + 1]
        if d1 > 0:
            dB3[:, i] += (3.0 / d1) * B2[:, i]
            d2B3[:, i] += (3.0 / d1) * dB2[:, i]
        if d2 > 0:
            dB3[:, i] -= (3.0 / d2) * B2[:, i + 1]
            d2B3[:, i] -= (3.0 / d2) * dB2[:, i + 1]
    return (
        B3.astype(np.float32),
        (dB3 * scale).astype(np.float32),
        (d2B3 * (scale ** 2)).astype(np.float32),
    )


def _control_diff2(ny, nx):
    rows = []
    for j in range(1, ny - 1):
        for i in range(nx):
            r = np.zeros((ny, nx), dtype=np.float32)
            r[j - 1, i] = 1.0
            r[j, i] = -2.0
            r[j + 1, i] = 1.0
            rows.append(r.ravel())
    for j in range(ny):
        for i in range(1, nx - 1):
            r = np.zeros((ny, nx), dtype=np.float32)
            r[j, i - 1] = 1.0
            r[j, i] = -2.0
            r[j, i + 1] = 1.0
            rows.append(r.ravel())
    s2 = np.float32(np.sqrt(2.0))
    for j in range(ny - 1):
        for i in range(nx - 1):
            r = np.zeros((ny, nx), dtype=np.float32)
            r[j, i] = s2
            r[j + 1, i] = -s2
            r[j, i + 1] = -s2
            r[j + 1, i + 1] = s2
            rows.append(r.ravel())
    return np.stack(rows, axis=0) if rows else np.zeros((1, ny * nx), dtype=np.float32)


def _get_grid_bundle(h, w):
    key = (h, w)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    ny_c = min(5, max(4, h // 15))
    nx_c = min(6, max(4, w // 15))
    ny_f = min(8, max(4, h // 10))
    nx_f = min(10, max(4, w // 10))

    def build(ny, nx):
        By, dBy, d2By = _bspline_basis_1d(h, ny)
        Bx, dBx, d2Bx = _bspline_basis_1d(w, nx)
        Phi = (By[:, None, :, None] * Bx[None, :, None, :]).reshape(h * w, ny * nx).astype(np.float32)
        G0y = (By.T @ By).astype(np.float32)
        G1y = (dBy.T @ dBy).astype(np.float32)
        G2y = (d2By.T @ d2By).astype(np.float32)
        G0x = (Bx.T @ Bx).astype(np.float32)
        G1x = (dBx.T @ dBx).astype(np.float32)
        G2x = (d2Bx.T @ d2Bx).astype(np.float32)
        Kb = np.kron(G2y, G0x) + 2.0 * np.kron(G1y, G1x) + np.kron(G0y, G2x)
        Km = np.kron(G1y, G0x) + np.kron(G0y, G1x)
        D2 = _control_diff2(ny, nx)
        s_d2 = float(np.trace(Kb) / max(float(np.trace(D2.T @ D2)), 1e-6))
        D2 = (D2 * np.sqrt(s_d2)).astype(np.float32)
        return Phi, Kb, Km, D2

    Phi_c, Kb_c, Km_c, _ = build(ny_c, nx_c)
    Phi_f, Kb_f, Km_f, D2_f = build(ny_f, nx_f)
    P_c2f = np.linalg.solve(
        (Phi_f.T @ Phi_f).astype(np.float64) + 1e-5 * np.eye(Phi_f.shape[1]),
        (Phi_f.T @ Phi_c).astype(np.float64),
    ).astype(np.float32)
    ys2, xs2 = np.indices((h, w))
    sub2 = ((ys2 % 2 == 0) & (xs2 % 2 == 0)).ravel()
    sub_chk = ((ys2 + xs2) % 2 == 0).ravel()
    Phi_c_sub = np.ascontiguousarray(Phi_c[sub2])
    Phi_f_chk = np.ascontiguousarray(Phi_f[sub_chk])
    bundle = (Phi_c, Phi_c_sub, sub2, Kb_c, Km_c, Phi_f, Phi_f_chk, sub_chk, Kb_f, Km_f, D2_f, P_c2f)
    _GRID_CACHE[key] = bundle
    return bundle


def _normalize_texture(img, blur=0.28, hp=2.8):
    log = np.log(np.clip(img, 0.0, 2.0) + 0.045).astype(np.float32)
    low = cv2.GaussianBlur(log, (0, 0), blur) if blur > 0.1 else log
    res = low - cv2.GaussianBlur(low, (0, 0), hp)
    pwr = cv2.GaussianBlur(res * res, (0, 0), 4.0)
    floor = max(float(np.median(pwr)) * 0.14, 1e-6)
    tex = np.clip(res / np.sqrt(pwr + floor), -2.6, 2.6).astype(np.float32)
    env = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 4.0)
    rel = np.clip((env - 0.035) / 0.13, 0.08, 1.0).astype(np.float32)
    return tex, rel


def _pack_img_grad(img):
    gy, gx = np.gradient(img)
    return np.ascontiguousarray(np.stack([img, gx, gy], axis=-1), dtype=np.float32)


def _fft_shift(a, b):
    h, w = a.shape
    win = np.sqrt(np.outer(np.hanning(h), np.hanning(w)))
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    corr = np.fft.fftshift(np.fft.irfft2(fb * fa.conj(), s=(h, w)))
    y0, x0 = h // 2, w // 2
    ry, rx = min(20, y0), min(20, x0)
    sub = corr[y0 - ry:y0 + ry + 1, x0 - rx:x0 + rx + 1]
    iy, ix = np.unravel_index(sub.argmax(), sub.shape)
    return float(ix - rx), float(iy - ry)


def _farneback_init(a, b, Phi_c):
    def enc(im):
        return np.clip(127.0 + 48.0 * im, 0, 255).astype(np.uint8)
    fl = cv2.calcOpticalFlowFarneback(enc(b), enc(a), None, 0.5, 3, 21, 3, 5, 1.2, 0)
    u = (-fl[:, :, 0]).astype(np.float32)
    v = (-fl[:, :, 1]).astype(np.float32)
    M = Phi_c.shape[1]
    G = (Phi_c.T @ Phi_c).astype(np.float64) + 1e-2 * np.eye(M)
    cu = np.linalg.solve(G, (Phi_c.T @ u.ravel()).astype(np.float64))
    cv_c = np.linalg.solve(G, (Phi_c.T @ v.ravel()).astype(np.float64))
    return np.column_stack([cu, cv_c]).astype(np.float32)


def _refine_bspline(a, b, rel_a, rel_b, x_grid, y_grid, Phi, K_bend, K_mem, coef,
                    iters, lam_bend, lam_mem, static_w=None, D2=None, huber_tau=None,
                    sub_mask=None, Phi_sub=None):
    h, w = a.shape
    M = Phi.shape[1]
    pack_a = _pack_img_grad(a)
    pack_b = _pack_img_grad(b)
    rel = (rel_a * rel_b).ravel().astype(np.float32)
    if static_w is not None:
        rel = rel * static_w.ravel().astype(np.float32)
    if sub_mask is not None:
        rel_s = rel[sub_mask]
        P_use = Phi_sub
        scale_r = float(P_use.shape[0]) / float(Phi.shape[0])
    else:
        rel_s = rel
        P_use = Phi
        scale_r = 1.0

    coef = coef.astype(np.float32).copy()
    eye_m = np.eye(M, dtype=np.float32)
    R_fixed = (scale_r * (lam_bend * K_bend + lam_mem * K_mem) + 1e-4 * eye_m).astype(np.float32)
    wm1, hm1 = np.float32(w - 1), np.float32(h - 1)

    mad_last = 0.25
    for _ in range(iters):
        disp = (Phi @ coef).T.reshape(2, h, w)
        du_h = 0.5 * disp[0]
        dv_h = 0.5 * disp[1]
        px_a = x_grid - du_h
        py_a = y_grid - dv_h
        px_b = x_grid + du_h
        py_b = y_grid + dv_h

        sa = cv2.remap(pack_a, px_a, py_a, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sb = cv2.remap(pack_b, px_b, py_b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        res_f = (sb[:, :, 0] - sa[:, :, 0]).ravel()
        gx_f = (0.5 * (sa[:, :, 1] + sb[:, :, 1])).ravel()
        gy_f = (0.5 * (sa[:, :, 2] + sb[:, :, 2])).ravel()

        edge = np.minimum(
            np.minimum(np.minimum(px_a, px_b), wm1 - np.maximum(px_a, px_b)),
            np.minimum(np.minimum(py_a, py_b), hm1 - np.maximum(py_a, py_b)),
        )
        valid_f = np.clip((edge - 1.0) * 0.5, 0.0, 1.0).ravel()

        if sub_mask is not None:
            res = res_f[sub_mask]
            gx = gx_f[sub_mask]
            gy = gy_f[sub_mask]
            valid = valid_f[sub_mask]
        else:
            res, gx, gy, valid = res_f, gx_f, gy_f, valid_f

        obs = res[valid > 0.5]
        if obs.size < 24:
            break
        mad_last = float(np.median(np.abs(obs)))
        scale = max(mad_last * 1.5, 0.12)
        wt = valid * rel_s / (1.0 + (res / (2.0 * scale)) ** 2)

        if D2 is not None and huber_tau is not None:
            du2 = D2 @ coef[:, 0]
            dv2 = D2 @ coef[:, 1]
            mag2 = np.hypot(du2, dv2)
            rw = (1.0 / np.sqrt(1.0 + (mag2 / huber_tau) ** 2)).astype(np.float32)
            Kb_eff = (D2.T * rw) @ D2
            R_blk = (scale_r * (lam_bend * Kb_eff + lam_mem * K_mem) + 1e-4 * eye_m).astype(np.float32)
        else:
            R_blk = R_fixed

        w_gx = wt * gx
        w_gy = wt * gy
        H_xx = (P_use.T * (w_gx * gx)) @ P_use + R_blk
        H_yy = (P_use.T * (w_gy * gy)) @ P_use + R_blk
        H_xy = (P_use.T * (w_gx * gy)) @ P_use

        H_mat = np.empty((2 * M, 2 * M), dtype=np.float64)
        H_mat[:M, :M] = H_xx
        H_mat[M:, M:] = H_yy
        H_mat[:M, M:] = H_xy
        H_mat[M:, :M] = H_xy.T

        g_x = (P_use.T @ (w_gx * res)) + R_blk @ coef[:, 0]
        g_y = (P_use.T @ (w_gy * res)) + R_blk @ coef[:, 1]
        rhs = -np.concatenate([g_x, g_y]).astype(np.float64)

        step = np.linalg.solve(H_mat, rhs).astype(np.float32)
        step2 = np.column_stack([step[:M], step[M:]])
        max_chg = float(np.max(np.abs(Phi @ step2)))
        damp = min(0.88, 2.2 / max(max_chg, 1e-6))
        coef += damp * step2
        if max_chg < 0.005:
            break
    return coef, mad_last


def _midpoint_to_current(coef, Phi, x_grid, y_grid):
    h, w = x_grid.shape
    d_grid = np.ascontiguousarray((Phi @ coef).reshape(h, w, 2), dtype=np.float32)
    mx = x_grid.copy()
    my = y_grid.copy()
    for _ in range(5):
        s = cv2.remap(d_grid, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        mx = x_grid - 0.5 * s[:, :, 0]
        my = y_grid - 0.5 * s[:, :, 1]
    s = cv2.remap(d_grid, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(s.transpose(2, 0, 1), dtype=np.float32)


def _enforce_diffeomorphic(flow):
    if not np.isfinite(flow).all():
        return np.zeros_like(flow, dtype=np.float32)
    u, v = flow[0], flow[1]
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    det = (1.0 - ux) * (1.0 - vy) - uy * vx
    if det.min() >= 0.58 and det.max() <= 1.50 and np.abs(flow).max() <= 24.0:
        return flow.astype(np.float32)
    trans = flow.mean(axis=(1, 2), keepdims=True)
    deform = flow - trans
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        du, dv = deform * mid
        uy, ux = np.gradient(du)
        vy, vx = np.gradient(dv)
        d = (1.0 - ux) * (1.0 - vy) - uy * vx
        if d.min() >= 0.58 and d.max() <= 1.50:
            lo = mid
        else:
            hi = mid
    return np.clip(trans + deform * lo, -24.0, 24.0).astype(np.float32)


def register(images):
    """Return strictly causal current-grid displacements for consecutive pairs."""
    n, h, w = images.shape
    if n < 2 or min(h, w) < 9:
        return np.zeros((max(n - 1, 0), 2, h, w), dtype=np.float32)

    y_grid, x_grid = np.indices((h, w), dtype=np.float32)
    Phi_c, Phi_c_sub, sub2, Kb_c, Km_c, Phi_f, Phi_f_chk, sub_chk, Kb_f, Km_f, D2_f, P_c2f = _get_grid_bundle(h, w)

    clutter_sum = np.zeros((h, w), dtype=np.float64)
    clutter_sq = np.zeros((h, w), dtype=np.float64)
    clutter_wt = np.zeros((h, w), dtype=np.float64)
    prev_tex_clean = None
    prev_rel_clean = None

    flows = []
    img_prev = images[0].astype(np.float32)
    raw_hp_prev = (img_prev - cv2.GaussianBlur(img_prev, (0, 0), 3.2)).astype(np.float64)

    def _estimate_ring(c_sum, c_sq, c_wt, k_idx):
        if k_idx < 2:
            return np.zeros((h, w), dtype=np.float32)
        mean_c = c_sum / np.maximum(c_wt, 1e-6)
        var_c = np.maximum(c_sq / np.maximum(c_wt, 1e-6) - mean_c ** 2, 1e-6)
        snr = (mean_c ** 2) / (var_c + 2.5e-4)
        eff = np.maximum(c_wt - 1.5, 0.0)
        shrink = (eff / (eff + 1.5)) * (snr / (snr + 0.35))
        return (shrink * mean_c).astype(np.float32)

    for k in range(n - 1):
        img_curr = images[k + 1].astype(np.float32)
        raw_hp_curr = (img_curr - cv2.GaussianBlur(img_curr, (0, 0), 3.2)).astype(np.float64)

        ring_est = _estimate_ring(clutter_sum, clutter_sq, clutter_wt, k)
        a_clean = np.clip(img_prev - ring_est, 0.0, 1.0)
        b_clean = np.clip(img_curr - ring_est, 0.0, 1.0)

        a_coarse, rel_a = _normalize_texture(a_clean, blur=1.10, hp=4.2)
        b_coarse, rel_b = _normalize_texture(b_clean, blur=1.10, hp=4.2)
        a_fine, _ = _normalize_texture(a_clean, blur=0.28, hp=2.8)
        b_fine, _ = _normalize_texture(b_clean, blur=0.28, hp=2.8)

        if k >= 1 and prev_tex_clean is not None:
            bx = x_grid - flows[-1][0]
            by = y_grid - flows[-1][1]
            warped_prev = cv2.remap(prev_tex_clean, bx, by, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            warped_rel = cv2.remap(prev_rel_clean, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            corr = float(np.mean(warped_prev[8:-8, 8:-8] * a_fine[8:-8, 8:-8])) / max(
                float(np.std(warped_prev[8:-8, 8:-8]) * np.std(a_fine[8:-8, 8:-8])), 1e-5
            )
            gamma = float(np.clip(0.32 * max(corr, 0.0), 0.0, 0.32))
            shad_boost = np.clip((0.5 - rel_a) * 0.9, 0.0, 0.35)
            mix_w = np.clip(gamma + shad_boost * np.clip(corr, 0.0, 1.0), 0.0, 0.58) * np.clip(warped_rel, 0.0, 1.0)
            a_ref = ((1.0 - mix_w) * a_fine + mix_w * warped_prev).astype(np.float32)
            rel_ref = np.maximum(rel_a, 0.85 * mix_w * warped_rel).astype(np.float32)
        else:
            a_ref = a_fine
            rel_ref = rel_a

        sx_fft, sy_fft = _fft_shift(a_coarse, b_coarse)
        coef_fft = np.zeros((Phi_c.shape[1], 2), dtype=np.float32)
        coef_fft[:, 0] = sx_fft
        coef_fft[:, 1] = sy_fft
        coef_fb = _farneback_init(a_coarse, b_coarse, Phi_c)

        def pair_cost(c_init):
            d = (Phi_c @ c_init).T.reshape(2, h, w)
            va = cv2.remap(a_coarse, x_grid - 0.5 * d[0], y_grid - 0.5 * d[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vb = cv2.remap(b_coarse, x_grid + 0.5 * d[0], y_grid + 0.5 * d[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            err = (vb - va)[6:-6, 6:-6]
            return float(np.mean(np.minimum(err * err, 3.0)))

        coef_c = coef_fb if pair_cost(coef_fb) <= 1.05 * pair_cost(coef_fft) else coef_fft
        coef_c, _ = _refine_bspline(
            a_coarse, b_coarse, rel_ref, rel_b, x_grid, y_grid, Phi_c, Kb_c, Km_c,
            coef_c, iters=5, lam_bend=120.0, lam_mem=1.0,
            sub_mask=sub2, Phi_sub=Phi_c_sub,
        )

        coef_f = P_c2f @ coef_c
        coef_f, mad1 = _refine_bspline(
            a_ref, b_fine, rel_ref, rel_b, x_grid, y_grid, Phi_f, Kb_f, Km_f,
            coef_f, iters=3, lam_bend=95.0, lam_mem=0.08,
            sub_mask=sub_chk, Phi_sub=Phi_f_chk,
        )

        noise_ratio = float(np.clip((mad1 / 0.30) ** 3.0, 0.45, 5.5))
        lam_adapt = 82.0 * noise_ratio
        huber_tau = 0.065 * (noise_ratio ** 0.65)

        disp1 = (Phi_f @ coef_f).T.reshape(2, h, w)
        speed = np.hypot(disp1[0], disp1[1])
        va1 = cv2.remap(a_ref, x_grid - 0.5 * disp1[0], y_grid - 0.5 * disp1[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        vb1 = cv2.remap(b_fine, x_grid + 0.5 * disp1[0], y_grid + 0.5 * disp1[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        e_move_s = cv2.GaussianBlur(np.abs(vb1 - va1), (0, 0), 1.4)
        e_stat_s = cv2.GaussianBlur(np.abs(b_fine - a_fine), (0, 0), 1.4)
        moving_mask = np.clip((speed - 0.65) / 1.2, 0.0, 1.0)
        sig_em = max(mad1 * 1.4, 0.22)
        stat_lik = np.exp(-0.5 * (e_stat_s / sig_em) ** 2)
        move_lik = np.exp(-0.5 * (e_move_s / sig_em) ** 2)
        p_move = move_lik / (move_lik + 0.90 * moving_mask * stat_lik + 1e-6)
        static_w = np.clip(0.12 + 0.88 * p_move, 0.12, 1.0).astype(np.float32)

        wt_motion = np.clip((speed - 0.75) / 1.3, 0.0, 1.0).astype(np.float64)
        if k == 0:
            clutter_sum += wt_motion * raw_hp_prev
            clutter_sq += wt_motion * (raw_hp_prev ** 2)
            clutter_wt += wt_motion
        clutter_sum += wt_motion * raw_hp_curr
        clutter_sq += wt_motion * (raw_hp_curr ** 2)
        clutter_wt += wt_motion

        ring_est2 = _estimate_ring(clutter_sum, clutter_sq, clutter_wt, k)
        if k >= 2:
            a_clean2 = np.clip(img_prev - ring_est2, 0.0, 1.0)
            b_clean2 = np.clip(img_curr - ring_est2, 0.0, 1.0)
            a_fine2, rel_a2 = _normalize_texture(a_clean2, blur=0.26, hp=2.8)
            b_fine2, rel_b2 = _normalize_texture(b_clean2, blur=0.26, hp=2.8)
            if prev_tex_clean is not None:
                a_ref2 = ((1.0 - mix_w) * a_fine2 + mix_w * warped_prev).astype(np.float32)
                rel_ref2 = np.maximum(rel_a2, 0.85 * mix_w * warped_rel).astype(np.float32)
            else:
                a_ref2 = a_fine2
                rel_ref2 = rel_a2
        else:
            a_ref2, b_fine2, rel_ref2, rel_b2 = a_ref, b_fine, rel_ref, rel_b

        coef_f, _ = _refine_bspline(
            a_ref2, b_fine2, rel_ref2, rel_b2, x_grid, y_grid, Phi_f, Kb_f, Km_f,
            coef_f, iters=2, lam_bend=lam_adapt, lam_mem=0.03,
            static_w=static_w, D2=D2_f, huber_tau=huber_tau,
            sub_mask=sub_chk, Phi_sub=Phi_f_chk,
        )
        coef_f, _ = _refine_bspline(
            a_ref2, b_fine2, rel_ref2, rel_b2, x_grid, y_grid, Phi_f, Kb_f, Km_f,
            coef_f, iters=2, lam_bend=lam_adapt, lam_mem=0.03,
            static_w=static_w, D2=D2_f, huber_tau=huber_tau,
        )

        flow_k = _enforce_diffeomorphic(_midpoint_to_current(coef_f, Phi_f, x_grid, y_grid))
        flows.append(flow_k)

        prev_tex_clean = b_fine2
        prev_rel_clean = rel_b2
        img_prev = img_curr
        raw_hp_prev = raw_hp_curr

    return np.ascontiguousarray(np.stack(flows, axis=0), dtype=np.float32)
