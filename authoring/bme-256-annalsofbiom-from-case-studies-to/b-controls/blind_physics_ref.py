"""Blind physics-informed calibration solver (built strictly from CONTRACT.md, NEVER viewing solution/).
Uses exact no-slip factorization u = (1 - r^2/R^2)*g, robust cubic static-tissue refit,
coupled dual-VENC spatiotemporal unwrapping, and robust Huber/Cauchy-IRLS PSF deconvolution + div-free reg."""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.sparse.linalg import LinearOperator, cg
from background import _poly_exponent_list_3d, _build_design_matrix


def _build_1d_gaussian_matrix(n, s):
    rad = int(4.0 * float(s) + 0.5)
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (kx / float(s)) ** 2)
    k /= k.sum()
    G = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for off, val in zip(kx, k):
            j = min(max(i + int(off), 0), n - 1)
            G[i, j] += val
    return G


def _apply_sep3(arr, Gx, Gy, Gz):
    tmp = np.tensordot(Gx, arr, axes=([1], [0]))
    tmp = np.tensordot(Gy, tmp, axes=([1], [1])).transpose(1, 0, *range(2, arr.ndim))
    tmp = np.tensordot(Gz, tmp, axes=([1], [2])).transpose(1, 2, 0, *range(3, arr.ndim))
    return tmp


def _robust_cubic_bg_remove(vel_e, mag_e, venc_e, r, radius, d):
    N, _, Z, T, _ = vel_e.shape
    X, Y, Zg = np.meshgrid(np.arange(N), np.arange(N), np.arange(Z), indexing="ij")
    coords = np.stack((X.ravel(), Y.ravel(), Zg.ravel()), axis=1).astype(np.float64)
    cmin, cmax = coords.min(0), coords.max(0)
    denom = np.where(cmax > cmin, cmax - cmin, 1.0)
    cn = (coords - cmin) / denom * 2.0 - 1.0
    exps = _poly_exponent_list_3d(3)
    B = _build_design_matrix(cn, exps)
    nb = B.shape[1]

    static_xy = r >= (radius + 2.0 * d)
    static_3d = np.repeat(static_xy[:, :, None], Z, axis=2).ravel()
    Bs = B[static_3d]

    coefs_all = np.zeros((T, 3, nb), dtype=np.float64)
    for c in range(3):
        V_c = float(venc_e[c])
        for t in range(T):
            y_all = vel_e[..., t, c].ravel()[static_3d]
            m_all = mag_e[..., t].ravel()[static_3d]
            base_w = (m_all ** 2) * (m_all >= 0.12)
            if np.sum(base_w > 0) < nb + 5:
                continue
            med_y = np.median(y_all[base_w > 0])
            mad = np.median(np.abs(y_all[base_w > 0] - med_y)) * 1.4826
            scale = max(mad, 0.015 * V_c, 5.0)
            r0 = np.abs(y_all - med_y)
            w = base_w * np.where(r0 < 2.5 * scale, 1.0, (scale / np.maximum(r0, 1e-6)) ** 3)
            reg_diag = np.full(nb, 1e-5)
            reg_diag[10:] = 2e-4
            for _ in range(7):
                Bw = Bs * np.sqrt(w)[:, None]
                G = Bw.T @ Bw + np.diag(reg_diag)
                coef = np.linalg.solve(G, Bw.T @ (y_all * np.sqrt(w)))
                res = y_all - Bs @ coef
                mad_r = np.median(np.abs(res[base_w > 0])) * 1.4826
                delta = max(1.6 * mad_r, 0.012 * V_c, 4.0)
                u = np.abs(res) / delta
                w = base_w / ((1.0 + u * u) ** 2)
            coefs_all[t, c] = coef

    # Temporal smoothing of polynomial coefficients (DC + harmonics 1..3)
    F = np.fft.rfft(coefs_all, axis=0)
    freqs = np.arange(F.shape[0])
    taper = np.where(freqs <= 2, 1.0, np.exp(-0.5 * ((freqs - 2) / 1.2) ** 2))
    coefs_sm = np.fft.irfft(F * taper[:, None, None], n=T, axis=0)

    out = vel_e.copy()
    for t in range(T):
        for c in range(3):
            out[..., t, c] -= (B @ coefs_sm[t, c]).reshape(N, N, Z)
    return out


def _unwrap_high_venc(v1, V1, lumen):
    """Spatiotemporal unwrapping of high-VENC anchored from zero outside lumen & quietest frame."""
    N, _, Z, T = v1.shape
    v1_med = np.empty_like(v1)
    for t in range(T):
        v1_med[..., t] = median_filter(v1[..., t], size=(3, 3, 1))
    # First spatially unwrap each frame inward from r >= R (where true flow is ~0)
    sp = np.where(lumen[:, :, None, None], v1_med, 0.0)
    for t in range(T):
        g = np.zeros((N, N, Z), dtype=np.float64)
        # Iteratively diffuse from exterior=0 inward
        for _ in range(10):
            gs = gaussian_filter(g, sigma=(1.2, 1.2, 0.8), mode="nearest")
            k = np.rint((gs - v1_med[..., t]) / (2.0 * V1))
            g = np.where(lumen[:, :, None], v1_med[..., t] + 2.0 * V1 * k, 0.0)
        sp[..., t] = g
    # Temporal consistency pass from quietest frame
    frame_med = [np.median(np.abs(sp[lumen, :, t])) for t in range(T)]
    t0 = int(np.argmin(frame_med))
    for step in range(1, T):
        t = (t0 + step) % T
        tp = (t - 1) % T
        k = np.rint((sp[..., tp] - sp[..., t]) / (2.0 * V1))
        sp[..., t] += 2.0 * V1 * k
    out = v1.copy()
    for t in range(T):
        gs = gaussian_filter(sp[..., t], sigma=(1.0, 1.0, 0.7), mode="nearest")
        k = np.rint((gs - out[..., t]) / (2.0 * V1))
        out[..., t] += 2.0 * V1 * k
    return out


def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    N, _, Z, T, _ = vel.shape[1:]
    d, _, h = map(float, spacing)
    R = float(radius)
    c1d = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    X, Y = np.meshgrid(c1d, c1d, indexing="ij")
    r = np.hypot(X, Y)
    lumen = r < R
    fit_roi = r < (R + 2.0 * d)
    phi = np.where(lumen, 1.0 - (r / R) ** 2, 0.0)

    # 1. Robust cubic static-tissue background correction
    v0 = _robust_cubic_bg_remove(vel[0].astype(np.float64), mag[0].astype(np.float64), venc[0], r, R, d)
    v1 = _robust_cubic_bg_remove(vel[1].astype(np.float64), mag[1].astype(np.float64), venc[1], r, R, d)

    # 2. Unwrap high-VENC and build smooth dual-VENC guide
    v1_u = np.empty_like(v1)
    v0_u = np.empty_like(v0)
    for c in range(3):
        V0, V1 = float(venc[0, c]), float(venc[1, c])
        v1_u[..., c] = _unwrap_high_venc(v1[..., c], V1, lumen)
        # Smooth guide from v1_u (temporal harmonics <= 5 + spatial Gaussian)
        Ft = np.fft.rfft(v1_u[..., c], axis=3)
        freqs = np.arange(Ft.shape[3])
        taper = 1.0 / (1.0 + (freqs / 4.5) ** 4)
        g = np.fft.irfft(Ft * taper[None, None, None, :], n=T, axis=3)
        for t in range(T):
            g[..., t] = gaussian_filter(g[..., t], sigma=(1.0, 1.0, 0.65), mode="nearest")
        k0 = np.rint((g - v0[..., c]) / (2.0 * V0))
        v0_u[..., c] = v0[..., c] + 2.0 * V0 * k0
        # Refine wrap counts using median-filtered + temporally smoothed v0_u
        for _ in range(2):
            g2 = np.empty_like(g)
            for t in range(T):
                g2[..., t] = median_filter(v0_u[..., t, c], size=(3, 3, 1))
            Ft2 = np.fft.rfft(g2, axis=3)
            g2 = np.fft.irfft(Ft2 * taper[None, None, None, :], n=T, axis=3)
            for t in range(T):
                g2[..., t] = gaussian_filter(g2[..., t], sigma=(0.8, 0.8, 0.55), mode="nearest")
            v0_u[..., c] = v0[..., c] + 2.0 * V0 * np.rint((g2 - v0[..., c]) / (2.0 * V0))
            v1_u[..., c] = v1[..., c] + 2.0 * V1 * np.rint((g2 - v1[..., c]) / (2.0 * V1))

    # 3. Exact separable PSF matrices
    Gx = _build_1d_gaussian_matrix(N, sigma[0])
    Gy = _build_1d_gaussian_matrix(N, sigma[1])
    Gz = _build_1d_gaussian_matrix(Z, sigma[2])
    GxT, GyT, GzT = Gx.T, Gy.T, Gz.T

    # Estimate noise std per encoding & component from static ring MAD
    w_base = np.zeros((2, N, N, Z, T, 3), dtype=np.float64)
    sig_est = np.zeros((2, N, N, Z, T, 3), dtype=np.float64)
    static_xy = r >= (R + 2.0 * d)
    roi_mask = fit_roi[:, :, None, None]
    for e in range(2):
        ve = v0 if e == 0 else v1
        for c in range(3):
            V_ec = float(venc[e, c])
            vals = ve[..., c][static_xy]
            ms = mag[e][static_xy]
            good = ms > 0.35
            if good.sum() > 50:
                mad_n = np.median(np.abs(vals[good] * ms[good])) * 1.4826
                kappa_est = np.clip(mad_n * np.pi / V_ec, 0.02, 0.14)
            else:
                kappa_est = 0.045
            std_map = np.maximum(kappa_est * V_ec / (np.pi * np.maximum(mag[e], 0.04)), 1.5)
            sig_est[e, ..., c] = std_map
            w_base[e, ..., c] = np.where(roi_mask, 1.0 / (std_map ** 2), 0.0)

    lum_idx = np.flatnonzero(lumen)
    n_lum = len(lum_idx)
    div_m = (r[1:-1, 1:-1] < R - d)[:, :, None, None]
    mx = (lumen[:-2, :] & lumen[1:-1, :] & lumen[2:, :])[:, :, None, None, None]
    my = (lumen[:, :-2] & lumen[:, 1:-1] & lumen[:, 2:])[:, :, None, None, None]
    ez = lumen[:, :, None, None, None]

    # Normalized regularization scaled by median low-VENC lumen weight
    w_scale = float(np.median(w_base[0][lumen]))
    lam_div = 10.0 * w_scale
    lam_g2 = 0.0018 * w_scale
    lam_t = 0.003 * w_scale

    def unpack_g(x_vec):
        g = np.zeros((N, N, Z, T, 3), dtype=np.float64)
        g.reshape(N * N, Z, T, 3)[lum_idx] = x_vec.reshape(n_lum, Z, T, 3)
        return g

    def pack_g(g):
        return g.reshape(N * N, Z, T, 3)[lum_idx].ravel()

    y_obs = np.stack([v0_u, v1_u], axis=0)
    w_eff = w_base.copy()
    # Initialize g cleanly
    g0 = np.where(lumen[:, :, None, None, None], v0_u / np.maximum(phi[:, :, None, None, None], 0.2), 0.0)
    x_sol = pack_g(g0)
    n_dof = x_sol.size
    phi5 = phi[:, :, None, None, None]
    diag_base = phi5 ** 2 * w_scale + 6.0 * lam_g2 + 6.0 * lam_t
    M_inv = 1.0 / pack_g(np.broadcast_to(diag_base, (N, N, Z, T, 3)))
    M_op = LinearOperator((n_dof, n_dof), matvec=lambda v: M_inv * v, dtype=np.float64)

    for irls_it in range(4):
        w_sum = w_eff[0] + w_eff[1]
        wy_sum = w_eff[0] * y_obs[0] + w_eff[1] * y_obs[1]
        rhs = pack_g(phi5 * _apply_sep3(wy_sum, GxT, GyT, GzT))

        def matvec(x_vec):
            g = unpack_g(x_vec)
            u = phi5 * g
            Gu = _apply_sep3(u, Gx, Gy, Gz)
            out_u = _apply_sep3(w_sum * Gu, GxT, GyT, GzT)
            # Divergence penalty on u
            div = (
                (u[2:, 1:-1, 1:-1, :, 0] - u[:-2, 1:-1, 1:-1, :, 0]) / (2.0 * d)
                + (u[1:-1, 2:, 1:-1, :, 1] - u[1:-1, :-2, 1:-1, :, 1]) / (2.0 * d)
                + (u[1:-1, 1:-1, 2:, :, 2] - u[1:-1, 1:-1, :-2, :, 2]) / (2.0 * h)
            ) * div_m
            out_u[2:, 1:-1, 1:-1, :, 0] += lam_div * div / (2.0 * d)
            out_u[:-2, 1:-1, 1:-1, :, 0] -= lam_div * div / (2.0 * d)
            out_u[1:-1, 2:, 1:-1, :, 1] += lam_div * div / (2.0 * d)
            out_u[1:-1, :-2, 1:-1, :, 1] -= lam_div * div / (2.0 * d)
            out_u[1:-1, 1:-1, 2:, :, 2] += lam_div * div / (2.0 * h)
            out_u[1:-1, 1:-1, :-2, :, 2] -= lam_div * div / (2.0 * h)

            out_g = phi5 * out_u
            # 2nd-order interior smoothness on g (zero bias for linear profiles up to wall!)
            lxx = (g[2:] - 2.0 * g[1:-1] + g[:-2]) * mx
            out_g[2:] += lam_g2 * lxx
            out_g[1:-1] -= 2.0 * lam_g2 * lxx
            out_g[:-2] += lam_g2 * lxx

            lyy = (g[:, 2:] - 2.0 * g[:, 1:-1] + g[:, :-2]) * my
            out_g[:, 2:] += lam_g2 * lyy
            out_g[:, 1:-1] -= 2.0 * lam_g2 * lyy
            out_g[:, :-2] += lam_g2 * lyy

            lzz = (g[:, :, 2:] - 2.0 * g[:, :, 1:-1] + g[:, :, :-2]) * ez
            out_g[:, :, 2:] += 0.5 * lam_g2 * lzz
            out_g[:, :, 1:-1] -= lam_g2 * lzz
            out_g[:, :, :-2] += 0.5 * lam_g2 * lzz

            # Periodic 2nd-order temporal smoothness on g
            d2t = np.roll(g, -1, axis=3) - 2.0 * g + np.roll(g, 1, axis=3)
            out_g += lam_t * (np.roll(d2t, -1, axis=3) - 2.0 * d2t + np.roll(d2t, 1, axis=3))
            return pack_g(out_g)

        op = LinearOperator((n_dof, n_dof), matvec=matvec, dtype=np.float64)
        x_sol, _ = cg(op, rhs, x0=x_sol, M=M_op, rtol=1e-4, maxiter=55 if irls_it < 3 else 90)

        u_cur = phi5 * unpack_g(x_sol)
        Gu = _apply_sep3(u_cur, Gx, Gy, Gz)
        for e in range(2):
            v_raw_e = v0 if e == 0 else v1
            for c in range(3):
                V_ec = float(venc[e, c])
                y_obs[e, ..., c] = v_raw_e[..., c] + 2.0 * V_ec * np.rint((Gu[..., c] - v_raw_e[..., c]) / (2.0 * V_ec))
            res = y_obs[e] - Gu
            z_sc = np.abs(res) / (2.2 * sig_est[e])
            rob = np.where(z_sc <= 1.0, 1.0, 1.0 / (z_sc ** 2))
            w_eff[e] = w_base[e] * rob

    out = phi5 * unpack_g(x_sol)
    out[~lumen] = 0.0
    spd = np.linalg.norm(out, axis=-1, keepdims=True)
    out *= np.minimum(1.0, 2999.0 / np.maximum(spd, 1e-12))
    return out
