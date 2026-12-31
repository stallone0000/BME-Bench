"""Wrong control 5: ultra-strong competent baseline (robust order-2 bg refit + dual-VENC unwrap +
exact masked adjoint CG PSF deconvolution + divergence-free + temporal regularization, L2 mag/VENC weighted,
without near-wall no-slip factorization & robust IRLS outlier/artifact rejection)."""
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


def _robust_order2_bg(vel_e, mag_e, r, radius, d):
    N, _, Z, T, _ = vel_e.shape
    X, Y, Zg = np.meshgrid(np.arange(N), np.arange(N), np.arange(Z), indexing="ij")
    coords = np.stack((X.ravel(), Y.ravel(), Zg.ravel()), axis=1).astype(np.float64)
    cmin, cmax = coords.min(0), coords.max(0)
    denom = np.where(cmax > cmin, cmax - cmin, 1.0)
    cn = (coords - cmin) / denom * 2.0 - 1.0
    B = _build_design_matrix(cn, _poly_exponent_list_3d(2))
    static_3d = np.repeat((r >= radius + 2.0 * d)[:, :, None], Z, axis=2).ravel()
    Bs = B[static_3d]
    out = vel_e.copy()
    for t in range(T):
        m = mag_e[..., t].ravel()[static_3d]
        bw = (m ** 2) * (m >= 0.12)
        if np.sum(bw > 0) < 15:
            continue
        for c in range(3):
            y = vel_e[..., t, c].ravel()[static_3d]
            w = bw.copy()
            for _ in range(4):
                Bw = Bs * np.sqrt(w)[:, None]
                coef = np.linalg.solve(Bw.T @ Bw + 1e-4 * np.eye(10), Bw.T @ (y * np.sqrt(w)))
                res = y - Bs @ coef
                mad = max(np.median(np.abs(res[bw > 0])) * 1.4826, 5.0)
                w = bw / np.maximum(1.0, np.abs(res) / (1.5 * mad))
            out[..., t, c] -= (B @ coef).reshape(N, N, Z)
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

    v0 = _robust_order2_bg(vel[0].astype(np.float64), mag[0].astype(np.float64), r, R, d)
    v1 = _robust_order2_bg(vel[1].astype(np.float64), mag[1].astype(np.float64), r, R, d)

    # Dual-VENC unwrapping (high-VENC spatial-temporal median guide -> low-VENC)
    v1_u = v1.copy()
    v0_u = np.empty_like(v0)
    for c in range(3):
        V0, V1 = float(venc[0, c]), float(venc[1, c])
        # Simple temporal unwrap of high-VENC from quietest frame
        t0 = int(np.argmin([np.median(np.abs(v1[lumen, :, t, c])) for t in range(T)]))
        g = np.empty_like(v1[..., c])
        for t in range(T):
            g[..., t] = median_filter(v1[..., t, c], size=(3, 3, 1))
        for step in range(1, T):
            t = (t0 + step) % T
            tp = (t - 1) % T
            g[..., t] += 2.0 * V1 * np.rint((g[..., tp] - g[..., t]) / (2.0 * V1))
        v1_u[..., c] = v1[..., c] + 2.0 * V1 * np.rint((g - v1[..., c]) / (2.0 * V1))
        v0_u[..., c] = v0[..., c] + 2.0 * V0 * np.rint((g - v0[..., c]) / (2.0 * V0))

    # L2 inverse-variance weights (mag / venc)^2
    w0 = np.zeros_like(v0)
    w1 = np.zeros_like(v1)
    for c in range(3):
        w0[..., c] = np.where(fit_roi[:, :, None, None], (mag[0] / float(venc[0, c])) ** 2, 0.0)
        w1[..., c] = np.where(fit_roi[:, :, None, None], (mag[1] / float(venc[1, c])) ** 2, 0.0)
    w_sum = w0 + w1
    wy_sum = w0 * v0_u + w1 * v1_u

    Gx = _build_1d_gaussian_matrix(N, sigma[0])
    Gy = _build_1d_gaussian_matrix(N, sigma[1])
    Gz = _build_1d_gaussian_matrix(Z, sigma[2])
    GxT, GyT, GzT = Gx.T, Gy.T, Gz.T

    lum_idx = np.flatnonzero(lumen)
    n_lum = len(lum_idx)
    div_m = (r[1:-1, 1:-1] < R - d)[:, :, None, None]
    mx = (lumen[:-2, :] & lumen[1:-1, :] & lumen[2:, :])[:, :, None, None, None]
    my = (lumen[:, :-2] & lumen[:, 1:-1] & lumen[:, 2:])[:, :, None, None, None]
    ez = lumen[:, :, None, None, None]
    w_sc = float(np.median(w0[lumen]))
    lam_div = 10.0 * w_sc
    lam_sp = 0.015 * w_sc
    lam_t = 0.04 * w_sc

    def unpack(xv):
        u = np.zeros((N, N, Z, T, 3), dtype=np.float64)
        u.reshape(N * N, Z, T, 3)[lum_idx] = xv.reshape(n_lum, Z, T, 3)
        return u

    def pack(u):
        return u.reshape(N * N, Z, T, 3)[lum_idx].ravel()

    rhs = pack(_apply_sep3(wy_sum, GxT, GyT, GzT))

    def mv(xv):
        u = unpack(xv)
        Gu = _apply_sep3(u, Gx, Gy, Gz)
        out = _apply_sep3(w_sum * Gu, GxT, GyT, GzT)
        div = (
            (u[2:, 1:-1, 1:-1, :, 0] - u[:-2, 1:-1, 1:-1, :, 0]) / (2.0 * d)
            + (u[1:-1, 2:, 1:-1, :, 1] - u[1:-1, :-2, 1:-1, :, 1]) / (2.0 * d)
            + (u[1:-1, 1:-1, 2:, :, 2] - u[1:-1, 1:-1, :-2, :, 2]) / (2.0 * h)
        ) * div_m
        out[2:, 1:-1, 1:-1, :, 0] += lam_div * div / (2.0 * d)
        out[:-2, 1:-1, 1:-1, :, 0] -= lam_div * div / (2.0 * d)
        out[1:-1, 2:, 1:-1, :, 1] += lam_div * div / (2.0 * d)
        out[1:-1, :-2, 1:-1, :, 1] -= lam_div * div / (2.0 * d)
        out[1:-1, 1:-1, 2:, :, 2] += lam_div * div / (2.0 * h)
        out[1:-1, 1:-1, :-2, :, 2] -= lam_div * div / (2.0 * h)

        lxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) * mx
        out[2:] += lam_sp * lxx
        out[1:-1] -= 2.0 * lam_sp * lxx
        out[:-2] += lam_sp * lxx
        lyy = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) * my
        out[:, 2:] += lam_sp * lyy
        out[:, 1:-1] -= 2.0 * lam_sp * lyy
        out[:, :-2] += lam_sp * lyy
        lzz = (u[:, :, 2:] - 2.0 * u[:, :, 1:-1] + u[:, :, :-2]) * ez
        out[:, :, 2:] += 0.5 * lam_sp * lzz
        out[:, :, 1:-1] -= lam_sp * lzz
        out[:, :, :-2] += 0.5 * lam_sp * lzz
        d2t = np.roll(u, -1, axis=3) - 2.0 * u + np.roll(u, 1, axis=3)
        out += lam_t * (np.roll(d2t, -1, axis=3) - 2.0 * d2t + np.roll(d2t, 1, axis=3))
        return pack(out)

    op = LinearOperator((n_lum * Z * T * 3, n_lum * Z * T * 3), matvec=mv, dtype=np.float64)
    x_sol, _ = cg(op, rhs, rtol=1e-4, maxiter=80)
    out = unpack(x_sol)
    out[~lumen] = 0.0
    spd = np.linalg.norm(out, axis=-1, keepdims=True)
    out *= np.minimum(1.0, 2999.0 / np.maximum(spd, 1e-12))
    return out
