"""Wrong control 4: strong competent generalist baseline (dual-VENC unwrap + mag-weighted fusion +
quadratic background refit + FFT Wiener PSF deconvolution + temporal low-pass + div-free projection).
Represents a clean, bug-free 30-50 turn strong baseline without coupled robust IRLS / exact masked adjoint PSF / cubic bg."""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from background import _poly_exponent_list_3d, _build_design_matrix


def _unalias_laplacian_4d(vel_mps, venc_mps, spacing_xyz, dt):
    vel = np.asarray(vel_mps, dtype=np.float64)
    venc = np.asarray(venc_mps, dtype=np.float64).reshape(3,)
    X, Y, Z, T, _ = vel.shape
    dx, dy, dz = map(float, spacing_xyz)
    dt = float(dt)
    wx = 2.0 * np.pi * np.fft.fftfreq(X)
    wy = 2.0 * np.pi * np.fft.fftfreq(Y)
    wz = 2.0 * np.pi * np.fft.fftfreq(Z)
    wt = 2.0 * np.pi * np.fft.fftfreq(T)
    lam = (
        (-4.0 * (np.sin(wx / 2.0) ** 2)) / (dx * dx)[:, None, None, None]
        if False
        else (
            (-4.0 * (np.sin(wx / 2.0) ** 2) / (dx * dx))[:, None, None, None]
            + (-4.0 * (np.sin(wy / 2.0) ** 2) / (dy * dy))[None, :, None, None]
            + (-4.0 * (np.sin(wz / 2.0) ** 2) / (dz * dz))[None, None, :, None]
            + (-4.0 * (np.sin(wt / 2.0) ** 2) / (dt * dt))[None, None, None, :]
        )
    )
    mask = lam != 0.0
    out = np.empty_like(vel)
    for d in range(3):
        phi_w = ((np.pi * vel[..., d] / venc[d] + np.pi) % (2.0 * np.pi)) - np.pi
        sinw, cosw = np.sin(phi_w), np.cos(phi_w)
        lap_true = cosw * np.fft.ifftn(lam * np.fft.fftn(sinw)).real - sinw * np.fft.ifftn(lam * np.fft.fftn(cosw)).real
        lap_w = np.fft.ifftn(lam * np.fft.fftn(phi_w)).real
        G = np.fft.fftn(lap_true - lap_w)
        outF = np.zeros_like(G)
        outF[mask] = G[mask] / lam[mask]
        n_int = np.rint(np.fft.ifftn(outF).real / (2.0 * np.pi))
        out[..., d] = (phi_w + 2.0 * np.pi * n_int) * venc[d] / np.pi
    return out


def _refit_bg_order2(vel_e, mag_e, r, radius, d):
    N, _, Z, T, _ = vel_e.shape
    X, Y, Zg = np.meshgrid(np.arange(N), np.arange(N), np.arange(Z), indexing="ij")
    coords = np.stack((X.ravel(), Y.ravel(), Zg.ravel()), axis=1).astype(np.float64)
    cmin, cmax = coords.min(0), coords.max(0)
    denom = np.where(cmax > cmin, cmax - cmin, 1.0)
    cn = (coords - cmin) / denom * 2.0 - 1.0
    exps = _poly_exponent_list_3d(2)
    B = _build_design_matrix(cn, exps)
    static = (r >= radius + 2.0 * d).ravel()
    static_3d = np.repeat(static.reshape(N, N, 1), Z, axis=2).ravel()

    out = vel_e.copy()
    for t in range(T):
        w = mag_e[..., t].ravel()
        idx = static_3d & (w >= 0.15)
        if idx.sum() < B.shape[1]:
            continue
        Bs = B[idx]
        ws = w[idx]
        Bw = Bs * np.sqrt(ws)[:, None]
        G = Bw.T @ Bw + 1e-4 * np.eye(B.shape[1])
        for c in range(3):
            y = vel_e[..., t, c].ravel()[idx] * np.sqrt(ws)
            coef = np.linalg.solve(G, Bw.T @ y)
            out[..., t, c] -= (B @ coef).reshape(N, N, Z)
    return out


def _wiener_deconv_3d(vol, sigma, lam=0.04):
    N, _, Z = vol.shape
    # Build 1D Gaussian kernels of matching FFT length
    def kern_fft(n, s):
        rad = int(4.0 * s + 0.5)
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-0.5 * (kx / s) ** 2)
        k /= k.sum()
        arr = np.zeros(n, dtype=np.float64)
        for i, val in enumerate(k):
            arr[(i - rad) % n] += val
        return np.fft.fftn(arr)

    Hx = kern_fft(N, sigma[0])[:, None, None]
    Hy = kern_fft(N, sigma[1])[None, :, None]
    Hz = kern_fft(Z, sigma[2])[None, None, :]
    H = Hx * Hy * Hz
    F = np.fft.fftn(vol)
    deconv = np.fft.ifftn(F * np.conj(H) / (np.abs(H) ** 2 + lam)).real
    return deconv


def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    N, _, Z, T, _ = vel.shape[1:]
    d, _, h = map(float, spacing)
    c1d = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    X, Y = np.meshgrid(c1d, c1d, indexing="ij")
    r = np.hypot(X, Y)
    lumen = r < radius

    v0 = _refit_bg_order2(vel[0].astype(np.float64), mag[0].astype(np.float64), r, radius, d)
    v1 = _refit_bg_order2(vel[1].astype(np.float64), mag[1].astype(np.float64), r, radius, d)

    # Unwrap high-VENC with 4D Laplacian, then unwrap low-VENC against smoothed high-VENC
    v1_u = _unalias_laplacian_4d(v1, venc[1], spacing, dt)
    v1_guide = np.empty_like(v1_u)
    for c in range(3):
        for t in range(T):
            v1_guide[..., t, c] = median_filter(v1_u[..., t, c], size=(3, 3, 1))

    v0_u = np.empty_like(v0)
    for c in range(3):
        V0 = float(venc[0, c])
        k = np.rint((v1_guide[..., c] - v0[..., c]) / (2.0 * V0))
        v0_u[..., c] = v0[..., c] + 2.0 * V0 * k

    # Standard magnitude/VENC inverse-variance fusion
    fused = np.empty_like(v0)
    for c in range(3):
        w0 = (mag[0] / float(venc[0, c])) ** 2
        w1 = (mag[1] / float(venc[1, c])) ** 2
        fused[..., c] = (w0 * v0_u[..., c] + w1 * v1_u[..., c]) / np.maximum(w0 + w1, 1e-12)

    # Periodic temporal Fourier low-pass filter (keep harmonics <= 6)
    Ft = np.fft.rfft(fused, axis=3)
    freqs = np.arange(Ft.shape[3])
    taper = 1.0 / (1.0 + (freqs / 5.5) ** 4)
    fused_t = np.fft.irfft(Ft * taper[None, None, None, :, None], n=T, axis=3)

    # Standard 3D FFT Wiener deconvolution per frame/component
    out = np.empty_like(fused_t)
    for c in range(3):
        for t in range(T):
            out[..., t, c] = _wiener_deconv_3d(fused_t[..., t, c], sigma, lam=0.05)

    out[~lumen] = 0.0
    spd = np.linalg.norm(out, axis=-1, keepdims=True)
    out *= np.minimum(1.0, 2999.0 / np.maximum(spd, 1e-12))
    return out
