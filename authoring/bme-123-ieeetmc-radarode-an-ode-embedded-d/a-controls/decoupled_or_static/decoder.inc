        import numpy as np
        if not hasattr(self, '_epoch'):
            self._epoch = 0
            self._G = np.ones((2, 5), dtype=np.float64)
            self._tau = np.zeros((2, 5), dtype=np.float64)
            self._phi = np.zeros((2, 5), dtype=np.float64)
        k_fft = np.fft.rfft(kernel, n=128, axis=-1)
        h, self._G, self._tau, self._phi = _calibrate_static(
            quiet, k_fft, self._epoch, self._G, self._tau, self._phi
        )
        self._epoch += 1
        return _track_static(radar, quiet[:, :1200], h, count)


import math
import numpy as np
from scipy.signal import fftconvolve, find_peaks
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

_FFT_N = 128
_OMEGA = 2.0 * math.pi * np.arange(_FFT_N // 2 + 1, dtype=np.float64) / _FFT_N


def _eval_bank_fft(k_fft_bank, g, tau, phi):
    mult = np.exp(1j * (phi - _OMEGA * tau))
    mult[0] = math.cos(phi)
    mult[-1] = math.cos(phi - math.pi * tau)
    h = np.fft.irfft(k_fft_bank * mult, n=_FFT_N, axis=-1)[..., :65] * g
    h[..., 0] = 0.0
    h[..., -1] = 0.0
    return h


def _fit_bank_vib(k_fft_b, obs_bank, inv_var):
    tau_grid = np.linspace(-2.2, 2.2, 31)
    w = inv_var[:, None]
    mult0 = np.exp(-1j * tau_grid[:, None] * _OMEGA[None, :])
    mult0[:, 0] = 1.0
    mult0[:, -1] = np.cos(-math.pi * tau_grid)
    mult1 = 1j * mult0
    mult1[:, 0] = 0.0
    mult1[:, -1] = np.sin(math.pi * tau_grid)
    b0 = np.fft.irfft(k_fft_b[None, :, :] * mult0[:, None, :], n=_FFT_N, axis=-1)[..., :65]
    b1 = np.fft.irfft(k_fft_b[None, :, :] * mult1[:, None, :], n=_FFT_N, axis=-1)[..., :65]
    b0[..., 0] = b0[..., -1] = 0.0
    b1[..., 0] = b1[..., -1] = 0.0
    wb0, wb1 = b0 * w[None, :, :], b1 * w[None, :, :]
    g00 = np.sum(wb0 * b0, axis=(1, 2))
    g11 = np.sum(wb1 * b1, axis=(1, 2))
    g01 = np.sum(wb0 * b1, axis=(1, 2))
    y0 = np.sum(wb0 * obs_bank[None, :, :], axis=(1, 2))
    y1 = np.sum(wb1 * obs_bank[None, :, :], axis=(1, 2))
    det = np.maximum(g00 * g11 - g01 * g01, 1e-12)
    u = (g11 * y0 - g01 * y1) / det
    v = (g00 * y1 - g01 * y0) / det
    gc = np.clip(np.hypot(u, v), 0.68, 1.32)
    pc = np.clip(np.arctan2(v, u), -1.10, 1.10)
    uc, vc = gc * np.cos(pc), gc * np.sin(pc)
    sc = 2.0 * (uc * y0 + vc * y1) - (uc * uc * g00 + 2.0 * uc * vc * g01 + vc * vc * g11)
    ix = int(np.argmax(sc))
    return float(gc[ix]), float(tau_grid[ix]), float(pc[ix]), float(sc[ix])


def _calibrate_static(quiet, k_fft, epoch, G, tau, phi):
    G, tau, phi = G.copy(), tau.copy(), phi.copy()
    q_bg = quiet[:, :1200] - gaussian_filter1d(quiet[:, :1200], 10, axis=1)
    var = np.clip(np.var(np.diff(q_bg, n=3, axis=1), axis=1) / 20.0, 0.30 ** 2, 3.0 ** 2)
    q_hp = quiet - gaussian_filter1d(quiet, 10, axis=1)
    yp_all, ym_all = q_hp[:, 1248:1313], q_hp[:, 1448:1513]
    cand = np.zeros((5, 2, 3), dtype=np.float64)
    scores = np.zeros(5, dtype=np.float64)
    for j in range(5):
        sl = slice(10 * j, 10 * j + 10)
        iv = 1.0 / var[sl]
        yp, ym = yp_all[sl], ym_all[sl]
        g0, t0, p0, s0 = _fit_bank_vib(k_fft[0, 0, sl], 0.5 * (yp + ym) / 1.2, iv)
        g1, t1, p1, s1 = _fit_bank_vib(k_fft[1, 0, sl], 0.5 * (yp - ym) / 1.2, iv)
        cand[j, 0], cand[j, 1], scores[j] = (g0, t0, p0), (g1, t1, p1), s0 + s1
    switched = (0, 1, 2, 3, 4) if epoch == 0 else tuple(sorted(int(x) for x in np.argsort(scores)[-2:]))
    for j in switched:
        for b in range(2):
            G[b, j], tau[b, j], phi[b, j] = cand[j, b]
    H = np.zeros((2, 2, 50, 65), dtype=np.float64)
    for b in range(2):
        for j in range(5):
            sl = slice(10 * j, 10 * j + 10)
            H[b, :, sl, :] = _eval_bank_fft(k_fft[b, :, sl, :], G[b, j], tau[b, j], phi[b, j])
    return H, G, tau, phi


def _track_static(radar, quiet_bg, h, count):
    x = radar - gaussian_filter1d(radar, 12, axis=1)
    q = quiet_bg - gaussian_filter1d(quiet_bg, 12, axis=1)
    cov = np.cov(q) + 1e-4 * np.eye(50)
    W = np.linalg.inv(np.linalg.cholesky(cov))
    xw = W @ x
    hw = W @ h
    N = x.shape[1]
    corr = np.array([[fftconvolve(xw, v[:, ::-1], mode='same', axes=1).sum(0) for v in pair] for pair in hw])
    n0 = np.sum(hw[0, 0] ** 2)
    n1 = np.sum(hw[1, 0] ** 2)
    s0 = corr[0, 0] / max(math.sqrt(n0), 1e-6)
    s1 = corr[1, 0] / max(math.sqrt(n1), 1e-6)

    cand = find_peaks(s0, distance=16, height=4.0)[0]
    cand = cand[(cand > 65) & (cand < N - 90)]
    if len(cand) < count:
        centers = np.linspace(110, max(111, N - 135), count).astype(int)
    else:
        val = s0[cand] + maximum_filter1d(s1, 39)[np.minimum(cand + 55, N - 1)]
        gap = cand[:, None] - cand[None, :]
        trans = np.where((gap >= 82) & (gap <= 258), 0.0, -1e12)
        dp = np.where((cand >= 86) & (cand <= 165), val, -1e12)
        parents = []
        for _ in range(1, count):
            table = trans + dp[None, :]
            parents.append(np.argmax(table, axis=1))
            dp = np.max(table, axis=1) + val
        end = N - cand
        dp_end = np.where((end >= 92) & (end <= 165), dp, -1e12)
        if np.max(dp_end) < -1e10:
            centers = np.linspace(110, max(111, N - 135), count).astype(int)
        else:
            path = [int(np.argmax(dp_end))]
            for par in reversed(parents):
                path.append(int(par[path[-1]]))
            centers = cand[path[::-1]]

    # Decoupled static per-beat amplitude & delay readout (ignores memory, drift, echoes, extra motion)
    rows = np.zeros((count, 4), dtype=np.float64)
    for k, c in enumerate(centers):
        lo1, hi1 = min(N - 2, int(c) + 38), min(N - 1, int(c) + 75)
        if hi1 <= lo1:
            c1 = min(N - 2, int(c) + 55)
        else:
            c1 = lo1 + int(np.argmax(s1[lo1:hi1]))
        a0 = max(float(corr[0, 0, int(c)] / max(n0, 1e-6)), 0.1)
        a1 = max(float(corr[1, 0, c1] / max(n1, 1e-6)), 0.08)
        rows[k] = (float(c), float(c1 - c), a0, a1)
    return rows, N
