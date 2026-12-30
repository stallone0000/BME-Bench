        import numpy as np
        if not hasattr(self, '_epoch'):
            self._epoch = 0
            self._G = np.ones((2, 5), dtype=np.float64)
            self._tau = np.zeros((2, 5), dtype=np.float64)
            self._phi = np.zeros((2, 5), dtype=np.float64)
        k_fft = np.fft.rfft(kernel, n=128, axis=-1)
        h, self._G, self._tau, self._phi = _calibrate_r2_quiet(
            quiet, k_fft, self._epoch, self._G, self._tau, self._phi
        )
        self._epoch += 1
        return _track_r2_classical(radar, quiet[:, :1200], h, count)


import math
import numpy as np
from scipy.signal import fftconvolve, find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.optimize import minimize_scalar

_FFT_N = 128
_OMEGA = 2.0 * math.pi * np.arange(_FFT_N // 2 + 1, dtype=np.float64) / _FFT_N
_BANK_OF_RX = np.arange(50, dtype=np.int64) // 10


def _eval_bank_fft(k_fft_bank, g, tau, phi):
    mult = np.exp(1j * (phi - _OMEGA * tau))
    mult[0] = math.cos(phi)
    mult[-1] = math.cos(phi - math.pi * tau)
    h = np.fft.irfft(k_fft_bank * mult, n=_FFT_N, axis=-1)[..., :65] * g
    h[..., 0] = 0.0
    h[..., -1] = 0.0
    return h


def _fit_bank_vib(k_fft_b, obs_bank, inv_var):
    tau_grid = np.linspace(-2.2, 2.2, 45)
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


def _calibrate_r2_quiet(quiet, k_fft, epoch, G, tau, phi):
    G, tau, phi = G.copy(), tau.copy(), phi.copy()
    q_bg = quiet[:, :1200] - gaussian_filter1d(quiet[:, :1200], 10, axis=1)
    var = np.clip(np.var(np.diff(q_bg, n=3, axis=1), axis=1) / 20.0, 0.30 ** 2, 3.0 ** 2)
    q_hp = quiet - gaussian_filter1d(quiet, 10, axis=1)
    yp_all = q_hp[:, 1248:1313]
    ym_all = q_hp[:, 1448:1513]

    cand = np.zeros((5, 2, 3), dtype=np.float64)
    scores = np.zeros(5, dtype=np.float64)
    for j in range(5):
        sl = slice(10 * j, 10 * j + 10)
        iv = 1.0 / var[sl]
        yp, ym = yp_all[sl], ym_all[sl]
        # Downweight top 3 highest-energy channels (pilot interference guard)
        e_ch = np.maximum(np.sum(yp ** 2, axis=1), np.sum(ym ** 2, axis=1)) * iv
        ord_ch = np.argsort(e_ch)
        w = iv.copy()
        w[ord_ch[7:]] *= 0.05
        g0, t0, p0, s0 = _fit_bank_vib(k_fft[0, 0, sl], 0.5 * (yp + ym) / 1.2, w)
        g1, t1, p1, s1 = _fit_bank_vib(k_fft[1, 0, sl], 0.5 * (yp - ym) / 1.2, w)
        cand[j, 0] = (g0, t0, p0)
        cand[j, 1] = (g1, t1, p1)
        scores[j] = s0 + s1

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


def _track_r2_classical(radar, quiet_bg, h, count):
    x = radar - gaussian_filter1d(radar, 12, axis=1)
    q = quiet_bg - gaussian_filter1d(quiet_bg, 12, axis=1)
    # 4D quiet spatial covariance whitening + broadband HF burst downweighting
    cov = np.cov(q) + 1e-4 * np.eye(50)
    W = np.linalg.inv(np.linalg.cholesky(cov))
    xw = W @ x
    hw = W @ h

    # Broadband burst suppression via 3rd-order finite differences (classical HF gating)
    hf = np.diff(xw, n=3, axis=1, prepend=xw[:, :3]) / math.sqrt(20.0)
    hf_e = uniform_filter1d(hf ** 2, size=21, axis=1)
    xw = xw / np.sqrt(np.where(hf_e > 3.2, hf_e, 1.0))

    N = x.shape[1]
    corr = np.array([[fftconvolve(xw, v[:, ::-1], mode='same', axes=1).sum(0) for v in pair] for pair in hw])
    score = np.array([c[0] / max(float(np.linalg.norm(v[0])), 1e-6) for c, v in zip(corr, hw)])

    cand = find_peaks(score[0], distance=14, height=5.0)[0]
    cand = cand[(cand > 65) & (cand < N - 90)]
    if len(cand) < count:
        centers = np.linspace(110, max(111, N - 135), count).astype(int)
    else:
        s1_win = maximum_filter1d(score[1], 39)
        value = score[0, cand] + s1_win[np.minimum(cand + 55, N - 1)]
        gap = cand[:, None] - cand[None, :]
        trans = np.where((gap >= 82) & (gap <= 258), 0.0, -1e12)
        dp = np.where((cand >= 86) & (cand <= 165), value, -1e12)
        parents = []
        for _ in range(1, count):
            table = trans + dp[None, :]
            parents.append(np.argmax(table, axis=1))
            dp = np.max(table, axis=1) + value
        end = N - cand
        dp_end = np.where((end >= 92) & (end <= 165), dp, -1e12)
        if np.max(dp_end) < -1e10:
            centers = np.linspace(110, max(111, N - 135), count).astype(int)
        else:
            path = [int(np.argmax(dp_end))]
            for par in reversed(parents):
                path.append(int(par[path[-1]]))
            centers = cand[path[::-1]]

    def fit(data, H_b, start, stop):
        if stop <= start:
            stop = start + 1
        Y = np.lib.stride_tricks.sliding_window_view(data, 65, axis=1)[:, start:stop + 2]
        dots = np.einsum('ctk,bck->tb', Y, H_b)
        gram = np.einsum('bct,dct->bd', H_b, H_b) + 1e-9 * np.eye(H_b.shape[0])
        cross = np.einsum('bct,dct->bd', H_b[:, :, 1:], H_b[:, :, :-1])
        merit = np.sum((dots @ np.linalg.inv(gram)) * dots, axis=1)
        merit[dots[:, 0] < 0] = 0.0
        j = int(np.argmax(merit))

        def solve(z):
            f = z % 1.0
            i = min(int(z), len(dots) - 2)
            v = (1.0 - f) * dots[i] + f * dots[i + 1]
            G = ((1.0 - f) ** 2 + f * f) * gram + f * (1.0 - f) * (cross + cross.T)
            a = np.linalg.solve(G, v)
            return float(v @ a), a

        z = float(minimize_scalar(lambda z: -solve(z)[0], bounds=(max(0, j - 1), min(len(dots) - 2, j + 1)), method='bounded').x)
        power, a = solve(z)
        pred = np.zeros_like(data)
        i = int(z) + start
        packet = np.einsum('b,bct->ct', a, H_b)
        if 0 <= i and i + 66 <= data.shape[1]:
            pred[:, i:i + 65] = (1.0 - z % 1.0) * packet
            pred[:, i + 1:i + 66] += (z % 1.0) * packet
        return start + z, a, pred, power

    data = np.pad(xw, ((0, 0), (40, 140)))

    def local(c, p=None):
        A, B = hw if p is None else hw[:, :1] + p * hw[:, 1:]
        c_idx = int(np.clip(c, 8, N - 8))
        block = data[:, c_idx:c_idx + 175]
        r_loc, a, primary, _ = fit(block, A, 4, 12)
        rem = block - primary
        echo = 0.0
        for _ in range(2):
            t_loc, b, secondary, _ = fit(rem - echo, B, 44, 82)
            _, e, echo, power = fit(rem - secondary, hw[0], 45, 76)
            if power < 40.0 or e[0] < 0.15:
                echo = 0.0
        return (c_idx - 8) + r_loc, t_loc - r_loc, a, b

    first = [local(c) for c in centers]
    angle = np.array([
        (a[0] * a[1] + b[0] * b[1]) / max(a[0] ** 2 + b[0] ** 2, 1e-6)
        for _, _, a, b in first
    ])
    if len(angle) >= 7:
        smooth = np.clip(savgol_filter(angle, 7, 2), -1.0, 1.0)
    else:
        smooth = np.clip(angle, -1.0, 1.0)
    rows = np.array([[r, lag, a[0], b[0]] for r, lag, a, b in (local(c, p) for c, p in zip(centers, smooth))], dtype=np.float64)
    return rows, N
