"""Control 5: ultra-strong-competent-baseline.
A genuinely strong, bug-free multi-stage classical/ML solver:
- Multi-layer quadratic ridge inverse of frozen Encoder tokens -> 50 Hz sensor voltage
- Spectral line attenuation + jump/contact-loss quality weighting
- Iteratively reweighted Huber spatial separation with explicit frontal ocular component
  (using nominal maps + ocular pattern, WITHOUT cross-epoch recurring-pulse subspace recovery)
- AR(1) temporal whitening + 4-phase multiscale CubicSpline prototype matching + peak detection
"""

CLASSIFIER_EXT = '''    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        cache = getattr(LatentActivityReducer, "_ctrl5_cache", None)
        if cache is None:
            from encoder import Encoder
            enc = Encoder()
            rng = np.random.default_rng(7711)
            x = rng.standard_normal((48, 8, 1000))
            f = np.fft.rfftfreq(1000, 1.0 / 200.0)
            x = np.fft.irfft(np.fft.rfft(x) / ((1.0 + (f / 7.0) ** 2) ** 0.6))
            x *= rng.uniform(10.0, 50.0, (48, 8, 1)) / (x.std() + 1e-8)
            x = np.clip(x, -120.0, 120.0).astype(np.float32)
            a = enc(x).transpose(4, 0, 2, 3, 1, 5).reshape(8, -1, 48).astype(np.float64)
            y50 = x.reshape(48, 8, 250, 4).mean(-1).transpose(1, 0, 2).reshape(8, -1, 1).astype(np.float64)
            mu = a.mean(1, keepdims=True)
            sd = a.std(1, keepdims=True) + 1e-6
            b = (a - mu) / sd
            h = np.concatenate([np.ones_like(b[:, :, :1]), b, b[:, :, :24] ** 2], axis=2)
            ht = h.transpose(0, 2, 1)
            w = np.linalg.solve(ht @ h + 0.05 * np.eye(h.shape[2]), ht @ y50)
            cache = (mu, sd, w)
            LatentActivityReducer._ctrl5_cache = cache

        mu, sd, w = cache
        a = tokens.transpose(4, 0, 2, 3, 1, 5).reshape(8, -1, 48).astype(np.float64)
        b = (a - mu) / sd
        h = np.concatenate([np.ones_like(b[:, :, :1]), b, b[:, :, :24] ** 2], axis=2)
        v = (h @ w).reshape(8, len(tokens), 250).transpose(1, 0, 2)
        return v
'''

DECODER_SRC = '''import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline


def reconstruct(features, maps, prototype):
    """Return two source time series per epoch in microvolts."""
    x = np.asarray(features, dtype=np.float64)
    B = x.shape[0]

    # Local jump/contact-loss quality weights
    delta = np.diff(x, axis=2, prepend=x[:, :, :1])
    jump = maximum_filter1d(np.abs(delta), 9, axis=2)
    pwr = uniform_filter1d(delta ** 2, 17, axis=2).clip(0.0)
    q = 1.0 / (1.0 + (jump / 110.0) ** 6 + (pwr / 720.0) ** 2)
    q *= np.where(pwr < 0.6, 0.01, 1.0)

    # Mild narrowband alpha attenuation
    fft = np.fft.rfft(x, axis=-1)
    p = np.abs(fft) ** 2
    base = np.median(p[:, :, 37:66], axis=2, keepdims=True)
    fft[:, :, 37:66] /= (1.0 + (p[:, :, 37:66] / (base + 1.0) / 10.0) ** 2) ** 0.45
    xb = np.fft.irfft(fft, n=250, axis=-1).transpose(0, 2, 1)  # (B, 250, 8)
    qt = q.transpose(0, 2, 1)

    # Huber IRLS with nominal maps + frontal ocular component (no recurring-pulse subspace)
    eye = np.array([1.0, 0.42, 0.17, 0.06, 1.0, 0.42, 0.17, 0.06], dtype=np.float64)
    A = np.column_stack((maps, eye))  # (8, 3)
    w = qt.copy()
    pen = np.diag([0.025, 0.025, 0.035])[None, None, :, :]
    for _ in range(4):
        normal = np.einsum("btc,ci,cj->btij", w, A, A)
        rhs = (w * xb) @ A
        v = np.linalg.solve(normal + pen, rhs[..., None])[..., 0]
        err = xb - v @ A.T
        w = qt / (1.0 + (err / 22.0) ** 2)

    src = v[:, :, :2].transpose(0, 2, 1)  # (B, 2, 250)

    # 4-phase multiscale matched-filter reconstruction (without slow-rebound residual fit)
    out = np.zeros((B, 2, 1000), dtype=np.float64)
    for s in range(2):
        f = CubicSpline(np.arange(-32, 69), prototype[s], extrapolate=False)
        offsets = np.arange(-40, 84)
        scales = np.geomspace(0.65, 1.50, 11)
        grid = (offsets[None, None, :] - np.arange(4)[None, :, None]) / scales[:, None, None]
        wave = np.nan_to_num(f(grid)).reshape(-1, 124)
        short = wave.reshape(-1, 31, 4).mean(-1)
        diff = short.copy()
        diff[:, 1:] -= 0.75 * short[:, :-1]
        norms = np.linalg.norm(diff, axis=1) + 1e-8
        templates = diff / norms[:, None]

        sig = src[:, s].copy()
        sig[:, 1:] -= 0.75 * src[:, s, :-1]
        padded = np.pad(sig, ((0, 0), (10, 20)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, 31, axis=1)
        scores = patches.reshape(-1, 31) @ templates.T
        best_idx = scores.argmax(axis=1)
        best_sc = scores[np.arange(len(scores)), best_idx].reshape(B, 250)
        best_idx = best_idx.reshape(B, 250)

        buf = np.zeros((B, 1120), dtype=np.float64)
        for b in range(B):
            for t in find_peaks(best_sc[b], height=22.0, distance=14)[0]:
                seg = patches[b, t]
                proj = best_sc[b, t] / (np.linalg.norm(seg[7:18]) + 1e-6)
                if proj < 0.45:
                    continue
                idx = best_idx[b, t]
                amp = min(105.0, best_sc[b, t] / norms[idx])
                conf = np.clip((best_sc[b, t] - 22.0) / 10.0, 0.0, 1.0)
                buf[b, t * 4 : t * 4 + 124] += conf * amp * wave[idx]
        out[:, s] = np.clip(buf[:, 40:1040], -115.0, 115.0)
    return out.astype(np.float32)
'''
