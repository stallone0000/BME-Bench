"""Control 6 (very-strong-full-gravity-classical):
An exceptionally strong classical implementation (upper bound of standard 30-50 turn coding agent):
- Exact robust SPD + thermal ellipsoid calibration via Cauchy nonlinear least squares
- Irregular-grid 4-point Lagrange despiking + CubicSpline resampling
- Full 16-tap (0..150 ms) causal bed cancellation with full [1, u_x, u_y, u_z] linear gravity map (64 features),
  matched high-pass regression, IRLS burst masking, and smooth contact-gain interpolation across bouts
- Off-grid bed subtraction before final CubicSpline resampling onto 100 Hz grid
- Standard 20 Hz lowpass cleanup (NO iterative spline-inversion round-trip correction and NO STFT spectral shrinkage denoising).
"""
from pathlib import Path
from ctrl4_strong_baseline import CAL_CODE

RES_CODE = '''import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt


def _deglitch(t, x):
    out = x.copy()
    for j in range(3):
        y = out[:, j]
        for thr in (0.22, 0.15):
            c = np.arange(2, len(y) - 2)
            near = c[:, None] + np.array([-2, -1, 1, 2])
            offsets = t[near] - t[c, None]
            pred = np.zeros(len(c))
            noise = np.ones(len(c))
            for k in range(4):
                w = np.ones(len(c))
                for l in range(4):
                    if k != l:
                        w *= offsets[:, l] / (offsets[:, l] - offsets[:, k])
                pred += y[near[:, k]] * w
                noise += w * w
            score = np.abs(pred - y[c]) / np.sqrt(noise)
            spikes = c[(score > thr) & (score == maximum_filter1d(score, 5))]
            if len(spikes) > 0:
                keep = np.ones(len(y), dtype=bool)
                keep[spikes] = False
                y[spikes] = CubicSpline(t[keep], y[keep], bc_type="not-a-knot")(t[spikes])
    return out


def _smooth3(x, half_w):
    for _ in range(3):
        x = uniform_filter1d(x, size=2 * half_w + 1, axis=0)
    return x


def restore(time, calibrated, bed):
    clean = _deglitch(time, calibrated)
    P = len(bed)
    ticks = np.arange(P, dtype=np.float64) / 100.0
    wrist = CubicSpline(time, clean, bc_type="not-a-knot")(ticks)

    # Full 16-tap causal bed lag matrix x [1, u_x, u_y, u_z]
    lags = np.lib.stride_tricks.sliding_window_view(np.pad(bed, (15, 0)), 16)
    grav = sosfiltfilt(butter(4, 0.65, fs=100, output="sos"), wrist, axis=0)
    up = grav / np.maximum(np.linalg.norm(grav, axis=1, keepdims=True), 0.4)
    frame = np.column_stack((np.ones(P), up))
    design = (lags[:, :, None] * frame[:, None, :]).reshape(P, -1)

    high = butter(3, 1.5, fs=100, btype="highpass", output="sos")
    target = sosfiltfilt(high, wrist, axis=0)
    filtered = np.ascontiguousarray(sosfiltfilt(high, design, axis=0))

    z = filtered[::3].copy()
    reg = 1e-3 * np.eye(z.shape[1])
    trust = np.ones(P, dtype=np.float64)
    gain = np.ones(P, dtype=np.float64)
    idx_all = np.arange(P, dtype=np.float64)

    for scale in (0.055, 0.030, 0.022, 0.018, 0.018, 0.018):
        h = z * gain[::3, None]
        wt = h.T * trust[::3]
        coeff = np.linalg.solve(wt @ h + reg, wt @ target[::3])
        ref = filtered @ coeff
        resid = target - ref * gain[:, None]
        trust = 1.0 / (1.0 + np.sum(resid**2, axis=1) / (scale**2))
        quiet = _smooth3(trust, 12)
        w = trust * np.minimum(1.0, (quiet / 0.44)**4)
        energy = w * np.sum(ref * ref, axis=1)
        power = _smooth3(energy, 160)
        cross = _smooth3(w * np.sum(ref * target, axis=1), 160)
        anc = (quiet > 0.35) & (power > 1e-5) & (cross > 0)
        if anc.any():
            centers = _smooth3(idx_all * energy, 160)[anc] / power[anc]
            gain = np.interp(idx_all, centers, cross[anc] / power[anc])
            m = float(np.mean(gain))
            coeff *= m
            gain /= m

    vib = (design @ coeff) * gain[:, None]
    # Off-grid subtraction and resample
    obs_clean = clean - CubicSpline(ticks, vib, bc_type="not-a-knot")(time)
    res = CubicSpline(time, obs_clean, bc_type="not-a-knot")(ticks)
    return res
'''


def apply(ws: Path) -> None:
    (ws / "wrist" / "calibration.py").write_text(CAL_CODE)
    (ws / "wrist" / "resampling.py").write_text(RES_CODE)
