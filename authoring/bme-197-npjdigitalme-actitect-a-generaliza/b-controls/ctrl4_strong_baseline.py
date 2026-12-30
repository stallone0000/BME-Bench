"""Control 4 (strong-competent-baseline):
A genuinely strong, bug-free classical implementation:
- Full robust SPD + thermal ellipsoid calibration via IRLS + Gauss-Newton (passes all calib checks!)
- Robust Hampel/second-difference impulsive spike detection & removal
- Cubic spline resampling onto 100 Hz grid
- Strong classical sliding-window 16-tap causal FIR adaptive bed cancellation with IRLS/Huber burst masking
  (handles causal 150 ms memory + slow contact drift via overlapping windows,
   but lacks explicit gravity-direction u(t) modulation and joint off-grid bed subtraction across gaps).
"""
from pathlib import Path

CAL_CODE = '''import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import least_squares
from dataclasses import dataclass

@dataclass(frozen=True)
class CalibParams:
    calibration_cube_range_threshold: float = .3
    min_num_stat_samples: int = 50
    window_size: str = '10s'
    stationary_std_tolerance: float = .015

def _unpack_spd(p):
    # Symmetric 3x3 from 6 params (upper/lower)
    L = np.array([
        [p[0], p[3], p[4]],
        [p[3], p[1], p[5]],
        [p[4], p[5], p[2]],
    ], dtype=np.float64)
    return L

def calibrate(epochs):
    epochs = np.asarray(epochs, dtype=np.float64)
    # Stage 1: std filter
    stds = np.max(epochs[:, 3:6], axis=1)
    mask = stds < 0.018
    if np.sum(mask) < 40:
        mask = stds < np.percentile(stds, 75)
    r = epochs[mask, :3]
    dT = epochs[mask, 6] - 30.0

    # Stage 2: Robust nonlinear least squares directly on C = [L (sym 6), cb (3), ck (3)]
    # minimizing ||L r + cb + ck dT|| - 1 with soft_l1 -> Cauchy loss to reject low-var outliers!
    p0 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def resid(p):
        L = _unpack_spd(p[:6])
        cb = p[6:9]
        ck = p[9:12]
        x = r @ L.T + cb[None, :] + dT[:, None] * ck[None, :]
        return np.linalg.norm(x, axis=1) - 1.0

    res1 = least_squares(resid, p0, loss='soft_l1', f_scale=0.01, max_nfev=200)
    # Keep tight inliers and refit with tighter Cauchy loss
    res2 = least_squares(resid, res1.x, loss='cauchy', f_scale=0.0025, max_nfev=300)
    p = res2.x
    L = _unpack_spd(p[:6])
    # Project L strictly to symmetric positive definite in [0.75, 1.25]
    L = 0.5 * (L + L.T)
    vals, vecs = np.linalg.eigh(L)
    vals = np.clip(vals, 0.76, 1.24)
    L = vecs @ np.diag(vals) @ vecs.T
    L = 0.5 * (L + L.T)
    C = np.zeros((3, 5), dtype=np.float64)
    C[:, :3] = L
    C[:, 3] = p[6:9]
    C[:, 4] = p[9:12]
    return C
'''

RES_CODE = '''import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

def _despike_and_resample(time, calibrated, t_grid):
    # Detect isolated single-axis spikes via local 3-point prediction residual + MAD
    N = len(time)
    Y = np.empty((len(t_grid), 3), dtype=np.float64)
    for a in range(3):
        y = calibrated[:, a]
        # Linear interpolation of neighbors for interior points
        dt1 = time[1:-1] - time[:-2]
        dt2 = time[2:] - time[1:-1]
        pred = (y[:-2] * dt2 + y[2:] * dt1) / (dt1 + dt2)
        diff = np.abs(y[1:-1] - pred)
        mad = float(np.median(diff)) + 1e-6
        bad = np.zeros(N, dtype=bool)
        bad[1:-1] = diff > max(0.35, 12.0 * mad)
        # Keep endpoints
        bad[0] = False
        bad[-1] = False
        good = ~bad
        cs = CubicSpline(time[good], y[good], bc_type='not-a-knot')
        Y[:, a] = cs(t_grid)
    return Y

def _build_bed_lags(bed, max_lag=15):
    P = len(bed)
    B = np.zeros((P, max_lag + 1), dtype=np.float64)
    B[:, 0] = bed
    for l in range(1, max_lag + 1):
        B[l:, l] = bed[:-l]
    return B

def restore(time, calibrated, bed):
    P = len(bed)
    t_grid = np.arange(P, dtype=np.float64) / 100.0
    Y_raw = _despike_and_resample(time, calibrated, t_grid)

    # High-pass to isolate >0.6 Hz for regression (so gravity DC does not bias FIR)
    sos_hp = butter(3, 0.6 / 50.0, btype='highpass', output='sos')
    Y_hp = sosfiltfilt(sos_hp, Y_raw, axis=0)
    B = _build_bed_lags(bed, max_lag=15)
    B_hp = sosfiltfilt(sos_hp, B, axis=0)

    # Sliding overlapping 45-second windows with Huber IRLS to adapt to drift & mask active bursts
    # (Classic strong adaptive FIR baseline without explicit gravity u(t) coupling)
    win = 4500
    hop = 1500
    V_est = np.zeros((P, 3), dtype=np.float64)
    w_sum = np.zeros(P, dtype=np.float64)
    centers = list(range(0, P, hop))
    if centers[-1] != P - 1:
        centers.append(P - 1)

    for c in centers:
        i0 = max(0, c - win // 2)
        i1 = min(P, c + win // 2)
        if i1 - i0 < 500:
            continue
        Bw = B_hp[i0:i1]
        B_raw_w = B[i0:i1]
        Yw = Y_hp[i0:i1]

        # Robust IRLS per window
        n_w = i1 - i0
        w_obs = np.ones(n_w, dtype=np.float64)
        coef = np.zeros((16, 3), dtype=np.float64)
        reg = 1e-4 * np.eye(16)
        for _ in range(3):
            BtW = Bw.T * w_obs[None, :]
            coef = np.linalg.solve(BtW @ Bw + reg, BtW @ Yw)
            res = Yw - Bw @ coef
            rn = np.linalg.norm(res, axis=1)
            scale = max(float(np.median(rn)) * 1.4826, 0.008)
            w_obs = np.minimum(1.0, (1.5 * scale) / np.maximum(rn, 1e-9))

        # Raised-cosine blending weight across window
        t_loc = np.linspace(-1.0, 1.0, n_w)
        blend = 0.5 * (1.0 + np.cos(np.pi * t_loc)) + 1e-3
        V_est[i0:i1] += blend[:, None] * (B_raw_w @ coef)
        w_sum[i0:i1] += blend

    V_est /= np.maximum(w_sum[:, None], 1e-9)
    return Y_raw - V_est
'''

def apply(ws: Path) -> None:
    (ws / "wrist" / "calibration.py").write_text(CAL_CODE)
    (ws / "wrist" / "resampling.py").write_text(RES_CODE)
