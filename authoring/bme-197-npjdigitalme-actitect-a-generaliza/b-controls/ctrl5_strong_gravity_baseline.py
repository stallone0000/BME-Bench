"""Control 5 (strong-gravity-resample-then-cancel):
An even stronger competent baseline (upper end of classical solver):
- Robust SPD + thermal calibration via IRLS/Cauchy (passes all calib checks)
- Hampel despiking + cubic spline resampling to 100 Hz (resample FIRST, then cancel)
- 16-tap causal FIR with gravity u(t) modulation (using lowpass gravity) + sliding windows with IRLS,
  WITHOUT joint off-grid bed subtraction before gap interpolation and with simpler isotropic u_a coupling
  (axis a regresses on [bed_lag, u_a * bed_lag], not full 3x3 linear map in u).
"""
from pathlib import Path
from ctrl4_strong_baseline import CAL_CODE

RES_CODE = '''import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

def _despike_and_resample(time, calibrated, t_grid):
    N = len(time)
    Y = np.empty((len(t_grid), 3), dtype=np.float64)
    for a in range(3):
        y = calibrated[:, a]
        dt1 = time[1:-1] - time[:-2]
        dt2 = time[2:] - time[1:-1]
        pred = (y[:-2] * dt2 + y[2:] * dt1) / (dt1 + dt2)
        diff = np.abs(y[1:-1] - pred)
        mad = float(np.median(diff)) + 1e-6
        bad = np.zeros(N, dtype=bool)
        bad[1:-1] = diff > max(0.35, 12.0 * mad)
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

    sos_lp = butter(3, 0.4 / 50.0, btype='lowpass', output='sos')
    u_est = sosfiltfilt(sos_lp, Y_raw, axis=0)
    u_est /= np.maximum(np.linalg.norm(u_est, axis=1, keepdims=True), 1e-6)

    sos_hp = butter(3, 0.6 / 50.0, btype='highpass', output='sos')
    Y_hp = sosfiltfilt(sos_hp, Y_raw, axis=0)
    B = _build_bed_lags(bed, max_lag=15)

    # Fit per-axis sliding-window FIR with [B, u_a * B] (32 features per axis)
    win = 9000
    hop = 3000
    V_est = np.zeros((P, 3), dtype=np.float64)
    w_sum = np.zeros(P, dtype=np.float64)
    centers = list(range(0, P, hop))
    if centers[-1] != P - 1:
        centers.append(P - 1)

    for c in centers:
        i0 = max(0, c - win // 2)
        i1 = min(P, c + win // 2)
        n_w = i1 - i0
        if n_w < 500:
            continue
        t_loc = np.linspace(-1.0, 1.0, n_w)
        blend = 0.5 * (1.0 + np.cos(np.pi * t_loc)) + 1e-3
        Bw = B[i0:i1]
        for a in range(3):
            Phi = np.hstack((Bw, Bw * u_est[i0:i1, a:a+1]))
            Phi_hp = sosfiltfilt(sos_hp, Phi, axis=0)
            yw = Y_hp[i0:i1, a]
            w_obs = np.ones(n_w, dtype=np.float64)
            reg = 1e-4 * np.eye(32)
            coef = np.zeros(32, dtype=np.float64)
            for _ in range(3):
                PtW = Phi_hp.T * w_obs[None, :]
                coef = np.linalg.solve(PtW @ Phi_hp + reg, PtW @ yw)
                res = np.abs(yw - Phi_hp @ coef)
                scale = max(float(np.median(res)) * 1.4826, 0.006)
                w_obs = np.minimum(1.0, (1.5 * scale) / np.maximum(res, 1e-9))
            V_est[i0:i1, a] += blend * (Phi @ coef)
        w_sum[i0:i1] += blend

    V_est /= np.maximum(w_sum[:, None], 1e-9)
    return Y_raw - V_est
'''

def apply(ws: Path) -> None:
    (ws / "wrist" / "calibration.py").write_text(CAL_CODE)
    (ws / "wrist" / "resampling.py").write_text(RES_CODE)
