"""Control 4: Strong competent classical baseline.

A clean, bug-free, full classical implementation:
- PCHIP preload interpolation (4 Hz -> 500 Hz)
- Joint 42-feature preload-affine causal FIR (lags 0..20) witness subtraction + drift highpass BEFORE preload division
- Standard zero-phase Butterworth band separation for flow, cardiac, snore
- 3-point parabolic sub-sample J-peak localization on 50 Hz cardiac
- Highpassed cumulative_trapezoid + linear interpolation (2 Hz -> 4 Hz) for respiratory volume
"""
from pathlib import Path
from patch_util import patch_region

FORCE_BODY = """
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfiltfilt, resample_poly

N = len(pad)
T = N // 500
t500 = np.arange(N, dtype=np.float64) / 500.0
t4 = np.arange(len(preload), dtype=np.float64) / 4.0

# Shape-preserving preload interpolation (bounded)
p_interp = PchipInterpolator(t4, preload.astype(np.float64), extrapolate=True)
p500 = np.clip(p_interp(t500), 0.5, 1.5)

y = pad.astype(np.float64)
w = witness.astype(np.float64)

# Highpass both pad and witness features gently above 0.06 Hz to fit affine taps cleanly
sos_hp_fit = butter(4, 0.08, btype="highpass", fs=500.0, output="sos")
y_fit = sosfiltfilt(sos_hp_fit, y)

cols_raw = []
cols_fit = []
for tau in range(21):
    ws = w if tau == 0 else np.concatenate([np.zeros(tau, dtype=np.float64), w[:-tau]])
    pws = p500 * ws
    cols_raw.append(ws)
    cols_raw.append(pws)
    cols_fit.append(sosfiltfilt(sos_hp_fit, ws))
    cols_fit.append(sosfiltfilt(sos_hp_fit, pws))

Xf = np.column_stack(cols_fit)
Xr = np.column_stack(cols_raw)
# Ridge-regularized affine 42-tap OLS
A = Xf.T @ Xf + 1e-3 * np.eye(Xf.shape[1])
b = Xf.T @ y_fit
theta = np.linalg.solve(A, b)
y_novib = y - Xr @ theta

# Remove slow pad drift (<0.06 Hz) BEFORE dividing by preload
sos_drift = butter(4, 0.07, btype="highpass", fs=500.0, output="sos")
y_nodrift = sosfiltfilt(sos_drift, y_novib)
phys = y_nodrift / p500

# Standard Butterworth band separation
sos_flow = butter(4, [0.07, 0.72], btype="bandpass", fs=500.0, output="sos")
flow500 = sosfiltfilt(sos_flow, phys)
flow2 = np.clip(flow500[::250], -5.0, 5.0).astype(np.float32)

sos_card = butter(4, [0.75, 24.0], btype="bandpass", fs=500.0, output="sos")
card500 = sosfiltfilt(sos_card, phys)
card50 = np.clip(resample_poly(card500, 1, 10, padtype="constant", cval=0.0), -3.0, 3.0).astype(np.float32)

sos_snore = butter(4, [28.0, 198.0], btype="bandpass", fs=500.0, output="sos")
snore500 = sosfiltfilt(sos_snore, phys)
snore400 = np.clip(resample_poly(snore500, 4, 5, padtype="constant", cval=0.0), -3.0, 3.0).astype(np.float32)

return flow2, card50, snore400
"""

TRANSFER_BODY = """
import numpy as np
from scipy.signal import find_peaks, butter, sosfiltfilt
from scipy.integrate import cumulative_trapezoid

f = flow.astype(np.float64)
c = cardiac.astype(np.float64)
T = len(f) // 2
t2 = np.arange(len(f), dtype=np.float64) / 2.0
t4 = np.arange(4 * T, dtype=np.float64) / 4.0

# Competent 50 Hz peak detection + 3-point parabolic sub-sample interpolation
prom = max(0.18, 1.2 * np.std(c))
peaks, _ = find_peaks(c, distance=18, prominence=prom, height=0.22)
j_times = []
for k in peaks:
    if 0 < k < len(c) - 1:
        denom = c[k - 1] - 2.0 * c[k] + c[k + 1]
        delta = 0.5 * (c[k - 1] - c[k + 1]) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        j_times.append((k + delta) / 50.0)
    else:
        j_times.append(k / 50.0)
j_times = np.asarray(j_times, dtype=np.float64)

if len(j_times) >= 2:
    rr = np.interp(t4, j_times[1:], np.diff(j_times))
    hr = np.clip(60.0 / np.clip(rr, 60.0 / 180.0, 60.0 / 30.0), 30.0, 180.0)
else:
    hr = np.full(4 * T, 70.0)

# Competent cumtrapz + zero-phase highpass detrend + linear interp to 4 Hz
v2 = cumulative_trapezoid(1.5 * f, dx=0.5, initial=0.0)
sos_hp = butter(3, 0.05, btype="highpass", fs=2.0, output="sos")
v2 = sosfiltfilt(sos_hp, v2)
v4 = np.interp(t4, t2, v2)
sd = np.std(v4, ddof=0)
v4 = (v4 - np.mean(v4)) / (sd if sd > 1e-8 else 1.0)
v4 = np.clip(v4, -5.0, 5.0)
return hr.astype(np.float32), v4.astype(np.float32)
"""

patch_region(Path("/workspace/extractors.py"), FORCE_BODY)
patch_region(Path("/workspace/model.py"), TRANSFER_BODY)
