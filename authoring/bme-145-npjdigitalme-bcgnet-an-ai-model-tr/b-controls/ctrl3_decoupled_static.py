"""Control 3: Decoupled / static / naive partial implementation.

Divides by linear preload first, uses static lags 0..5 OLS witness subtraction,
fixed Butterworth bandpasses, integer 50 Hz peak detection, and cumtrapz volume.
"""
from pathlib import Path
from patch_util import patch_region

FORCE_BODY = """
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

N = len(pad)
T = N // 500
t500 = np.arange(N, dtype=np.float64) / 500.0
t4 = np.arange(len(preload), dtype=np.float64) / 4.0

# Naive: divide by linear preload BEFORE removing drift or vibration
p500 = np.interp(t500, t4, preload.astype(np.float64))
y = pad.astype(np.float64) / np.clip(p500, 0.5, 1.5)
w = witness.astype(np.float64)

# Static lags 0..5 only, ignoring preload slope and lags 6..20
X = np.column_stack([w if k == 0 else np.concatenate([np.zeros(k), w[:-k]]) for k in range(6)])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
clean = y - X @ coef

sos_f = butter(4, [0.08, 0.60], btype="bandpass", fs=500.0, output="sos")
flow500 = sosfiltfilt(sos_f, clean)
flow2 = np.clip(flow500[::250], -5.0, 5.0).astype(np.float32)

sos_c = butter(4, [0.85, 22.0], btype="bandpass", fs=500.0, output="sos")
card500 = sosfiltfilt(sos_c, clean)
card50 = np.clip(resample_poly(card500, 1, 10), -3.0, 3.0).astype(np.float32)

sos_s = butter(4, [30.0, 195.0], btype="bandpass", fs=500.0, output="sos")
snore500 = sosfiltfilt(sos_s, clean)
snore400 = np.clip(resample_poly(snore500, 4, 5), -3.0, 3.0).astype(np.float32)

return flow2, card50, snore400
"""

TRANSFER_BODY = """
import numpy as np
from scipy.signal import find_peaks
from scipy.integrate import cumulative_trapezoid

f = flow.astype(np.float64)
c = cardiac.astype(np.float64)
T = len(f) // 2
t2 = np.arange(len(f), dtype=np.float64) / 2.0
t4 = np.arange(4 * T, dtype=np.float64) / 4.0

# Integer-sample 50 Hz peak detection
prom = max(0.15, 0.35 * np.std(c))
peaks, _ = find_peaks(c, distance=18, prominence=prom)
if len(peaks) >= 2:
    jt = peaks.astype(np.float64) / 50.0
    rr = np.interp(t4, jt[1:], np.diff(jt))
    hr = np.clip(60.0 / np.clip(rr, 0.3, 2.0), 30.0, 180.0)
else:
    hr = np.full(4 * T, 70.0)

v2 = cumulative_trapezoid(1.5 * f, dx=0.5, initial=0.0)
v2 = v2 - np.polyval(np.polyfit(t2, v2, 1), t2)
v4 = np.interp(t4, t2, v2)
sd = np.std(v4)
v4 = (v4 - np.mean(v4)) / (sd if sd > 1e-8 else 1.0)
v4 = np.clip(v4, -5.0, 5.0)
return hr.astype(np.float32), v4.astype(np.float32)
"""

patch_region(Path("/workspace/extractors.py"), FORCE_BODY)
patch_region(Path("/workspace/model.py"), TRANSFER_BODY)
