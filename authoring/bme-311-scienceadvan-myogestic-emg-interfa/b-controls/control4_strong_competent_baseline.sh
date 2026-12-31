#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong-competent-baseline — high-pass 25-450Hz, short+medium window RMS & variance,
# spatial-inverse deblurring, rest-noise subtraction, power-space NNLS/ridge regression,
# winsorized bad-channel attenuation, adaptive EWMA smoothing, servo lead compensation, exact safety projection.
# (Competent classical EMG engineering, WITHOUT full signed cross-channel covariance / online circumferential shift tracking / subspace involuntary rejection.)
python3 - <<'PY'
import pathlib

feat_path = pathlib.Path("/workspace/recipes/features.py")
raw = feat_path.read_text()
prefix = raw[: raw.index("# Extension point\n") + len("# Extension point\n")]
feat_path.write_text(prefix + '''from scipy.signal import butter, filtfilt

_HP_SOS = butter(3, 25.0 / 1000.0, btype="highpass", output="sos")
_LP_SOS = butter(2, 420.0 / 1000.0, btype="lowpass", output="sos")

# Precompute inverse of Stream.push spatial kernel S
def _build_spatial_inv():
    S = np.zeros((32, 32), dtype=np.float64)
    for c in range(2):
        for r in range(16):
            i = 16 * c + r
            S[i, i] += 0.5 / 4.0
            S[i, 16 * (1 - c) + r] += 1.0 / 4.0
            S[i, 16 * c + ((r - 1) % 16)] += 1.0 / 4.0
            S[i, 16 * c + ((r + 1) % 16)] += 1.0 / 4.0
    return np.linalg.inv(S)

_S_INV = _build_spatial_inv()

def describe(emg, envelope):
    """High-pass filtered, spatially unblurred short- and medium-window EMG energy features."""
    x = np.asarray(emg, dtype=np.float64)
    # Undo spatial blur from Stream.push
    u = _S_INV @ x
    # Remove DC / low-frequency motion artifacts (<25 Hz) cleanly via zero-phase HPF inside window
    from scipy.signal import sosfiltfilt
    hp = sosfiltfilt(_HP_SOS, u, axis=1)
    # Short window (current tick: last 72 samples) & medium window (last 144 samples)
    w1 = hp[:, -72:]
    w2 = hp[:, -144:]
    var1 = np.mean(w1 * w1, axis=1)
    rms1 = np.sqrt(np.maximum(var1, 0.0))
    var2 = np.mean(w2 * w2, axis=1)
    rms2 = np.sqrt(np.maximum(var2, 0.0))
    # High-band ratio (120-400Hz) for basic spectral cue
    diff1 = np.diff(w1, axis=1)
    wl1 = np.mean(np.abs(diff1), axis=1)
    return np.concatenate([var1, rms1, var2, rms2, wl1]).astype(np.float64)
''')

filt_path = pathlib.Path("/workspace/outputs/filters.py")
raw_f = filt_path.read_text()
prefix_f = raw_f[: raw_f.index("# Extension point\n") + len("# Extension point\n")]
filt_path.write_text(prefix_f + '''from scipy.optimize import nnls


def _project_safe(u, prev):
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    u = np.clip(u, prev - 0.20, prev + 0.20)
    u = np.clip(u, 0.0, 1.0)
    s = float(np.sum(u))
    if s > 2.6:
        # Project onto sum(u) <= 2.6 while preserving bounds and slew
        lo = np.maximum(0.0, prev - 0.20)
        hi = np.minimum(1.0, prev + 0.20)
        excess = s - 2.6
        for _ in range(12):
            room = u - lo
            tot_room = float(np.sum(room))
            if tot_room <= 1e-12 or excess <= 1e-12:
                break
            u = u - room * min(1.0, excess / tot_room)
            u = np.clip(u, lo, hi)
            excess = float(np.sum(u)) - 2.6
    return u


class Controller:
    def __init__(self, records, targets):
        R = np.asarray(records, dtype=np.float64)
        Y = np.asarray(targets, dtype=np.float64)
        # Features from describe: [var1(32), rms1(32), var2(32), rms2(32), wl1(32)] starting at col 32
        var1 = R[:, 32:64]
        rms1 = R[:, 64:96]

        # Estimate baseline noise variance per channel from rest ticks
        rest_mask = np.max(Y, axis=1) < 1e-6
        if np.sum(rest_mask) >= 10:
            self.noise_var = np.median(var1[rest_mask], axis=0)
        else:
            self.noise_var = np.percentile(var1, 10, axis=0)

        # Fit per-digit power templates A (32 x 4) such that excess_var ≈ A @ (y^2)
        exc_var = np.maximum(var1 - self.noise_var[None, :], 0.0)
        Y2 = Y * Y
        reg = 1e-3 * np.eye(4, dtype=np.float64)
        # Ridge fit for power templates
        A = np.linalg.solve(Y2.T @ Y2 + reg, Y2.T @ exc_var).T  # (32, 4)
        self.A = np.maximum(A, 0.0)
        # Channel peak calibration scale for outlier detection
        self.cal_ch_max = np.maximum(np.percentile(var1, 98, axis=0), 1e-5)

        # Also fit a regularized linear fine-tuning map from sqrt(nnls_alpha) to y
        preds = np.zeros_like(Y)
        for i in range(Y.shape[0]):
            alpha, _ = nnls(self.A, exc_var[i])
            preds[i] = np.sqrt(np.maximum(alpha, 0.0))
        self.gain_cal = np.ones(4, dtype=np.float64)
        for d in range(4):
            m = Y[:, d] > 0.15
            if np.sum(m) >= 5:
                num = float(np.dot(preds[m, d], Y[m, d]))
                den = float(np.dot(preds[m, d], preds[m, d])) + 1e-8
                self.gain_cal[d] = float(np.clip(num / den, 0.75, 1.35))

        self.last_u = np.zeros(4, dtype=np.float64)
        self.u_hist = [np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float64)]
        self.state = np.zeros(4, dtype=np.float64)
        self.noise_est = self.noise_var.copy()
        self.tick = 0

    def step(self, record):
        r = np.asarray(record, dtype=np.float64)
        var1 = r[32:64]

        # Mild online noise floor update during low-energy ticks
        if float(np.median(var1 / np.maximum(self.cal_ch_max, 1e-6))) < 0.08:
            self.noise_est = 0.96 * self.noise_est + 0.04 * np.minimum(var1, 4.0 * self.noise_var)

        # Robustly downweight outlier channels (bad contact with huge variance)
        ratio = var1 / np.maximum(self.cal_ch_max, 1e-6)
        weights = np.where(ratio > 3.0, 0.05, 1.0)
        exc = np.maximum(var1 - self.noise_est, 0.0)

        w_sqrt = np.sqrt(weights)
        alpha, _ = nnls(self.A * w_sqrt[:, None], exc * w_sqrt)
        y_raw = np.sqrt(np.maximum(alpha, 0.0)) * self.gain_cal
        # Soft threshold tiny noise floor
        y_raw = np.where(y_raw < 0.03, 0.0, y_raw)
        y_raw = np.clip(y_raw, 0.0, 1.0)

        # Adaptive temporal filter: slower during holds, faster during large transitions
        diff = np.abs(y_raw - self.state)
        alpha_t = np.clip(0.18 + 2.8 * diff, 0.18, 0.85)
        self.state = (1.0 - alpha_t) * self.state + alpha_t * y_raw

        # Servo lead compensation for GaussianFilter(3, 1.0)
        if self.tick == 0:
            u_cmd = self.state.copy()
        elif self.tick == 1:
            w0 = 1.0 / (1.0 + np.exp(-0.5))
            w1 = np.exp(-0.5) / (1.0 + np.exp(-0.5))
            u_cmd = (self.state - w1 * self.u_hist[-1]) / w0
        else:
            denom = 1.0 + np.exp(-0.5) + np.exp(-2.0)
            w0 = 1.0 / denom
            w1 = np.exp(-0.5) / denom
            w2 = np.exp(-2.0) / denom
            # Damped inversion (0.65 blend) to avoid amplifying jitter
            u_inv = (self.state - w1 * self.u_hist[-1] - w2 * self.u_hist[-2]) / w0
            u_cmd = 0.60 * u_inv + 0.40 * self.state

        u = _project_safe(u_cmd, self.last_u)
        self.last_u = u.copy()
        self.u_hist.append(u.copy())
        if len(self.u_hist) > 2:
            self.u_hist.pop(0)
        self.tick += 1
        return u
''')
PY
