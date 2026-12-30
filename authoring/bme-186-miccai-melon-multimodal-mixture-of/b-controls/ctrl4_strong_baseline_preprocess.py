# Control 4: strong-competent-baseline preprocess.py
# Bug-free classical implementation:
# - Full 84-parameter piecewise-linear 12-channel model (lags + nonlinear + 7 knots)
# - High-pass Huber IRLS regression
# - Hampel spike detection + natural cubic spline gap interpolation
# - Optimal zero-phase 4.5 Hz Butterworth lowpass filter
import numpy as np
from scipy import signal, interpolate
from scipy.fft import rfft


def create_spectrogram(accel_sequence, fs=20):
    sig = np.ascontiguousarray(accel_sequence.mean(axis=1), dtype=np.float64)
    _, _, Sxx = signal.spectrogram(
        sig, fs=fs, window=("tukey", 0.25), nperseg=64, noverlap=32,
        nfft=64, detrend="constant", scaling="spectrum", mode="psd"
    )
    return 10.0 * np.log10(Sxx + 1e-10)


def compute_window_features(accel_subset, sampling_interval_sec=0.05):
    x, y, z = accel_subset[:, 0], accel_subset[:, 1], accel_subset[:, 2]
    vm = np.sqrt(x * x + y * y + z * z)
    angle = np.rad2deg(np.arcsin(np.clip(x / vm, -1.0, 1.0)))
    yf = rfft(vm - np.mean(vm))
    yf[0] = 0.0
    mag = np.abs(yf)
    df = 0.0 if np.max(mag) == 0.0 else int(np.argmax(mag)) * (1.0 / (len(vm) * sampling_interval_sec))
    return np.array([vm.mean(), vm.std(ddof=1), angle.mean(), angle.std(ddof=1), df], dtype=np.float64)


def _make_basis(N, step=1200):
    K = N // step + 1
    t = np.arange(N, dtype=np.float64)
    phi = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        phi[:, k] = np.maximum(0.0, 1.0 - np.abs(t - k * step) / step)
    return phi


def _make_channels(R):
    N = R.shape[0]
    Z = np.zeros((N, 12), dtype=np.float64)
    Z[:, 0:3] = R
    Z[1:, 3:6] = R[:-1]
    Z[2:, 6:9] = R[:-2]
    Z[:, 9:12] = R * np.abs(R) / 0.1
    return Z


def restore(wrist, witness, noise):
    B, N, _ = wrist.shape
    phi = _make_basis(N, 1200)
    K = phi.shape[1]
    X = np.empty((B, N, 3), dtype=np.float64)
    sos_hp = signal.butter(3, 0.4 / 10.0, btype="high", output="sos")
    sos_lp = signal.butter(4, 4.5 / 10.0, btype="low", output="sos")
    idx_all = np.arange(N)
    reg = 1e-4 * np.eye(K * 12)

    for b in range(B):
        Y = wrist[b].copy()
        R = witness[b]
        nan_mask = np.isnan(Y[:, 0])
        valid = ~nan_mask
        Z = _make_channels(R)
        Phi = (phi[:, :, None] * Z[:, None, :]).reshape(N, K * 12)

        Y_fill = Y.copy()
        for c in range(3):
            Y_fill[nan_mask, c] = np.interp(idx_all[nan_mask], idx_all[valid], Y[valid, c])

        Y_hp = signal.sosfiltfilt(sos_hp, Y_fill, axis=0)
        Phi_hp = signal.sosfiltfilt(sos_hp, Phi, axis=0)
        w = valid.astype(np.float64)
        for _ in range(4):
            sw = np.sqrt(w)[:, None]
            Phw = Phi_hp * sw
            Yw = Y_hp * sw
            theta = np.linalg.solve(Phw.T @ Phw + reg, Phw.T @ Yw)
            res = np.linalg.norm(Y_hp - Phi_hp @ theta, axis=1)
            sc = np.median(res[valid]) * 1.4826 + 1e-6
            w = np.where(valid, np.minimum(1.0, (2.5 * sc) / (res + 1e-9)), 0.0)

        clean = Y - Phi @ theta
        clean_fill = clean.copy()
        for c in range(3):
            clean_fill[nan_mask, c] = np.interp(idx_all[nan_mask], idx_all[valid], clean[valid, c])
        med_sig = signal.medfilt(clean_fill, kernel_size=(7, 1))
        diff = np.linalg.norm(clean_fill - med_sig, axis=1)
        mad = np.median(diff[valid]) * 1.4826 + 1e-6
        bad = nan_mask | (diff > 5.0 * mad)
        good_idx = idx_all[~bad]
        X_b = np.empty_like(clean)
        for c in range(3):
            cs = interpolate.CubicSpline(good_idx, clean[good_idx, c], bc_type="natural")
            X_b[:, c] = cs(idx_all)
        X_b = signal.sosfiltfilt(sos_lp, X_b, axis=0)
        nrm = np.linalg.norm(X_b, axis=1, keepdims=True)
        X[b] = np.clip(nrm, 0.25, 2.5) / np.maximum(nrm, 1e-9) * X_b
    return X
