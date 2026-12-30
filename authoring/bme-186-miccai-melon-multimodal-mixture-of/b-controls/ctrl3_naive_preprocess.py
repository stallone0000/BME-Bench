# Control 3: decoupled-static-naive preprocess.py
# Exact A/D views, static 9-channel linear-only OLS (no nonlinear channels, no drift, no robust glitch rejection),
# linear NaN fill, fixed 5 Hz Butterworth lowpass.
import numpy as np
from scipy import signal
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


def restore(wrist, witness, noise):
    B, N, _ = wrist.shape
    X = np.empty((B, N, 3), dtype=np.float64)
    sos_hp = signal.butter(3, 0.4 / 10.0, btype="high", output="sos")
    sos_lp = signal.butter(4, 5.0 / 10.0, btype="low", output="sos")
    idx = np.arange(N)
    for b in range(B):
        Y = wrist[b].copy()
        R = witness[b]
        valid = ~np.isnan(Y[:, 0])
        for c in range(3):
            Y[~valid, c] = np.interp(idx[~valid], idx[valid], Y[valid, c])
        Z = np.zeros((N, 9), dtype=np.float64)
        Z[:, 0:3] = R
        Z[1:, 3:6] = R[:-1]
        Z[2:, 6:9] = R[:-2]
        Y_hp = signal.sosfiltfilt(sos_hp, Y, axis=0)
        Z_hp = signal.sosfiltfilt(sos_hp, Z, axis=0)
        beta = np.linalg.solve(Z_hp.T @ Z_hp + 1e-4 * np.eye(9), Z_hp.T @ Y_hp)
        clean = Y - Z @ beta
        X_b = signal.sosfiltfilt(sos_lp, clean, axis=0)
        nrm = np.linalg.norm(X_b, axis=1, keepdims=True)
        X[b] = np.clip(nrm, 0.25, 2.5) / np.maximum(nrm, 1e-9) * X_b
    return X
