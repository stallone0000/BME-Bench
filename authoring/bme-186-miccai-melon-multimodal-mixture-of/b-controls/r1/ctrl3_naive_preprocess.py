# SPDX-License-Identifier: GPL-3.0-only
"""Control 3: Decoupled static naive baseline (constant linear gain, linear gap fill, uniform smoothing)."""
import numpy as np
from scipy import signal
from scipy.fft import rfft


def create_spectrogram(accel_sequence, fs=20):
    sig = np.ascontiguousarray(np.mean(accel_sequence, axis=1), dtype=np.float64)
    _, _, Sxx = signal.spectrogram(
        sig, fs=fs, window=("tukey", 0.25), nperseg=64, noverlap=32,
        nfft=64, detrend="constant", return_onesided=True, scaling="spectrum", mode="psd",
    )
    return 10.0 * np.log10(Sxx + 1e-10)


def compute_window_features(accel_subset, sampling_interval_sec=0.05):
    w = np.ascontiguousarray(accel_subset, dtype=np.float64)
    x, y, z = w[:, 0], w[:, 1], w[:, 2]
    vm = np.sqrt(x * x + y * y + z * z)
    ang = np.rad2deg(np.arcsin(np.clip(x / vm, -1.0, 1.0)))
    yf = rfft(vm - np.mean(vm))
    yf[0] = 0.0
    mag = np.abs(yf)
    df = 0.0 if float(np.max(mag)) == 0.0 else float(int(np.argmax(mag))) / (len(vm) * sampling_interval_sec)
    return np.array([vm.mean(), vm.std(ddof=1), ang.mean(), ang.std(ddof=1), df], dtype=np.float64)


def restore(wrist, witness, noise):
    W = np.array(wrist, dtype=np.float64, copy=True)
    R = np.ascontiguousarray(witness, dtype=np.float64)
    B, N, _ = W.shape
    X = np.empty_like(W)
    idx = np.arange(N)
    for b in range(B):
        wb = W[b].copy()
        obs = np.all(np.isfinite(wb), axis=-1)
        # Linear fill gaps
        for ax in range(3):
            wb[~obs, ax] = np.interp(idx[~obs], idx[obs], wb[obs, ax])
        # Constant 3-channel linear regression on witness (no delay, no drift, no m/c)
        rb = R[b]
        w_hp = wb - signal.savgol_filter(wb, 51, 2, axis=0)
        coef, *_ = np.linalg.lstsq(rb[obs], w_hp[obs], rcond=None)
        clean = wb - rb @ coef
        # Simple median despike + Savitzky-Golay
        for ax in range(3):
            med = signal.medfilt(clean[:, ax], kernel_size=5)
            bad = np.abs(clean[:, ax] - med) > 0.05
            clean[bad, ax] = med[bad]
        X[b] = signal.savgol_filter(clean, 11, 3, axis=0)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    X = np.where(norms < 0.25, X / np.maximum(norms, 1e-8) * 0.25, X)
    X = np.where(norms > 2.5, X / np.maximum(norms, 1e-8) * 2.5, X)
    return X
