# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq


def create_spectrogram(accel_sequence, fs=20):
    signal_mean = np.ascontiguousarray(accel_sequence.mean(axis=1), dtype=np.float32)
    _, _, Sxx = signal.spectrogram(
        signal_mean, fs=fs, nperseg=64, noverlap=32, scaling='spectrum'
    )
    Sxx_log = 10 * np.log10(Sxx + 1e-10)
    return Sxx_log


def compute_window_features(accel_subset, sampling_interval_sec=0.1):
    x, y, z = accel_subset.T
    vm = np.sqrt(x**2 + y**2 + z**2)
    angle = np.rad2deg(np.arcsin(x / vm))
    yf = rfft(vm - np.mean(vm))
    xf = rfftfreq(len(vm), sampling_interval_sec)
    yf[0] = 0
    dominant_frequency_index = int(np.argmax(np.abs(yf)))
    df_value = float(xf[dominant_frequency_index])
    return np.array([vm.mean(), vm.std(ddof=1), angle.mean(), angle.std(ddof=1), df_value])


def restore(wrist, witness, noise):
    raise NotImplementedError("restore the sampled bursts")
