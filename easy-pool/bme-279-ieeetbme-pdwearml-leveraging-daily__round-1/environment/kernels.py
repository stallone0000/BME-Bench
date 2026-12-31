"""Wrist feature kernels. Adapted under the accompanying MIT license."""
import numpy as np
from scipy.signal import butter, lfilter, welch

def autocorr(x):
    result = np.correlate(x, x, mode='full')
    return result[len(result) // 2:]

def get_autocorr_values(y_values, N, fs):
    autocorr_values = autocorr(y_values)
    x_values = np.arange(N) / fs
    return x_values, autocorr_values

def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def get_psd_values(y_values, N, fs):
    f_values, psd_values = welch(y_values, fs, nperseg=min(256, N))
    return f_values, psd_values


def FeatureExtractWithProcess1(data, frequency):
    """Single-record in-memory accelerometer path, with scales restored."""
    accdata = np.column_stack((data, np.sqrt(
        data[:, 0] * data[:, 0] + data[:, 1] * data[:, 1] + data[:, 2] * data[:, 2])))
    scale = accdata.std(axis=0)
    accdata = (accdata - accdata.mean(axis=0)) / np.where(scale > 0, scale, 1)
    databand_acc = accdata.copy()
    for k in range(0, 4):
        databand_acc[:, k] = butter_bandpass_filter(accdata[:, k], 0.3, 17, frequency, order=3)
    return databand_acc * scale


def windows(x, fs):
    n = 3 * fs // 2
    return np.lib.stride_tricks.sliding_window_view(x, n, axis=0)[::n // 2]


def domains(x, fs):
    """Batched time, spectral and autocorrelation feature blocks."""
    w = windows(x, fs)
    n = w.shape[-1]
    drms = np.sqrt((np.square(w).mean(axis=-1)))
    f, power = get_psd_values(w, n, fs)
    c = w - w.mean(axis=-1, keepdims=True)
    ac = np.array([get_autocorr_values(row, n, fs)[1] for row in c.reshape(-1, n)])
    return drms, f, power, ac.reshape(w.shape) / n
