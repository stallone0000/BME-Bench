"""Pulse readout. Modified for local windows. See LICENSE."""
import numpy as np
import scipy
import scipy.io
from scipy.signal import butter
import scipy.sparse as sparse
import scipy.sparse.linalg as splinalg

def _next_power_of_2(x):
    """Calculate the nearest power of 2."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

def _detrend(input_signal, lambda_value):
    """Detrend PPG signal using sparse linear solve for better performance."""
    input_signal = np.asarray(input_signal, dtype=np.float64)
    signal_length = input_signal.shape[0]
    if signal_length < 3:
        return input_signal

    # Construct second-order difference matrix D with shape (n-2, n)
    diags_data = np.vstack([
        np.ones(signal_length - 2),
        -2 * np.ones(signal_length - 2),
        np.ones(signal_length - 2)
    ])
    D = sparse.diags(diags_data, [0, 1, 2], shape=(signal_length - 2, signal_length), format='csc')

    # Solve (I + lambda^2 D^T D) z = x, then output x - z
    I = sparse.eye(signal_length, format='csc')
    A = I + (lambda_value ** 2) * (D.T @ D)
    trend = splinalg.spsolve(A, input_signal)
    detrended_signal = input_signal - trend
    return detrended_signal

def power2db(mag):
    """Convert power to db."""
    return 10 * np.log10(mag)

def _calculate_fft_hr(ppg_signal, fs=60, low_pass=0.75, high_pass=2.5):
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    ppg_signal = np.expand_dims(ppg_signal, 0)
    N = _next_power_of_2(ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
    fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
    mask_ppg = np.take(f_ppg, fmask_ppg)
    mask_pxx = np.take(pxx_ppg, fmask_ppg)
    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
    return fft_hr

# EDIT BELOW
def track(z):
    h = np.array([_calculate_fft_hr(_detrend(z[c-90:c+90], 100), 30, .7, 3.)
                     for c in range(90, len(z)-89, 15)])
    for i in range(1, len(h)):
        h[i] = np.clip(h[i], h[i-1]-24, h[i-1]+24)
    return h
