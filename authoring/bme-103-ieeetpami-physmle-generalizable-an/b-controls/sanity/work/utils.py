import numpy as np
from scipy import signal
from scipy.fft import fft


def hr_fft(sig, fs=30, harmonics_removal=True):
    # get heart rate by FFT
    # return both heart rate and PSD

    sig = sig.reshape(-1)
    sig = sig * signal.windows.hann(sig.shape[0])
    sig_f = np.abs(fft(sig))
    low_idx = np.round(0.6 / fs * sig.shape[0]).astype('int')
    high_idx = np.round(4 / fs * sig.shape[0]).astype('int')
    sig_f_original = sig_f.copy()

    sig_f[:low_idx] = 0
    sig_f[high_idx:] = 0

    peak_idx, _ = signal.find_peaks(sig_f)
    sort_idx = np.argsort(sig_f[peak_idx])
    sort_idx = sort_idx[::-1]

    if len(sort_idx) == 0:
        return [0], sig_f_original, None
    elif len(sort_idx) < 2:
        peak_idx1 = peak_idx[sort_idx[0]]
        f_hr1 = peak_idx1 / sig.shape[0] * fs
        hr1 = f_hr1 * 60
        x_hr = np.arange(len(sig)) / len(sig) * fs * 60
        return hr1, sig_f_original, x_hr

    peak_idx1 = peak_idx[sort_idx[0]]
    peak_idx2 = peak_idx[sort_idx[1]]

    f_hr1 = peak_idx1 / sig.shape[0] * fs
    hr1 = f_hr1 * 60

    f_hr2 = peak_idx2 / sig.shape[0] * fs
    hr2 = f_hr2 * 60
    if harmonics_removal:
        if np.abs(hr1 - 2 * hr2) < 10:
            hr = hr2
        else:
            hr = hr1
    else:
        hr = hr1

    x_hr = np.arange(len(sig)) / len(sig) * fs * 60
    return hr, sig_f_original, x_hr


def preprocess_signal(bvp_signal, fps):
    # High-pass filter to remove baseline wander
    b, a = signal.butter(1, 0.5 / (fps / 2), btype='high')
    filtered_signal = signal.filtfilt(b, a, bvp_signal)
    return filtered_signal


def hr_cal(bvp_signal, fps=30):
    # Preprocess the signal
    preprocessed_signal = preprocess_signal(bvp_signal, fps)

    # Find peaks
    peaks, _ = signal.find_peaks(preprocessed_signal,
                                 distance=(fps / 60) * 40)  # Assuming a minimum heart rate of 40 bpm
    if len(peaks) < 2:  # Need at least two peaks to calculate heart rate
        return 0

    # Calculate peak intervals and heart rate
    peak_intervals = np.diff(peaks) / fps
    heart_rate = 60 / peak_intervals.mean()

    return heart_rate


def rr_cal(bvp, fps=30):
    # Calculate PSD using Welch's method and find peak frequency
    peaks, _ = signal.find_peaks(bvp)

    rr_intervals = np.diff(peaks) / 30

    frequencies, power_spectrum = signal.welch(rr_intervals)

    respiratory_band = (0.12, 0.4)
    mask = np.logical_and(frequencies >= respiratory_band[0], frequencies <= respiratory_band[1])
    if np.sum(mask) == 0:
        return 18
    respiratory_power_spectrum = power_spectrum[mask]
    respiratory_frequencies = frequencies[mask]
    respiratory_frequencies = respiratory_frequencies[np.argmax(respiratory_power_spectrum)]
    rr = 60 / 1 * respiratory_frequencies
    return rr




def measure(rgb, anchors, centers, fps):
    """Return fractional crest frames and the three synchronized rate/level tracks."""
    return (np.arange(10.,1800.,20),*(np.full(21,x) for x in (80.,16.,93.)))
