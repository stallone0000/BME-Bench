"""Local pulse-rate readout."""
import numpy as np
from scipy.signal import find_peaks, periodogram


def _next_power_of_2(x):
    """Calculate the nearest power of 2."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

def _calculate_fft_hr_rr(ppg_signal, fs=30, low_pass=0.75, high_pass=2.5):
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    ppg_signal = np.expand_dims(ppg_signal, 0)
    N = _next_power_of_2(ppg_signal.shape[1])
    f_ppg, pxx_ppg = periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
    fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
    mask_ppg = np.take(f_ppg, fmask_ppg)
    mask_pxx = np.take(pxx_ppg, fmask_ppg)
    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
    return fft_hr


def _calculate_peak_hr(ppg_signal, fs, show_plots=False):
    """Calculate heart rate based on PPG using peak detection."""
    ppg_peaks, _ = find_peaks(ppg_signal)
    hr_peak = 60 / (np.mean(np.diff(ppg_peaks)) / fs)
    return hr_peak


from scipy.ndimage import gaussian_filter1d


def estimate_phase(bvp,fs):
    # Find a coherent path in overlapping short-time spectra.
    t = np.arange(len(bvp))/fs
    f = np.arange(40,171)
    centers = np.arange(0,60,.25)
    windows = np.exp(-.5*((t-centers[:,None])/.96)**2)
    power = np.abs((windows*bvp) @ np.exp(-2j*np.pi*t[:,None]*f/60))
    power /= np.maximum(power.max(1,keepdims=True),1e-10)
    penalty = ((f-f[:,None])/9)**2
    last = power[0]
    links = []
    for row in power[1:]:
        total = last - penalty
        links.append(total.argmax(1))
        last = total.max(1)+row
    path = [last.argmax()]
    for link in links[::-1]:
        path.append(link[path[-1]])
    freq = np.interp(t,centers,f[path[::-1]])
    # Smooth phase residuals in the moving carrier frame.
    phase = 2*np.pi*np.cumsum(freq)/(60*fs)
    amp = gaussian_filter1d(bvp*np.exp(-1j*phase),.43*fs)
    phase += np.unwrap(np.angle(amp))
    return phase


def track(bvp,fs):
    phase = estimate_phase(bvp,fs)
    idx = np.arange(4,57,2)*fs
    return np.clip((phase[idx+2*fs]-phase[idx-2*fs])*60/(8*np.pi),40,170)
