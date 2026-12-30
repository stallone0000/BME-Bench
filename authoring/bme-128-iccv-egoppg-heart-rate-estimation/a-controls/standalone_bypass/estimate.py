"""Standalone raw-camera estimator. Expects an NPZ archive with video and fs."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram


def estimate(video, fs):
    source = video.astype(float)
    rel = source / np.maximum(source.mean(0), 1)
    trim = np.isin(np.arange(rel.shape[-1])%20, [0,19])
    pooled = np.median(rel[:,:,~trim],axis=(1,2)) - rel[:,:,trim].mean((1,2))
    pulse = -sosfiltfilt(butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos'),pooled)
    rates = []
    for k in range(4,57,2):
        f,s = periodogram(pulse[(k-3)*fs:(k+3)*fs],fs=fs,window='hann',nfft=4096)
        valid = (f*60>=40)&(f*60<=170)
        rates.append(f[valid][s[valid].argmax()]*60)
    return pulse, np.array(rates)


if __name__ == '__main__':
    import sys
    with np.load(sys.argv[1]) as data:
        pulse, bpm = estimate(data['video'],int(data['fs']))
        np.savez(sys.argv[2],bvp=pulse,bpm=bpm)
