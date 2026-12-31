import numpy as np


def rms(x):
    return np.mean(x*x)**.5


def spectrum(g):
    n = g.shape[1]
    samples = np.arange(128*n)
    phase = 2*np.pi*(samples%32)/32
    signal = np.zeros_like(phase)
    for band, harmonic in zip(g,[1,4,8,12]):
        envelope = np.interp(samples/128, np.arange(n), band)
        signal += envelope*(np.sin(harmonic*phase)+.5*np.sin((harmonic+1)*phase))
    frames = np.lib.stride_tricks.sliding_window_view(signal,256)[::128]
    return abs(np.fft.rfft(frames*np.hanning(256),axis=1))/64


def errors(g, y, d, m):
    f, pred = spectrum(g),spectrum(y)
    diff = y-g
    return np.array([rms(pred-f)/rms(f),
                     rms(20*np.log10((pred+.01)/(f+.01))),
                     rms(np.diff(diff))/rms(np.diff(g)),
                     rms(diff[2:])/rms(g[2:]),
                     rms(d-m)])
