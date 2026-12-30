import numpy as np
from scipy.signal import butter, sosfiltfilt


def measure(rgb, reference, response, lag):
    good = np.isfinite(rgb[:, 0, 0, 0])
    d = -1000 * np.log(rgb.astype(float)).reshape(300, 64, 3)
    t = np.arange(300)
    v = response - response.mean()
    p = d @ v / (v @ v)
    p = np.stack([np.interp(t, t[good], r[good]) for r in p.T], axis=1)
    p -= np.median(p, axis=0)
    p -= np.median(p[:, reference.ravel()], axis=1, keepdims=True)
    y = sosfiltfilt(
        butter(3, [0.65, 4], btype="bandpass", fs=30, output="sos"), np.clip(p, -28, 28), axis=0
    )
    sig = np.median(y[:, ~reference.ravel()], axis=1)
    amp = np.clip((sig @ y) / (300 * sig.std()), 0.001, 11.999)
    return y.reshape(300, 8, 8), np.log(amp / (12 - amp)).reshape(8, 8)


def estimate(traces, gain, lag):
    return np.median(traces[:, gain > 0], axis=1)
