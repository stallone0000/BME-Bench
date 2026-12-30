"""Optical pulse reconstruction."""
import numpy as np


def diff_standardize_label(label):
    """Difference frames and normalization labels"""
    diff_labels = np.diff(label, axis=0)
    diff_standardize_labels = diff_labels / np.std(diff_labels)
    diff_standardize_labels = np.append(diff_standardize_labels, np.zeros(1), axis=0)  # (1, 3)
    diff_standardize_labels[np.isnan(diff_standardize_labels)] = 0
    return diff_standardize_labels


from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import gaussian_filter1d


def optical(dc, weighted, support, quality):
    steps = weighted.astype(float)/quality[:,None,None]/support
    frames = np.roll(np.cumsum(steps,axis=0),1,axis=0)
    frames += dc-frames.mean(0)
    rim = np.isin(np.arange(dc.shape[1])%20,[0,19])
    exposure = frames[:,:,rim].mean((1,2))/dc[:,rim].mean()
    tissue = (~rim)&(dc>.8*np.median(dc[:,~rim]))
    values = frames[:,tissue]/exposure[:,None]
    values -= values.mean(0)
    # Trim localized glints and downweight spatially inconsistent traces.
    center = np.median(values,axis=1)
    for _ in range(3):
        err = values-center[:,None]
        scale = np.sqrt(np.mean(err**2,axis=0))
        k = np.median(scale)
        w = np.minimum(1,2*k/(abs(err)+1e-8))/(k*k+scale**2+1e-10)
        center += (w*err).sum(1)/w.sum(1)
    return center


def carrier(z,fs):
    # Track spectral continuity even if the analytic signal crosses zero.
    t = np.arange(len(z))/fs
    f = np.arange(40,171,2)
    centers = np.arange(0,60,.5)
    windows = np.exp(-.5*((t-centers[:,None])/.9)**2)
    power = np.abs((windows*z) @ np.exp(-2j*np.pi*t[:,None]*f/60))
    power /= np.maximum(power.max(1,keepdims=True),1e-10)
    penalty = ((f-f[:,None])/11)**2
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
    return 2*np.pi*np.cumsum(freq)/(60*fs)


def forward(dc, weighted, support, quality, imu, fs):
    y = optical(dc,weighted,support,quality)
    x = imu-imu.mean(0)
    x /= x.std()
    lags = np.column_stack([x[np.maximum(np.arange(len(x))-k,0)]
                            for k in range(int(np.ceil(.15*fs))+1)])
    quad = np.column_stack([x[:,i]*x[:,j] for i in range(3) for j in range(i+1)])
    B = np.column_stack((lags,quad))
    B -= B.mean(0)
    lhs = B.T*np.sqrt(quality)
    coef = np.linalg.solve(lhs@B+.01*len(y)*np.eye(B.shape[1]),lhs@y)
    return diff_standardize_label(y-B@coef)
