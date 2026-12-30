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
    # Reference-surface disagreement measures read noise independently
    # of skin motion. Remove static variation between trim pixels.
    trim = frames[:,:,rim].reshape(len(frames),-1)/exposure[:,None]
    noise = np.std(trim-trim.mean(0))/trim.mean()
    return center,noise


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


def regress(y,imu,quality,fs):
    t = np.arange(len(y))/fs
    x = imu-imu.mean(0)
    x /= x.std()
    y = (y-y.mean())/y.std()
    # Finite impulse response for directional delays, smooth mount drift
    # and instantaneous second-order coupling.
    taps = np.column_stack([x[np.maximum(np.arange(len(x))-k,0)]
                            for k in range(int(np.ceil(.15*fs))+1)])
    quad = np.column_stack([x[:,i]*x[:,j] for i in range(3) for j in range(i+1)])
    drift = np.tanh((t[:,None]-np.arange(10,60,10))/6)
    varying = (taps[:,:,None]*drift[:,None,:]).reshape(len(t),-1)
    B = np.column_stack((taps,quad,varying))
    B -= B.mean(0)
    penalty = np.repeat([.00015,.0005,.003],[taps.shape[1],6,varying.shape[1]])
    def fit(A,reg):
        lhs = A.T*np.sqrt(quality)
        return np.linalg.solve(lhs@A+len(y)*np.diag(reg),lhs@y)
    # Test how much out-of-band optical energy the inertial channels explain.
    high = butter(4,3.35,fs=fs,btype='highpass',output='sos')
    hi = sosfiltfilt(high,np.column_stack((y,B)),axis=0)
    H = hi[:,1:]
    coef = np.linalg.solve(H.T@H+len(y)*np.diag(penalty),H.T@hi[:,0])
    fraction = np.linalg.norm(H@coef)/np.linalg.norm(hi[:,0])
    weak = fraction < .45
    # Reduce cardiac leakage during initialization without discarding
    # low frequencies needed to identify the summed impulse response.
    init = np.linalg.solve(H.T@H+.025*(B.T@B)+len(y)*np.diag(penalty*2),
                           H.T@hi[:,0]+.025*(B.T@y))
    residual = y if weak else y-B@init
    band = butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos')
    tiles = np.exp(-.5*((t[:,None]-np.arange(0,62,1.5))/1.25)**2)
    tiles /= tiles.sum(1,keepdims=True)
    for _ in range(3):
        z = hilbert(sosfiltfilt(band,residual))
        phase = carrier(z,fs)
        phase += np.unwrap(np.angle(gaussian_filter1d(z*np.exp(-1j*phase),.38*fs)))
        carriers = np.column_stack([f(k*phase) for k in (1,2,3) for f in (np.cos,np.sin)])
        pulse = (tiles[:,:,None]*carriers[:,None,:]).reshape(len(y),-1)
        design = np.column_stack((B,pulse,np.ones_like(y)))
        reg = np.r_[penalty*(150 if weak else 1),np.full(pulse.shape[1],.000015),0.]
        coef = fit(design,reg)
        residual = y-B@coef[:B.shape[1]]
    return residual


def forward(dc,weighted,support,quality,imu,fs):
    y,noise = optical(dc,weighted,support,quality)
    u = regress(y,imu,quality,fs)
    # At low optical SNR shrink broadband error toward the two
    # locally coherent harmonics while preserving measured phase.
    blend = np.clip((noise-.005)/.006,0,.5)
    if blend:
        band = butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos')
        z = hilbert(sosfiltfilt(band,u))
        phase = carrier(z,fs)
        clean = np.zeros_like(u)
        for k in (1,2):
            tone = np.exp(1j*k*phase)
            envelope = gaussian_filter1d(z*tone.conj(),.43*fs)
            clean += (envelope*tone).real
        u += blend*(clean-u)
    return diff_standardize_label(u)
