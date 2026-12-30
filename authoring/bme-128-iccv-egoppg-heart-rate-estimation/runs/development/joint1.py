"""Optical pulse reconstruction."""
import numpy as np


def diff_standardize_label(label):
    """Difference frames and normalization labels"""
    diff_labels = np.diff(label, axis=0)
    diff_standardize_labels = diff_labels / np.std(diff_labels)
    diff_standardize_labels = np.append(diff_standardize_labels, np.zeros(1), axis=0)  # (1, 3)
    diff_standardize_labels[np.isnan(diff_standardize_labels)] = 0
    return diff_standardize_labels


from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d


def optical(dc, weighted, support, quality, fs):
    # Restore the time origin of each channel. Retain optical gain information
    # while estimating the exposure trajectory from the fixed frame.
    s = support.ravel().astype(float)
    data = weighted.reshape(len(quality),-1).astype(float)
    data /= quality[:,None] * s
    data = np.vstack((np.zeros_like(data[:1]), np.cumsum(data[:-1],axis=0)))
    data -= data.mean(axis=0)
    data /= dc.ravel()
    rim = np.isin(np.arange(len(s)) % 20, (0,19))
    ambient = data[:,rim].mean(1)
    # Reject eye motion, glare, and unstable tissue based on both integrated
    # and short-timescale measurements. Balance the optical axes.
    rel = data - ambient[:,None]
    fluct = np.std(rel, axis=0)
    typical = np.median(fluct[~rim])
    w = s**2 / (1+(fluct/typical)**6)
    w[rim] = 0
    traces = []
    for eye in (np.arange(len(s))%40 < 20, np.arange(len(s))%40 >= 20):
        wt = w*eye
        init = rel @ wt/wt.sum()
        residual = rel-init[:,None]
        limit = 3*np.median(np.abs(residual[:,wt>.1]))
        traces.append(init + (np.clip(residual,-limit,limit) @ wt)/wt.sum())
    return np.mean(traces,axis=0)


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


def regress(y, imu, quality, fs):
    def hp(x):
        return sosfiltfilt(butter(3,.37,fs=fs,btype='highpass',output='sos'),x,axis=0)
    x = imu - np.median(imu,axis=0)
    y = hp(y)
    y /= y.std()
    t = np.arange(len(y))/fs
    # Estimate subframe mechanical delay across the entire recording.
    best = np.inf
    for delay in np.arange(-.02,.161,.005):
        a = np.column_stack([np.interp(t-delay,t,v) for v in x.T])
        A = hp(a)
        fit = A @ np.linalg.lstsq(A,y,rcond=None)[0]
        if np.mean((y-fit)**2) < best:
            best = np.mean((y-fit)**2)
            aligned = a
    lin = hp(aligned)
    quad = hp(np.column_stack([aligned[:,i]*aligned[:,j] for i in range(3) for j in range(i+1)]))
    # Smooth transfer variations due to the mount plus quadratic optical distortion.
    window = np.exp(-.5*((t[:,None]-np.arange(0,65,10))/7)**2)
    window /= window.sum(1,keepdims=True)
    basis = np.column_stack((lin,quad))
    basis /= basis.std(0)
    drift = (window[:,:,None]*basis[:,None,:]).reshape(len(t),-1)
    B = np.column_stack((basis, drift))
    weight = np.sqrt(quality)
    pen = np.r_[np.full(3,.001),np.full(6,.004),np.tile(np.repeat([.025,.12],[3,6]),window.shape[1])]
    gram = B.T*weight
    mapping = np.linalg.solve(gram @ B + np.diag(pen*len(y)),gram)
    residual = y - B @ (mapping @ y)
    band = butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos')
    phase = estimate_phase(sosfiltfilt(band,residual),fs)
    # Keep shared cadence and pulse energy out of the transfer estimate.
    # Fit slowly modulated quadratures as a nuisance subspace jointly
    # with mount dynamics, then subtract just the inertial component.
    tile = np.exp(-.5*((t[:,None]-np.arange(0,62,2))/1.7)**2)
    tile /= tile.sum(1,keepdims=True)
    harmonics = np.column_stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)])
    pulse = (tile[:,:,None]*harmonics[:,None,:]).reshape(len(y),-1)
    design = np.column_stack((B,pulse))
    strength = np.r_[pen*.4,np.tile([.001,.0002,.001,.001],tile.shape[1])]
    lhs = design.T*weight
    coef = np.linalg.solve(lhs @ design + np.diag(strength*len(y)),lhs @ y)
    refined = y-B @ coef[:B.shape[1]]
    return refined


def forward(dc, weighted, support, quality, imu, fs):
    y = optical(dc,weighted,support,quality,fs)
    residual = regress(y,imu,quality,fs)
    return diff_standardize_label(residual)
