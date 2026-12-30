# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq


def create_spectrogram(accel_sequence, fs=20):
    signal_mean = np.ascontiguousarray(accel_sequence.mean(axis=-1))
    _, _, Sxx = signal.spectrogram(
        signal_mean, fs=fs, nperseg=64, noverlap=32, scaling='spectrum'
    )
    db = 10 * np.log10(Sxx + 1e-10)
    return np.pad(db, ((0,0),(0,0),(0,36-db.shape[-1])), constant_values=-100)


def compute_window_features(accel_subset, sampling_interval_sec=.05):
    x, y, z = np.moveaxis(accel_subset, -1, 0)
    vm = np.sqrt(x**2 + y**2 + z**2)
    angle = np.rad2deg(np.arcsin(np.clip(x / vm,-1,1)))
    yf = rfft(vm - np.mean(vm,axis=-1,keepdims=True))
    xf = rfftfreq(vm.shape[1], sampling_interval_sec)
    yf[:,0] = 0
    df = xf[np.argmax(np.abs(yf),axis=-1)]
    df[np.ptp(vm,axis=-1)==0] = 0.
    return np.stack([vm.mean(1), vm.std(1,ddof=1), angle.mean(1), angle.std(1,ddof=1), df],-1)


def design(r):
    b, n, _ = r.shape
    pad = np.pad(r, ((0,0),(2,0),(0,0)))
    x = np.concatenate((r,pad[:,1:-1],pad[:,:-2],r*abs(r)*10),axis=2)
    u = np.arange(1200)[None,:,None]/1200
    x = x.reshape(-1,1200,12)
    return np.concatenate((x*(1-u),x*u),axis=2)


def fit(y, r, noise, order, rounds):
    # Solve the block-tridiagonal normal equations for all output axes jointly.
    b, n, _ = y.shape
    k = n//1200
    h = (k+1)*12
    orig = design(r)
    x = np.diff(orig, n=order,axis=1)
    d = np.diff(y.reshape(-1,1200,3), n=order,axis=1)
    ok = np.isfinite(d[...,0])
    d[~ok] = 0
    w = ok.astype(float)
    for it in range(rounds):
        xtw = (x*w[...,None]).transpose(0,2,1)
        lhs = (xtw@x).reshape(b,k,24,24)
        rhs = (xtw@d).reshape(b,k,24,3)
        L = np.broadcast_to(np.eye(h)*1.e-5,(b,h,h)).copy()
        R = np.zeros((b,h,3))
        for i in range(k):
            s = slice(12*i,12*i+24)
            L[:,s,s] += lhs[:,i]
            R[:,s] += rhs[:,i]
        c = np.linalg.solve(L,R).reshape(b,k+1,12,3)
        coeff = np.concatenate((c[:,:-1],c[:,1:]),axis=2).reshape(-1,24,3)
        if it+1 < rounds:
            err = d-x@coeff
            w = weights(err, noise, it)*ok
    return y - (orig@coeff).reshape(y.shape)


def fill(x):
    flat = x.reshape(-1,3)
    idx = np.isnan(flat[:,0])
    for a in flat.T:
        a[idx] = np.interp(np.flatnonzero(idx),np.flatnonzero(~idx),a[~idx])
    return x


def weights(err, noise, it):
    norm = np.linalg.norm(err,axis=-1)
    s = np.maximum(np.median(norm,axis=1,keepdims=True), 2.2*noise)
    return np.minimum(1, 1.5*s/(norm+1.e-12))


def restore(wrist,witness,noise):
    from scipy.ndimage import median_filter
    from scipy.interpolate import CubicSpline
    x = fit(wrist,witness,noise,1,7)
    for j in range(2):
        v = fill(x.copy())
        e = np.linalg.norm(v[:,1:-1]-(v[:,:-2]+v[:,2:])*.5,axis=-1)
        local = median_filter(e,(1,15))
        out = (e > np.maximum(8*noise,4.0*local)) & (e>=np.roll(e,1,1)) & (e>=np.roll(e,-1,1))
        x[:,1:-1][out] = np.nan
    v = fill(x.copy())
    for i,row in enumerate(x):
        good = np.isfinite(row[:,0])
        v[i,~good] = CubicSpline(np.where(good)[0],row[good])(np.where(~good)[0])
    # Local activity dependent bandwidth.
    strength = np.linalg.norm(signal.savgol_filter(v,7,3,deriv=1,axis=1),axis=-1)
    mix = np.clip((median_filter(strength,(1,11))-.002)/.014,0,1)[...,None]
    return mix*signal.savgol_filter(v,5,3,axis=1)+(1-mix)*signal.savgol_filter(v,11,3,axis=1)
