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
    q = np.linalg.norm(err,axis=-1)
    scale = np.maximum(4*noise, np.median(q,axis=-1,keepdims=True))
    return 1/(1+(q/scale)**2)


def restore(wrist,witness,noise):
    from scipy.linalg import solveh_banded
    from scipy.ndimage import median_filter, gaussian_filter1d
    x = fit(wrist,witness,noise,2,9)
    v = fill(x.copy())
    d = np.linalg.norm(np.diff(v,axis=1,prepend=v[:,:1]),axis=-1)
    level = median_filter(d,(1,17))
    speed = np.sqrt(np.maximum(level**2-4.8*noise**2,0))
    penalty = gaussian_filter1d(np.clip(1.5*(.01/(.001+speed))**3,.012,140),2,axis=1)
    # Third-difference penalty for arbitrary packet masks.
    c = [1,-3,3,-1]
    base = np.zeros((len(x),4,x.shape[1]))
    n = x.shape[1]-3
    for j in range(4):
        for k in range(j,4):
            base[:,k-j,j:j+n] += c[j]*c[k]*penalty[:,1:-2]
    valid = np.isfinite(x[:,:,0])
    w = valid.astype(float)
    target = np.nan_to_num(x)
    for i in range(7):
        ab = base.copy()
        ab[:,0] += w+1.e-9
        z = np.stack([solveh_banded(a,rhs,lower=True) for a,rhs in zip(ab,w[...,None]*target)])
        err = np.linalg.norm(z-target,axis=-1)
        ratio = err/(noise*np.clip(4.0*penalty**.25,2.3,5))
        w = valid/(1+ratio**(2 if i<4 else 3))
    return z
