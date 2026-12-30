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
        coeff = solve_knots(lhs,rhs)
        if it+1 < rounds:
            err = d-x@coeff
            w = weights(err, noise, it)*ok
    return y - (orig@coeff).reshape(y.shape)


def solve_knots(lhs,rhs):
    b,k = lhs.shape[:2]
    h = (k+1)*12
    L = np.broadcast_to(np.eye(h)*1.e-5,(b,h,h)).copy()
    R = np.zeros((b,h,3))
    for i in range(k):
        s = slice(12*i,12*i+24)
        L[:,s,s] += lhs[:,i]
        R[:,s] += rhs[:,i]
    c = np.linalg.solve(L,R).reshape(b,k+1,12,3)
    coeff = np.concatenate((c[:,:-1],c[:,1:]),axis=2).reshape(-1,24,3)
    return coeff


def weights(err, noise, it):
    # Redescending innovations in the common mechanical transfer fit.
    q = (err*err).sum(-1)
    s2 = (np.maximum(np.median(q,axis=1,keepdims=True), 13*noise**2)
          if it < 2 else 16*noise**2)
    return 1/(1+q/s2)


def describe(y, noise):
    # Characterize each short motion epoch before sparse-error inference.
    dy = np.diff(y,axis=1)
    level = np.nanmedian(np.linalg.norm(dy,axis=-1),axis=1)
    energy = np.clip((level**2-4.8*noise**2)/.001, .0003, 4.)
    baseline = np.nanmedian(y,axis=1,keepdims=True)
    z = np.nan_to_num(y-baseline)
    z *= np.minimum(1,.18/(np.linalg.norm(z,axis=-1,keepdims=True)+1.e-8))
    p = np.abs(rfft(z*np.hanning(y.shape[1])[None,:,None],n=128,axis=1))**2
    freq = (p[:,4:18].sum(-1).argmax(1)+4)*20/128
    return energy, freq


def posterior(y, noise, transfer=False):
    # Covariance of locally smooth attitude, narrowband motion, and broadband limb motion.
    m,n,_ = y.shape
    power, f = describe(y,noise)
    lag = np.arange(n)
    dt = lag[None,:]
    phi = 2*np.pi/20*f[:,None]*dt
    cov = (.2 + .035*np.exp(-.5*(dt/30)**2)
           + .000001*np.exp(-.5*(dt/2.6)**2)
           + power[:,None]*(.0018*np.cos(phi)*np.exp(-.5*(dt/17)**2)
                           +.00018*np.cos(2*phi)*np.exp(-.5*(dt/12)**2)
                           +.00049*np.exp(-.5*(dt/2.45)**2)))
    kernel = cov[:,np.abs(lag[:,None]-lag[None,:])]
    valid = np.isfinite(y[...,0])
    obs = np.nan_to_num(y)
    idx = np.arange(m)
    # Build observed precision. Infinite variance rows are projected out.
    v = kernel*valid[:,:,None]*valid[:,None,:]
    v[:,lag,lag] += noise**2
    inv = np.linalg.inv(v)
    inv *= valid[:,:,None]*valid[:,None,:]
    for k in range(6):
        score = ((inv@obs)**2).sum(-1)/np.maximum(inv.diagonal(axis1=1,axis2=2),1.e-8)
        pick = score.argmax(1)
        hit = idx[score[idx,pick] > 38.]
        if not hit.size:
            break
        h = pick[hit]
        a = inv[hit,h]
        inv[hit] -= a[:,:,None]*a[:,None,:]/inv[hit,h,h,None,None]
        inv[hit,h] = 0
        inv[hit,:,h] = 0
    if transfer:
        return inv
    return kernel@(inv@obs)


def restore(wrist,witness,noise):
    x = fit(wrist,witness,noise,2,7)
    # Refit the full transfer in the same colored noise model used for
    # inference. The precision has zero rows for gaps and rejected spikes.
    b = len(x)
    r = design(witness)
    blocks = x.reshape(-1,40,3)
    left, right = [], []
    for y, a in zip(np.array_split(blocks,12),np.array_split(r.reshape(-1,40,24),12)):
        inv = posterior(y,noise*1.15,True)
        atw = a.transpose(0,2,1)@inv
        left.append(atw@a)
        right.append(atw@np.nan_to_num(y))
    lhs = np.concatenate(left).reshape(b,-1,30,24,24).sum(2)
    rhs = np.concatenate(right).reshape(b,-1,30,24,3).sum(2)
    x -= (r@solve_knots(lhs,rhs)).reshape(x.shape)
    out = np.zeros_like(x)
    mass = np.zeros(x.shape[1])
    n = 40
    taper = np.hanning(n+2)[1:-1]
    for offset in (0,n//2):
        end = x.shape[1]-offset
        y = x[:,offset:end].reshape(-1,n,3)
        z = np.concatenate([posterior(block, noise*1.04) for block in np.array_split(y,8)])
        w = np.broadcast_to(taper,z.shape[:2]).copy().reshape(len(x),-1)
        if offset==0:
            w[:,:n//2] = w[:,-n//2:] = 1
        out[:,offset:end] += z.reshape(len(x),-1,3)*w[...,None]
        mass[offset:end] += w[0]
    return out/mass[None,:,None]
