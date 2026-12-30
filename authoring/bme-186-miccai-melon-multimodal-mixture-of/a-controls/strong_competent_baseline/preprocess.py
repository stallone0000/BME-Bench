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


def power(x):
    return np.einsum("...i,...i->...",x,x)


def dot(x,y):
    return np.einsum("...i,...i->...",x,y)[...,None]


def synchronize(wrist, witness):
    # Profile out the unknown multiaxis transfer in each clock epoch.
    b,n,_ = witness.shape
    samples = np.pad(witness,((0,0),(6,0),(0,0)))
    def taps(j):
        return samples[:,6-j:6-j+n].reshape(-1,600,3)
    y = np.diff(wrist.reshape(-1,600,3),1,axis=1)
    valid = np.isfinite(y[:,:,0])
    y = np.nan_to_num(y)
    def basis(u):
        return np.concatenate((u[:,2:],u[:,1:-1],u[:,:-2],
                               10*u[:,2:]*np.abs(u[:,2:])),axis=2)
    def fit_local(x, z, w):
        wx = (x*w[...,None]).transpose(0,2,1)
        return np.linalg.solve(wx@x+1e-5*np.eye(x.shape[-1]),wx@z)
    scores = []
    grid = (np.arange(4)[:,None]+np.linspace(.12,.88,5)).ravel()
    for lag in grid:
        j,f = divmod(lag,1)
        u = (1-f)*taps(int(j))+f*taps(int(j)+1)
        x = np.diff(basis(u),1,axis=1)[:,::2]
        z = y[:,2::2]
        good = valid[:,2::2]
        x = np.concatenate((x,x*np.linspace(-1,1,x.shape[1])[None,:,None]),axis=-1)
        beta = fit_local(x,z,good)
        beta = fit_local(x,z,good/(.002+power(z-x@beta)))
        cost = power(z-x@beta)
        scores.append(np.sum(good*np.log1p(cost/.001),axis=1))
    scores = np.array(scores)
    best = np.argmin(scores,axis=0)
    c = np.arange(len(best))
    # Carry competing alignments through the nonlinear fit when ambiguous.
    cost = scores[best,c]
    order = scores.argsort(axis=0)
    j = np.where(scores[order[1],c] < 1.7*cost)[0]
    extra = np.where(scores[order[2],c] < 1.35*cost)[0]
    rows = np.r_[c,j,extra]
    lag = grid[np.r_[best,order[1,j],order[2,extra]]]
    def refine(rows, lag):
        integer = lag.astype(int)
        start = rows*600 + rows//(n//600)*6 + 6 - integer
        loc = start[:,None]+np.arange(600)
        raw = samples.reshape(-1,3)
        r = raw[loc]
        dr = raw[loc-1]-r
        f = (lag-integer)[:,None,None]
        # Refine the fractional delays by variable projection, keeping the
        # derivatives orthogonal to local amplitude and channel mixing changes.
        w = valid[rows,2:].astype(float)
        z = y[rows,2:]
        for _ in range(5):
            u = r+f*dr
            phi = basis(u)
            dphi = basis(dr)
            dphi[...,9:] = 20*abs(u[:,2:])*dr[:,2:]
            x = np.diff(phi,1,axis=1)
            dx = np.diff(dphi,1,axis=1)
            time = np.linspace(-1.,1.,x.shape[1])[None,:,None]
            x = np.concatenate((x,x*time),axis=-1)
            dx = np.concatenate((dx,dx*time),axis=-1)
            beta = fit_local(x,z,w)
            err = z-x@beta
            w = valid[rows,2:]/(.00055+power(err))
            tangent = dx@beta
            tangent -= x@fit_local(x,tangent,w)
            step = (w*dot(tangent,err)[...,0]).sum(1)/((w*power(tangent)).sum(1)+1.e-8)
            f = np.clip(f+np.clip(step,-.075,.075)[:,None,None],.10,.90)
        cost = (valid[rows,2:] * np.log1p(power(err)/.00055)).sum(1)
        out = r+f*dr
        return out,cost
    out,cost = refine(rows,lag)
    for idx, start in [(j,len(c)),(extra,len(c)+len(j))]:
        trial = start+np.arange(len(idx))
        accept = cost[trial] < cost[idx]
        cost[idx[accept]] = cost[trial[accept]]
        out[idx[accept]] = out[trial[accept]]
    aligned = out[:len(c)].reshape(b,n,3)
    # Neighboring epochs constrain each other's knot gains. Check the
    # common fit for whole-sample aliases hidden by free local tap gains.
    pilot = fit(wrist,aligned,.003,2,4)
    high = np.diff(pilot.reshape(-1,600,3),2,axis=1)
    suspect = np.flatnonzero(np.nanmedian(power(high),axis=1) > .032**2)
    search = (np.arange(4)[:,None]+np.linspace(.10,.90,9)).ravel()
    for row in suspect:
        variants,loss = refine(np.full(len(search),row),search)
        pick = loss.argmin()
        if loss[pick] < cost[row]:
            out[row] = variants[pick]
    return aligned

def impute(y):
    from scipy.ndimage import median_filter
    z = np.nan_to_num(y)
    med = median_filter(z,(1,5,1))
    z = y.copy()
    z[power(z-med)>.065**2] = np.nan
    for row in z:
        good = np.isfinite(row[:,0])
        for a in row.T:
            a[~good] = np.interp(np.flatnonzero(~good),np.flatnonzero(good),a[good])
    return z


def contact(s):
    axis = signal.lfilter([.025],[1,-.975],s,axis=1,zi=.975*s[:,:1])[0]
    energy = power(s-axis)
    v = energy/(energy+.038**2)
    load = 1+.70*signal.lfilter([.018],[1,-.982],v,axis=1)
    return axis,load[...,None]


def apply(x,axis,load):
    return (x+.65*axis*dot(x,axis))*load


def unmix(x,axis,load):
    return (x-axis*(.65/(1+.65*dot(axis,axis))*dot(x,axis)))/load


def estimate(wrist,aligned,noise):
    # Initial linearization at constant load, then update both mechanical
    # states from the decontaminated sequence and solve for shared knots.
    y = fit(wrist,aligned,noise,2,4)
    for it in range(4):
        s = impute(y)
        axis,load = contact(s)
        base = signal.savgol_filter(s,21,2,axis=1)
        z = unmix(wrist-base,axis,load)
        res = fit(z,aligned,noise,2,4)
        y = base + apply(res,axis,load)
    return y,axis,load


def restore(wrist,witness,noise):
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import uniform_filter1d
    aligned = synchronize(wrist,witness)
    x,_,_ = estimate(wrist,aligned,noise)
    # Robust outlier removal around a band-limited pilot, cubic gap repair.
    guide = impute(x)
    for _ in range(3):
        local = signal.sosfiltfilt(signal.butter(5,5.4,fs=20,output='sos'),guide,axis=1)
        good = power(x-local)<.044**2
        for y,a,ok in zip(guide,x,good):
            y[ok] = a[ok]
            y[~ok] = CubicSpline(np.where(ok)[0],a[ok])(np.where(~ok)[0])
    # Pool local periodograms across axes and neighboring times. Preserve
    # slow posture and estimate the mobile component with a Wiener mask.
    trend = signal.sosfiltfilt(signal.butter(4,.30,fs=20,output='sos'),guide,axis=1)
    dynamic = np.pad((guide-trend).transpose(0,2,1),((0,0),(0,0),(64,64)),mode='reflect')
    f,t,z = signal.stft(dynamic,fs=20,nperseg=96,noverlap=80)
    p = uniform_filter1d((abs(z)**2).mean(1),5,axis=-1)
    floor = noise**2*1.5/96
    gain = np.maximum(0,1-1.2*floor/np.maximum(p,1.e-15))
    gain[:,f>5.7] = 0
    _,y = signal.istft(z*gain[:,None],fs=20,nperseg=96,noverlap=80)
    return trend+y[:,:,64:64+x.shape[1]].transpose(0,2,1)
