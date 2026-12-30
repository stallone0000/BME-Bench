        centers, compression, duration = recover(*x)
        load, fill = getattr(self, 'memory', (0.,0.))
        beats = []
        for c,a,b in zip(centers,compression,duration):
            s = np.clip((a-.30*load-.10*fill)/.60,-1.,1.)
            d = np.clip((b-.23*fill+.12*load)/.65,-1.,1.)
            beats.append([c-15+5*s-2*d-4*load+3*fill,s,d])
            load = .78*load+.22*s
            fill = .61*fill+.39*d
        self.memory = load, fill
        return np.array(beats)


import numpy as np
from scipy.signal import find_peaks


def _log_transition(y):
    dy = y[1]-y[0]
    edges = np.r_[-np.inf, y[:-1]+0.5*dy, np.inf]
    lo, hi = y[:,None]-0.29, y[:,None]+0.29
    trans = np.maximum(0., np.minimum(hi, edges[None,1:])-np.maximum(lo, edges[None,:-1]))/0.58
    trans /= trans.sum(axis=1, keepdims=True)
    return np.log(np.maximum(trans, 1e-300))


_Y_GRID = np.arange(-1., 1.001, .05)
_LOG_T = _log_transition(_Y_GRID)


def profile(a, t):
    y = _Y_GRID
    tt = np.repeat(t,len(y))
    _,_,power = a.localize(tt,np.tile(y,len(t)),np.arange(-1.,1.01,.1))
    return y, power.reshape(len(t),-1)**2


def fit_tilt(y, scores):
    # Exact forward-backward posterior mean under bounded uniform increments
    # in [-0.29, 0.29] clipped to [-1, 1], reset at each epoch.
    log_l = 0.5*scores
    n_beats, n_grid = log_l.shape
    alpha = np.empty((n_beats, n_grid))
    beta = np.zeros((n_beats, n_grid))
    alpha[0] = log_l[0] - log_l[0].max()
    for k in range(1, n_beats):
        tmp = alpha[k-1][:,None] + _LOG_T
        m = tmp.max(axis=0)
        alpha[k] = log_l[k] + m + np.log(np.exp(tmp-m).sum(axis=0))
        alpha[k] -= alpha[k].max()
    for k in range(n_beats-2, -1, -1):
        tmp = _LOG_T + (log_l[k+1]+beta[k+1])[None,:]
        m = tmp.max(axis=1)
        beta[k] = m + np.log(np.exp(tmp-m[:,None]).sum(axis=1))
        beta[k] -= beta[k].max()
    post = alpha + beta
    post -= post.max(axis=1, keepdims=True)
    weights = np.exp(post)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights @ y).clip(-1., 1.)


def _subtract_packets(data, h, centers, amps, angles):
    out = data.copy()
    n = data.shape[1]
    for t, amp, angle in zip(centers, amps, angles):
        if amp <= 0.:
            continue
        c = int(t)
        f = t - c
        packet = (h[0]+angle*h[1])*amp
        for left, wt in ((c-32, 1.-f), (c-31, f)):
            if left < 0 or left >= n:
                continue
            end = min(n, left+65)
            out[:,left:end] -= wt*packet[:,:end-left]
    return out


def remove_echoes(a, u, data):
    clean = data.copy()
    noise = find_peaks(a.snr,distance=18,height=6.5)[0]
    noise = noise[(noise>35)&(noise<a.n-36)]
    if len(noise):
        d = noise[None,:] - u[:,None]
        valid = (np.min(np.abs(d), axis=0) > 12) & np.any((d >= 40) & (d <= 71), axis=0)
        noise = noise[valid]
    if len(noise):
        grid = _Y_GRID
        t, amp, score = a.localize(np.repeat(noise,len(grid)),np.tile(grid,len(noise)),
                                    np.arange(-1,1.01,.1))
        ts, amps, angs = [], [], []
        for i, j in enumerate(score.reshape(len(noise),-1).argmax(1)):
            ix = i*len(grid)+j
            if 0.18 <= amp[ix] <= 1.1:
                ts.append(t[ix])
                amps.append(amp[ix])
                angs.append(grid[j])
        if ts:
            clean = _subtract_packets(clean, a.h, ts, amps, angs)
    return clean


def recover(a,b,centers,radar):
    y, primary = profile(a,centers)
    p = fit_tilt(y,primary)
    u, f, _ = a.localize(centers,p,np.arange(-4.,4.01,.04))
    no_prim = _subtract_packets(radar, a.h, u, f, p)
    a.measure(no_prim)
    clean_b = remove_echoes(a,u,no_prim)
    b.measure(clean_b)
    v, g, _ = b.localize(u+56,p,np.arange(-17.,17.01,.2))
    # Remove fitted primary and closure before re-estimating reflected energy.
    for _ in range(2):
        no_ps = _subtract_packets(no_prim, b.h, v, g, p)
        a.measure(no_ps)
        clean_b = remove_echoes(a,u,no_prim)
        b.measure(clean_b)
        v, g, _ = b.localize(u+56,p,np.arange(-17.,17.01,.1))
    echo_only = no_prim - clean_b
    clean_a = _subtract_packets(radar - echo_only, b.h, v, g, p)
    a.measure(clean_a)
    _, primary2 = profile(a, u)
    _, secondary2 = profile(b, v)
    p = fit_tilt(y, primary2 + secondary2)
    u, f, _ = a.localize(u,p,np.arange(-1.5,1.51,.03))
    v, g, _ = b.localize(v,p,np.arange(-1.,1.01,.05))
    v, g, _ = b.localize(v,p,np.arange(-.3,.31,.025))
    s = ((.70*f-g)/np.maximum(.70*f+g,.25)/.36).clip(-1,1)
    d = ((v-u-56+5*s)/12).clip(-1,1)
    return u, s, d
