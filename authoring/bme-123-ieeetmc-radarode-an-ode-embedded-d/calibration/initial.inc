        return recover(*x)


import numpy as np
from scipy.signal import find_peaks


def fit_tilt(a, t, damping=1.3):
    # Profile the packet amplitudes and continuous times. Use curvature
    # regularization for slowly varying orientation, with robust residuals.
    k = len(t)
    y = np.arange(-1.,1.001,.04)
    tt = np.repeat(t,len(y))
    _,_,power = a.localize(tt,np.tile(y,k),np.arange(-3.,3.01,.2))
    scores = power.reshape(k,-1)**2
    idx = scores.argmax(1)
    raw = y[idx]
    diff = np.diff(np.eye(k),n=2,axis=0)
    prior = damping*diff.T@diff + .025*np.eye(k)
    weights = np.ones(k)
    for _ in range(4):
        fit = np.linalg.solve(prior+np.diag(weights),weights*raw)
        weights = np.minimum(1,.22/(np.abs(raw-fit)+1e-6))
    return fit.clip(-.97,.97)


def remove_echoes(a, u, data):
    clean = data.copy()
    noise = find_peaks(a.snr,distance=19,height=5)[0]
    noise = noise[(noise>35)&(noise<a.n-36)]
    noise = noise[np.min(np.abs(u[:,None]-noise),0)>34]
    if len(noise):
        grid = np.linspace(-1,1,41)
        t, amp, score = a.localize(np.repeat(noise,len(grid)),np.tile(grid,len(noise)),
                                    np.arange(-3,3.01,.15))
        for i, j in enumerate(score.reshape(len(noise),-1).argmax(1)):
            ix = i*len(grid)+j
            packet = (a.h[0]+grid[j]*a.h[1])*amp[ix]
            c = int(t[ix])
            f = t[ix]-c
            clean[:,c-32:c+33] -= packet*(1-f)
            clean[:,c-31:c+34] -= packet*f
    return clean


def recover(a,b,centers,radar):
    p = fit_tilt(a,centers)
    u, f, _ = a.localize(centers,p,np.arange(-4.,4.01,.04))
    b.measure(remove_echoes(a,u,radar))
    v, g, _ = b.localize(u+56,p,np.arange(-17.,17.01,.2))
    v, g, _ = b.localize(v,p,np.arange(-.3,.31,.025))
    s = ((.70*f-g)/np.maximum(.70*f+g,.25)/.36).clip(-1,1)
    # Shrink noisy ratio measurements toward the local physiological trend.
    diff = np.diff(np.eye(len(u)),n=2,axis=0)
    s = np.linalg.solve(np.eye(len(u))+.055*diff.T@diff,s).clip(-1,1)
    d = ((v-u-56+5*s)/12).clip(-1,1)
    return np.column_stack([u-15+5*s-2*d, s, d])
