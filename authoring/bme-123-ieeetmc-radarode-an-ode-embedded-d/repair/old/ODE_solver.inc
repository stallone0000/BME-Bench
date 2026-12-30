        return recover(*x)


import numpy as np
from scipy.signal import find_peaks


def profile(a, t):
    y = np.arange(-1.,1.001,.05)
    tt = np.repeat(t,len(y))
    _,_,power = a.localize(tt,np.tile(y,len(t)),np.arange(-3.,3.01,.18))
    return y, power.reshape(len(t),-1)**2


def fit_tilt(y, scores):
    # Joint likelihood with a smooth orientation trajectory.
    k = len(scores)
    diff = np.diff(np.eye(k),n=2,axis=0)
    prior = 240*diff.T@diff + 1.*np.eye(k)
    design = np.column_stack([y*y, y, np.ones(len(y))])
    fit = np.zeros(k)
    for _ in range(5):
        near = np.abs(y[None,:]-fit[:,None]) < .39
        poly = np.linalg.solve(design.T@(near[:,:,None]*design),
                               (design.T@(near*scores)[...,None]))[:,:,0]
        precision = np.maximum(8.,-poly[:,0])
        fit = np.linalg.solve(prior+np.diag(precision),poly[:,1]/2).clip(-.97,.97)
    return fit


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
    y, primary = profile(a,centers)
    p = fit_tilt(y,primary)
    u, f, _ = a.localize(centers,p,np.arange(-4.,4.01,.04))
    b.measure(remove_echoes(a,u,radar))
    v, g, _ = b.localize(u+56,p,np.arange(-17.,17.01,.2))
    _, secondary = profile(b,v)
    p = fit_tilt(y, primary + secondary)
    u, f, _ = a.localize(centers,p,np.arange(-4.,4.01,.04))
    v, g, _ = b.localize(v,p,np.arange(-1.,1.01,.10))
    v, g, _ = b.localize(v,p,np.arange(-.3,.31,.025))
    s = ((.70*f-g)/np.maximum(.70*f+g,.25)/.36).clip(-1,1)
    # Shrink noisy ratio measurements toward the local physiological trend.
    diff = np.diff(np.eye(len(u)),n=2,axis=0)
    s = np.linalg.solve(np.eye(len(u))+.055*diff.T@diff,s).clip(-1,1)
    d = ((v-u-56+5*s)/12).clip(-1,1)
    # A weak closure may jump one carrier period. Compare against
    # neighboring systolic times before accepting an isolated jump.
    trend = np.linalg.solve(np.eye(len(u))+.9*diff.T@diff,d)
    alt, amp, _ = b.localize(u+56+12*trend-5*s,p,np.arange(-6.,6.01,.05))
    bad = np.abs(trend-d)>.39
    d[bad] = ((alt-u-56+5*s)/12).clip(-1,1)[bad]
    return np.column_stack([u-15+5*s-2*d, s, d])
