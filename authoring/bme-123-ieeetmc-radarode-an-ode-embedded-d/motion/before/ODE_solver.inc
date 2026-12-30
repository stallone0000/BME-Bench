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
from scipy.optimize import least_squares


def profile(a, t):
    y = np.arange(-1.,1.001,.05)
    tt = np.repeat(t,len(y))
    _,_,power = a.localize(tt,np.tile(y,len(t)),np.arange(-1.,1.01,.1))
    return y, power.reshape(len(t),-1)**2


def fit_tilt(y, scores):
    # Joint likelihood with a smooth orientation trajectory.
    k = len(scores)
    diff = np.diff(np.eye(k),n=3,axis=0)
    prior = 24000*diff.T@diff + 1.*np.eye(k)
    design = np.column_stack([y*y, y, np.ones(len(y))])
    fit = np.zeros(k)
    for width in (.48,.34,.20,.16,.13,.11):
        near = np.abs(y[None,:]-fit[:,None]) < width
        poly = np.linalg.solve(design.T@(near[:,:,None]*design),
                               (design.T@(near*scores)[...,None]))[:,:,0]
        precision = np.maximum(8.,-poly[:,0])
        fit = np.linalg.solve(prior+np.diag(precision),poly[:,1]/2).clip(-1,1)
    # Test a periodic posture model against the local smooth estimate.
    # Weight each beat by the curvature of its profile likelihood.
    time = np.arange(k) - (k-1)/2
    def motion(params):
        w, a, b = params
        return a*np.cos(w*time) + b*np.sin(w*time)

    root = np.sqrt(precision)
    target = poly[:,1]/(2*precision)
    def residual(params):
        return root*(motion(params)-target)

    frequencies = np.linspace(.05, .6, 24)
    basis = np.stack([np.cos(frequencies[:,None]*time),
                      np.sin(frequencies[:,None]*time)],axis=2)
    candidates = np.column_stack((frequencies, np.linalg.pinv(basis) @ fit))
    start = min(candidates, key=lambda z: np.linalg.norm(residual(z)))
    result = least_squares(residual, start, loss='soft_l1', f_scale=2.)
    if result.cost < k:
        return motion(result.x).clip(-1,1)
    return fit


def remove_echoes(a, u, data):
    clean = data.copy()
    noise = find_peaks(a.snr,distance=19,height=7)[0]
    noise = noise[(noise>35)&(noise<a.n-36)]
    noise = noise[np.min(np.abs(u[:,None]-noise),0)>34]
    if len(noise):
        grid = np.linspace(-1,1,41)
        t, amp, score = a.localize(np.repeat(noise,len(grid)),np.tile(grid,len(noise)),
                                    np.arange(-1,1.01,.1))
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
    # Remove the predicted closure before re-estimating reflected energy.
    original = a.b
    for _ in range(2):
        residual = radar.copy()
        for t, amp, angle in zip(v,g,p):
            c = int(t)
            packet = (b.h[0]+angle*b.h[1])*amp
            residual[:,c-32:c+33] -= packet*(1-(t-c))
            residual[:,c-31:c+34] -= packet*(t-c)
        a.measure(residual)
        b.measure(remove_echoes(a,u,radar))
        v, g, _ = b.localize(u+56,p,np.arange(-17.,17.01,.1))
    a.b = original
    _, secondary = profile(b,v)
    p = fit_tilt(y, primary + secondary)
    u, f, _ = a.localize(centers,p,np.arange(-4.,4.01,.04))
    v, g, _ = b.localize(v,p,np.arange(-1.,1.01,.10))
    v, g, _ = b.localize(v,p,np.arange(-.3,.31,.025))
    s = ((.70*f-g)/np.maximum(.70*f+g,.25)/.36).clip(-1,1)
    d = ((v-u-56+5*s)/12).clip(-1,1)
    return u, s, d
