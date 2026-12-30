"""Optical bench. All time and amplitude targets are upstream of camera synthesis."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from scipy.signal import find_peaks
import torch
from camera import instrument

# nominal bpm, excursion, respiration, RSA, AM, peak OD, shot, shear,
# contamination, lowest saturation, illumination, occlusion
DOMAINS = {
    'tungsten': (69, 7, 12, 3.6,.13, 4.2,.52, 2.4, .14, 93, 5, 0),
    'sprint': (131, 18, 20, 3.4,.14, 3.1,.64, 3.5, .19, 90, 7, 0),
    'slow': (55, 6, 14, 3.1,.10, 3.4,.49, 2.2, .21, 91, 4, 1),
    'low_return': (88, 10, 17, 3.8,.14, 1.8,.67, 2.6, .12, 89, 5, 0),
    'tracking': (96, 13, 13, 4.3,.14, 3.5,.52, 5.5, .27, 93, 8, 1),
    'oxygen_ramp': (78, 9, 18, 3.6,.10, 3.7,.54, 3.1, .20, 83, 6, 0),
    'double_time': (105, 16, 21, 2.6,.19, 3.0,.59, 3.6, .16, 87, 9, 1),
    'shallow': (72, 7, 16, 1.7,.055, 4.1,.52, 2.4, .17, 91, 6, 0),
    'recovery': (111, 29, 17, 4.2,.13, 3.6,.58, 3.4, .19, 86, 7, 1),
    'sway': (65, 9, 12, 4.6,.11, 2.9,.60, 5.7, .23, 88, 8, 0),
    'backlit': (91, 11, 20, 3.8,.16, 2.4,.70, 3.6, .20, 92, 10, 1),
    'mixed': (83, 14, 15, 3.4,.125, 2.7,.66, 4.2, .25, 85, 9, 1),
}


def crests(x):
    i = find_peaks(x, distance=9, prominence=.25*np.std(x))[0]
    return i + .5*(x[i-1]-x[i+1])/(x[i-1]-2*x[i]+x[i+1])


def make(domain, rep):
    idx = list(DOMAINS).index(domain)
    rng = np.random.default_rng([947651, idx, rep])
    U = rng.uniform
    N = rng.standard_normal
    bpm, change, br, rsa, am, strength, noise, shear, reject, low, light, occl = DOMAINS[domain]
    n = 1800
    t = np.arange(n)/30
    def osc(f):
        return np.sin(2*np.pi*f*t + U(0, 6.28))
    def colored(shape, width):
        x = blur(N(shape), width, axis=-1)
        return x/x.std(axis=-1, keepdims=True)

    def clock(rate):
        return U(0, 6.28) + 2*np.pi*(np.cumsum(rate)-.5*rate)/1800

    breath = br + U(-.75,.75) + U(1.2,2.7)*osc(U(.018,.04))
    breath = np.clip(breath,9.,24.)
    theta = clock(breath)
    trend = osc(U(.012,.032))
    if domain == 'recovery':
        trend = np.tanh((26-t)/6)
    heart = bpm + U(-2,2) + change*trend + rsa*np.sin(theta) + 1.4*osc(.086)
    phi = clock(heart)
    center = U(22,39)
    sat = U(96.2,99.1)
    saturation = sat - (sat-low)*np.exp(-.5*((t-center)/U(3.5,8))**2) + .45*osc(.023)
    anchors = np.array([U(1.23,1.5), U(.45,.69)])
    ratio = np.interp(saturation, [80,100], anchors)
    amp = strength*.001*(1+am*np.cos(theta+U(-1,1))+.09*osc(.074)+.05*osc(.027))
    wave = amp*(np.cos(phi)+U(.18,.33)*np.cos(2*phi+.41)+U(.06,.14)*np.cos(3*phi+.65))
    target = np.array([ratio*wave, 2*wave, wave])
    centers = np.arange(300,1501,60)
    def mean(x, radius):
        return np.array([x[c-radius:c+radius].mean() for c in centers])
    truth = target, crests(wave), mean(heart,90), mean(breath,210), mean(saturation,60)

    # Spatially calibrated gain field and low-order illumination over the face.
    pos = np.indices((5,5)).reshape(2,-1).T / 2. - 1
    pos = pos[rng.permutation(25)]
    sens = U(.48,1.52,(25,1))*U(.81,1.19,(25,3))
    clean = sens[:,None,:]*target.T
    drift = .036*colored((25,n),85)[:,:,None]
    clean *= 1 + drift
    lamp = light*.001*(.55*colored((3,3,n),5)+.45*colored((3,3,n),30))
    f = 2*bpm/60 if domain=='double_time' else U(.86,2.32)
    lamp[0] += light*.001*U(-1,1,(3,1))*osc(f)
    obs = clean + np.einsum('ij,jct->itc', np.c_[np.ones(25),pos], lamp)
    shade = shear*.001*colored((25,n),4)
    coupling = U(.96,1.04,(25,1,3))
    obs += shade[:,:,None]*coupling
    usable = np.ones((25,n), dtype=bool)
    # Local tracking failures have a stable spectral direction over a short burst.
    for _ in range(int(25*reject*60/2.2)):
        row = rng.integers(25)
        start = rng.integers(n-30)
        end = min(n,start+rng.integers(30,115))
        artifact = colored((end-start,),U(1,5))
        usable[row,start:end] = False
        obs[row,start:end] += U(.006,.026)*artifact[:,None]*U(-1,1,(1,3))
    if occl:
        for start in rng.integers(100,n-90,size=5):
            rows = rng.choice(25, 13, replace=False)
            usable[rows,start:start+25] = False
            obs[rows,start:start+25] += .014*N((13,25,3))
    if noise*.001*1.4 > .001:
        raise ValueError("read noise scale")
    read = noise*.001*N(obs.shape)*U(.7,1.4,(25,1,3))
    obs += read
    check_sampling(pos, sens, target, usable, drift, shade[:,:,None]*(coupling-1), read)
    # Factory differential camera response, driven by the reference photodiodes.
    query = np.zeros((25,n,6))
    query[:,:,:3] = colored((25,3,n),18).transpose(0,2,1)
    raw = np.zeros_like(query)
    raw[:,:,3:] = light*.001*colored((25,3,n),3).transpose(0,2,1)
    camera = instrument()
    camera.get_query(torch.from_numpy(query))
    raw[:,:,:3] = obs - camera(torch.from_numpy(raw)).numpy()
    return (raw, query, sens, pos, anchors, centers), truth


def response(pos, sens):
    # Orthonormal coordinates for reference signals (red, 2*blue, blue).
    basis = np.array([[1.,0.],[0.,2/np.sqrt(5)],[0.,1/np.sqrt(5)]])
    d = sens[:,:,None]*basis
    d -= d.mean(axis=1, keepdims=True)
    x = np.column_stack((np.ones(len(pos)), pos))
    d = d.reshape(len(pos),6)
    d -= x @ np.linalg.lstsq(x,d,rcond=None)[0]
    d = d.reshape(-1,2)
    return np.linalg.svd(d,compute_uv=False)[-1]/np.sqrt(len(pos)), d


def check_sampling(pos, sens, target, usable, drift, leakage, read):
    counts = usable.sum(axis=0)
    good = counts >= 13
    masks, groups = np.unique(usable[:,good].T,axis=0,return_inverse=True)
    frames = np.flatnonzero(good)
    residual = drift*sens[:,None,:]*target.T + leakage + read
    energy = cross = 0.
    floor = np.inf
    for i, m in enumerate(masks):
        sigma, design = response(pos[m],sens[m])
        floor = min(floor,sigma)
        j = frames[groups.ravel()==i]
        pulse = design @ np.stack((target[0,j], np.sqrt(5)*target[2,j]))
        err = residual[np.ix_(m,j)].transpose(0,2,1).reshape(pulse.shape)
        energy += np.sum(pulse**2)
        cross += np.sum(pulse*err)
    edges = np.flatnonzero(np.diff(np.r_[False,~good,False]))
    gap = np.diff(edges)[::2].max(initial=0)
    p = np.sqrt(np.mean(target[2]**2))
    stats = dict(full=response(pos,sens)[0], regular=floor, rows=counts.min(),
                 outages=(~good).sum(), gap=gap, affected=1-usable.mean(),
                 blue=p, drift=np.abs(drift).max(),
                 shading=np.sqrt(np.mean(leakage**2))/p,
                 noise=np.sqrt(np.mean(read**2))/p, bias=abs(cross)/energy)
    if not (stats['full'] >= .08 and floor >= .05 and counts.min() >= 3
            and stats['outages'] <= 130 and gap <= 45 and stats['affected'] <= .28
            and .0013 <= p <= .0032 and stats['drift'] <= .19
            and stats['shading'] <= .07 and stats['noise'] <= .55 and stats['bias'] <= .03):
        raise ValueError(f"invalid acquisition: {stats}")
    return stats
