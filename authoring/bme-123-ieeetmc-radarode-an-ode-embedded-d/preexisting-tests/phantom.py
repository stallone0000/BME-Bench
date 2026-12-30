"""Deterministic displacement phantoms. All times in 200 Hz sample units."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


# period, ramp, RSA, independent noise, motion, local faults, clutter, tilt speed
REGIMES = {
    "rest":       (168,  2,  8, .55, 2.6,  6, .23, .19),
    "deep":       (185, -6, 18, .52, 3.8, 10, .35, .26),
    "sleep":      (208,  4, 12, .67, 1.8,  8, .26, .15),
    "turn":       (176,  8, 10, .61, 5.5, 25, .40, .50),
    "fast":       (120, -2,  5, .53, 3.2, 14, .29, .28),
    "recovery":   (146, 22,  9, .65, 4.6, 18, .40, .21),
    "arousal":    (178,-24, 14, .58, 3.7, 18, .34, .34),
    "shallow":    (155,  6,  6, .81, 2.0,  8, .25, .17),
    "irregular":  (165,  5, 22, .62, 4.4, 12, .43, .27),
    "slip":       (162, -8, 12, .56, 3.4, 35, .31, .45),
    "multipath":  (171,  0,  9, .68, 4.2, 14, .74, .23),
    "mixed":      (149, 13, 12, .73, 5.6, 26, .51, .39),
}


def trial(family, rep):
    period, ramp, rsa, sigma, motion, faults, clutter, speed = REGIMES[family]
    rng = np.random.default_rng(72933 + 569*list(REGIMES).index(family) + 31*rep)
    normal, uniform = rng.standard_normal, rng.uniform
    k = 32
    i = np.arange(k)
    phase = uniform(0, 6.28, 5)
    resp = i*uniform(.78, 1.45) + phase[0] + .55*np.sin(.27*i)
    drift = np.linspace(-1, 1, k)
    rr = period + ramp*drift + rsa*np.sin(resp) + normal(k)*2.3 + uniform(-3, 3)
    rr = rr.clip(108, 232)
    r = np.cumsum(np.r_[uniform(96, 130), rr[:-1]])
    n = int(r[-1] + uniform(135, 155))
    s = .46*np.sin(.32*i+phase[1]) + .29*np.sin(resp+.6) + .125*normal(k)
    d = .44*np.cos(.25*i+phase[2]) + .24*np.cos(resp) + .12*normal(k) + .24*(rr-165)/65
    s, d = s.clip(-.96,.96), d.clip(-.96,.96)
    p = .65*np.sin(speed*i+phase[3]) + .18*np.sin(.17*i+phase[4]) + .024*normal(k)
    p = p.clip(-.95,.95)
    gain = uniform(.78,1.22,k)
    u = r + 15 - 5*s + 2*d
    v = u + 56 + 12*d - 5*s

    # Spatial pulse responses and their calibrated postural derivatives.
    grid = np.arange(-32,33)
    kernel = np.zeros((2,2,50,65))
    load = normal((2,50))
    load[1] = .48*load[0] + .87*load[1]
    for b, (hz, width) in enumerate([(13, 10.5), (19, 8.7)]):
        phi = uniform(-.6,.6,(50,1)) + uniform(-1,1)
        carrier = 2*np.pi*uniform(hz-1.8,hz+1.8)*grid/200 + phi
        env = np.exp(-(grid/(width*uniform(.91,1.09)))**2)
        main = load[b,:,None]*np.cos(carrier)*env
        tilt = (.44*(-1)**b)*main + .39*normal((50,1))*np.cos(carrier+.32)*env
        tilt += (.47-.18*b)*load[b,:,None]*np.sin(carrier)*env
        kernel[b] = main, tilt

    # Quiet calibration and measurement share a spatial noise field.
    length = n+1600
    basis = normal((50,5))*.45
    basis[:,:2] += .65*load.T
    common = gaussian_filter1d(normal((5, length)), 1.45)*2.1
    t = np.arange(length)
    common[2] += 2.1*np.sin(.009*t+phase[0])
    for _ in range(13):
        start = rng.integers(1600, length-120)
        common[:,start:start+120] *= 1 + motion*np.hanning(120)
    noise = normal((50,length))*sigma*uniform(.66,1.38,(50,1))
    signal = noise + basis@common
    quiet, radar = signal[:,:1600], signal[:,1600:]
    for _ in range(faults):
        size = rng.integers(48, 174)
        start = rng.integers(0,n-size)
        bad = rng.choice(50,rng.integers(3,12),replace=False)
        radar[bad,start:start+size] += uniform(3,9)*normal((len(bad),size))*np.hanning(size)

    def pulse(b, center, amp, angle):
        j = int(center)
        frac = center-j
        shape = amp*(kernel[b,0]+angle*kernel[b,1])
        radar[:,j-32:j+33] += shape*(1-frac)
        radar[:,j-31:j+34] += shape*frac

    for j in range(k):
        pulse(0,u[j],gain[j]*(1+.36*s[j]),p[j])
        pulse(1,v[j],gain[j]*.70*(1-.36*s[j]),p[j])
        if j+1 < k and rng.random() < clutter:
            # Specular secondary return with independent path and delay.
            pulse(0,u[j]+rr[j]*uniform(.36,.69),uniform(.54,1.39),uniform(-.94,.94))
    return (radar.copy(),quiet.copy(),kernel,k), np.column_stack([r,s,d])
