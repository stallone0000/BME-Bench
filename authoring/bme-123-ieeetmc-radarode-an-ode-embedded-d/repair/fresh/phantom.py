"""Independent displacement synthesis. All time coordinates in samples."""
import numpy as np

# interval, modulation, receiver SD, motion, burst count, echo probability, drift, second sensitivity
REGIMES = {
    'fractional': (163, 13, .58, .45, 4, .08, .42, 1),
    'brady': (216, 19, .70, .8, 6, .26, .65, .94),
    'crowded': (116, 11, .63, .65, 5, .16, .68, 1),
    'alternans': (170, 54, .62, .7, 7, .24, .6, .96),
    'acceleration': (170, 65, .68, .65, 5, .32, .8, 1),
    'motion': (155, 32, .65, 2.6, 9, .22, .7, .96),
    'heterogeneous': (182, 34, .82, .85, 6, .25, .7, 1),
    'reflections': (197, 23, .64, .65, 5, .91, .7, 1),
    'drop_ins': (174, 39, .65, .65, 44, .21, .56, 1),
    'rotation': (160, 31, .7, .6, 6, .27, 1, 1),
    'weak_return': (176, 33, .63, .7, 4, .25, .55, .78),
    'mixed': (170, 52, .72, 1.4, 16, .54, .87, .95),
}


def simulate(name, rep):
    rng = np.random.default_rng([76329017, list(REGIMES).index(name), rep])
    base, swing, sd, motion, bursts, echoes, drift, sensitivity = REGIMES[name]
    uniform, normal = rng.uniform, rng.standard_normal
    k = np.arange(32)
    def osc(period):
        return np.sin(2*np.pi*k/period + uniform(0, 6.28))
    modulation = .62*osc(17) + .38*uniform(-1, 1, 32)
    if name == 'alternans':
        modulation = (-1.)**k * uniform(.72, 1, 32)
    if name == 'acceleration':
        modulation = np.linspace(1, -1, 32)
    rr = np.clip(base + swing*modulation[:31], 105, 235)
    if name == 'crowded':
        rr[7] = 105
    if name == 'brady':
        rr[12] = 235
    r = np.r_[0, rr.cumsum()] + [90., 135., uniform(90,135)][rep % 3]
    n = int(np.ceil(r[-1])) + [125, 159, 143][rep % 3]
    s = np.clip(.58*osc(13) + .32*normal(32), -1, 1)
    d = np.clip(.57*osc(21) + .36*normal(32), -1, 1)
    if name == 'alternans':
        s = .6*s + .4*(-1.)**k
    p = drift*osc(24 if name == 'rotation' else 35)
    gain = uniform(.75, 1.25, 32)
    gain[1:3] = [.75, 1.25]

    h = np.empty((2,2,50,65))
    for b, level in enumerate([1., sensitivity]):
        for a, scale in enumerate([1., .56]):
            lag = np.arange(-32,33) - uniform(-3,3,(50,1))
            phase = uniform(0, 2*np.pi, (50,1))
            arg = lag * uniform(.31, .65, (50,1))
            packet = np.exp(-.5*(lag/10)**2)*(np.cos(arg+phase)+.27*np.sin(1.57*arg-phase))
            h[b,a] = level*scale*packet*uniform(.84,1.46,(50,1))
    # Opposing directional gains in the two vibration modes.
    h[0,1] += .54*h[0,0]
    h[1,1] -= .54*h[1,0]
    scales = sd*np.exp(uniform(-(.96 if name=='heterogeneous' else .46),
                                .96 if name=='heterogeneous' else .46,(50,1)))
    field = normal((50,4))
    def background(length):
        t = np.arange(length)
        carrier = normal((4,length))
        carrier[:,1:] += .55*carrier[:,:-1].copy()
        envelope = .45 + .55*np.sin(t/273+uniform(0,6.28))**2
        breath = normal((50,1))*np.sin(.009*t + uniform(0,6.28))
        return scales*normal((50,length)) + motion*(field@carrier)*envelope/2 + .22*breath
    quiet = background(1600)
    x = background(n)
    for _ in range(bursts):
        width = int(rng.integers(7, 39))
        start = rng.integers(n-width)
        rows = rng.choice(50, size=5, replace=False)
        x[rows,start:start+width] += 3.8*normal((5,width))*np.hanning(width)
    def add(center, b, weight, angle):
        j = int(np.floor(center))
        f = center-j
        packet = weight*(h[b,0]+angle*h[b,1])
        for shift, coef in [(0,1-f),(1,f)]:
            lo = j-32+shift
            x[:,lo:min(lo+65,n)] += coef*packet[:,:min(65,n-lo)]
    for i in k:
        c = r[i]+15-5*s[i]+2*d[i]
        add(c,0,gain[i]*(1+.36*s[i]),p[i])
        add(c+56+12*d[i]-5*s[i],1,.7*gain[i]*(1-.36*s[i]),p[i])
        if rng.random() < echoes:
            add(c+uniform(41,83),0,uniform(.45,1.09),uniform(-1,1))
    return (x,quiet,h,32), np.column_stack((r,s,d))
