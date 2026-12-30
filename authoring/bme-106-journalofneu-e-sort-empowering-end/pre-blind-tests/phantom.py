"""Compact axial array, moving current sources and correlated extracellular background."""
import numpy as np
from scipy.signal import lfilter

# pitch, noise, motion in row spacings, mode, annotation count, pair fraction,
# spatial correlation, artifact rate, amplitude scale
CASES = [
    (20, 15, 1.22, 'ramp',  8, .27, .23,  6, 1.00),
    (15, 18, -.95, 'jump', 10, .31, .35, 12, 1.02),
    (12, 21, .73, 'flex', 12, .35, .26,  8, 1.00),
    (18, 25, 1.12, 'wave',  8, .25, .42,  6, 1.15),
    (16, 17,-1.35, 'ramp',  6, .39, .21, 16,  .95),
    (12, 15, 1.18, 'jump',  7, .38, .46, 19,  .90),
    (20, 22, -.82, 'flex', 10, .30, .31,  9, 1.06),
    (15, 19,-1.21, 'wave',  9, .43, .25, 10, 1.01),
    (18, 23, -.81, 'jump', 12, .38, .18,  7, 1.13),
    (13, 17, 1.42, 'ramp',  7, .27, .41, 14,  .94),
    (16, 20, .84, 'flex',  9, .41, .22, 12, 1.02),
    (20, 26,-1.02, 'wave', 12, .33, .35, 15, 1.18)
]


def sites(pitch):
    return np.array([(x*pitch, z*pitch) for z in range(8) for x in (-.68,.68)])


def background(rng, n, sd, corr, pole):
    raw = rng.normal(size=(n+128,17))
    ar = lfilter([1], [1, -pole], raw, axis=0)
    ar -= lfilter([.05], [1,-.95], ar, axis=0)
    ar = ar[128:]/ar[128:].std(axis=0)
    return sd*(np.sqrt(corr)*ar[:,16:] + np.sqrt(1-corr)*ar[:,:16])


def morphology(rng):
    return (rng.uniform(.83,1.17), rng.uniform(2.5,5.3), rng.uniform(7,14),
            rng.uniform(.26,.62), rng.uniform(-.65,.65), rng.uniform(-.45,.45))


def field(grid, x, z, morph, phase=0):
    radius, width, delay, ratio, tilt, slope = morph
    lateral, axial = (grid-[x,z]).T
    dist = np.hypot(lateral, axial)
    # Spatial attenuation with finite source radius and a displaced return current.
    def decay(a):
        return (1+(lateral**2+a**2)/(1.28*radius)**2)**-1.42
    t = np.arange(-48,48)[:,None]-phase-slope*axial
    v = -decay(axial)*np.exp(-.5*(t/width)**2)
    v += ratio*decay(axial-tilt)*np.exp(-.5*((t-delay)/(width*1.57))**2)
    v += .14*decay(axial+tilt)*np.exp(-.5*((t+9)/4.2)**2)
    return v


def motion(mode, q, u):
    if mode == 'ramp':
        return np.minimum(1, 1.15*q)
    if mode == 'jump':
        return (.07*np.sin(q*10) + (q>.23)*.78 + (q>.54)*.22 - (q>.78)*.65)
    if mode == 'flex':
        return np.sin(7*q+u*.27)*(.64+.32*np.sin(u+1))
    return np.sin(5.6*q)


def make(case):
    pitch, sd, extent, mode, shots, pair, corr, artifacts, gain = CASES[case]
    rng = np.random.default_rng(729475+case*1531)
    grid = sites(pitch)/pitch
    n, k = 96000, 6
    pole = rng.uniform(.42,.71)
    def noise(m):
        return background(rng,m,sd,corr,pole)
    z = np.linspace(1.05,5.95,k)+rng.uniform(-.17,.17,k)
    x = np.array([-.55,.52,-.43,.45,-.57,.58])*rng.choice([-1,1])+rng.uniform(-.20,.20,k)
    order = rng.permutation(k)
    x,z = x[order],z[order]
    shapes = [morphology(rng) for _ in range(k)]
    amp = rng.permutation([69,82,96,108,128,145])*gain
    radius_gain = np.array([amp[u]/-field(grid,x[u],z[u],shapes[u]).min() for u in range(k)])
    def wave(u, dz=0, phase=0):
        return radius_gain[u]*field(grid,x[u],z[u]+dz,shapes[u],phase)
    ref = np.stack([wave(u)[19:79] for u in range(k)])
    noise_bank = noise(128*96).reshape(-1,96,16)
    cal = noise(k*shots*96).reshape(k,shots,96,16)
    for u in range(k):
        for row in cal[u]:
            row += rng.lognormal(-.005,.10)*wave(u,0,rng.uniform(-.5,.5))
            if rng.random()<.11:
                row += wave((u+rng.integers(1,k))%k,0,rng.uniform(-26,26))
    traces = noise(n)
    # Nonstationary electrode background and localized switching transients.
    traces *= (1+.17*np.sin(np.arange(n)*.00016))[:,None]
    t = np.arange(-48,48)
    for _ in range(artifacts*3):
        a = rng.integers(0,n-96)
        w = rng.uniform(1.3,6)
        pulse = (t/w)*np.exp(-.5*(t/w)**2)*rng.uniform(150,340)
        if rng.random()<.45:
            traces[a:a+96] += pulse[:,None]*rng.uniform(.7,1.3,16)
        else:
            traces[a:a+96,rng.integers(16)] += pulse
    events = [[] for _ in range(k)]
    def add(u, a):
        if all(abs(a-b)>=62 for b in events[u]):
            events[u].append(a)
            return True
        return False
    rates = rng.permutation([23,36,43,54,61,75])
    for u in range(k):
        for a in rng.integers(110,n-110,rates[u]):
            if add(u,a) and rng.random()<pair:
                v = (u+rng.integers(1,k))%k
                add(v,a+rng.integers(-12,13))
    truth = []
    for u,row in enumerate(events):
        for a in sorted(row):
            dz = extent*motion(mode,a/n,u)+rng.normal(0,.04)
            traces[a-48:a+48] += rng.lognormal(-.011,.15)*wave(u,dz,rng.uniform(-.5,.5))
            truth.append((a,u))
    return (np.array(cal,'f'), np.array(noise_bank,'f'), np.array(grid*pitch,'f'),
            np.array(traces,'f'), ref, np.array(truth))
