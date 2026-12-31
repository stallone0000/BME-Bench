"""Independent transmission scans and held-out projections."""
from pathlib import Path
import numpy as np

CELLS = np.loadtxt(Path(__file__).with_name('cells.txt'))
# angular span, views, pitch in cells, band, two additives, speed offsets,
# gain drift, timing drift, shadow probability, dropout, noise, morphology
FAMILIES = [
    (174,15,.97,1.0,3,8,-24,31,1,1,.12,.12,1,0),
    (139,15,.96,.88,4,9,-22,28,1,1,.08,.16,1,1),
    (170,14,.94,1.1,5,7,-33,20,1.7,.9,.09,.15,.92,2),
    (165,16,.99,.86,3,10,-18,28,1,1.9,.15,.13,1,0),
    (156,15,.97,1.,11,8,-20,19,1,1,.17,.23,1.1,1),
    (174,14,.98,1.16,4,7,-15,16,1,1,.12,.09,.95,2),
    (167,15,.95,.94,5,9,-35,22,1.5,1.4,.16,.19,1.2,0),
    (145,14,.96,1.,3,8,-19,32,.8,1.1,.11,.14,1,2),
    (175,16,.95,.89,11,10,-26,24,1.7,1.5,.19,.18,.85,1),
    (169,15,.99,1.1,4,9,-22,21,1.1,1.8,.14,.3,1,0),
    (177,13,.97,.93,5,7,-26,24,1.5,1,.12,.2,1.05,1),
    (151,16,.96,1.12,3,10,-17,22,1.1,.8,.16,.16,1.1,2),
]
N = 12


def paths(angles, offsets):
    """Slab intersection with unit direction; convert cell lengths to mm."""
    x, y = np.meshgrid(np.arange(N)-N/2, np.arange(N)-N/2)
    lo, hi = -np.inf, np.inf
    for grid, normal, tangent in ((x, np.cos(angles), -np.sin(angles)),
                                  (y, np.sin(angles), np.cos(angles))):
        origin = offsets * normal[:, None]
        entry = (grid.ravel() - origin[..., None]) / tangent[:, None, None]
        exit = entry + 1 / tangent[:, None, None]
        lo = np.maximum(lo, np.minimum(entry, exit))
        hi = np.minimum(hi, np.maximum(entry, exit))
    return np.maximum(hi-lo, 0)*2.


def mixture(rng, morphology):
    y, x = (np.indices((N,N)) - (N-1)/2)
    bg = (rng.uniform(.055,.115,(2,1,1)) + rng.uniform(-.004,.004,(2,1,1))*x
          + rng.uniform(-.004,.004,(2,1,1))*y
          + .009*np.sin(.55*x + .4*y + rng.uniform(0,6,(2,1,1))))
    fg = np.zeros_like(bg)
    for j in range(6):
        t = rng.uniform(0, np.pi)
        dx, dy = rng.uniform(-4.5,4.5,2)
        u = np.cos(t)*(x-dx) + np.sin(t)*(y-dy)
        v = np.cos(t)*(y-dy) - np.sin(t)*(x-dx)
        a, b = rng.uniform(1.1,2.55,2)
        if morphology == 1 and j%3 == 1:
            a, b = 3.7, .72
        r = np.hypot(u/a,v/b)
        dist = (1-r)*min(a,b)
        if morphology == 2 and j in (2,3):
            dist = np.minimum(dist, (r-.52)*min(a,b))
        cover = np.clip(.5+dist/rng.uniform(.55,1.1),0,1)
        fg *= 1-cover
        fg[j%2] += cover*rng.uniform(.38,.69)
    return (bg+fg).reshape(2,-1).T


def transmit(lengths, mix, spec):
    weights = np.column_stack((1-mix.sum(1),mix))
    return np.einsum('...k,kfc->...fc',lengths @ weights, spec)


def scan(bank, seed, regime, repeat):
    rng = np.random.default_rng([seed, regime, repeat])
    arc,V,pitch,band,a,b,ca,cb,gd,td,echo,drop,level,style = FAMILIES[regime]
    D,F = 18,9
    cells = CELLS[[rng.integers(0,3),a,b]]
    c = rng.uniform(1525,1555) + np.array([0,ca,cb]) + rng.uniform(-2,2,3)
    rows = np.column_stack((c,cells[:,:2],rng.uniform(.91,1.09,3)*band,
                            rng.uniform(.92,1.08,3),cells[:,2:]))
    hz = band * np.linspace(1.65,10.8,F)*1e6
    angles = np.deg2rad(rng.uniform(0,180) + np.arange(V)*arc/V)
    offsets = pitch*(np.arange(D)-(D-1)/2) + rng.uniform(-.24,.24,(V,1))
    L = paths(angles, offsets)
    truth = mixture(rng,style)
    while not ((truth.max(1)<.2).any() and ((truth.max(1)>.32)&(truth.min(1)<.16)).any()):
        truth = mixture(rng,style)
    assert np.all(truth >= 0) and np.all(truth.sum(1) <= 1)
    clean = transmit(L,truth,bank(rows,hz))
    # Shared electronics, frequency-dependent gain, and onset error.
    z = np.linspace(-1,1,F)
    scale = np.array([.22*gd,5*td,.13*gd])
    drift = (rng.normal(size=(V,1,3)) + rng.normal(size=(1,D,3)))*scale
    signal = clean.copy()
    signal[...,0] += drift[:,:,0,None]+drift[:,:,2,None]*z
    signal[...,1] += drift[:,:,1,None]
    sigma = (level*rng.uniform(.8,1.2,(V,D,1,1))
             * (1+.6*z[:,None]**2)*np.array([.077,2.7]))
    data = signal + sigma*rng.normal(size=signal.shape)
    # Multipath contamination of log gain and phase with unknown onset.
    bad = rng.random((V,D)) < echo
    phase = rng.uniform(0,6.28,(V,D,1)) - 2*np.pi*hz*rng.uniform(40,340,(V,D,1))*1e-9
    ghost = np.log(1+rng.uniform(.07,.34,(V,D,1))*np.exp(1j*phase))
    data[...,0] -= bad[...,None]*(8.686*ghost.real+rng.normal(0,.7,(V,D,1)))
    data[...,1] -= bad[...,None]*(1e9*ghost.imag/(2*np.pi*hz)+rng.normal(0,18,(V,D,1)))
    hit = rng.random((V,D,F)) < .018
    data[...,1] += hit*rng.choice([-1,1],size=hit.shape)*1e9/hz
    missing = rng.random((V,D,F)) < drop
    missing |= rng.random((V,D,1)) < .04
    data[missing] = 0
    sigma[missing] = 0
    probe = paths(rng.uniform(.001,3.14,16),np.linspace(-6,6,15))
    check = bank(rows, np.linspace(1.5,14,11)*1e6)
    return (rows,hz,L,data,sigma), (truth,probe,check)


def errors(estimate, target):
    truth,probe,check = target
    diff = estimate - truth
    quiet = truth.max(1)<.2
    active = truth>.32
    cross = (truth<.16) & active[:,::-1]
    grid = diff.reshape(N,N,2)
    detail = np.stack([np.diff(grid,axis=i).ravel() for i in (0,1)])
    residual = transmit(probe,estimate,check) - transmit(probe,truth,check)
    return np.array([np.mean(v*v) for v in
                     (diff[quiet],diff[active],diff[cross],detail,residual[...,0],residual[...,1])])
