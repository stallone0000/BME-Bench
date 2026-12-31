"""Short-axis material transport and complex harmonic acquisitions."""
import numpy as np
from scipy.ndimage import binary_erosion

# translation, twist, thickening, tag pitch, noise, dropout width, local dyskinesia, spurious tracks
PROTOCOLS = [
    (3, .13, .24, 6.1, .15, .39, 1.1, 3),
    (6, .15, .19, 6.7, .16, .44, 1.3, 4),
    (4, .23, .22, 6.3, .14, .50, 1.1, 3),
    (4, .12, .30, 7.2, .17, .42, 1.3, 4),
    (5, .17, .22, 5.3, .17, .39, 1.2, 3),
    (3, .18, .21, 6.2, .22, .45, 1.3, 4),
    (4, .14, .23, 6.6, .14, .65, 1.2, 3),
    (3, .15, .24, 6.3, .14, .42, 2.1, 3),
    (5, .19, .20, 6.0, .16, .41, 1.2, 6),
    (5, .21, .26, 5.8, .18, .49, 1.6, 4),
    (4, .10, .18, 7.0, .19, .55, 1.7, 5),
    (6, .20, .25, 6.4, .17, .52, 1.4, 5),
]
Y, X = np.mgrid[:96, :96]
XY = np.stack([X, Y], -1)


def jacobian(u):
    dy, dx = np.gradient(u, axis=(0, 1))
    return np.stack([dx, dy], -1) + np.eye(2)


def case(seed, regime, number):
    rng = np.random.default_rng([seed, regime, number])
    shift, twist, slope, period, noise, width, focal, bad = PROTOCOLS[regime]
    uniform = rng.uniform
    phase = lambda: uniform(-np.pi, np.pi)
    center = uniform(44, 51, 2)
    x, y = (XY-center).transpose(2, 0, 1)
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    mid = 21 + uniform(0.4, 2)*np.cos(2*a+phase()) + .6*np.cos(3*a+phase())
    mask = abs(r-mid) < 7 + .7*np.cos(a+phase())
    direction = phase()
    trans = shift*np.array([np.cos(direction), np.sin(direction)])
    fade = phase()
    focus = fade + (number%6)*np.pi/3 + uniform(-.11,.11)
    local = np.exp((np.cos(a-focus)-1)/.057)
    rad = slope*(35-r) + .8*np.cos(2*a+phase()) + .45*np.cos(3*a+phase())
    rad += .04*(r-21)*np.sin(3*a+phase()) - focal*local
    angle = (-1)**number * (twist + .004*(21-r)) + .034*np.sin(2*a+phase())
    angle += .022*np.sin(4*a+phase()) + .035*local
    q = center + trans + (r+rad)[..., None]*np.stack([np.cos(a+angle), np.sin(a+angle)], -1)
    # Smooth non-axisymmetric residual tissue motion
    for _ in range(9):
        dist = ((XY-uniform(22, 74, 2))**2).sum(-1)
        q += np.exp(-dist[..., None]/uniform(55, 180))*uniform(-.65, .65, 2)
    u = q-XY
    if np.linalg.det(jacobian(u))[mask].min() < .39 or np.linalg.norm(u[mask],axis=1).max() >= 17:
        return case(seed, regime, number+1000)
    pitch = period*uniform(.92, 1.08, 2)
    phi0 = uniform(-np.pi, np.pi, 2)
    drift = uniform(-np.pi, np.pi, 2)
    def carrier(z):
        return (2*np.pi/pitch)*z + phi0 + .26*np.sin(z[..., ::-1]/14 + drift)
    def acquire(z, amp, sigma):
        v = amp * np.exp(1j*carrier(z))
        return np.stack([v.real, v.imag], -1).reshape(96,96,4) + rng.normal(0,sigma,(96,96,4))
    moving = acquire(XY, 1., .047)
    # Spatially coherent tag fade and interfering tissue signal
    loss = np.cos(a-fade) > np.cos(width)
    weak = loss & mask
    amp = (.85 + .24*np.cos(a[..., None]+uniform(-3,3,2))) * mask[..., None]
    amp[loss] *= .035
    contamination = np.exp((np.cos(a-fade-uniform(1.05,4.95))-1)/.023) * mask
    fixed = acquire(q, amp, noise)
    fixed += acquire(XY+uniform(-5,5,2), .59*contamination[...,None], 0)
    # sparse tracks with occasional neighboring-cycle mistakes
    pts = []
    for theta in np.arange(20)*np.pi/10 + phase():
        choices = np.flatnonzero(mask & (np.cos(a-theta) > .992))
        pts.append(rng.choice(choices))
    src = XY.reshape(-1,2)[pts]
    dst = q.reshape(-1,2)[pts] + rng.normal(0,.35,(20,2))
    ids = rng.choice(20, bad, replace=False)
    dst[ids] += uniform(-7,7,(bad,2))
    scan = dict(mask=mask, tags=np.stack([fixed,moving]).astype('f'), pitch=pitch.astype('f'),
                marks=np.column_stack([src,dst]).astype('f'))
    return scan, (u, weak, carrier)


def metrics(scan, truth, out):
    u, weak, carrier = truth
    m = scan['mask']
    i = binary_erosion(m)
    j = jacobian(out)
    def strain(g):
        return .5*(g.swapaxes(-1,-2) @ g - np.eye(2))
    err = np.linalg.norm(out-u, axis=-1)
    de = strain(j)-strain(jacobian(u))
    lap = sum(np.roll(out, s, axis=k) for s in (-1,1) for k in (0,1)) - 4*out
    dphase = carrier(XY+out)-carrier(XY+u)
    return np.array([1.4*err[m].mean(), np.abs(np.linalg.det(j[i]) - np.linalg.det(jacobian(u)[i])).mean(),
                     np.linalg.norm(de[i],axis=(1,2)).mean(),
                     np.mean(2*abs(np.sin(.5*dphase[m & ~weak]))),
                     np.linalg.norm(lap[i], axis=-1).mean(),
                     np.linalg.det(j)[m].min(), np.linalg.norm(out[m],axis=-1).max()])
