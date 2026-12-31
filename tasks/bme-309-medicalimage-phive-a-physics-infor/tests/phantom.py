import numpy as np
from scipy.ndimage import gaussian_filter
from core import Decoder, SCALE, L

# knots, noise, shim gradient, phase, damping, spikes, baseline, tissue mixing, focal contrast
PANELS = [
    (3,  4.8, 25, .52, 29, .009,  6, 1.5, .55),
    (6,  5.5, 13, .38, 36, .022, 11, 2.6, .75),
    (9,  4.4, 18, .64, 42, .016, 14, 1.1, 1.1),
    (12, 5.3, 19, .44, 32, .006,  8, 1.8, .8),
    (6,  3.9, 22, .56, 46, .029,  6, 1.2, 1.25),
    (9,  6.1, 12, .36, 26, .011,  7, 2.4, .75),
    (3,  5.1, 23, .59, 39, .024, 14, 1.3, 1.15),
    (12, 4.3, 17, .47, 43, .018, 12, 2.8, .9),
    (9,  4.7, 26, .49, 35, .032, 10, 1.6, 1.2),
    (3,  5.8, 16, .65, 34, .014, 10, 2.2, 1.4),
    (12, 4.9, 25, .33, 38, .026, 15, 1.2, .65),
    (6,  4.2, 14, .54, 32, .035, 12, 2.3, 1.3),
]


def panel(seed, spec, side=16):
    k, noise, gradient, rot, width, spikes, height, rough, contrast = spec
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal
    n = side**2
    x, y = np.indices((side, side)).reshape(2, n)/(side-1)*2-1

    def field(r):
        v = gaussian_filter(normal((side, side)), r).ravel()
        return (v-v.mean())/v.std()

    def axis():
        angle = rng.uniform(-np.pi, np.pi)
        return x*np.cos(angle)+y*np.sin(angle)

    def island():
        i, j = rng.uniform(-.5, .5, 2)
        return np.hypot(x-i, y-j)

    lesion = 1/(1+np.exp((island()-.37+.05*field(1.3))/.046))
    gray = (1-lesion)/(1+np.exp(-2*field(rough)))
    tissue = np.column_stack((gray, lesion))
    gain = np.clip(1+.14*axis()+.06*field(4), .7, 1.3)
    sigma = noise*np.clip(1+.28*axis()+.11*field(2), .52, 1.6)
    base = np.r_[SCALE, 1.15]
    mix = np.array([[.08,-.11,.27,-.13,.14,.19,-.11,.15],
                    [-.10,-.37,-.16,.51,.27,-.18,.23,.42]])
    level = 1+.05*normal(8)+tissue@(
        mix*np.array([[1],[contrast]])+.07*normal((2,8)))
    for j in range(8):
        level[:, j] += .062*field(rng.uniform(1.5,3.3))+.021*normal(n)
    # Small metabolically active structures without a segmentation label.
    level += .16*np.exp(-(island()/.22)**2)[:,None]*normal(8)
    z = np.zeros((n,23))
    z[:,:8] = np.clip(base*gain[:,None]*np.clip(level,.32,2.2), .04, 5.5)
    z[:,0] = np.clip(z[:,0], .34, 2)
    z[:,-3] = np.clip(gradient*axis()+3*field(2.8)+.16*normal(n), -42,42)
    z[:,-2] = np.clip(width+6*field(3)+7*lesion+1.0*normal(n), 11,72)
    z[:,-1] = np.clip(rot*axis()+.13*field(3)+.022*normal(n), -1.19,1.19)
    z[:,8:8+k] = height*(.45*normal(k)+.66*np.stack([field(2) for _ in range(k)],1)
                          +.37*normal((n,k)))
    parts = np.array(Decoder(k).components(z))
    raw = parts.sum(0) + sigma[:,None]*normal((n,L))
    mask = rng.random((n,L)) < spikes
    raw += mask*rng.choice([-1,1], (n,L))*rng.uniform(5,17,(n,L))*sigma[:,None]
    return (raw, tissue, gain, sigma), (z, parts)


def regime(seed,i):
    # Preserve the acquisition regime across independent anatomical patches,
    # varying residual background flexibility in each reconstruction.
    k,*other = PANELS[i]
    for j in range(3):
        yield panel([seed,i,j], ((k-3+3*j)%12+3,*other))
