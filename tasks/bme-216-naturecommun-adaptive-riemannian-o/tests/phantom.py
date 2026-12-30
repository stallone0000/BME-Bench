"""Clamped gel and two fluorescent labels. Coordinates here are z,y,x."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates


# depth, lateral extent, motion, correlation radius, axial motion,
# depth fade, noise, local signal dropout, shear direction
CASES = [
 (29,49,3.1,7.0,.55,.25,.030,.25,0),
 (33,45,3.8,7.6,.38,.36,.038,.42,1),
 (25,53,3.2,6.0,.54,.50,.042,.32,2),
 (29,45,3.6,6.8,.33,.27,.051,.38,3),
 (33,49,3.4,5.8,.55,.34,.043,.48,4),
 (29,53,4.2,8.0,.52,.22,.036,.52,5),
 (25,49,3.3,6.8,.64,.48,.041,.55,0),
 (33,45,3.5,5.5,.46,.40,.050,.32,2),
 (29,53,3.6,6.8,.49,.23,.062,.37,3),
 (25,45,3.1,5.9,.39,.56,.039,.43,4),
 (33,49,4.0,7.2,.60,.37,.042,.46,1),
 (29,49,3.8,6.2,.42,.42,.050,.51,5),
]


def make(i, seed):
    rng = np.random.default_rng(seed)
    z, w, amp, r, axial, fade, noise, loss, kind = CASES[i]
    shape = (z, w-8, w)
    grid = np.indices(shape, dtype=float)
    Z, Y, X = norm = grid / (np.array(shape)[:, None, None, None]-1)
    clamp = np.prod(np.sin(np.pi*norm), axis=0)
    spacing = np.array([.1625, .1625, (.32,.40,.36)[i%3]])

    def texture(sig):
        f = blur(rng.standard_normal(shape), sig)
        return (f-f.mean())/f.std()

    # Superpose long range shear and a heterogeneous elastic velocity field.
    v = np.stack([texture((.68*r,r,r))+.21*texture((.38*r,.54*r,.54*r))
                  for _ in range(3)])
    v[0] *= axial
    v[1:] += rng.uniform(-.6,.6,size=(2,1,1,1))
    v[2] += 1.3*(Y-.5, Z-.5, np.sin(2*np.pi*Y), X-.5, Y-X, Z-Y)[kind]
    v[1] += 1.3*(X-.5, .5-X, Z-Y, Y-.5, X+Y-1, np.sin(2*np.pi*Z))[kind]
    v *= clamp
    v *= amp / np.percentile(np.linalg.norm(v,axis=0), 95)
    u = v/64
    for _ in range(6):
        u += np.stack([map_coordinates(a, grid+u, order=1, mode='nearest') for a in u])
    # Cell bodies in laminae, fine punctate stain and fibrillar neuropil.
    layer = .75+.25*np.cos(18*Y+3*X+np.sin(9*Z))
    clean = []
    for c in range(2):
        spots = (rng.random(shape) < (.028+.04*c)*layer)*rng.uniform(.3,1.3,shape)
        cells = blur(spots, (.85,1.22-.48*c,1.22-.48*c))
        cells /= cells.std()
        fibres = texture((1.3,.8,2.3) if c else (.9,2.4,1))
        clean.append(np.maximum(0, .21*cells+.13*fibres+.16*texture(2.3)+.27)*layer)
    pair = []
    for j in range(2):
        channels = []
        for c, a in enumerate(clean):
            b = a if j else map_coordinates(a,grid+u,order=3,mode='nearest')
            center = rng.uniform(.25,.75,(3,1,1,1))
            drop = np.exp(-((norm-center)**2).sum(0)/.044)
            b = np.maximum(b,0)**rng.uniform(.86,1.17)*(1-loss*drop)*np.exp(-fade*(Z if j else 1-Z))
            b = blur(b,(.32+.12*((i+c+j)%3),.38,.38))
            b += noise*rng.standard_normal(shape)*np.sqrt(.3+b)
            channels.append(np.maximum(0,b))
        pair.append(channels)
    return np.float32(pair), spacing, np.moveaxis(u[::-1],0,-1)
