import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def smooth(z, sigma):
    return gaussian_filter(z, (sigma, sigma, 0))


def read(z, pos):
    return np.stack([map_coordinates(c, pos[:, ::-1].T, order=1, mode='nearest')
                     for c in np.moveaxis(z, -1, 0)], -1)


def fit(b, y, w, penalty):
    left = b.T * w
    return np.linalg.solve(left @ b + np.diag(penalty), left @ y)


def descriptors(scan):
    y, x = np.indices((96, 96))
    xy = np.stack([x, y], -1).astype(float)
    m = scan['mask']
    p = xy[m]
    k = 2*np.pi/scan['pitch'].astype(float)
    tags = scan['tags'].astype(float)
    complex_tags = tags[..., ::2] + 1j*tags[..., 1::2]
    fixed, ref = complex_tags * np.exp(-1j*k*xy)
    ref = smooth(ref, 2.)
    ref /= np.maximum(.1, abs(ref))
    marks = scan['marks'].astype(float)
    loc = tuple(marks[:, :2].astype(int)[:, ::-1].T)
    target = marks[:,2:]-marks[:,:2]
    # Smooth angular modes and transmural gradients in the wall.
    c = p.mean(0)
    dx, dy = (xy-c).transpose(2,0,1)
    r = np.hypot(dx,dy)
    a = np.arctan2(dy,dx)
    d = (r-21)/7
    harmonics = [np.ones_like(a)]
    for i in range(1, 11):
        harmonics.extend((np.sin(i*a), np.cos(i*a)))
    basis = np.stack(harmonics + [h*d for h in harmonics[:11]], -1)
    b = basis[m]
    h = basis[loc]
    freq = (np.arange(21)+1)//2
    reg = np.r_[.12 + .00046*freq**6, 2 + .15*freq[:11]**4]
    # Short-baseline phase differences constrain spatial derivatives even
    # across whole-cycle ambiguities. The tracks fix the translation gauge.
    z = smooth(fixed*m[...,None], .9)*ref.conj()
    edges, arcs, strength = [], [], []
    for dim in (0,1):
        def shift(x):
            return np.roll(x, 3, axis=dim)
        valid = m & shift(m)
        edges.append((basis-shift(basis))[valid])
        cross = (z*shift(z).conj())[valid]
        arcs.append(np.angle(cross)/k)
        strength.append(np.minimum(abs(cross),.6))
    diff = np.vstack(edges)
    obs = np.vstack(arcs)
    conf = np.vstack(strength)
    design = np.vstack([diff,h])
    coef = np.zeros((b.shape[1],2))
    for scale in (3.,1.2,.7,.5):
        w = conf/(1+((obs-diff@coef)/scale)**2)
        wt = 4/(1+np.sum((target-h@coef)**2,1)/(4*scale**2))
        coef = np.stack([fit(design, np.r_[obs[:,j],target[:,j]],
                             np.r_[w[:,j],wt],reg*1.2) for j in range(2)], -1)
        coef[0] += np.median(target-h@coef,axis=0)
    # Circular innovations. Use coarse phasors before fitting fine structure.
    for sigma, steps, stiffness in [(1.35,6,5.), (.65,4,1.5), (0,3,1.)]:
        f = smooth(fixed*m[...,None],sigma)[m]
        amp = np.abs(f)
        for _ in range(steps):
            pred = b @ coef
            phase = np.angle(f * read(ref,p+pred).conj() * np.exp(-1j*k*pred))
            weights = np.minimum(1,(amp/.8)**2) / (1+(phase/1.15)**4)
            tracks = 1.6/(1+np.sum((h@coef-target)**2,1))
            coef = np.stack([fit(np.vstack([b,h]),
                                 np.r_[pred[:,j]+phase[:,j]/k[j],target[:,j]],
                                 np.r_[weights[:,j],tracks], reg*stiffness)
                             for j in range(2)], -1)
    disp = basis @ coef
    disp *= np.clip(r[...,None]/9,0,1)
    return np.stack([xy+disp-48, xy-48]).astype('f')
