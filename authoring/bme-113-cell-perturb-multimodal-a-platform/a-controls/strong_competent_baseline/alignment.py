import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


def beads(frame):
    # Estimate the detection floor from the robust scatter of the bandpass.
    im = gaussian_filter(frame, .74) - gaussian_filter(frame, 4)
    median = np.median(im)
    noise = max(1e-6, 1.4826 * np.median(abs(im - median)))
    loc = np.argwhere((im == maximum_filter(im, 5)) & (im > median + 5*noise))
    loc = loc[((loc >= 3) & (loc < np.array(im.shape)-3)).all(1)]
    if not len(loc):
        return np.empty((0, 2))

    off = np.indices((7, 7)).reshape(2, -1).T - 3
    y, x = (loc[:, None] + off).transpose(2, 0, 1)
    obs = frame[y, x].astype(float)
    p = np.zeros((len(loc), 2))
    sigma = np.full((len(loc), 1), 1.25)
    # Linearize the centre and log-width around each current peak. Fit
    # amplitude and pedestal jointly, downweighting shot noise and blends.
    sd = np.sqrt(10 + obs.clip(0))
    robust = 1.
    for _ in range(9):
        d = off - p[:, None]
        radius2 = (d*d).sum(-1) / sigma**2
        g = np.exp(-.5 * radius2)
        design = np.stack([g, np.ones_like(g), g*radius2,
                           *(d*g[:, :, None]).transpose(2, 0, 1)], 2)
        w = robust * g**.35 / sd**2
        t = design.transpose(0, 2, 1) * w[:, None]
        fit = np.linalg.solve(t @ design, t @ obs[:, :, None])[:, :, 0]
        amp = fit[:, :1].clip(1)
        p = np.clip(p + (fit[:, 3:]*sigma**2/amp).clip(-.4, .4), -1.5, 1.5)
        sigma = (sigma * np.exp((fit[:, 2:3]/amp).clip(-.2, .2))).clip(.65, 2.4)
        residual = (obs - (design @ fit[:, :, None])[:, :, 0]) / sd
        robust = 1 / (1 + (residual/3)**2)
    good = ((np.linalg.norm(p, axis=1) < 1.1) &
            (fit[:, 0] > 6*sd[:, 24]) &
            (np.mean(abs(residual), axis=1) < 1.7))
    return (loc + p)[good]


def safe(model, shift, scale):
    # Each component reaches its extrema at corners of the normalized tile.
    if not np.isfinite(model).all():
        return False
    extent = abs(shift + model[:, 0]) + abs(model[:, 1:]).sum(axis=1)
    jac = np.eye(2) + model[:, 1:] * scale
    return extent.max() <= 8 and np.linalg.det(jac) >= .90


def imagestack_compute_registration(fiducials, coarse):
    ref = beads(fiducials[0])
    scale = 2 / (np.array(fiducials.shape[1:]) - 1)
    basis = np.c_[np.ones(len(ref)), ref*scale - 1]
    result = np.zeros((7, 2, 3))
    for i in range(1, 7):
        shift = coarse[i].astype(float)
        # Fall back to bounded translation if affine support is missing.
        model = result[i]
        model[:, 0] = shift.clip(-8, 8) - shift
        target = beads(fiducials[i]) - shift
        if min(len(ref), len(target)) < 6:
            continue
        tree = cKDTree(target)
        for cutoff in (2.7, 1.3, .65, .3, .18, .14, .12, .11):
            predicted = ref + basis @ model.T
            dist, idx = tree.query(predicted)
            reverse = cKDTree(predicted).query(target)[1]
            keep = (reverse[idx] == np.arange(len(ref))) & (dist < 3*cutoff)
            if keep.sum() < 6:
                break
            w = (1 + (dist[keep, None]/cutoff)**4)**(-.5)
            design = basis[keep] * w
            if np.linalg.cond(design) > 20:
                break
            delta = target[idx[keep]] - ref[keep]
            fit, _, rank, _ = np.linalg.lstsq(design, delta*w, rcond=None)
            if rank < 3 or not safe(fit.T, shift, scale):
                break
            model[:] = fit.T
        if not safe(model, shift, scale):
            raise ValueError("invalid registration")
    return result
