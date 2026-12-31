"""Estimate two-stream material coordinates from periodic MR measurements."""
from itertools import combinations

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


def wall_modes(xy, mask):
    dx, dy = np.moveaxis(xy - xy[mask].mean(0), -1, 0)
    r = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    radii = r[mask]
    center = radii.mean()
    width = max(2 * radii.std(), 1.)
    # Continue the wall model a few samples beyond each boundary. Avoid
    # extrapolating high powers into the far field or the cavity center.
    offset = np.clip(r, max(0., radii.min()-4), radii.max()+4) - center
    d = offset / width
    waves = [np.ones_like(r)]
    for order in range(1, 9):
        waves.extend((np.cos(order * angle), np.sin(order * angle)))
    modes = waves + [d * h for h in waves[:11]]
    # The leading thickening term decays approximately as inverse radius.
    # Couple the first angular quadratic to a small opposite cubic correction.
    for i, h in enumerate(waves[:5]):
        correction = 1 - .7 * offset / center if i in (1, 2) else 1.
        modes.append(d**2 * h * correction)
    freq = (np.arange(len(waves)) + 1) // 2
    penalty = np.r_[.01 + .003 * freq**5, .25 + .25 * freq[:11]**4,
                    1. + .7 * freq[:5]**4]
    taper = np.minimum(1., r / max(.7 * radii.min(), 1.))
    return np.stack(modes, -1) * taper[..., None], penalty


def seed_tracks(h, target):
    # Enumerate nondegenerate three-point first-harmonic hypotheses. The
    # truncated score limits the influence of coherent whole-period slips.
    low = h[:, :3]
    ids = np.array(list(combinations(range(len(h)), 3)))
    ids = ids[np.abs(np.linalg.det(low[ids])) > .1]
    coef = np.zeros((h.shape[1], 2))
    if len(ids):
        candidates = np.linalg.solve(low[ids], target[ids])
        err2 = np.sum((low @ candidates - target)**2, axis=-1)
        coef[:3] = candidates[np.minimum(err2, 5.).sum(1).argmin()]
    else:
        coef[0] = np.median(target, axis=0)
    for scale in (2., 1.4, 1.):
        err2 = np.sum((h @ coef - target)**2, axis=1)
        weight = 1 / (1 + err2 / scale**2)
        # Allow broad regional variation and a transmural slope first.
        coef = fit(h, target, weight, np.r_[
            .001, .03, .03, 1., 1., np.full(12, 30.),
            1., .6, .6, np.full(8, 10.), np.full(5, 20.)])
    return coef


def descriptors(scan):
    y, x = np.indices((96, 96))
    xy = np.stack([x, y], -1).astype(float)
    mask = scan['mask']
    p = xy[mask]
    k = 2*np.pi / scan['pitch'].astype(float)
    tags = scan['tags'].astype(float)
    fixed, ref = (tags[..., ::2] + 1j*tags[..., 1::2]) * np.exp(-1j*k*xy)
    ref = smooth(ref, 4.)
    ref /= np.maximum(.1, abs(ref))

    basis, penalty = wall_modes(xy, mask)
    b = basis[mask]
    marks = scan['marks'].astype(float)
    h = basis[marks[:, 1].astype(int), marks[:, 0].astype(int)]
    target = marks[:, 2:] - marks[:, :2]
    coef = seed_tracks(h, target)
    design = np.vstack([b, h])
    support = mask[..., None].astype(float)
    confidence = 1.
    for sigma, steps, stiffness, scale in [
            (1.6, 5, 12., 1.25), (.8, 4, 4., .8), (0., 5, 1., .85)]:
        f = smooth(fixed * support, sigma)[mask] / smooth(support, sigma)[mask]
        power = np.minimum(1., (abs(f) / .85)**2)
        for step in range(steps):
            pred = b @ coef
            phase = np.angle(f * read(ref, p + pred).conj() * np.exp(-1j*k*pred))
            # A bad direction makes both observations suspect. Pool evidence
            # locally so coincidental phase matches in a ghost are downweighted.
            joint = np.sum(phase**2, axis=1, keepdims=True)
            if sigma and step == steps - 1:
                support_score = np.zeros_like(support)
                support_score[mask] = 1 / (1 + (joint / .45)**2)
                consistency = smooth(support_score, 2.)[mask] / smooth(support, 2.)[mask]
                confidence = np.minimum(1., consistency / .8)**4
            weights = confidence * power / (1 + (joint / scale**2)**2)
            tracks = 1.5 / (1 + (np.sum((h @ coef - target)**2, 1) / 1.2)**2)
            observations = np.vstack([pred + phase/k, target])
            coef = np.column_stack([
                fit(design, observations[:, j], np.r_[weights[:, j], tracks],
                    penalty * stiffness) for j in range(2)])
    disp = basis @ coef
    return np.stack([xy + disp - 47.5, xy - 47.5]).clip(-128, 128).astype('f')
