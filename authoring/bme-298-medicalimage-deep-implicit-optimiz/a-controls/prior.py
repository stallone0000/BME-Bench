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
    penalty = np.r_[.01 + .035 * freq**5, .35 + .85 * freq[:11]**4,
                    3. + 1.5 * freq[:5]**4]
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
    # Allow broad regional variation and a transmural slope first.
    prior = np.r_[.001, .03, .03, 1., 1., np.full(12, 30.),
                  1., .6, .6, np.full(8, 10.), np.full(5, 20.)]
    for scale in (2., 1.4, 1.):
        err2 = np.sum((h @ coef - target)**2, axis=1)
        weight = 1 / (1 + err2 / scale**2)
        coef = fit(h, target, weight, prior)
    return coef


def reconcile_slopes(fixed, ref, mask, basis, h, target, coef, penalty, k):
    # Whole-cycle track errors can bias even a consensus fit. Use short
    # phase increments to correct broad slopes before admitting local detail.
    support = mask[..., None].astype(float)
    z = smooth(fixed * support, .9) * ref.conj() / np.maximum(smooth(support, .9), 1e-6)
    differences, products = [], []
    for axis in (0, 1):
        tail = [slice(None)] * 2
        head = tail.copy()
        tail[axis], head[axis] = slice(None, -2), slice(2, None)
        a, b = tuple(tail), tuple(head)
        valid = mask[a] & mask[b]
        differences.append((basis[b] - basis[a])[valid])
        products.append((z[b] * z[a].conj())[valid])
    delta, cross = np.vstack(differences), np.vstack(products)
    power = np.minimum(abs(cross), .8).mean(1)
    design = np.vstack((delta, h))
    for radius in (1.2, .8, .5):
        slope = delta @ coef
        residual = np.angle(cross * np.exp(-1j*k*slope))
        w = power / (1 + np.sum(residual**2, axis=1) / radius**2)
        tracks = 2 / (1 + np.sum((h @ coef - target)**2, 1) / 2)
        coef = fit(design, np.vstack([slope + residual/k, target]),
                   np.r_[w, tracks], 2 * penalty)
        coef[0] += np.median(target - h @ coef, axis=0)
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
    coef = reconcile_slopes(fixed, ref, mask, basis, h, target, coef, penalty, k)
    design = np.vstack([b, h])
    support = mask[..., None].astype(float)

    def masked_signal(sigma):
        return smooth(fixed * support, sigma)[mask] / smooth(support, sigma)[mask]

    amplitude = np.minimum(1., abs(masked_signal(1.)) / .85)
    neighborhood = smooth(support, 2.)[mask]
    confidence = 1.
    for sigma, steps, stiffness, scale in [
            (1.4, 4, 6., 1.), (.8, 4, 2., .8), (0., 4, 1., 1.55)]:
        f = masked_signal(sigma)
        power = amplitude * abs(f) / .85
        for step in range(steps):
            pred = b @ coef
            phase = np.angle(f * read(ref, p + pred).conj() * np.exp(-1j*k*pred))
            # A bad direction makes both observations suspect. Pool evidence
            # locally so coincidental phase matches in a ghost are downweighted.
            joint = np.sum(phase**2, axis=1, keepdims=True)
            if sigma and step == steps - 1:
                support_score = np.zeros_like(support)
                support_score[mask] = 1 / (1 + (joint / .45)**2)
                consistency = smooth(support_score, 2.)[mask] / neighborhood
                confidence = np.minimum(1., consistency / .8)**4
            weights = confidence * power / (1 + (joint / scale**2)**2)
            tracks = 1. / (1 + (np.sum((h @ coef - target)**2, 1) / 1.2)**2)
            observations = np.vstack([pred + np.sin(phase)/k, target])
            coef = np.column_stack([
                fit(design, observations[:, j], np.r_[weights[:, j], tracks],
                    penalty * stiffness) for j in range(2)])
    disp = basis @ coef
    return np.stack([xy + disp - 47.5, xy - 47.5]).clip(-128, 128).astype('f')
