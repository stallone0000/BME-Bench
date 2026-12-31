"""Local metric reconstruction on a calibrated primary crop."""
import numpy as np

FOCAL = 170.
PRINCIPAL = np.array([47.5, 39.5])
CALIBRATED_SHAPE = (80, 96)


def bilinear(image, x, y):
    h, w = image.shape
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    ix, iy = int(x), int(y)
    a, b = x - ix, y - iy
    return float(image[iy, ix] * (1-a) * (1-b) + image[iy, ix+1] * a * (1-b)
                 + image[iy+1, ix] * (1-a) * b + image[iy+1, ix+1] * a * b)


def unproject(x, y, depth):
    cx, cy = PRINCIPAL
    return np.array([(x-cx)/FOCAL*depth, (y-cy)/FOCAL*depth, depth])


def distance_targets(annotation, depth=None, labels=None, *, frame=None):
    """Fit a local tissue plane and triangulate valid hover targets."""
    g = annotation
    size = len(g["tissue_mask"])
    result = {
        "frame": frame if frame is not None else g["frame"],
        "d_perp_mm": [None] * size,
        "d_perp_valid": [0] * size,
        "d_perp_frame": None,
        "n_used": 0,
    }
    idx = [i for i in range(size) if g["d_side_valid"][i] and g["tissue_uv_left"][i][0] >= 0]
    if g["contact_state"] != 0 or not g["tip_valid"]:
        return result
    if depth is None or labels is None or depth.shape != CALIBRATED_SHAPE or labels.shape != depth.shape:
        raise ValueError("Expected depth and labels on the calibrated 80 × 96 primary image grid")
    instrument = np.isin(labels, (1, 2, 10)).astype(np.float64)
    tip = np.asarray(g["tip_uv_left"])
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    offsets = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    ring = []
    for x, y in np.concatenate([tip + offsets * radius * 200 for radius in (0.03, 0.08)]):
        if 0 <= x < 96 and 0 <= y < 80 and bilinear(instrument, x, y) < 1e-3:
            z = bilinear(depth, x, y)
            if z > 0:
                ring.append(unproject(x, y, z))
    if len(ring) < 6:
        return result
    samples = np.asarray(ring)
    center = samples.mean(axis=0)
    _, _, vt = np.linalg.svd(samples - center)
    normal = vt[-1]
    if normal[2] > 0:
        normal = -normal
    ray = unproject(*tip, 1.0)
    ray /= np.linalg.norm(ray)
    rn = ray @ normal
    if abs(rn) < 1e-6:
        return result
    intersection = ((center @ normal) / rn) * ray
    result.update(normal=normal, intercept=intersection[2], projection=-rn / ray[2])
    used, weights = [], []
    for i in idx:
        x, y = g["tissue_uv_left"][i]
        z = bilinear(depth, x, y)
        if z <= 0:
            continue
        segment = unproject(x, y, z) - intersection
        length = np.linalg.norm(segment)
        if length < 1e-6:
            continue
        cosine = float((-ray) @ segment / length)
        distance = g["d_side_mm"][i]
        discriminant = distance*distance - length*length*(1.0-cosine*cosine)
        if discriminant <= 0:
            continue
        offset = length*cosine + np.sqrt(discriminant)
        if offset <= 0:
            continue
        target = float(offset * abs(rn))
        kappa = distance/max(np.sqrt(discriminant), 1e-6)
        result["d_perp_mm"][i] = target
        result["d_perp_valid"][i] = 1
        used.append(target)
        weights.append(1.0/max(kappa*kappa, 1e-6))
    if used:
        order = np.argsort(used)
        sorted_values, sorted_weights = np.asarray(used)[order], np.asarray(weights)[order]
        cumulative = np.cumsum(sorted_weights) / sorted_weights.sum()
        result["d_perp_frame"] = float(sorted_values[np.searchsorted(cumulative, 0.5)])
        result["n_used"] = len(used)
    return result


def reconstruct(c):
    from fusion import profile
    coeff, ranges = restore(c)
    n = len(c['tip'])
    assert coeff.shape == (n, 6) and ranges.shape == (n, 8)
    assert np.all(np.isfinite(coeff)) and np.all(np.isfinite(ranges))
    rows = []
    v, u = np.indices(CALIBRATED_SHAPE)
    for i, ((x, y), b, d) in enumerate(zip(c['tip'], coeff, ranges)):
        r, s = (u-x)/16, (v-y)/16
        depth = b[0]+b[1]*r+b[2]*s+b[3]*r*r+b[4]*r*s+b[5]*s*s
        a = dict(tissue_mask=np.ones(8), d_side_valid=d>0,
                 tissue_uv_left=c['anchors'][i], tip_uv_left=(x,y),
                 d_side_mm=d, contact_state=0, tip_valid=True)
        rec = distance_targets(a, depth, c['mask'][i], frame=i)
        if 'normal' not in rec:
            raise ValueError("Missing tissue plane")
        rows.append(rec)
    z = np.asarray(profile(c, coeff, ranges, rows), dtype=float)
    assert z.shape == (n, 6)
    return np.column_stack((coeff, z))


# Editable section
from scipy.linalg import solve


def smooth(y, order, scale):
    d = np.diff(np.eye(len(y)), n=order, axis=0)
    return solve(np.eye(len(y)) + scale * d.T @ d, y, assume_a='pos')


def restore(c):
    y, x = np.indices((80, 96))
    estimates = []
    for (tx, ty), mask, z in zip(c['tip'], c['mask'], c['depth']):
        u, v = (x-tx)/16, (y-ty)/16
        valid = (mask == 0) & (z > 0) & (u*u+v*v < 2.4**2)
        u, v = u[valid], v[valid]
        A = np.stack([np.ones_like(u), u, v, u*u, u*v, v*v], axis=1)
        yobs = z[valid]
        weights = np.ones(len(yobs))
        for cutoff in (1., .66, .47, .43, .42, .42):
            W = A.T * weights
            beta = np.linalg.solve(W@A, W@yobs)
            res = (A@beta-yobs)/cutoff
            weights = 1/(1+res**4)
        estimates.append(beta)
    b = np.array(estimates)
    b[:, 1:3] = smooth(b[:, 1:3], 4, 170)
    b[:, 3:] = smooth(b[:, 3:], 3, 14)
    b[:, 0] = smooth(b[:, 0], 4, 2.5)
    gauge = c['gauge']
    t = np.arange(len(b))
    ok = gauge > 0
    scale = smooth(np.interp(t, t[ok], gauge[ok])/9.2, 3, 4)
    return b, c['ranges']/scale[:, None]
