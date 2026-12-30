# Control 3: Decoupled / affine-only + naive uncoupled optical flow (no bias handling, no cavity awareness, no inverse consistency)
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def _field_from_affine(grid, aff):
    return grid @ (aff[:3, :3] - np.eye(3)).T + aff[:3, 3]


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    sp = np.asarray(spacing, dtype=np.float64)
    shape = pre.shape[1:]
    grid = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0) * sp
    aff = affine_pre_to_post_mm(parameters, centre)
    f = _field_from_affine(grid, aff)
    g = _field_from_affine(grid, np.linalg.inv(aff))

    # Naive decoupled single-direction optical flow on T1c only (no bias/lesion/inverse coupling)
    idx = np.indices(shape, dtype=np.float64)
    pre0 = pre[0].astype(np.float64)
    post0 = post[0].astype(np.float64)
    for _ in range(4):
        q = idx + np.moveaxis(g / sp, -1, 0)
        warped = map_coordinates(pre0, q, order=1, mode="nearest")
        diff = post0 - warped
        gx, gy, gz = np.gradient(warped, sp[0], sp[1], sp[2])
        denom = gx * gx + gy * gy + gz * gz + 0.02
        upd = np.stack([diff * gx / denom, diff * gy / denom, diff * gz / denom], axis=-1)
        for a in range(3):
            upd[..., a] = gaussian_filter(upd[..., a], sigma=2.5, mode="nearest")
        g = g + 0.5 * upd

    # Decoupled forward update on T1c only
    for _ in range(4):
        q = idx + np.moveaxis(f / sp, -1, 0)
        warped = map_coordinates(post0, q, order=1, mode="nearest")
        diff = pre0 - warped
        gx, gy, gz = np.gradient(warped, sp[0], sp[1], sp[2])
        denom = gx * gx + gy * gy + gz * gz + 0.02
        upd = np.stack([diff * gx / denom, diff * gy / denom, diff * gz / denom], axis=-1)
        for a in range(3):
            upd[..., a] = gaussian_filter(upd[..., a], sigma=2.5, mode="nearest")
        f = f + 0.5 * upd

    return f.astype(np.float32), g.astype(np.float32)
