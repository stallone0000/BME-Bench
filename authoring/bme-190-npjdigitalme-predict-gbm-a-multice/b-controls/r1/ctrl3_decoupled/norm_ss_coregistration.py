"""Control 3 (decoupled-static): affine + smooth Demons ignoring packet motion & phase distortion."""
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    a = np.eye(4)
    a[:3, :3] = matrix
    a[:3, 3] = translation + centre - matrix @ centre
    return a


def _invert_field(g, spacing, n_iter=15):
    shape = g.shape[:3]
    sp = np.asarray(spacing, dtype=np.float64)
    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    x = idx * sp
    y = x - g
    for _ in range(n_iter):
        q = np.moveaxis(y / sp, -1, 0)
        gy = np.stack([map_coordinates(g[..., d], q, order=1, mode="nearest") for d in range(3)], axis=-1)
        y = y - 0.7 * ((y + gy) - x)
    return y - x


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    sp = np.asarray(spacing, dtype=np.float64)
    shape = pre.shape[1:]
    aff_fwd = affine_pre_to_post_mm(parameters, centre)
    aff_inv = np.linalg.inv(aff_fwd)

    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    phys = idx * sp
    g = np.einsum("ij,...j->...i", aff_inv[:3, :3] - np.eye(3), phys) + aff_inv[:3, 3]

    # Mask normal follow-up tissue inside eroded skull support
    valid = binary_erosion(post[0] > 0, iterations=1) & (follow == 0)
    if int(valid.sum()) < 50:
        return _invert_field(g, sp), g

    # Precompute spatial gradients of pre
    pre64 = pre.astype(np.float64)
    post64 = post.astype(np.float64)
    grads = np.zeros((2,) + shape + (3,), dtype=np.float64)
    for m in range(2):
        for d in range(3):
            grads[m, ..., d] = np.gradient(pre64[m], sp[d], axis=d, edge_order=1)

    # Simple multi-channel Gaussian-smoothed Gauss-Newton (no packet motion, no B(y), no bias)
    sig_vox = tuple(np.maximum(16.0 / sp, 1.5))
    for _ in range(6):
        q = np.moveaxis((phys + g) / sp, -1, 0)
        num = np.zeros(shape + (3,), dtype=np.float64)
        den = np.full(shape, 0.08, dtype=np.float64)
        for m in range(2):
            warped = map_coordinates(pre64[m], q, order=1, mode="nearest")
            # Simple linear scale/offset match
            w_v = warped[valid]
            p_v = post64[m][valid]
            a_sc = float(np.cov(w_v, p_v)[0, 1] / (np.var(w_v) + 1e-8)) if w_v.size > 10 else 1.0
            a_sc = float(np.clip(a_sc, 0.6, 1.6))
            b_of = float(np.mean(p_v) - a_sc * np.mean(w_v))
            res = (a_sc * warped + b_of) - post64[m]
            gm = np.stack([map_coordinates(grads[m, ..., d], q, order=1, mode="nearest") for d in range(3)], axis=-1) * a_sc
            g2 = np.sum(gm ** 2, axis=-1)
            mask_f = valid.astype(np.float64)
            num -= (res * mask_f)[..., None] * gm
            den += g2 * mask_f
        step = num / den[..., None]
        for d in range(3):
            g[..., d] += 0.6 * gaussian_filter(step[..., d], sigma=sig_vox, mode="nearest")

    f = _invert_field(g, sp)
    return f.astype(np.float64), g.astype(np.float64)
