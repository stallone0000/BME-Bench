"""Fixed tile interface. Coordinates are always in array axis order."""
import cv2
import numpy as np
from .kernels import register_translation_2d, decode_spots, count_barcodes_per_cell

cv2.setNumThreads(1)


def initial(fid):
    return np.stack([-register_translation_2d(m, fid[0]) for m in fid])


def geometry(fid, coarse, residual):
    if residual.shape != (7, 2, 3) or not np.isfinite(residual).all():
        raise ValueError("registration array")
    a = residual.copy().astype(float)
    a[:, :, 0] += coarse
    if np.any(a[0] != 0):
        raise ValueError("reference moved")
    y, x = np.indices(fid.shape[1:])
    basis = np.array([np.ones_like(y), 2*y/(len(y)-1)-1, 2*x/(y.shape[1]-1)-1])
    flow = np.einsum('rij,jhw->rihw', a, basis)
    jac = np.eye(2) + a[:, :, 1:] * (2/(np.array(y.shape)-1))
    if np.abs(flow).max() > 8 or np.min(np.linalg.det(jac)) < .90:
        raise ValueError("unsafe warp")
    return flow


def apply_shifts_by_image_index(images, flow):
    z, b, h, w = images.shape
    grids = (flow + np.indices((h,w))).astype('f')
    out = np.empty(images.shape, 'f')
    for i in range(b):
        y, x = grids[i//3]
        for k in range(z):
            out[k,i] = cv2.remap(images[k,i].astype('f'), x, y, cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REFLECT_101)
    return out


def export(rows, codes, n_active, mask):
    if rows.ndim != 2 or rows.shape[1] != 24 or not 1 <= len(rows) <= 4096:
        raise ValueError("spot array")
    pos, traces = rows[:, :3], rows[:, 3:]
    if (not np.isfinite(rows).all() or np.min(traces) < 0 or np.max(traces) > 4096
            or np.min(pos) < 0 or np.any(pos > np.array(mask.shape)-1)):
        raise ValueError("spot bounds")
    cell = mask[tuple(np.floor(pos+.5).astype(int).T)]
    ids, dist, mag, _ = decode_spots(codes*.5, traces, np.ones(21), np.zeros(21),
                                    distance_thresh=.66, magnitude_thresh=1.)
    if np.min(cell) == 0 or np.min(ids) < 0 or np.max(ids) >= n_active:
        raise ValueError("background, blank or invalid trace")
    counts = count_barcodes_per_cell(cell, ids, int(mask.max()), n_active)
    return pos, ids, mag/2, counts
