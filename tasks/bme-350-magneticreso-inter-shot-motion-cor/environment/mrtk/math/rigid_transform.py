import numpy as np
import scipy.sparse
from typing import NamedTuple


class RigidTransform(NamedTuple):
    mtx: np.ndarray


def build_trilinear_interpolation_matrix(shape, T):
    """Return a sparse scanner-to-reference pull in C order. Check axes and edges."""
    D, H, W = shape
    X, Y, Z = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing='ij')
    coords = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)  # (N, 3)

    ones = np.ones((coords.shape[0], 1))
    homo_coords = np.concatenate([coords, ones], axis=1)  # (N, 4)
    warped_coords = homo_coords @ T.T  # (N, 4)
    xw, yw, zw = warped_coords[:, 0], warped_coords[:, 1], warped_coords[:, 2]

    x0 = np.floor(xw).astype(int)
    y0 = np.floor(yw).astype(int)
    z0 = np.floor(zw).astype(int)

    dx = xw - x0
    dy = yw - y0
    dz = zw - z0

    valid = (
        (x0 >= 0) & (x0 < W - 1) &
        (y0 >= 0) & (y0 < H - 1) &
        (z0 >= 0) & (z0 < D - 1)
    )

    rows, cols, vals = [], [], []

    for dx_i in [0, 1]:
        for dy_i in [0, 1]:
            for dz_i in [0, 1]:
                w = (
                    (1 - dx if dx_i == 0 else dx) *
                    (1 - dy if dy_i == 0 else dy) *
                    (1 - dz if dz_i == 0 else dz)
                )

                x_idx = x0 + dx_i
                y_idx = y0 + dy_i
                z_idx = z0 + dz_i

                flat_input_idx = (z_idx * H + y_idx) * W + x_idx
                flat_target_idx = np.arange(xw.size)

                mask = valid & (flat_input_idx >= 0) & (flat_input_idx < D*H*W)

                rows.append(flat_target_idx[mask])
                cols.append(flat_input_idx[mask])
                vals.append(w[mask])

    row = np.concatenate(rows)
    col = np.concatenate(cols)
    val = np.concatenate(vals)

    A = scipy.sparse.coo_matrix((val, (row, col)), shape=(D*H*W, D*H*W))
    return A
