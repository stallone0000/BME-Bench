"""Control 2 (standalone-bypass): frame-0 hole-filled depth & raw frame-0 RGB."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def update(cloud, normals, scale2, K, poses, state):
    z0 = cloud[0, :, :, 2].astype(np.float64).copy()
    valid = (z0 >= 18.0) & (z0 <= 65.0)
    if not np.all(valid):
        if np.any(valid):
            _, idx = distance_transform_edt(~valid, return_indices=True)
            z0 = z0[idx[0], idx[1]]
        else:
            z0[:] = 38.0
    z0 = np.clip(gaussian_filter(z0, sigma=0.8), 18.0, 65.0)
    rgb0 = np.clip(cloud[0, :, :, 3:6].astype(np.float64), 0.0, 1.0)
    return poses.astype(np.float64), z0, rgb0
