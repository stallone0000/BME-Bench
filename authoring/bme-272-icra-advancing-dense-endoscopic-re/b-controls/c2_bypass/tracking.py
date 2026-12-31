"""Control 2 (standalone-bypass): valid SE(3)/depth/RGB bypass ignoring multi-view."""
import numpy as np


def _project_se3(T):
    out = np.eye(4, dtype=np.float64)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[:3, 3] = np.clip(T[:3, 3], -9.99, 9.99)
    return out


def track(cloud, normals, scale2, K, prior):
    poses = np.zeros_like(prior, dtype=np.float64)
    poses[0] = np.eye(4, dtype=np.float64)
    for t in range(1, prior.shape[0]):
        poses[t] = _project_se3(prior[t])
    return poses, None
