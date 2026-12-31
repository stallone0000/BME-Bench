import numpy as np
def quat_conj(q: np.ndarray) -> np.ndarray:
    qc = q.copy()
    qc[:, 1:] *= -1.0
    return qc


def quat_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(q, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return q / n


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = quat_normalize(np.asarray(q, dtype=float))
    if v.ndim == 1:
        v = np.tile(v.reshape(1, 3), (q.shape[0], 1))
    else:
        v = np.asarray(v, dtype=float)

    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    t_x = 2.0 * (y * v[:, 2] - z * v[:, 1])
    t_y = 2.0 * (z * v[:, 0] - x * v[:, 2])
    t_z = 2.0 * (x * v[:, 1] - y * v[:, 0])

    vpx = v[:, 0] + w * t_x + (y * t_z - z * t_y)
    vpy = v[:, 1] + w * t_y + (z * t_x - x * t_z)
    vpz = v[:, 2] + w * t_z + (x * t_y - y * t_x)

    return np.vstack([vpx, vpy, vpz]).T


def world(samples, q):
    """Free acceleration and angular velocity on each device's own clock."""
    shape = samples.shape
    flat = samples.reshape(-1, 6)
    quat = q.reshape(-1, 4)
    a = quat_rotate_vec(quat, flat[:, :3])
    a[:, 2] -= 9.80665
    w = quat_rotate_vec(quat, flat[:, 3:])
    return np.column_stack([a, w]).reshape(shape)


def synchronize(x, stamps, lab, forces):
    """Estimate master times of all L and R foot samples."""
    return np.repeat(np.arange(len(x), dtype=float)[:, None], 2, axis=1)
