import numpy as np


def recover(solver, field, r, lead, state):
    K, N, _ = field.shape
    m = solver.initialize_parameters(r, field).reshape(K, N, 2, 3).astype(np.float64)
    fn = np.linalg.norm(m[:, :, 0, :], axis=-1, keepdims=True)
    m[:, :, 0, :] *= np.minimum(1.0, (50.0 - 1e-6) / np.maximum(fn, 1e-12))
    mn = np.linalg.norm(m[:, :, 1, :], axis=-1, keepdims=True)
    m[:, :, 1, :] *= np.minimum(1.0, (4000.0 - 1e-6) / np.maximum(mn, 1e-12))
    return np.ascontiguousarray(m, dtype=np.float64)
