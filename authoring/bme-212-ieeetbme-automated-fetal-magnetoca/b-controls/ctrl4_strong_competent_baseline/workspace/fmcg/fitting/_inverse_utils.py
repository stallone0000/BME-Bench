import numpy as np
import scipy.signal as sps


def recover(solver, field, r, lead, state):
    K, N, C = field.shape
    T = K * N
    y_clean = state if state is not None else field
    W = solver.whitening_matrix
    F = W @ lead
    yw = W @ y_clean.transpose(0, 2, 1)
    F_inv = np.linalg.pinv(F, rcond=1e-8)
    m_gls = (F_inv @ yw).transpose(0, 2, 1).reshape(T, 6)
    sos = sps.butter(4, 45.0 / 125.0, btype="low", output="sos")
    m_out = sps.sosfiltfilt(sos, m_gls, axis=0).reshape(K, N, 2, 3)
    fn = np.linalg.norm(m_out[:, :, 0, :], axis=-1, keepdims=True)
    m_out[:, :, 0, :] *= np.minimum(1.0, (50.0 - 1e-6) / np.maximum(fn, 1e-12))
    mn = np.linalg.norm(m_out[:, :, 1, :], axis=-1, keepdims=True)
    m_out[:, :, 1, :] *= np.minimum(1.0, (4000.0 - 1e-6) / np.maximum(mn, 1e-12))
    return np.ascontiguousarray(m_out, dtype=np.float64)
