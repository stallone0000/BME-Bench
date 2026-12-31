"""Bilateral source interface and covariance features."""
import numpy as np

def cov_shrink(X: np.ndarray, alpha: float = 0.1, eps: float = 1e-6) -> np.ndarray:
    # X: (C,T). Shrink sample covariance toward scaled identity.
    C, T = X.shape[-2:]
    S = (X @ X.swapaxes(-1,-2)) / max(T - 1, 1)
    tr = np.trace(S, axis1=-1, axis2=-2)[...,None,None]
    mu = np.where(tr > 0, tr / C, 1.0)
    return (1 - alpha) * S + alpha * mu * np.eye(C) + eps * np.eye(C)

def _logm_spd(cov: np.ndarray) -> np.ndarray:
    """Log-Euclidean map for SPD matrix via eigen-decomposition."""
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 1e-12, None)
    logw = np.log(w)
    return (V * logw[...,None, :]) @ V.swapaxes(-1,-2)


def _vec_upper(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[-1])
    return mat[..., iu[0], iu[1]]


def features(source):
    """Log covariance change, flattened by band."""
    x = np.asarray(source, dtype=np.float64)
    rows = _vec_upper(_logm_spd(cov_shrink(x)))
    v = np.array(rows).reshape(len(x), 2, 2, 3)
    return (v[:, 1] - v[:, 0]).reshape(len(x), 6)


# === submission ===
def recover(scalp, fields, subject):
    """Implement the source reconstruction in this module."""
    return np.zeros((len(scalp), 2, 2, 2, 128))


def confidence(train, labels, source):
    """Implement the real-reference teacher in this module."""
    return np.full(len(source), 0.5)
