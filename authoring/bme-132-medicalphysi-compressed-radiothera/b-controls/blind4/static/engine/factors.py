# Modified under Apache-2.0. Quiet positive-rank path and calibration interface.
import numpy as np
import scipy

from sklearn.utils.extmath import randomized_svd


def split(A: np.ndarray, threshold_perc: float = 1, rank: int = 5):
    tol = np.max(A) * threshold_perc * 0.01
    S = np.where(A > tol, A, 0)
    if rank == 0:
        S = scipy.sparse.csr_matrix(S)
        return S
    else:
        [U, svd_S, V] = randomized_svd(A - S, n_components=rank + 1, random_state=0)
        H = U[:, :rank]
        W = np.diag(svd_S[:rank]) @ V[:rank, :]
        S = scipy.sparse.csr_matrix(S)
        return S, H, W


# Extension point
def calibrate(case, S, H, W, residual):
    """Return new CSR data on the same support and two replacement factors."""
    return S.data.copy(), H, W
