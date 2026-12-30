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
    """Fit the fixed CSR support and low-rank response factors."""
    from ._calibration import fit, plan_check, response_score
    from ._planning import solve_plan
    from .optimization import neighbors

    full = np.maximum(S.toarray() + H @ W + residual, 0)
    qx, qy, _, _ = neighbors(case["shape"])
    plan, derivative = solve_plan(case, full, (qx, qy))
    model = fit(case, S, full, H, W, plan, derivative)

    # A changed coverage subset can move the optimum to a different convex
    # problem. In that case, test a calibration anchored to the selected
    # subset's full-model optimum.
    check = plan_check(case, S, full, (qx, qy), model)
    if check[0] > 1 and check[1] is not None:
        alternate, gradient = solve_plan(case, full, (qx, qy), recipe=check[1])
        if np.any(alternate > 0) and np.linalg.norm(alternate - plan) > 1e-6:
            warm_sparse = S.copy()
            warm_sparse.data = model[0]
            candidate = fit(case, warm_sparse, full, model[1], model[2], alternate, gradient)
            candidate_check = plan_check(case, S, full, (qx, qy), candidate)[0]
            if candidate_check < check[0]:
                baseline_score = response_score(case, S, full, model)
                candidate_score = response_score(case, S, full, candidate)
                if candidate_score <= max(1.0, baseline_score):
                    return candidate
    return model
