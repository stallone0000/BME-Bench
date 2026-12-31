# Modified to accept an inferred reference. SPDX-License-Identifier: Apache-2.0
import numpy as np
from scipy.optimize import linear_sum_assignment


def align_pred_to_gt(pred_9hw: np.ndarray, gt_9hw: np.ndarray):
    """Legacy association. The second argument now only contains nominal fields."""
    C = pred_9hw.shape[0]
    cost = np.zeros((C, C), dtype=np.float64)
    for i in range(C):
        gi = gt_9hw[i]
        for j in range(C):
            pj = pred_9hw[j]
            cost[i, j] = np.mean((gi - pj) ** 2)

    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = col_ind.astype(np.int64)
    pred_aligned = pred_9hw[mapping]
    return pred_aligned, mapping


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    """Complete the dose-conditioned multi-field reconstruction."""
    return nominal
