"""Control 2 (standalone-bypass): bypasses affine_pre_to_post_mm and create_standard_plan/topk_plan module globals."""
import numpy as np


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    a = np.eye(4)
    a[:3, :3] = matrix
    a[:3, 3] = translation + centre - matrix @ centre
    return a


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    # Bypass: computes affine directly without calling affine_pre_to_post_mm!
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    a = np.eye(4)
    a[:3, :3] = matrix
    a[:3, 3] = translation + centre - matrix @ centre
    grid = np.indices(pre.shape[1:]).transpose(1, 2, 3, 0) * spacing
    f = grid @ (a[:3, :3] - np.eye(3)).T + a[:3, 3]
    inv_a = np.linalg.inv(a)
    g = grid @ (inv_a[:3, :3] - np.eye(3)).T + inv_a[:3, 3]
    return f.astype(np.float64), g.astype(np.float64)
