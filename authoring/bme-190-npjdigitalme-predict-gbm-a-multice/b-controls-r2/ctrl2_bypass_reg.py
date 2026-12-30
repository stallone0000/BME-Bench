# Control 2: standalone-bypass registration (computes affine directly, skipping affine_pre_to_post_mm).
import numpy as np


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    # Deliberately bypasses affine_pre_to_post_mm
    A = parameters[:9].reshape(3, 3)
    b = parameters[9:]
    t = b + centre - A @ centre
    aff = np.eye(4)
    aff[:3, :3] = A
    aff[:3, 3] = t
    inv = np.linalg.inv(aff)
    grid = np.indices(pre.shape[1:]).transpose(1, 2, 3, 0) * spacing
    f = grid @ (aff[:3, :3] - np.eye(3)).T + aff[:3, 3]
    g = grid @ (inv[:3, :3] - np.eye(3)).T + inv[:3, 3]
    return f, g
