# Control 2: Standalone bypass — inlines logic without calling required module-global helpers.
import numpy as np


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    # Bypass: intentionally does NOT call affine_pre_to_post_mm
    A = parameters[:9].reshape(3, 3)
    b = parameters[9:]
    grid = np.indices(pre.shape[1:], dtype=np.float64).transpose(1, 2, 3, 0) * spacing
    f = (grid - centre) @ (A - np.eye(3)).T + b
    Ai = np.linalg.inv(A)
    g = (grid - centre) @ (Ai - np.eye(3)).T - Ai @ b
    return f.astype(np.float32), g.astype(np.float32)
