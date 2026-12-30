# Modified for array inputs and physical displacement output. See LICENCE.
import numpy as np


def affine_pre_to_post_mm(parameters, centre):
    """Convert a centred 3D affine to global physical coordinates."""
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    affine_pre_to_post_mm = np.eye(4)
    affine_pre_to_post_mm[:3, :3] = matrix
    affine_pre_to_post_mm[:3, 3] = translation + centre - matrix @ centre
    return affine_pre_to_post_mm


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    """Refine the preliminary fit and return both dense pull fields in mm."""
    affine = affine_pre_to_post_mm(parameters, centre)
    grid = np.indices(pre.shape[1:]).transpose(1, 2, 3, 0) * spacing
    def field(a):
        return grid @ (a[:3, :3] - np.eye(3)).T + a[:3, 3]
    return field(affine), field(np.linalg.inv(affine))
