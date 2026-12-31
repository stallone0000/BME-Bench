"""Apache-2.0. Modified surface registration and strain routines."""

import numpy as np


def reconstruct(case):
    """Return the estimated phase-zero to current motion in voxels."""
    raise NotImplementedError("Recover material motion")


def calculate_principal_strains_covariant(Gij, gij, basis):
    """Return in-plane Green strains in the local Cartesian frame."""
    # Legacy metric difference. Its Cartesian interpretation needs repair.
    E = 0.5 * (gij - Gij)
    return E[..., :2, :2]
