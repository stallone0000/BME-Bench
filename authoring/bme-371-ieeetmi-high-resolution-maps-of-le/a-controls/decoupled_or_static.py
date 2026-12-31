"""Use the aligned population motion without individual adjustment."""

import numpy as np


def reconstruct(case):
    return case["atlas"] / case["spacing"]


def calculate_principal_strains_covariant(Gij, gij, basis):
    E = 0.5 * (gij[..., :2, :2] - Gij[..., :2, :2])
    dual = np.linalg.inv(basis)
    return dual @ E @ dual.swapaxes(-1, -2)
