"""Static muscle optimization and 3D joint contact / medial knee loading analysis."""

from __future__ import annotations

from typing import Dict

import numpy as np

from gait_dynamics.multibody_rnea import MusculoskeletalModel23


def solve_static_muscle_optimization(
    model: MusculoskeletalModel23,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    leg: str,
) -> np.ndarray:
    """Starter placeholder: returns minimal baseline muscle activations (18, T).

    Implement static muscle optimization minimizing sum(a_m^2) + reserve penalty
    subject to moment equilibrium across the 6 lower-limb DOFs using
    ``model.get_lower_limb_muscle_geometry`` and DeGroote-Fregly mechanics.
    """
    T = q.shape[1]
    return np.full((18, T), 0.01, dtype=np.float64)


def estimate_joint_loading(
    model: MusculoskeletalModel23,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    rxn_eval: np.ndarray,
    leg: str,
) -> Dict[str, np.ndarray]:
    """Compute muscle activations, compressive ankle/knee/hip JCF, and medial knee MCF."""
    activations = solve_static_muscle_optimization(model, q, qd, tau, leg)
    jcf, mcf = model.compute_joint_contact_and_mcf(q, qd, rxn_eval, activations, leg)
    return {
        "muscle_activations": activations,
        "jcf_compressive": jcf,
        "mcf_knee": mcf,
    }
