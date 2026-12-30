"""Robust deliverable IMPT treatment plan optimizer in the beamlet frame."""

from __future__ import annotations

import numpy as np

from .geometry import BeamletGrid, VolumeGeometry


def optimize_robust_impt_plan(
    ct: np.ndarray,
    geom: VolumeGeometry,
    grid: BeamletGrid,
    structures: dict,
    beamlets: list[dict],
    scenarios: list[dict],
    clinical_spec: dict,
    device: str = "cuda",
) -> dict:
    """Compute robust, deliverable proton spot weights for an IMPT clinical case.

    Parameters
    ----------
    ct:
        3D float32 CT volume ``(nz, ny, nx)`` in Hounsfield units.
    geom:
        :class:`VolumeGeometry` describing the CT grid.
    grid:
        :class:`BeamletGrid` defining the ray-aligned beamlet cuboid.
    structures:
        Dictionary containing:
        - ``"ptv"``: bool array ``(nz, ny, nx)``
        - ``"serial_oars"``: list of ``{"name": str, "mask": bool array, "d1_max_gy": float}``
        - ``"parallel_oars"``: list of ``{"name": str, "mask": bool array, "v_thr_gy": float,
          "v_max_frac": float, "dmean_max_gy": float}``
    beamlets:
        List of candidate spot dicts, each with ``beam_idx``, ``layer_id``,
        ``energy``, ``ray_source``, ``ray_target``, and optional ``minimum_cutoff``.
    scenarios:
        List of robustness scenario dicts, each with ``name``, ``rsp_scale``,
        and ``shift_mm`` ``(dx, dy, dz)``. Index 0 is always the nominal scenario.
    clinical_spec:
        Dictionary with ``d_rx_gy``, ``max_active_layers``, ``w_min_mu``,
        ``w_max_mu``, ``t_beam_sec``, ``t_layer_sec``, ``t_spot_sec``, ``t_mu_sec``.
    device:
        Target torch device (``"cuda"`` or ``"cpu"``).

    Returns
    -------
    dict
        ``{"weights": np.ndarray}`` of shape ``(len(beamlets),)`` float32 satisfying
        all hard clinical safety, deliverability, and multi-objective targets in
        ``CONTRACT.md``.
    """
    raise NotImplementedError(
        "Implement optimize_robust_impt_plan in models/planner.py"
    )
