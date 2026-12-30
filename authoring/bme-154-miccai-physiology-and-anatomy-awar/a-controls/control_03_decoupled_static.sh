#!/usr/bin/env bash
set -euo pipefail
# Control 3: Decoupled/static baseline.
# Repairs Part A forward engine cleanly, then runs a single-stage fixed-nominal-EP,
# chronic-only, unweighted-L2 AHA-territory search (ignoring EP shift, acute MI, lead artifacts, and bifocal MI).

bash /sol/solve.sh >/dev/null

cat <<'EOF' > /workspace/cardiac_dt/inference/inverse_engine.py
"""Decoupled/static baseline: fixed nominal EP, chronic-only BZ ratio, unweighted L2 territory search."""

import numpy as np

from cardiac_dt.infarct.scar_synthesis import AHA_CORONARY_TERRITORIES, build_border_zone_halo
from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS


def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tv = np.asarray(mesh_dict["tv"], dtype=np.float64)
    tm = np.asarray(mesh_dict["tm"], dtype=np.float64)
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    lv = tv < 0.5
    n_nodes = xyz.shape[0]
    n_samples = int(meta_dict.get("n_samples", ecg_observed.shape[1]))
    bz_r = float(meta_dict.get("bz_radius_cm", 0.85))
    mv_scale = float(meta_dict.get("mv_gain_scale", 1.0))

    ms_dict = get_shared_ms_dictionary(100, 450, n_samples)
    geom = EikonalGeometry_withScar(mesh_dict)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_m = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=n_samples)
    ecg_m = PseudoEcgTetFromVM(geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=mv_scale)
    sim = SimulateECG(ecg_m, ep_m)

    ep_fixed = {
        "cv_scale": 1.0,
        "apd_max": float(NOMINAL_EP_PARAMS["apd_max"]),
        "apd_min": float(NOMINAL_EP_PARAMS["apd_min"]),
        "g_tm": float(NOMINAL_EP_PARAMS["g_tm"]),
        "apd_bz_ratio": 1.30,
        "dt_shift_ms": 0.0,
        "elec_dz_cm": 0.0,
        "global_gain": 1.0,
    }
    p_full = resolve_forward_params(ep_fixed)

    # Evaluate healthy + 7 AHA territories x 2 transmuralities x 2 radii under fixed nominal EP & raw L2
    candidates = [np.zeros(n_nodes, dtype=np.int32)]
    for zones in AHA_CORONARY_TERRITORIES.values():
        roi = lv & np.isin(aha, zones)
        if not np.any(roi):
            continue
        c = xyz[roi].mean(axis=0)
        d = np.linalg.norm(xyz - c[None, :], axis=1)
        for rad in (1.9, 2.5):
            for sub in (False, True):
                s = lv & (d < rad) & ((tm > 0.45) if sub else True)
                candidates.append(build_border_zone_halo(xyz, tv, s, bz_radius_cm=bz_r))

    best_l = 1e18
    best_mask = candidates[0]
    best_ecg = None
    for mask in candidates:
        geom.set_scar_mask(mask)
        _, _, _, ecg_sim = sim.simulate_particle(p_full)
        err = float(np.mean((ecg_sim - ecg_observed) ** 2))
        if err < best_l:
            best_l = err
            best_mask = mask
            best_ecg = ecg_sim

    return {
        "node_labels": best_mask.astype(np.int32),
        "ep_params": ep_fixed,
        "ecg_reconstructed": np.asarray(best_ecg, dtype=np.float64),
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
EOF
echo "Control 3 (decoupled_or_static) installed."
