#!/usr/bin/env python3
"""Control 3: Decoupled static-EP naive single-territory AHA dictionary search (fixes Part A, ignores EP coupling/confounders)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from part_a_helper import install_part_a_fix

install_part_a_fix()

INVERSE_NAIVE = '''"""Decoupled static-EP naive territory lookup."""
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
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    lv = tv < 0.5
    n_samples = int(meta_dict.get("n_samples", ecg_observed.shape[1]))
    mv_gain = float(meta_dict.get("mv_gain_scale", 1.0))
    bz_rad = float(meta_dict.get("bz_radius_cm", 0.85))

    geom = EikonalGeometry_withScar(mesh_dict)
    ms_dict = get_shared_ms_dictionary(100, 450, n_samples)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_mod = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=n_samples)
    ecg_mod = PseudoEcgTetFromVM(geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=mv_gain)
    sim = SimulateECG(ecg_mod, ep_mod)

    ep_nom = {
        "cv_scale": 1.0,
        "apd_max": float(NOMINAL_EP_PARAMS["apd_max"]),
        "apd_min": float(NOMINAL_EP_PARAMS["apd_min"]),
        "g_tm": float(NOMINAL_EP_PARAMS["g_tm"]),
        "apd_bz_ratio": 1.30,
        "dt_shift_ms": 0.0,
        "elec_dz_cm": 0.0,
        "global_gain": 1.0,
    }
    p_full = resolve_forward_params(ep_nom)

    candidates = [np.zeros(xyz.shape[0], dtype=np.int32)]
    for zones in AHA_CORONARY_TERRITORIES.values():
        roi = np.isin(aha, zones) & lv
        c = np.mean(xyz[roi], axis=0)
        d = np.linalg.norm(xyz - c[None, :], axis=1)
        for rad in (1.7, 2.2):
            candidates.append(build_border_zone_halo(xyz, tv, lv & (d <= rad), bz_rad))

    best_loss = 1e18
    best_mask = candidates[0]
    best_ecg = None
    for mask in candidates:
        geom.set_scar_mask(mask)
        _, _, _, ecg = sim.simulate_particle(p_full)
        loss = float(np.linalg.norm(ecg - ecg_observed))
        if loss < best_loss:
            best_loss = loss
            best_mask = mask
            best_ecg = ecg

    return {
        "node_labels": best_mask.astype(np.int32),
        "ep_params": ep_nom,
        "ecg_reconstructed": np.asarray(best_ecg, dtype=np.float64),
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
'''

with open("/workspace/cardiac_dt/inference/inverse_engine.py", "w", encoding="utf-8") as f:
    f.write(INVERSE_NAIVE)
print("Applied Control 3: decoupled-static-naive")
