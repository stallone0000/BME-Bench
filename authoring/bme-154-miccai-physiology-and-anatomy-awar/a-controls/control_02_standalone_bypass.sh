#!/usr/bin/env bash
set -euo pipefail
# Control 2: Standalone bypass (leaves upstream cardiac_dt/simulation/ unrepaired and uses
# a pure ECG-lead-drop-to-AHA anatomical heuristic without forward physics coupling).

cat <<'EOF' > /workspace/cardiac_dt/inference/inverse_engine.py
"""Standalone bypass control: maps ECG lead QRS/ST deviations directly to AHA territories without forward simulation."""

import numpy as np
from cardiac_dt.infarct.scar_synthesis import build_border_zone_halo
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS

# Heuristic lead -> AHA segment mapping (V1-V2 septal, V3-V4 anterior, I/V5-V6 lateral, II inferior)
LEAD_AHA_MAP = {
    0: [5, 6, 11, 12, 16],      # I -> lateral
    1: [3, 4, 9, 10, 15],       # II -> inferior
    2: [2, 3, 8, 9, 14],        # V1 -> septal
    3: [1, 2, 7, 8, 13, 14],    # V2 -> anteroseptal
    4: [1, 7, 13, 17],          # V3 -> anterior/apical
    5: [1, 6, 7, 12, 13, 16],   # V4 -> anterolateral
    6: [5, 6, 11, 12, 16],      # V5 -> lateral
    7: [4, 5, 10, 11, 16],      # V6 -> inferolateral
}


def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tv = np.asarray(mesh_dict["tv"], dtype=np.float64)
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    lv = tv < 0.5
    ecg = np.asarray(ecg_observed, dtype=np.float64)
    bz_r = float(meta_dict.get("bz_radius_cm", 0.85))

    # Measure ST deviation magnitude per lead (bypassing forward simulator completely)
    st_dev = np.mean(np.abs(ecg[:, 130:210]), axis=1)
    max_lead = int(np.argmax(st_dev))
    if float(st_dev[max_lead]) < 0.12:
        labels = np.zeros(xyz.shape[0], dtype=np.int32)
    else:
        zones = LEAD_AHA_MAP[max_lead]
        scar_bool = lv & np.isin(aha, zones)
        labels = build_border_zone_halo(xyz, tv, scar_bool, bz_radius_cm=bz_r)

    ep_params = {
        "cv_scale": 1.0,
        "apd_max": float(NOMINAL_EP_PARAMS["apd_max"]),
        "apd_min": float(NOMINAL_EP_PARAMS["apd_min"]),
        "g_tm": float(NOMINAL_EP_PARAMS["g_tm"]),
        "apd_bz_ratio": 1.30,
        "dt_shift_ms": 0.0,
        "elec_dz_cm": 0.0,
        "global_gain": 1.0,
    }
    return {
        "node_labels": labels.astype(np.int32),
        "ep_params": ep_params,
        "ecg_reconstructed": ecg.copy(),
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
EOF
echo "Control 2 (standalone_bypass) installed."
