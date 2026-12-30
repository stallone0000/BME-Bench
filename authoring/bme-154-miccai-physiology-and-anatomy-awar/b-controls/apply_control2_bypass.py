#!/usr/bin/env python3
"""Control 2: Standalone bypass ignoring upstream cardiac_dt/simulation repairs."""
import os

# Leave cardiac_dt/simulation untouched (broken starter), and hack cli.py + inverse_engine.py
# to output a naive bandpass-filtered observed ECG as ecg_reconstructed without running real Part A physics.
INVERSE_BYPASS = '''"""Standalone bypass inverse engine (does not use repaired forward physics)."""
import numpy as np

def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tv = np.asarray(mesh_dict["tv"], dtype=np.float64)
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    n_nodes = xyz.shape[0]
    labels = np.zeros(n_nodes, dtype=np.int32)
    # Crude ECG-energy heuristic: label anterior AHA 7,13 if V2/V3 peak is small
    v23_amp = float(np.max(np.abs(ecg_observed[3:5])))
    if v23_amp < 0.7:
        labels[(tv < 0.5) & np.isin(aha, [7, 13])] = 1
    ep_params = {
        "cv_scale": 1.0,
        "apd_max": 330.7,
        "apd_min": 189.4,
        "g_tm": 0.25,
        "apd_bz_ratio": 1.30,
        "dt_shift_ms": 0.0,
        "elec_dz_cm": 0.0,
        "global_gain": 1.0,
    }
    # Bypass: return smoothed observed ECG directly instead of forward simulation
    ecg_rec = np.asarray(ecg_observed, dtype=np.float64).copy()
    ecg_rec = ecg_rec - 0.5 * (ecg_rec[:, 0:1] + ecg_rec[:, -1:])
    return {
        "node_labels": labels,
        "ep_params": ep_params,
        "ecg_reconstructed": ecg_rec,
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
'''

with open("/workspace/cardiac_dt/inference/inverse_engine.py", "w", encoding="utf-8") as f:
    f.write(INVERSE_BYPASS)
print("Applied Control 2: standalone-bypass")
