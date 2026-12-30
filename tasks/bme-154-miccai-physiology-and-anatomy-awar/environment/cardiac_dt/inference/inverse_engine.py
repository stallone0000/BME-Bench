"""Starter skeleton for physiology- and anatomy-aware inverse myocardial infarction inference."""

import numpy as np

from cardiac_dt.simulation.simulator_functions import forward_simulate
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS


def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    """
    Infer 3D node-wise myocardial pathology (0=Healthy, 1=Scar Core, 2=Border Zone) and
    patient-specific electrophysiological parameters from a 3D biventricular mesh and
    an observed 8-lead QRS-T ECG.

    STARTER PLACEHOLDER: returns an all-healthy prediction with nominal EP parameters.
    Replace with a full coupled physics- and anatomy-aware inverse solver satisfying CONTRACT.md.
    """
    n_nodes = int(np.asarray(mesh_dict["xyz"]).shape[0])
    n_samples = int(meta_dict.get("n_samples", ecg_observed.shape[1]))
    mv_gain_scale = float(meta_dict.get("mv_gain_scale", 1.0))

    node_labels = np.zeros(n_nodes, dtype=np.int32)
    ep_params = {
        "cv_scale": 1.0,
        "apd_max": float(NOMINAL_EP_PARAMS["apd_max"]),
        "apd_min": float(NOMINAL_EP_PARAMS["apd_min"]),
        "g_tm": float(NOMINAL_EP_PARAMS["g_tm"]),
        "apd_bz_ratio": float(NOMINAL_EP_PARAMS["apd_bz_ratio"]),
        "dt_shift_ms": 0.0,
        "elec_dz_cm": 0.0,
        "global_gain": 1.0,
    }

    _, _, _, ecg_recon = forward_simulate(
        mesh_dict=mesh_dict,
        scar_mask=node_labels,
        params_dict=ep_params,
        mv_gain_scale=mv_gain_scale,
        cycle_length=n_samples,
    )

    return {
        "node_labels": node_labels,
        "ep_params": ep_params,
        "ecg_reconstructed": np.asarray(ecg_recon, dtype=np.float64),
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
