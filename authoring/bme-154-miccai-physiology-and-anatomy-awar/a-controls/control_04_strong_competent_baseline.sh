#!/usr/bin/env bash
set -euo pipefail
# Control 4: Strong Competent Classical BME Baseline (gpt-6.2-sol medium / Role-B caliber).
# - Fully repairs Part A forward engine (exact machine-precision parity + fast execution)
# - Applies clean PR/TP baseline detrending + cross-correlation QRS onset shift alignment
# - Jointly optimizes patient-specific baseline EP (cv_scale, apd_max, apd_min, g_tm, global_gain) via SciPy Powell
# - Searches all 17 AHA segments x {transmural, subendo} x {chronic, acute} with healthy null-model comparison
# - Continuously refines best single-territory parametric ellipsoid + transmural decay + EP params via Nelder-Mead/Powell
# - Guarantees 0 RV false positives and exact morphological BZ halo (passes check_smoke.py cleanly!).
# Structural limitations vs coupled physiology-and-anatomy-aware solver:
#   * Uses standard unweighted RMSE+PCC across all 8 leads (vulnerable to corrupted single-lead artifacts)
#   * Single-lobe spherical/ellipsoidal parametric scar (cannot capture bifocal MI or irregular shapes)
#   * Assumes nominal torso electrode placement (elec_dz_cm = 0)
#   * Derivative-free Nelder-Mead in high-dimensional coupled EP+geometry space hits local minima on hard subendo/noisy regimes.

bash /sol/solve.sh >/dev/null

cat <<'EOF' > /workspace/cardiac_dt/inference/inverse_engine.py
"""Strong competent classical BME baseline: detrending + multi-start AHA search + Powell/Nelder-Mead joint refinement."""

import numpy as np
from scipy.optimize import minimize

from cardiac_dt.infarct.scar_synthesis import build_border_zone_halo
from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.discrepancy_functions import calculate_ecg_pcc
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS


def _detrend_pr_tp(ecg):
    t = np.linspace(0.0, 1.0, ecg.shape[1])
    out = np.empty_like(ecg, dtype=np.float64)
    for l in range(8):
        y0 = float(np.median(ecg[l, :5]))
        y1 = float(np.median(ecg[l, -25:]))
        out[l] = ecg[l] - (y0 * (1.0 - t) + y1 * t)
    return out


def _shift_ecg(ecg, dt_ms):
    if abs(dt_ms) < 1e-4:
        return ecg
    t = np.arange(ecg.shape[1], dtype=np.float64)
    out = np.empty_like(ecg)
    for l in range(8):
        out[l] = np.interp(t - dt_ms, t, ecg[l], left=0.0, right=0.0)
    return out


def _unweighted_ecg_discrepancy(ecg_sim, ecg_obs, dt_ms):
    """Standard clinical ECG RMSE + PCC discrepancy across all 8 leads."""
    sh = _shift_ecg(ecg_sim, dt_ms)
    rmse_qrs = float(np.sqrt(np.mean((sh[:, :165] - ecg_obs[:, :165]) ** 2)))
    rmse_stt = float(np.sqrt(np.mean((sh[:, 130:440] - ecg_obs[:, 130:440]) ** 2)))
    pcc = float(np.mean(calculate_ecg_pcc(sh[:, :440], ecg_obs[:, :440])))
    return rmse_qrs + 1.2 * rmse_stt + 0.15 * (1.0 - pcc)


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

    ecg_obs = _detrend_pr_tp(np.asarray(ecg_observed, dtype=np.float64))

    ms_dict = get_shared_ms_dictionary(100, 450, n_samples)
    geom = EikonalGeometry_withScar(mesh_dict)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_m = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=n_samples)
    ecg_m = PseudoEcgTetFromVM(
        geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=mv_scale
    )
    sim = SimulateECG(ecg_m, ep_m)

    def eval_sim(mask, cv, amx, amn, gtm, bzr, dt_ms, gain):
        geom.set_scar_mask(mask)
        ep_d = {
            "cv_scale": float(np.clip(cv, 0.76, 1.24)),
            "apd_max": float(np.clip(amx, 280.0, 390.0)),
            "apd_min": float(np.clip(amn, 155.0, 235.0)),
            "g_tm": float(np.clip(gtm, -0.30, 0.65)),
            "apd_bz_ratio": float(np.clip(bzr, 0.52, 1.45)),
            "elec_dz_cm": 0.0,
            "global_gain": float(np.clip(gain, 0.85, 1.15)),
        }
        _, _, _, ecg_s = sim.simulate_particle(resolve_forward_params(ep_d))
        return _unweighted_ecg_discrepancy(ecg_s, ecg_obs, dt_ms), ecg_s, ep_d

    # Stage 1: Healthy baseline EP + timing shift optimization via Powell
    zero_mask = np.zeros(n_nodes, dtype=np.int32)
    # Coarse shift scan [-12, 12] ms
    best_dt0, best_h0 = 0.0, 1e18
    for dt_try in (-10.0, -5.0, 0.0, 5.0, 10.0):
        val, _, _ = eval_sim(zero_mask, 1.0, 330.7, 189.4, 0.25, 1.30, dt_try, 1.0)
        if val < best_h0:
            best_h0, best_dt0 = val, dt_try

    def obj_healthy(x):
        val, _, _ = eval_sim(zero_mask, x[0], x[1], x[2], x[3], 1.30, x[4], x[5])
        return val + 0.02 * ((x[5] - 1.0) ** 2)

    res0 = minimize(
        obj_healthy,
        x0=np.array([1.0, 330.7, 189.4, 0.25, best_dt0, 1.0]),
        method="Powell",
        bounds=[(0.78, 1.22), (285.0, 385.0), (160.0, 230.0), (-0.25, 0.60), (-15.0, 15.0), (0.88, 1.12)],
        options={"maxiter": 2, "maxfev": 65, "ftol": 1e-3},
    )
    h_x = res0.x
    healthy_loss, healthy_ecg, _ = eval_sim(zero_mask, h_x[0], h_x[1], h_x[2], h_x[3], 1.30, h_x[4], h_x[5])

    # Stage 2: Exhaustive 17-AHA single-lobe search x {transmural, subendo} x {chronic 1.30, acute 0.62}
    aha_centers = {}
    for seg in range(1, 18):
        sel = (aha == seg) & lv
        if np.any(sel):
            aha_centers[seg] = xyz[sel].mean(axis=0)

    best_seed = (healthy_loss, None, None, None, None)
    for seg, c_xyz in aha_centers.items():
        d = np.linalg.norm(xyz - c_xyz[None, :], axis=1)
        for sub in (False, True):
            s = lv & (d < 2.2) & ((tm > 0.45) if sub else True)
            mask_c = build_border_zone_halo(xyz, tv, s, bz_radius_cm=bz_r)
            for bzr in (1.30, 0.62):
                val, _, _ = eval_sim(mask_c, h_x[0], h_x[1], h_x[2], h_x[3], bzr, h_x[4], h_x[5])
                if val < best_seed[0]:
                    best_seed = (val, c_xyz.copy(), sub, bzr, mask_c)

    best_loss = healthy_loss
    best_mask = zero_mask
    best_ep = {
        "cv_scale": float(h_x[0]),
        "apd_max": float(h_x[1]),
        "apd_min": float(h_x[2]),
        "g_tm": float(h_x[3]),
        "apd_bz_ratio": 1.30,
        "dt_shift_ms": float(h_x[4]),
        "elec_dz_cm": 0.0,
        "global_gain": float(h_x[5]),
    }
    best_ecg = healthy_ecg

    # Stage 3: Continuous Nelder-Mead refinement of best single-lobe parametric scar + EP parameters
    if best_seed[1] is not None and best_seed[0] < healthy_loss - 0.015:
        c0, sub0, bzr0 = best_seed[1], best_seed[2], best_seed[3]

        def build_param_mask(cx, cy, cz, rad, decay_v):
            c = np.array([cx, cy, cz], dtype=np.float64)
            dist = np.linalg.norm(xyz - c[None, :], axis=1)
            fld = np.exp(-0.5 * (dist / max(0.8, rad)) ** 2)
            th = 0.50 + max(0.0, decay_v) * (1.0 - tm)
            s = lv & (fld > th) & ((tm > 0.45) if sub0 else True)
            return build_border_zone_halo(xyz, tv, s, bz_radius_cm=bz_r)

        def obj_mi(z):
            m = build_param_mask(z[0], z[1], z[2], z[3], z[4])
            val, _, _ = eval_sim(m, z[5], z[6], z[7], z[8], z[9], z[10], z[11])
            return val + 0.02 * ((z[11] - 1.0) ** 2)

        z0 = np.array([c0[0], c0[1], c0[2], 2.2, 0.25 if sub0 else 0.14, h_x[0], h_x[1], h_x[2], h_x[3], bzr0, h_x[4], h_x[5]])
        res1 = minimize(obj_mi, x0=z0, method="Nelder-Mead", options={"maxfev": 140, "xatol": 0.08, "fatol": 1e-3})
        zf = res1.x
        m_f = build_param_mask(zf[0], zf[1], zf[2], zf[3], zf[4])
        val_f, ecg_f, ep_f = eval_sim(m_f, zf[5], zf[6], zf[7], zf[8], zf[9], zf[10], zf[11])
        if val_f + 0.025 < best_loss and np.sum(m_f == 1) > 0:
            best_loss = val_f
            best_mask = m_f
            best_ecg = ecg_f
            best_ep = {
                "cv_scale": float(ep_f["cv_scale"]),
                "apd_max": float(ep_f["apd_max"]),
                "apd_min": float(ep_f["apd_min"]),
                "g_tm": float(ep_f["g_tm"]),
                "apd_bz_ratio": float(ep_f["apd_bz_ratio"]),
                "dt_shift_ms": float(np.clip(zf[10], -16.0, 16.0)),
                "elec_dz_cm": 0.0,
                "global_gain": float(ep_f["global_gain"]),
            }

    return {
        "node_labels": best_mask.astype(np.int32),
        "ep_params": best_ep,
        "ecg_reconstructed": np.asarray(best_ecg, dtype=np.float64),
        "suspect_lead_weights": np.ones(8, dtype=np.float64),
    }
EOF
echo "Control 4 (strong_competent_baseline) installed."
