#!/usr/bin/env bash
set -euo pipefail
# Control 5: Ultra-Strong Robust Multi-Start Classical BME Baseline (top frontier-agent heuristic caliber).
# - Fully repairs Part A forward engine (exact machine-precision parity + 2 ms execution)
# - Symmetric PR/TP linear baseline detrending + ST-T roughness-based bad-lead gating (robust Huber loss!)
# - Joint Powell calibration of baseline EP + timing shift + precordial elec_dz_cm
# - Exhaustive 17-AHA x {transmural, subendo} x {chronic, acute} x {dz in -1.5, 0, +1.5} seeding
# - Multi-start (top-2 seeds) Powell/Nelder-Mead derivative-free optimization (maxfev=260)
#   over single-lobe parametric ellipsoid + transmurality + EP + elec_dz + dt_shift!
# Structural limitation vs differentiable physiology- & anatomy-aware multi-foci PDE inverse solver:
#   * Derivative-free black-box search in 13D coupled geometry+EP space struggles with irregular
#     harmonic boundaries, bifocal opposite-wall dipole cancellation, and tight EP-scar identifiability.

bash /sol/solve.sh >/dev/null

cat <<'EOF' > /workspace/cardiac_dt/inference/inverse_engine.py
"""Ultra-strong robust multi-start classical BME baseline (Huber + roughness lead gating + elec_dz + Nelder-Mead)."""

import numpy as np
from scipy.optimize import minimize

from cardiac_dt.infarct.scar_synthesis import build_border_zone_halo
from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params


def _detrend(ecg):
    t = np.linspace(0.0, 1.0, ecg.shape[1])
    y0 = np.mean(ecg[:, :4], axis=1, keepdims=True)
    y1 = np.mean(ecg[:, -20:], axis=1, keepdims=True)
    return ecg - (y0 * (1.0 - t[None, :]) + y1 * t[None, :])


def _lead_quality(ecg):
    stt = ecg[:, 150:420]
    d2 = np.diff(stt, n=2, axis=1)
    r = np.sqrt(np.mean(d2 ** 2, axis=1)) + 1e-8
    rat = r / float(np.median(r))
    w = np.where(rat <= 2.3, 1.0, 1.0 / ((rat / 2.3) ** 4))
    return w / (np.mean(w) + 1e-8)


def _shift_ecg(ecg, dt_ms):
    if abs(dt_ms) < 1e-4:
        return ecg
    t = np.arange(ecg.shape[1], dtype=np.float64)
    out = np.empty_like(ecg)
    for l in range(8):
        out[l] = np.interp(t - dt_ms, t, ecg[l], left=0.0, right=0.0)
    return out


def _huber_loss(ecg_sim, ecg_obs_det, lw, dt_ms, beta=0.035):
    sh = _detrend(_shift_ecg(ecg_sim, dt_ms))
    diff = np.abs(sh - ecg_obs_det)
    hub = np.where(diff < beta, 0.5 * (diff ** 2) / beta, diff - 0.5 * beta)
    l_qrs = float(np.mean(np.mean(hub[:, :165], axis=1) * lw))
    l_st = float(np.mean(np.mean(hub[:, 110:250], axis=1) * lw))
    l_tw = float(np.mean(np.mean(hub[:, 210:455], axis=1) * lw))
    return 1.2 * l_qrs + 1.0 * l_st + 1.5 * l_tw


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

    ecg_raw = np.asarray(ecg_observed, dtype=np.float64)
    lw = _lead_quality(ecg_raw)
    ecg_obs_det = _detrend(ecg_raw)

    ms_dict = get_shared_ms_dictionary(100, 450, n_samples)
    geom = EikonalGeometry_withScar(mesh_dict)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_m = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=n_samples)
    ecg_m = PseudoEcgTetFromVM(
        geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=mv_scale
    )
    sim = SimulateECG(ecg_m, ep_m)

    def eval_sim(mask, cv, amx, amn, gtm, bzr, dt_ms, dz_cm, gain):
        geom.set_scar_mask(mask)
        ep_d = {
            "cv_scale": float(np.clip(cv, 0.76, 1.24)),
            "apd_max": float(np.clip(amx, 280.0, 390.0)),
            "apd_min": float(np.clip(amn, 155.0, 235.0)),
            "g_tm": float(np.clip(gtm, -0.30, 0.65)),
            "apd_bz_ratio": float(np.clip(bzr, 0.52, 1.45)),
            "elec_dz_cm": float(np.clip(dz_cm, -2.4, 2.4)),
            "global_gain": float(np.clip(gain, 0.85, 1.15)),
        }
        _, _, _, ecg_s = sim.simulate_particle(resolve_forward_params(ep_d))
        loss = _huber_loss(ecg_s, ecg_obs_det, lw, dt_ms)
        return loss, ecg_s, ep_d

    zero_mask = np.zeros(n_nodes, dtype=np.int32)
    best_dt0, best_h0 = 0.0, 1e18
    for dt_try in (-10.0, -5.0, 0.0, 5.0, 10.0):
        val, _, _ = eval_sim(zero_mask, 1.0, 330.7, 189.4, 0.25, 1.30, dt_try, 0.0, 1.0)
        if val < best_h0:
            best_h0, best_dt0 = val, dt_try

    def obj_h(x):
        val, _, _ = eval_sim(zero_mask, x[0], x[1], x[2], x[3], 1.30, x[4], x[5], x[6])
        return val + 0.002 * (x[5] ** 2) + 0.025 * ((x[6] - 1.0) ** 2)

    res0 = minimize(
        obj_h,
        x0=np.array([1.0, 330.7, 189.4, 0.25, best_dt0, 0.0, 1.0]),
        method="Powell",
        bounds=[(0.78, 1.22), (285.0, 385.0), (160.0, 230.0), (-0.25, 0.60), (-15.0, 15.0), (-2.2, 2.2), (0.88, 1.12)],
        options={"maxiter": 2, "maxfev": 80, "ftol": 1e-4},
    )
    hx = res0.x
    h_loss, h_ecg, h_ep = eval_sim(zero_mask, hx[0], hx[1], hx[2], hx[3], 1.30, hx[4], hx[5], hx[6])
    h_score = h_loss + 0.002 * (hx[5] ** 2)

    aha_centers = {}
    for seg in range(1, 18):
        sel = (aha == seg) & lv
        if np.any(sel):
            aha_centers[seg] = xyz[sel].mean(axis=0)

    # Coarse 17-AHA x {transmural, subendo} x {chronic, acute} x {dz in 0, +1.5, -1.5}
    seeds = []
    for seg, c_xyz in aha_centers.items():
        d = np.linalg.norm(xyz - c_xyz[None, :], axis=1)
        for sub in (False, True):
            s = lv & (d < 2.2) & ((tm > 0.45) if sub else True)
            mask_c = build_border_zone_halo(xyz, tv, s, bz_radius_cm=bz_r)
            for bzr in (1.30, 0.62):
                for dz_try in (0.0, 1.5, -1.5):
                    val, _, _ = eval_sim(mask_c, hx[0], hx[1], hx[2], hx[3], bzr, hx[4], dz_try, 1.0)
                    seeds.append((val + 0.002 * (dz_try ** 2), seg, c_xyz.copy(), sub, bzr, dz_try))
    seeds.sort(key=lambda t: t[0])

    # Multi-start top-2 distinct seeds via Nelder-Mead
    best_score = h_score
    best_mask = zero_mask
    best_ecg = h_ecg
    best_ep = dict(h_ep)
    best_ep["dt_shift_ms"] = float(hx[4])

    picked = []
    for item in seeds:
        if any(item[1] == p[1] and item[3] == p[3] for p in picked):
            continue
        picked.append(item)
        if len(picked) >= 2:
            break

    for _, _, c0, sub0, bzr0, dz0 in picked:
        def build_m(cx, cy, cz, rad, dec):
            c = np.array([cx, cy, cz], dtype=np.float64)
            dist = np.linalg.norm(xyz - c[None, :], axis=1)
            fld = np.exp(-0.5 * (dist / max(0.8, rad)) ** 2)
            th = 0.50 + max(0.0, dec) * (1.0 - tm)
            s = lv & (fld > th) & ((tm > 0.45) if sub0 else True)
            return build_border_zone_halo(xyz, tv, s, bz_radius_cm=bz_r)

        def obj_mi(z):
            m = build_m(z[0], z[1], z[2], z[3], z[4])
            val, _, _ = eval_sim(m, z[5], z[6], z[7], z[8], z[9], z[10], z[11], z[12])
            return val + 0.002 * (z[11] ** 2) + 0.025 * ((z[12] - 1.0) ** 2)

        z0 = np.array([c0[0], c0[1], c0[2], 2.2, 0.25 if sub0 else 0.14, hx[0], hx[1], hx[2], hx[3], bzr0, hx[4], dz0, 1.0])
        res = minimize(obj_mi, x0=z0, method="Nelder-Mead", options={"maxfev": 220, "xatol": 0.06, "fatol": 5e-4})
        zf = res.x
        m_f = build_m(zf[0], zf[1], zf[2], zf[3], zf[4])
        val_f, ecg_f, ep_f = eval_sim(m_f, zf[5], zf[6], zf[7], zf[8], zf[9], zf[10], zf[11], zf[12])
        sc = val_f + (0.011 if np.any(m_f == 1) else 0.0) + 0.002 * (ep_f["elec_dz_cm"] ** 2)
        if sc < best_score and np.sum(m_f == 1) > 0:
            best_score = sc
            best_mask = m_f
            best_ecg = ecg_f
            best_ep = dict(ep_f)
            best_ep["dt_shift_ms"] = float(np.clip(zf[10], -16.0, 16.0))

    return {
        "node_labels": best_mask.astype(np.int32),
        "ep_params": best_ep,
        "ecg_reconstructed": np.asarray(best_ecg, dtype=np.float64),
        "suspect_lead_weights": np.asarray(lw, dtype=np.float64),
    }
EOF
echo "Control 5 (ultra-strong robust multi-start classical baseline) installed."
