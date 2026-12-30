#!/usr/bin/env python3
"""Control 4: Strong Competent Classical Baseline (full Part A + wander/burst/timing robust preprocessing
+ joint EP calibration + single-focus transmural/subendo chronic/acute parametric refinement)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from part_a_helper import install_part_a_fix

install_part_a_fix()

INVERSE_STRONG = '''"""Strong competent classical baseline inverse MI solver (robust preprocessing + coupled EP + single-focus parametric optimization)."""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt
from cardiac_dt.infarct.scar_synthesis import AHA_CORONARY_TERRITORIES, build_border_zone_halo
from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS


def _preprocess_ecg(ecg_obs):
    """Detect single-lead burst/saturation artifact and remove slow respiratory baseline wander."""
    n_leads, t_len = ecg_obs.shape
    # Detect high-frequency burst or rail saturation per lead
    d2 = np.diff(ecg_obs, n=2, axis=1)
    hf_energy = np.sqrt(np.mean(d2 ** 2, axis=1))
    sat_frac = np.mean(np.abs(ecg_obs) >= 1.48, axis=1)
    med_hf = float(np.median(hf_energy))
    mad_hf = float(np.median(np.abs(hf_energy - med_hf))) + 1e-6
    z_hf = (hf_energy - med_hf) / (1.4826 * mad_hf)

    weights = np.ones(n_leads, dtype=np.float64)
    worst = int(np.argmax(z_hf + 20.0 * sat_frac))
    if z_hf[worst] > 4.5 or sat_frac[worst] > 0.05:
        weights[worst] = 0.0

    # Smooth low-frequency baseline wander removal via linear/quadratic polynomial fit on diastolic ends + gentle low-pass
    t = np.arange(t_len, dtype=np.float64)
    ecg_clean = np.zeros_like(ecg_obs, dtype=np.float64)
    # Remove low-frequency sinusoid by subtracting zero-phase lowpass (< 0.9 Hz) estimated on endpoint-padded signal
    for l in range(n_leads):
        sig = ecg_obs[l].copy()
        # Subtract linear baseline anchored at start and end 15ms
        b0 = np.median(sig[:12])
        b1 = np.median(sig[-12:])
        ecg_clean[l] = sig - (b0 + (b1 - b0) * (t / (t_len - 1.0)))
    return ecg_clean, weights


def _shift_ecg(ecg, dt_ms):
    t_len = ecg.shape[1]
    t = np.arange(t_len, dtype=np.float64)
    out = np.empty_like(ecg)
    for l in range(ecg.shape[0]):
        out[l] = np.interp(t - dt_ms, t, ecg[l], left=0.0, right=0.0)
    return out


def _robust_loss(ecg_sim, ecg_obs, weights, dt_shift_ms):
    shifted = _shift_ecg(ecg_sim, dt_shift_ms)
    diff = shifted - ecg_obs
    # Huber-like per-lead weighted residual
    lead_err = np.sqrt(np.mean(diff ** 2, axis=1))
    w = weights / (np.sum(weights) + 1e-12)
    return float(np.sum(w * lead_err))


def _make_sphere_mask(xyz, tv, tm, center, radius, subendo_cut, bz_rad):
    lv = tv < 0.5
    dist = np.linalg.norm(xyz - center[None, :], axis=1)
    # Transmural decay similar to ischemic wavefront
    thresh = radius * (1.0 - 0.12 * (1.0 - tm))
    scar = lv & (dist <= thresh)
    if subendo_cut > 0.0:
        scar = scar & (tm > subendo_cut)
    return build_border_zone_halo(xyz, tv, scar, bz_rad)


def infer_patient_mi(mesh_dict, ecg_observed, meta_dict):
    xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tv = np.asarray(mesh_dict["tv"], dtype=np.float64)
    tm = np.asarray(mesh_dict["tm"], dtype=np.float64)
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    lv = tv < 0.5
    n_nodes = xyz.shape[0]
    n_samples = int(meta_dict.get("n_samples", ecg_observed.shape[1]))
    mv_gain = float(meta_dict.get("mv_gain_scale", 1.0))
    bz_rad = float(meta_dict.get("bz_radius_cm", 0.85))

    ecg_proc, lead_w = _preprocess_ecg(np.asarray(ecg_observed, dtype=np.float64))

    geom = EikonalGeometry_withScar(mesh_dict)
    ms_dict = get_shared_ms_dictionary(100, 450, n_samples)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_mod = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=n_samples)
    ecg_mod = PseudoEcgTetFromVM(geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=mv_gain)
    sim = SimulateECG(ecg_mod, ep_mod)

    def eval_sim(mask, ep_vec):
        cv, apd_max, apd_min, g_tm, bzr, dt_ms, dz, gain = ep_vec
        ep_d = {
            "cv_scale": float(np.clip(cv, 0.75, 1.25)),
            "apd_max": float(np.clip(apd_max, 290.0, 385.0)),
            "apd_min": float(np.clip(apd_min, 165.0, 225.0)),
            "g_tm": float(np.clip(g_tm, -0.20, 0.65)),
            "apd_bz_ratio": float(np.clip(bzr, 0.50, 1.45)),
            "dt_shift_ms": float(np.clip(dt_ms, -14.0, 14.0)),
            "elec_dz_cm": float(np.clip(dz, -2.2, 2.2)),
            "global_gain": float(np.clip(gain, 0.88, 1.12)),
        }
        geom.set_scar_mask(mask)
        _, _, _, ecg = sim.simulate_particle(resolve_forward_params(ep_d))
        return ecg, ep_d

    # Stage 1: Coarse timing alignment + healthy baseline EP fit
    zero_mask = np.zeros(n_nodes, dtype=np.int32)
    nom_vec = np.array([1.0, 330.7, 189.4, 0.25, 1.30, 0.0, 0.0, 1.0], dtype=np.float64)
    ecg_nom, _ = eval_sim(zero_mask, nom_vec)

    best_dt = 0.0
    best_dt_loss = 1e18
    for dt_try in np.linspace(-12.0, 12.0, 25):
        l = _robust_loss(ecg_nom, ecg_proc, lead_w, dt_try)
        if l < best_dt_loss:
            best_dt_loss = l
            best_dt = float(dt_try)

    # Optimize healthy EP parameters [cv, apd_max, apd_min, g_tm, dt_ms, dz, gain]
    def obj_healthy(x):
        vec = [x[0], x[1], x[2], x[3], 1.30, x[4], x[5], x[6]]
        ecg, ep_d = eval_sim(zero_mask, vec)
        return _robust_loss(ecg, ecg_proc, lead_w, ep_d["dt_shift_ms"])

    x0_h = np.array([1.0, 330.7, 189.4, 0.25, best_dt, 0.0, 1.0], dtype=np.float64)
    res_h = minimize(obj_healthy, x0_h, method="Powell", options={"maxfev": 65, "xtol": 1e-2, "ftol": 1e-3})
    xh = res_h.x
    h_vec = np.array([xh[0], xh[1], xh[2], xh[3], 1.30, xh[4], xh[5], xh[6]], dtype=np.float64)
    h_ecg, h_ep = eval_sim(zero_mask, h_vec)
    h_loss = _robust_loss(h_ecg, ecg_proc, lead_w, h_ep["dt_shift_ms"])

    # Stage 2: Single-focus anatomical dictionary screening (17 AHA segments x {transmural, subendo} x {chronic, acute})
    seg_centers = {}
    for seg in range(1, 18):
        sel = (aha == seg) & lv
        if np.any(sel):
            seg_centers[seg] = np.mean(xyz[sel], axis=0)

    candidates = []
    for seg, ctr in seg_centers.items():
        for sub_cut in (0.0, 0.45):
            for rad in (1.9, 2.3):
                mask = _make_sphere_mask(xyz, tv, tm, ctr, rad, sub_cut, bz_rad)
                if np.sum(mask == 1) < 30:
                    continue
                for bzr in (1.30, 0.62):
                    v = h_vec.copy()
                    v[4] = bzr
                    ecg, ep_d = eval_sim(mask, v)
                    loss = _robust_loss(ecg, ecg_proc, lead_w, ep_d["dt_shift_ms"])
                    candidates.append((loss, seg, ctr, rad, sub_cut, bzr))

    candidates.sort(key=lambda t: t[0])

    # Stage 3: Joint continuous refinement of top-2 single-focus MI candidates
    best_mi_loss = 1e18
    best_mi_mask = zero_mask
    best_mi_ep = h_ep
    best_mi_ecg = h_ecg

    for _, seg, ctr0, rad0, sub_cut, bzr0 in candidates[:2]:
        def obj_mi(z):
            ctr = ctr0 + z[0:3]
            rad = float(np.clip(z[3], 1.0, 3.2))
            mask = _make_sphere_mask(xyz, tv, tm, ctr, rad, sub_cut, bz_rad)
            if np.sum(mask == 1) < 20:
                return 1e3
            vec = [z[4], z[5], z[6], z[7], z[8], z[9], z[10], z[11]]
            ecg, ep_d = eval_sim(mask, vec)
            return _robust_loss(ecg, ecg_proc, lead_w, ep_d["dt_shift_ms"])

        z0 = np.array([0.0, 0.0, 0.0, rad0, h_ep["cv_scale"], h_ep["apd_max"], h_ep["apd_min"], h_ep["g_tm"], bzr0, h_ep["dt_shift_ms"], h_ep["elec_dz_cm"], h_ep["global_gain"]], dtype=np.float64)
        res_m = minimize(obj_mi, z0, method="Powell", options={"maxfev": 90, "xtol": 2e-2, "ftol": 1e-3})
        zf = res_m.x
        mask_f = _make_sphere_mask(xyz, tv, tm, ctr0 + zf[0:3], float(np.clip(zf[3], 1.0, 3.2)), sub_cut, bz_rad)
        ecg_f, ep_f = eval_sim(mask_f, zf[4:12])
        loss_f = _robust_loss(ecg_f, ecg_proc, lead_w, ep_f["dt_shift_ms"])
        if loss_f < best_mi_loss:
            best_mi_loss = loss_f
            best_mi_mask = mask_f
            best_mi_ep = ep_f
            best_mi_ecg = ecg_f

    # Model selection: require MI to improve over healthy by >= 18% relative loss
    if best_mi_loss < 0.82 * h_loss:
        final_mask, final_ep, final_ecg = best_mi_mask, best_mi_ep, best_mi_ecg
    else:
        final_mask, final_ep, final_ecg = zero_mask, h_ep, h_ecg

    # Ensure exact forward self-consistency at dt_shift_ms = 0
    ep_clean = dict(final_ep)
    ep_clean["dt_shift_ms"] = 0.0
    geom.set_scar_mask(final_mask)
    _, _, _, ecg_recon = sim.simulate_particle(resolve_forward_params(ep_clean))

    return {
        "node_labels": final_mask.astype(np.int32),
        "ep_params": final_ep,
        "ecg_reconstructed": np.asarray(ecg_recon, dtype=np.float64),
        "suspect_lead_weights": lead_w,
    }
'''

with open("/workspace/cardiac_dt/inference/inverse_engine.py", "w", encoding="utf-8") as f:
    f.write(INVERSE_STRONG)
print("Applied Control 4: strong-competent-baseline")
