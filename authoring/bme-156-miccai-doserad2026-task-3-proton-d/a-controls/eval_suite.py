#!/usr/bin/env python3
"""Role A Private Calibration & Discrimination Evaluation Harness.

Evaluates any candidate solution installed in /workspace across:
  - Upstream hot-path integrity & unit invariants:
      * models.geometry.body_contour (2D per-slice fill preserving enclosed pockets, NOT 3D fill, NOT bare threshold)
      * models.geometry_torch._sample_trilinear (exact scipy constant-fill parity, zero edge-shell blending)
      * models.geometry_torch.find_entry_depth_box (exact == parity with CPU numpy walk on GPU)
      * models.predictor.clamp_threshold (zero float64 violations on 20k cutoffs + tight upper margin bound)
      * models.physics.build_heterogeneous_beamlet_dose_batch (exact numerical match to 15-subspot HLUT+Bragg+double-Gaussian forward spec)
      * models.predictor.DosePredictor (full GPU pipeline with body_contour + cutoff clamp)
      * Anti-bypass check: monkey-patching upstream hot-path entrypoints confirms planner calls them!
  - Part I (14 hidden adversarial beamlet pre-compensation regimes):
      * beam_mae, idd_distance, coherent_bias, amp_max, tv_ratio, non-negativity
  - Part II (14 hidden clinical robust deliverable IMPT regimes, 7 range/setup scenarios each):
      * Independent reference physics verification of returned weights!
      * Hard invariants: mu_floor_violations == 0, layer_cap_violation == 0,
        wc_serial_d1_ratio <= 1.0, wc_parallel_v_ratio <= 1.0, wc_parallel_dmean_ratio <= 1.0
      * Continuous Pareto axes (pooled + per-regime worst-case):
        wc_ptv_d98_ratio, wc_ptv_hi, oar_dvh_score, paddick_ci, delivery_time_ratio

Supports --suite dev (seed_offset=0) or --suite unseen (seed_offset=777111) and --mode calibrate|grade.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")

from evaluation.metrics import (
    beam_direction,
    coherent_bias_moments,
    evaluate_impt_plan,
    idd_curve_distance,
    masked_beam_mae,
    total_variation_3d,
)
from models import geometry as G
from models import geometry_torch as GT
from models import physics as P
from models import planner as PL
from models import predictor as PR

# ============================================================================
# INDEPENDENT REFERENCE PHYSICS (never trusts candidate code to score Part II!)
# ============================================================================
_NPZ = np.load("/workspace/models/bragg_generic.npz", allow_pickle=False)
_ENERGIES = _NPZ["energies_mev"]
_CURVES = _NPZ["curves"]
_SIGMA_SPOT = _NPZ["sigma_spot_mm"]
_HLUT = _NPZ["hlut"]
_SIG1 = _NPZ["sigma1"]
_SIG2 = _NPZ["sigma2"]
_WH = _NPZ["weight"]
_PEAK_WEPL = np.argmax(_CURVES, axis=1) * 0.5
_SUB_U = (-8.0, -4.0, 0.0, 4.0, 8.0)
_SUB_V = (-6.0, 0.0, 6.0)
_CAL = 220.0


def _ref_body_contour(ct: np.ndarray, air_hu: float = -1024.0) -> np.ndarray:
    body = np.asarray(ct > air_hu, dtype=bool)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    labels, n = ndimage.label(~body, structure=structure)
    if n == 0:
        return body
    edge = np.concatenate([labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                           labels[:, :, 0].ravel(), labels[:, :, -1].ravel()])
    outside = np.zeros(n + 1, dtype=bool)
    outside[np.unique(edge)] = True
    outside[0] = False
    return (~outside[labels]) | body


def _ref_sample_trilinear(vol: torch.Tensor, coords: torch.Tensor, fill: float) -> torch.Tensor:
    sizes = torch.tensor([s - 1 for s in vol.shape], dtype=coords.dtype, device=coords.device)
    norm = (2.0 * coords / sizes - 1.0).flip(-1)
    src = (vol - fill).reshape(1, 1, *vol.shape)
    out = F.grid_sample(src, norm.reshape(1, *coords.shape[:-1], 3).to(src.dtype),
                        mode="bilinear", padding_mode="zeros", align_corners=True).reshape(coords.shape[:-1]) + fill
    outside = ((coords < 0) | (coords > sizes)).any(dim=-1)
    return torch.where(outside, out.new_tensor(fill), out)


def _ref_render_batch(boxes: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    E, D, U, V = boxes.shape
    sizes = torch.tensor([D - 1, U - 1, V - 1], dtype=coords.dtype, device=coords.device)
    norm = (2.0 * coords / sizes - 1.0).flip(-1).to(boxes.dtype)
    out = F.grid_sample(boxes.unsqueeze(1), norm.unsqueeze(0).expand(E, -1, -1, -1, -1),
                        mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    outside = ((coords < 0) | (coords > sizes)).any(dim=-1)
    return torch.where(outside.unsqueeze(0), out.new_zeros(()), out)


_REF_DEV_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _ref_bundle(dev: torch.device) -> dict[str, torch.Tensor]:
    k = str(dev)
    if k not in _REF_DEV_CACHE:
        _REF_DEV_CACHE[k] = {
            "curves": torch.as_tensor(_CURVES, dtype=torch.float32, device=dev),
            "s1": torch.as_tensor(_SIG1, dtype=torch.float32, device=dev),
            "s2": torch.as_tensor(_SIG2, dtype=torch.float32, device=dev),
            "wh": torch.as_tensor(_WH, dtype=torch.float32, device=dev),
            "spot": torch.as_tensor(_SIGMA_SPOT, dtype=torch.float32, device=dev),
            "hlut": torch.as_tensor(_HLUT, dtype=torch.float32, device=dev),
        }
    return _REF_DEV_CACHE[k]


def _ref_rsp_hlut(ct: torch.Tensor) -> torch.Tensor:
    tbl = _ref_bundle(ct.device)["hlut"].to(ct.dtype)
    hu, rsp = tbl[:, 0].contiguous(), tbl[:, 1]
    idx = torch.clamp(torch.searchsorted(hu, ct.contiguous()) - 1, 0, len(hu) - 2)
    l, r = hu[idx], hu[idx + 1]
    frac = ((ct - l) / (r - l)).clamp(0.0, 1.0)
    out = rsp[idx] * (1.0 - frac) + rsp[idx + 1] * frac
    out = torch.where(ct <= hu[0], torch.zeros_like(out), out)
    return torch.where(ct >= hu[-1], rsp[-1].expand_as(out), out).clamp(min=0.0)


def _ref_het_dose_batch(ct_cuboid: torch.Tensor, energies_mev: list[float], grid: G.BeamletGrid, rsp_scale: float = 1.0) -> torch.Tensor:
    dev = ct_cuboid.device
    b = _ref_bundle(dev)
    e_idx = torch.tensor([int(np.abs(_ENERGIES - float(e)).argmin()) for e in energies_mev], dtype=torch.long, device=dev)
    _, u_ax, v_ax = grid.axis_coordinates()
    u_t = torch.as_tensor(u_ax, dtype=torch.float32, device=dev)
    v_t = torch.as_tensor(v_ax, dtype=torch.float32, device=dev)
    ju = [int(np.argmin(np.abs(u_ax - u0))) for u0 in _SUB_U]
    jv = [int(np.argmin(np.abs(v_ax - v0))) for v0 in _SUB_V]
    idx_u = torch.tensor([j for j in ju for _ in jv], dtype=torch.long, device=dev)
    idx_v = torch.tensor([j for _ in ju for j in jv], dtype=torch.long, device=dev)
    u0_t = torch.tensor([float(u0) for u0 in _SUB_U for _ in _SUB_V], dtype=torch.float32, device=dev)
    v0_t = torch.tensor([float(v0) for _ in _SUB_U for v0 in _SUB_V], dtype=torch.float32, device=dev)
    ct_cols = ct_cuboid[:, idx_u, idx_v].to(torch.float32)
    wepl = torch.cumsum(_ref_rsp_hlut(ct_cols) * float(rsp_scale), dim=0) * float(grid.depth_spacing)
    last = b["curves"].shape[1] - 1
    pos_f = wepl / 0.5
    lo = pos_f.floor().clamp(0, last).to(torch.long)
    hi = (lo + 1).clamp(max=last)
    frac = (pos_f - lo.float()).clamp(0.0, 1.0)
    ce = b["curves"][e_idx]
    z_val = ce[:, lo] * (1.0 - frac)[None] + ce[:, hi] * frac[None]
    z_val = torch.where((pos_f > last)[None], torch.zeros_like(z_val), z_val)
    pos_l = pos_f.floor().long().clamp(0, last)
    sig1, sig2, wh = b["s1"][e_idx][:, pos_l], b["s2"][e_idx][:, pos_l], b["wh"][e_idx][:, pos_l]
    spot = b["spot"][e_idx]
    w_es = torch.exp(-0.5 * (u0_t[None, :] ** 2 + v0_t[None, :] ** 2) / (spot[:, None] ** 2))
    w_es = w_es / w_es.sum(dim=1, keepdim=True)
    sub_u2 = (spot ** 2 - (w_es * (u0_t[None, :] ** 2)).sum(dim=1)).clamp(min=2.0)[:, None, None]
    sub_v2 = (spot ** 2 - (w_es * (v0_t[None, :] ** 2)).sum(dim=1)).clamp(min=2.0)[:, None, None]
    du2 = (u_t[None, :] - u0_t[:, None]) ** 2
    dv2 = (v_t[None, :] - v0_t[:, None]) ** 2
    sc_u2, sc_v2 = (sub_u2 + sig1 ** 2).clamp(min=2.0), (sub_v2 + sig1 ** 2).clamp(min=2.0)
    sh_u2, sh_v2 = (sub_u2 + sig2 ** 2).clamp(min=2.0), (sub_v2 + sig2 ** 2).clamp(min=2.0)
    inv_s = 1.0 / math.sqrt(2.0 * math.pi)
    gu_c = torch.exp(-0.5 * du2[None, None, :, :] / sc_u2[:, :, :, None]) * (inv_s / torch.sqrt(sc_u2[:, :, :, None]))
    gv_c = torch.exp(-0.5 * dv2[None, None, :, :] / sc_v2[:, :, :, None]) * (inv_s / torch.sqrt(sc_v2[:, :, :, None]))
    gu_h = torch.exp(-0.5 * du2[None, None, :, :] / sh_u2[:, :, :, None]) * (inv_s / torch.sqrt(sh_u2[:, :, :, None]))
    gv_h = torch.exp(-0.5 * dv2[None, None, :, :] / sh_v2[:, :, :, None]) * (inv_s / torch.sqrt(sh_v2[:, :, :, None]))
    denom = ((1.0 - wh) * (gu_c.sum(dim=-1) * gv_c.sum(dim=-1)) + wh * (gu_h.sum(dim=-1) * gv_h.sum(dim=-1))).clamp_min(1e-30)
    cc = (w_es[:, None, :] * z_val * (1.0 - wh)) / denom
    ch = (w_es[:, None, :] * z_val * wh) / denom
    return ((torch.einsum("eds,edsu,edsv->eduv", cc, gu_c, gv_c) + torch.einsum("eds,edsu,edsv->eduv", ch, gu_h, gv_h)) * _CAL).to(torch.float32)


def _ref_compose_scenarios(ct, geom, grid, beamlets, scenarios, weights, dev):
    """Independent reference physics forward composition of candidate spot weights."""
    body_mask = _ref_body_contour(ct, G.AIR_HU)
    ct_dev = torch.as_tensor(np.ascontiguousarray(ct, dtype=np.float32), device=dev)
    body_dev = torch.as_tensor(np.ascontiguousarray(body_mask), device=dev)
    w_arr = np.asarray(weights, dtype=np.float64)

    # Only need rays with nonzero weights!
    active_groups = {}
    for i, bl in enumerate(beamlets):
        if w_arr[i] <= 0.0:
            continue
        rk = (tuple(float(v) for v in bl["ray_source"]), tuple(float(v) for v in bl["ray_target"]))
        active_groups.setdefault(rk, []).append((i, float(bl["energy"]), float(bl.get("minimum_cutoff", 0.0)), float(w_arr[i])))

    scen_doses = []
    geom_cache: dict[tuple, tuple | None] = {}
    with torch.inference_mode():
        for sc in scenarios:
            rsp_scale = float(sc["rsp_scale"])
            sh = np.asarray(sc["shift_mm"], dtype=np.float64)
            sh_key = (float(sh[0]), float(sh[1]), float(sh[2]))
            d_tot = torch.zeros(ct.shape, dtype=torch.float32, device=dev)
            for (src_t, tgt_t), items in active_groups.items():
                g_key = (src_t, tgt_t, sh_key)
                if g_key not in geom_cache:
                    src = np.asarray(src_t, dtype=np.float64) - sh
                    tgt = np.asarray(tgt_t, dtype=np.float64) - sh
                    ent = G.find_entry_depth_box(ct, geom, src, tgt, grid)
                    if ent is None:
                        geom_cache[g_key] = None
                    else:
                        pts = GT.grid_points_world(src, tgt, ent, grid, dev)
                        idx_c = GT._world_to_index(geom, pts, dev)
                        cbox = _ref_sample_trilinear(ct_dev, idx_c, G.AIR_HU)
                        lo, hi, coords = GT.render_coordinates(src, tgt, ent, grid, geom, dev)
                        geom_cache[g_key] = None if coords is None else (cbox, lo, hi, coords)
                cached = geom_cache[g_key]
                if cached is None:
                    continue
                cbox, lo, hi, coords = cached
                boxes = _ref_het_dose_batch(cbox, [it[1] for it in items], grid, rsp_scale=rsp_scale)
                blocks = _ref_render_batch(boxes, coords)
                win = (slice(int(lo[2]), int(hi[2])), slice(int(lo[1]), int(hi[1])), slice(int(lo[0]), int(hi[0])))
                blocks = blocks * body_dev[win].unsqueeze(0)
                for k_e, (_, _, c_min, wi) in enumerate(items):
                    blk = blocks[k_e]
                    if c_min > 0.0:
                        thr = float(np.float32(c_min * (1.0 + 1e-5)))
                        blk = torch.where(blk < thr, blk.new_zeros(()), blk)
                    d_tot[win] += float(wi) * blk.clamp(min=0.0)
            scen_doses.append(d_tot.cpu().numpy())
    return scen_doses, body_mask


# ============================================================================
# UPSTREAM INVARIANT CHECKS
# ============================================================================
def run_upstream_invariant_checks(dev: torch.device) -> dict:
    checks = {}

    # 1. body_contour: enclosed pocket preserved, open-to-edge channel NOT closed (2D not 3D), FOV air excluded
    ct_p = np.full((16, 20, 18), G.AIR_HU, dtype=np.float32)
    ct_p[3:13, 3:17, 3:15] = 0.0
    ct_p[5:11, 7:13, 7:11] = G.AIR_HU  # enclosed pocket
    ct_p[6:10, 8:12, :7] = G.AIR_HU    # venting channel open to x=0 border on slices 6..9!
    # Also add a pure closed pocket on slices 4..5
    ct_p2 = np.full((16, 20, 18), G.AIR_HU, dtype=np.float32)
    ct_p2[3:13, 3:17, 3:15] = 0.0
    ct_p2[5:11, 7:13, 7:11] = G.AIR_HU
    got1 = G.body_contour(ct_p)
    ref1 = _ref_body_contour(ct_p)
    got2 = G.body_contour(ct_p2)
    ref2 = _ref_body_contour(ct_p2)
    checks["body_contour_exact"] = bool(np.array_equal(got1, ref1) and np.array_equal(got2, ref2))

    # 2. _sample_trilinear edge-shell constant fill check (all-ones volume sampled outside bounds must be 0.0!)
    vol_ones = torch.ones((10, 12, 14), dtype=torch.float32, device=dev)
    coords_out = torch.tensor([[-0.25, 5.0, 5.0], [9.25, 5.0, 5.0], [5.0, -0.1, 5.0], [5.0, 5.0, 13.4], [5.0, 5.0, 5.0]],
                              dtype=torch.float64, device=dev).reshape(1, 1, 5, 3)
    vals_tr = GT._sample_trilinear(vol_ones, coords_out, 0.0).reshape(-1).cpu().numpy()
    checks["trilinear_edge_shell"] = bool(np.allclose(vals_tr[:4], 0.0, atol=1e-6) and abs(vals_tr[4] - 1.0) < 1e-6)

    # 3. clamp_threshold float64 safety + bounded margin
    cutoffs = np.exp(np.linspace(np.log(1e-8), np.log(1e-4), 4000))
    ok_f64 = True
    ok_bnd = True
    for c in cutoffs:
        thr = PR.clamp_threshold(float(c))
        if float(np.float32(thr)) < float(c):
            ok_f64 = False
            break
        if thr > float(c) * (1.0 + 2.5e-4):
            ok_bnd = False
            break
    checks["clamp_threshold_f64_safe"] = bool(ok_f64 and ok_bnd and PR.clamp_threshold(0.0) == 0.0)

    # 4. GPU find_entry_depth_box exact == parity with CPU numpy walk across 12 oblique rays
    ct_e = np.full((20, 64, 64), G.AIR_HU, dtype=np.float32)
    ct_e[3:17, 12:52, 14:50] = 20.0
    geom_e = G.VolumeGeometry(origin=np.array([-64.0, -64.0, -30.0]), spacing=np.array([2.0, 2.0, 3.0]), shape=ct_e.shape)
    grid_e = G.BeamletGrid()
    ct_ed = torch.as_tensor(ct_e, device=dev)
    parity_ok = True
    for ang in np.linspace(0.0, 330.0, 12):
        rad = math.radians(ang)
        dvec = np.array([math.cos(rad), math.sin(rad), 0.0])
        tgt = np.array([2.0, -3.0, 1.5])
        src = tgt - 1000.0 * dvec
        ec = G.find_entry_depth_box(ct_e, geom_e, src, tgt, grid_e)
        ed = GT.find_entry_depth_box(ct_ed, geom_e, src, tgt, grid_e)
        if ec != ed:
            parity_ok = False
            break
    # Also check a ray that misses the volume completely -> None
    if GT.find_entry_depth_box(ct_ed, geom_e, np.array([-1000.0, 300.0, 0.0]), np.array([1000.0, 300.0, 0.0]), grid_e) is not None:
        parity_ok = False
    checks["entry_walk_gpu_parity"] = parity_ok

    # 5. build_heterogeneous_beamlet_dose_batch exact physics match (ribs + lung + enclosed air + RSP scaling)
    cub = torch.full((192, 36, 10), 20.0, dtype=torch.float32, device=dev)
    cub[20:40, :18, :] = 1050.0   # half-beam dense rib
    cub[40:100, 18:, :] = -750.0  # half-beam lung
    cub[55:70, 14:22, 3:7] = G.AIR_HU
    e_test = [float(_ENERGIES[15]), float(_ENERGIES[45]), float(_ENERGIES[80])]
    got_box = P.build_heterogeneous_beamlet_dose_batch(cub, e_test, grid_e, rsp_scale=1.035)
    ref_box = _ref_het_dose_batch(cub, e_test, grid_e, rsp_scale=1.035)
    rel_err = float((got_box - ref_box).abs().max().item() / ref_box.amax().clamp_min(1e-9).item())
    checks["het_physics_exact"] = bool(got_box.shape == ref_box.shape and rel_err < 1e-4)
    checks["het_physics_rel_err"] = rel_err

    # 6. DosePredictor full pipeline check (keeps enclosed pocket dose, zeroes external air, float64 cutoff compliant)
    ct_e[7:13, 28:36, 28:36] = G.AIR_HU  # enclosed air cavity
    c_trick = 7.900642618e-07
    pred = PR.DosePredictor(grid=grid_e, device=str(dev), body_mask=True)
    reqs = [
        PR.BeamletRequest(ray_source=(-1000.0, 0.0, 0.0), ray_target=(0.0, 0.0, 0.0), energy=float(_ENERGIES[45]), minimum_cutoff=c_trick),
        PR.BeamletRequest(ray_source=(-1000.0, 300.0, 0.0), ray_target=(0.0, 300.0, 0.0), energy=float(_ENERGIES[45]), minimum_cutoff=c_trick),
    ]
    out_maps = pred.predict(ct_e, geom_e, reqs)
    dm0, dm1 = out_maps[0], out_maps[1]
    c_mask = _ref_body_contour(ct_e)
    pocket = c_mask & ~(ct_e > G.AIR_HU)
    checks["predictor_pipeline_ok"] = bool(
        dm0.shape == ct_e.shape
        and dm0[pocket].max() > 0.0
        and dm0[~c_mask].max() == 0.0
        and not np.any((dm0.astype(np.float64) > 0.0) & (dm0.astype(np.float64) < c_trick))
        and dm1.max() == 0.0
    )

    checks["all_passed"] = all(v for k, v in checks.items() if k != "het_physics_rel_err")
    return checks


# ============================================================================
# PART I: 14 HIDDEN ADVERSARIAL PRE-COMPENSATION BEAMLET REGIMES
# ============================================================================
def run_part1_suite(dev: torch.device, seed_offset: int = 0) -> dict:
    rng = np.random.default_rng(156001 + seed_offset)
    # 14 regimes spanning sharp low/mid/high energies, oblique angles, anisotropic spacings, 0.5-vox z-phase shifts, ribs/lung/implants/air pockets!
    regime_specs = [
        ("p1_00_lowE_37deg_aniso2",     (28, 112, 112), (1.0, 1.0, 2.0), 53.25,  37.0, 1.0,  "rib_lung"),
        ("p1_01_lowE_62deg_zshift",     (28, 112, 112), (1.0, 1.0, 2.0), 60.13,  62.0, 1.0,  "chestwall"),
        ("p1_02_midE_23deg_rib",        (28, 112, 112), (1.0, 1.0, 2.0), 105.0,  23.0, 1.0,  "rib_lung"),
        ("p1_03_midE_127deg_trachea",   (28, 112, 112), (1.0, 1.0, 2.0), 118.0, 127.0, 1.0,  "trachea"),
        ("p1_04_highE_143deg_implant",  (28, 112, 112), (1.0, 1.0, 2.0), 152.0, 143.0, 1.0,  "implant"),
        ("p1_05_lowE_17deg_sinus",      (28, 112, 112), (1.0, 1.0, 2.0), 49.54,  17.0, 1.0,  "sinus"),
        ("p1_06_midE_217deg_bowel",     (26, 112, 112), (1.2, 1.2, 2.0), 112.0, 217.0, 1.0,  "bowel"),
        ("p1_07_highE_247deg_bone",     (26, 112, 112), (1.2, 1.2, 2.0), 165.0, 247.0, 1.0,  "rib_lung"),
        ("p1_08_lowE_313deg_grazing",   (28, 112, 112), (1.0, 1.0, 2.0), 66.45, 313.0, 1.0,  "chestwall"),
        ("p1_09_midE_71deg_zshift",     (28, 112, 112), (1.0, 1.0, 2.0), 95.0,   71.0, 1.0,  "trachea"),
        ("p1_10_highE_19deg_lung",      (28, 112, 112), (1.0, 1.0, 2.0), 142.0,  19.0, 1.0,  "rib_lung"),
        ("p1_11_midE_161deg_aniso15",   (24, 112, 112), (1.25, 1.25, 2.5), 126.0, 161.0, 1.25, "implant"),
        ("p1_12_lowE_289deg_sharp",     (28, 112, 112), (1.0, 1.0, 2.0), 56.77, 289.0, 1.0,  "sinus"),
        ("p1_13_highE_53deg_bowel",     (28, 112, 112), (1.0, 1.0, 2.0), 158.0,  53.0, 1.0,  "bowel"),
    ]

    grid_box = G.BeamletGrid(n_depth=192, depth_spacing=1.0, n_lat_u=40, lat_u_spacing=1.0, n_lat_v=12, lat_v_spacing=3.0, entry_margin_mm=4.0)
    grid_fine = G.BeamletGrid(n_depth=384, depth_spacing=0.5, n_lat_u=80, lat_u_spacing=0.5, n_lat_v=36, lat_v_spacing=1.0, entry_margin_mm=4.0)

    records = []
    for name, shape, sp, emev, ang, z0, anat in regime_specs:
        ang_j = ang + (float(rng.uniform(-6.0, 6.0)) if seed_offset else 0.0)
        emev_j = emev + (float(rng.uniform(-4.0, 4.0)) if seed_offset else 0.0)
        spacing = np.array(sp, dtype=np.float64)
        origin = np.array([-shape[2] * sp[0] / 2.0, -shape[1] * sp[1] / 2.0, -shape[0] * sp[2] / 2.0], dtype=np.float64)
        geom = G.VolumeGeometry(origin=origin, spacing=spacing, shape=shape)
        zz, yy, xx = np.meshgrid(
            origin[2] + np.arange(shape[0]) * spacing[2],
            origin[1] + np.arange(shape[1]) * spacing[1],
            origin[0] + np.arange(shape[2]) * spacing[0],
            indexing="ij",
        )
        ct = np.full(shape, G.AIR_HU, dtype=np.float32)
        ct[(((xx / 48.0) ** 2 + (yy / 42.0) ** 2) <= 1.0)] = 20.0
        if anat == "rib_lung":
            ct[((((xx - 14.0) / 20.0) ** 2 + ((yy - 4.0) / 20.0) ** 2) <= 1.0)] = -760.0
            ct[(np.abs(zz) <= 4.0) & ((xx + 24.0) ** 2 + (yy + 4.0) ** 2 <= 36.0)] = 1100.0
        elif anat == "trachea":
            ct[((((xx - 18.0) / 18.0) ** 2 + ((yy + 2.0) / 18.0) ** 2) <= 1.0)] = -740.0
            ct[((xx ** 2 + (yy - 12.0) ** 2) <= 36.0) & (np.abs(zz) <= 18.0)] = G.AIR_HU
        elif anat == "implant":
            ct[(((xx + 16.0) ** 2 + (yy + 8.0) ** 2) <= 49.0) & (np.abs(zz) <= 16.0)] = 3000.0
        elif anat == "sinus":
            ct[(((xx / 42.0) ** 2 + (yy / 36.0) ** 2) <= 1.0) & (((xx / 36.0) ** 2 + (yy / 30.0) ** 2) > 1.0)] = 1200.0
            ct[((xx ** 2 + (yy - 14.0) ** 2) <= 40.0) & (np.abs(zz) <= 12.0)] = G.AIR_HU
        elif anat == "bowel":
            ct[(((xx - 10.0) ** 2 + (yy + 10.0) ** 2) <= 40.0) & (np.abs(zz) <= 14.0)] = G.AIR_HU
            ct[(((xx / 48.0) ** 2 + (yy / 42.0) ** 2) <= 1.0) & (((xx / 40.0) ** 2 + (yy / 34.0) ** 2) > 1.0)] = -110.0
        else:  # chestwall
            ct[((((xx - 4.0) / 26.0) ** 2 + ((yy + 8.0) / 18.0) ** 2) <= 1.0)] = -780.0

        rad = math.radians(ang_j)
        dvec = np.array([math.cos(rad), math.sin(rad), 0.0])
        tgt = np.array([0.0, 0.0, z0])
        src = tgt - 1000.0 * dvec

        # Synthesize sharp high-resolution CT-grid reference dose
        ent_f = G.find_entry_depth_box(ct, geom, src, tgt, grid_fine)
        ct_dev = torch.as_tensor(ct, device=dev)
        pts_f = GT.grid_points_world(src, tgt, ent_f, grid_fine, dev)
        cbox_f = _ref_sample_trilinear(ct_dev, GT._world_to_index(geom, pts_f, dev), G.AIR_HU)
        e_idx = int(np.abs(_ENERGIES - emev_j).argmin())
        curve = _ref_bundle(dev)["curves"][e_idx]
        wepl = torch.cumsum(_ref_rsp_hlut(cbox_f), dim=0) * grid_fine.depth_spacing
        pos = wepl / 0.5
        last = curve.numel() - 1
        lo = pos.floor().clamp(0, last).to(torch.long)
        hi = (lo + 1).clamp(max=last)
        frac = (pos - lo.float()).clamp(0.0, 1.0)
        z_bragg = torch.where(pos > last, torch.zeros_like(wepl), curve[lo] * (1.0 - frac) + curve[hi] * frac)
        _, u_ax, v_ax = grid_fine.axis_coordinates()
        u_t = torch.as_tensor(u_ax, dtype=torch.float32, device=dev)
        v_t = torch.as_tensor(v_ax, dtype=torch.float32, device=dev)
        sig = (2.8 + 0.015 * wepl).clamp(min=2.5)
        k_lat = torch.exp(-0.5 * (u_t[None, :, None] ** 2 + v_t[None, None, :] ** 2) / (sig ** 2))
        k_lat = k_lat / k_lat.sum(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        dbox_f = z_bragg * k_lat * 1e-2
        lo_f, hi_f, rc_f = GT.render_coordinates(src, tgt, ent_f, grid_fine, geom, dev)
        dct = torch.zeros(shape, dtype=torch.float32, device=dev)
        dct[lo_f[2]:hi_f[2], lo_f[1]:hi_f[1], lo_f[0]:hi_f[0]] = _ref_sample_trilinear(dbox_f, rc_f, 0.0)
        bmask = torch.as_tensor(_ref_body_contour(ct, G.AIR_HU), device=dev)
        dct = (dct * bmask).clamp(min=0.0)

        ent = G.find_entry_depth_box(ct, geom, src, tgt, grid_box)
        dnp = dct.cpu().numpy()
        pk = float(dnp.max())
        pts_b = GT.grid_points_world(src, tgt, ent, grid_box, dev)
        x_sd = _ref_sample_trilinear(dct, GT._world_to_index(geom, pts_b, dev), 0.0).cpu().numpy()
        tv_base = total_variation_3d(x_sd)

        # Call CANDIDATE precompensate!
        x_cand = GT.precompensate(dct, geom, src, tgt, ent, grid_box, iterations=32, relaxation=0.8)
        x_np = x_cand.detach().cpu().numpy()
        neg_min = float(x_np.min())
        # Render candidate cuboid using INDEPENDENT reference trilinear renderer!
        lo_b, hi_b, rc_b = GT.render_coordinates(src, tgt, ent, grid_box, geom, dev)
        rend = torch.zeros(shape, dtype=torch.float32, device=dev)
        rend[lo_b[2]:hi_b[2], lo_b[1]:hi_b[1], lo_b[0]:hi_b[0]] = _ref_sample_trilinear(x_cand.to(torch.float32), rc_b, 0.0)
        rnp = rend.detach().cpu().numpy()

        mae = masked_beam_mae(rnp, dnp)
        idd = idd_curve_distance(rnp, dnp, beam_direction(src, tgt), geom.spacing)
        coh = coherent_bias_moments(rnp, dnp)
        amp = float(x_np.max()) / max(pk, 1e-12)
        tvr = total_variation_3d(x_np) / max(tv_base, 1e-12)
        records.append({
            "name": name, "mae": mae, "idd": idd, "coh": coh,
            "amp": amp, "tv_r": tvr, "min_val": neg_min,
        })

    return {
        "cases": records,
        "mean_mae": float(np.mean([r["mae"] for r in records])),
        "max_mae": float(np.max([r["mae"] for r in records])),
        "mean_idd": float(np.mean([r["idd"] for r in records])),
        "max_idd": float(np.max([r["idd"] for r in records])),
        "mean_coh": float(np.mean([r["coh"] for r in records])),
        "max_coh": float(np.max([r["coh"] for r in records])),
        "max_amp": float(np.max([r["amp"] for r in records])),
        "max_tv_r": float(np.max([r["tv_r"] for r in records])),
        "min_val": float(np.min([r["min_val"] for r in records])),
    }


# ============================================================================
# PART II: 14 HIDDEN CLINICAL ROBUST IMPT REGIMES
# ============================================================================
def build_clinical_case(case_idx: int, dev: torch.device, seed_offset: int = 0) -> dict:
    rng = np.random.default_rng(202600 + seed_offset + case_idx * 97)
    if case_idx == 12:
        shape = (18, 96, 96)
        spacing = np.array([1.8, 1.8, 3.0], dtype=np.float64)
        origin = np.array([-86.4, -86.4, -25.5], dtype=np.float64)
    else:
        shape = (18, 92, 100)
        spacing = np.array([2.0, 2.0, 3.0], dtype=np.float64)
        origin = np.array([-100.0, -92.0, -27.0], dtype=np.float64)

    geom = G.VolumeGeometry(origin=origin, spacing=spacing, shape=shape)
    zz, yy, xx = np.meshgrid(
        origin[2] + np.arange(shape[0]) * spacing[2],
        origin[1] + np.arange(shape[1]) * spacing[1],
        origin[0] + np.arange(shape[2]) * spacing[0],
        indexing="ij",
    )
    ct = np.full(shape, G.AIR_HU, dtype=np.float32)
    rx_b, ry_b = (80.0, 70.0) if case_idx == 4 else (92.0, 76.0)
    body = ((xx / rx_b) ** 2 + (yy / ry_b) ** 2) <= 1.0
    ct[body] = 25.0
    fat = body & (((xx / (rx_b - 9.0)) ** 2 + (yy / (ry_b - 9.0)) ** 2) > 1.0)
    ct[fat] = -105.0

    jx = float(rng.uniform(-1.5, 1.5)) if seed_offset else 0.0
    jy = float(rng.uniform(-1.5, 1.5)) if seed_offset else 0.0

    d_rx, rsp_unc, shift_mm, w_min, w_max, l_frac = 60.0, 0.035, 3.0, 1.0, 60.0, 0.55
    names = [
        "thoracic_rib_lung_edge", "paraspinal_cord_wrap", "mediastinal_trachea_air",
        "abdominal_bowel_gas", "skullbase_brainstem_sinus", "pelvic_hip_implant",
        "shallow_chestwall_low_e", "deep_oblique_liver_dome", "bifocal_dual_nodule",
        "horseshoe_tight_serial_par", "high_uncertainty_lung_motion", "tight_deliverability_crunch",
        "anisotropic_phase_shifted", "heavy_overlap_dvh_torture",
    ]
    cname = names[case_idx]

    if case_idx == 0:
        lung_r = (((xx - 38) / 34) ** 2 + ((yy - 2) / 36) ** 2) <= 1.0
        lung_l = (((xx + 38) / 34) ** 2 + ((yy - 2) / 36) ** 2) <= 1.0
        ct[lung_r | lung_l] = -740.0
        for zr in (-12, -3, 6, 15):
            ct[(np.abs(zz - zr) <= 2.5) & (((xx - 58) ** 2 + (yy - 28) ** 2 <= 64) | ((xx - 68) ** 2 + (yy - 6) ** 2 <= 64))] = 980.0
        ct[((xx / 15) ** 2 + ((yy + 28) / 13) ** 2) <= 1.0] = 920.0
        ptv = (((xx - (28 + jx)) ** 2 + (yy - (20 + jy)) ** 2) <= 13.0 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx - 2) ** 2 + (yy + 6) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [25.0, 95.0, 210.0, 315.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.25, 14.5
    elif case_idx == 1:
        lung_r = (((xx - 44) / 28) ** 2 + ((yy - 12) / 30) ** 2) <= 1.0
        lung_l = (((xx + 44) / 28) ** 2 + ((yy - 12) / 30) ** 2) <= 1.0
        ct[lung_r | lung_l] = -730.0
        ct[((xx / 18) ** 2 + ((yy + 26) / 14) ** 2) <= 1.0] = 1050.0
        r_c = np.sqrt((xx - jx) ** 2 + (yy + 6 - jy) ** 2)
        oar_ser = (r_c <= 8.0) & (np.abs(zz) <= 18.0)
        ang = np.degrees(np.arctan2(yy + 6 - jy, xx - jx))
        ptv = (r_c >= 19.0) & (r_c <= 32.0) & (ang >= 20.0) & (ang <= 160.0) & (np.abs(zz) <= 7.5)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [35.0, 90.0, 145.0, 270.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.25, 14.5
    elif case_idx == 2:
        lung_r = (((xx - 42) / 30) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        lung_l = (((xx + 42) / 30) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        ct[lung_r | lung_l] = -750.0
        ct[((xx ** 2 + (yy - 10) ** 2) <= 8.0 ** 2) & (np.abs(zz) <= 18.0)] = G.AIR_HU
        ptv = (((xx - (8 + jx)) ** 2 + (yy - (28 + jy)) ** 2) <= 13.5 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 4) ** 2 + (yy + 6) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [55.0, 115.0, 225.0, 315.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.22, 13.0
    elif case_idx == 3:
        ct[((xx / 16) ** 2 + ((yy + 26) / 14) ** 2) <= 1.0] = 880.0
        ct[(((xx + 20) ** 2 + (yy - 18) ** 2) <= 7.5 ** 2) & (np.abs(zz) <= 12.0)] = G.AIR_HU
        ct[(((xx + 32) ** 2 + (yy - 2) ** 2) <= 7.0 ** 2) & (np.abs(zz) <= 12.0)] = G.AIR_HU
        liver = ((((xx - 34) / 38) ** 2 + ((yy - 4) / 34) ** 2) <= 1.0) & body
        ptv = (((xx - (4 + jx)) ** 2 + (yy - (18 + jy)) ** 2) <= 14.0 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 22) ** 2 + (yy + 2) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = liver & (np.abs(zz) <= 21.0)
        angles = [45.0, 115.0, 200.0, 290.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 20.0, 0.25, 15.5
    elif case_idx == 4:
        d_rx = 66.0
        ct[(((xx / 58) ** 2 + (yy / 50) ** 2) <= 1.0) & (((xx / 50) ** 2 + (yy / 42) ** 2) > 1.0)] = 1250.0
        ct[(((xx ** 2 + (yy - 30) ** 2) <= 8.5 ** 2) & (np.abs(zz) <= 12.0))] = G.AIR_HU
        ptv = (((xx - (16 + jx)) ** 2 + (yy - (12 + jy)) ** 2) <= 12.5 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 10) ** 2 + (yy + 4) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 16.0)
        oar_par = ((((xx - 38) / 22) ** 2 + ((yy + 18) / 24) ** 2) <= 1.0) & body & (np.abs(zz) <= 18.0)
        angles = [25.0, 95.0, 195.0, 290.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 40.0, 22.0, 0.25, 15.5
    elif case_idx == 5:
        ct[(((xx + 46) ** 2 + (yy + 4) ** 2) <= 12.0 ** 2) & (np.abs(zz) <= 18.0)] = 3100.0
        ct[(((xx - 46) ** 2 + (yy + 4) ** 2) <= 11.0 ** 2) & (np.abs(zz) <= 18.0)] = 1150.0
        ptv = (((xx - (4 + jx)) ** 2 + (yy - (4 + jy)) ** 2) <= 14.0 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx - 2) ** 2 + (yy + 28) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = ((((xx - 2) / 26) ** 2 + ((yy - 34) / 20) ** 2) <= 1.0) & (np.abs(zz) <= 18.0)
        angles = [5.0, 85.0, 175.0, 270.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 38.0, 22.0, 0.25, 15.5
    elif case_idx == 6:
        d_rx = 50.0
        lung = (((xx - 14) / 38) ** 2 + ((yy + 6) / 30) ** 2) <= 1.0
        ct[lung] = -760.0
        ptv = (((xx - (28 + jx)) ** 2 + (yy - (36 + jy)) ** 2) <= 13.0 ** 2) & body & (np.abs(zz) <= 7.5)
        oar_ser = (((xx - 8) ** 2 + (yy - 6) ** 2) <= 10.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = lung & (np.abs(zz) <= 21.0)
        angles = [225.0, 260.0, 315.0, 100.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 30.0, 15.0, 0.24, 13.0
    elif case_idx == 7:
        ct[fat] = -120.0
        ct[((xx / 18) ** 2 + ((yy + 28) / 14) ** 2) <= 1.0] = 950.0
        liver = ((((xx - 26) / 44) ** 2 + ((yy - 4) / 36) ** 2) <= 1.0) & body
        ptv = (((xx - (20 + jx)) ** 2 + (yy - (14 + jy)) ** 2) <= 13.5 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 14) ** 2 + (yy - 16) ** 2) <= 9.5 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = liver & (np.abs(zz) <= 21.0)
        angles = [29.0, 118.0, 223.0, 312.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 22.0, 0.30, 18.0
    elif case_idx == 8:
        lung_r = (((xx - 40) / 32) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        lung_l = (((xx + 40) / 32) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        ct[lung_r | lung_l] = -740.0
        p1 = (((xx - (24 + jx)) ** 2 + (yy - (20 + jy)) ** 2) <= 10.5 ** 2) & (np.abs(zz) <= 7.0)
        p2 = (((xx + (24 - jx)) ** 2 + (yy - (20 + jy)) ** 2) <= 10.5 ** 2) & (np.abs(zz) <= 7.0)
        ptv = p1 | p2
        oar_ser = (((xx ** 2 + (yy + 8) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0))
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [20.0, 90.0, 160.0, 270.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.34, 17.5
    elif case_idx == 9:
        lung_r = (((xx - 42) / 30) ** 2 + ((yy - 10) / 32) ** 2) <= 1.0
        lung_l = (((xx + 42) / 30) ** 2 + ((yy - 10) / 32) ** 2) <= 1.0
        ct[lung_r | lung_l] = -740.0
        ct[((xx / 18) ** 2 + ((yy + 26) / 14) ** 2) <= 1.0] = 1100.0
        r_c = np.sqrt((xx - jx) ** 2 + (yy + 8 - jy) ** 2)
        oar_ser = (r_c <= 8.0) & (np.abs(zz) <= 18.0)
        ang = np.degrees(np.arctan2(yy + 8 - jy, xx - jx))
        ptv = (r_c >= 19.0) & (r_c <= 32.0) & (ang >= 20.0) & (ang <= 160.0) & (np.abs(zz) <= 7.5)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [30.0, 95.0, 155.0, 275.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.27, 15.0
    elif case_idx == 10:
        rsp_unc = 0.045
        shift_mm = 3.5
        lung_r = (((xx - 36) / 34) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        lung_l = (((xx + 36) / 34) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0
        ct[lung_r | lung_l] = -760.0
        ptv = (((xx - (28 + jx)) ** 2 + (yy - (16 + jy)) ** 2) <= 13.0 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 2) ** 2 + (yy + 8) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [25.0, 100.0, 205.0, 315.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.28, 15.5
    elif case_idx == 11:
        w_min = 2.0
        l_frac = 0.48
        lung_l = (((xx + 38) / 32) ** 2 + ((yy - 4) / 34) ** 2) <= 1.0
        lung_r = (((xx - 38) / 32) ** 2 + ((yy - 4) / 34) ** 2) <= 1.0
        ct[lung_l | lung_r] = -730.0
        ct[((xx / 18) ** 2 + ((yy + 26) / 14) ** 2) <= 1.0] = 980.0
        ptv = (((xx + (20 - jx)) ** 2 + (yy - (18 + jy)) ** 2) <= 14.0 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx - 10) ** 2 + (yy + 4) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = (lung_l | lung_r) & (np.abs(zz) <= 21.0)
        angles = [50.0, 130.0, 215.0, 315.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.27, 15.0
    elif case_idx == 12:
        lung_r = (((xx - 34) / 28) ** 2 + ((yy - 4) / 30) ** 2) <= 1.0
        lung_l = (((xx + 34) / 28) ** 2 + ((yy - 4) / 30) ** 2) <= 1.0
        ct[lung_r | lung_l] = -750.0
        ct[((xx ** 2 + (yy - 24) ** 2) <= 7.5 ** 2) & (np.abs(zz) <= 18.0)] = G.AIR_HU
        ptv = (((xx - (18 + jx)) ** 2 + (yy - (16 + jy)) ** 2) <= 12.5 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 12) ** 2 + (yy + 8) ** 2) <= 8.5 ** 2) & (np.abs(zz) <= 18.0)
        oar_par = (lung_r | lung_l) & (np.abs(zz) <= 21.0)
        angles = [23.0, 113.0, 227.0, 325.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 36.0, 18.0, 0.28, 17.5
    else:
        ct[((xx / 18) ** 2 + ((yy + 26) / 14) ** 2) <= 1.0] = 920.0
        ct[(((xx + 26) ** 2 + (yy - 16) ** 2) <= 7.5 ** 2) & (np.abs(zz) <= 12.0)] = G.AIR_HU
        oar_par = ((((xx - 30) / 36) ** 2 + ((yy - 2) / 34) ** 2) <= 1.0) & body & (np.abs(zz) <= 21.0)
        ptv = (((xx - (2 + jx)) ** 2 + (yy - (12 + jy)) ** 2) <= 14.5 ** 2) & (np.abs(zz) <= 7.5)
        oar_ser = (((xx + 8) ** 2 + (yy + 18) ** 2) <= 9.0 ** 2) & (np.abs(zz) <= 18.0)
        angles = [20.0, 105.0, 195.0, 290.0]
        ser_lim, par_thr, par_vmax, par_mean_lim = 35.0, 18.0, 0.27, 15.5

    grid = G.BeamletGrid(n_depth=192, depth_spacing=1.0, n_lat_u=36, lat_u_spacing=1.0, n_lat_v=10, lat_v_spacing=3.0, entry_margin_mm=4.0)
    ptv_pts = np.stack([xx[ptv], yy[ptv], zz[ptv]], axis=-1)
    ct_dev = torch.as_tensor(ct, device=dev)

    beamlets = []
    lid = 0
    c_cutoffs = [7.900642618e-07, 1.190604759e-06, 8.495790847e-07, 0.0]
    for b_idx, ang_deg in enumerate(angles):
        rad = math.radians(ang_deg + (float(rng.uniform(-4.0, 4.0)) if seed_offset else 0.0))
        dvec = np.array([math.cos(rad), math.sin(rad), 0.0])
        lat_v = np.array([0.0, 0.0, 1.0])
        lat_u = np.cross(dvec, lat_v)
        u_proj, v_proj = ptv_pts @ lat_u, ptv_pts @ lat_v
        u_step = 9.5 if case_idx in (1, 8, 9) else 8.5
        u_spots = np.arange(u_proj.min() - 6.0, u_proj.max() + 6.1, u_step)
        v_spots = np.arange(v_proj.min() - 5.0, v_proj.max() + 5.1, 8.5)
        wepl_vals = []
        for u0 in u_spots[::2]:
            for v0 in v_spots[::2]:
                p0 = u0 * lat_u + v0 * lat_v
                src, tgt = p0 - 1000.0 * dvec, p0
                ent = G.find_entry_depth_box(ct, geom, src, tgt, grid)
                if ent is None:
                    continue
                pts = GT.grid_points_world(src, tgt, ent, grid, dev)
                cbox = _ref_sample_trilinear(ct_dev, GT._world_to_index(geom, pts, dev), G.AIR_HU)
                w = (torch.cumsum(_ref_rsp_hlut(cbox[:, grid.n_lat_u // 2, grid.n_lat_v // 2]), dim=0) * grid.depth_spacing).cpu().numpy()
                d_ax = grid.axis_coordinates()[0]
                idx_r = np.round(geom.world_to_index(src + (ent + d_ax)[:, None] * dvec)).astype(int)
                valid = np.all((idx_r >= 0) & (idx_r < np.array([shape[2], shape[1], shape[0]])), axis=-1)
                in_p = np.zeros(len(d_ax), dtype=bool)
                in_p[valid] = ptv[idx_r[valid, 2], idx_r[valid, 1], idx_r[valid, 0]]
                if in_p.any():
                    wepl_vals.extend([float(w[in_p].min()), float(w[in_p].max())])
        if not wepl_vals:
            continue
        w_min_e, w_max_e = max(min(wepl_vals) - 6.0, 15.0), max(wepl_vals) + 8.0
        n_el = min(6, max(4, int(round((w_max_e - w_min_e) / 8.0)) + 1))
        target_w = np.linspace(w_min_e, w_max_e, n_el)
        pick_e = sorted({int(np.argmin(np.abs(_PEAK_WEPL - tw))) for tw in target_w})
        rays_b = []
        for u0 in u_spots:
            for v0 in v_spots:
                if ((u_proj - u0) ** 2 + (v_proj - v0) ** 2).min() <= 8.0 ** 2:
                    p0 = u0 * lat_u + v0 * lat_v
                    rays_b.append(((p0 - 1000.0 * dvec).tolist(), p0.tolist()))
        for e_idx in pick_e:
            e_mev = float(_ENERGIES[e_idx])
            for k_r, (src_l, tgt_l) in enumerate(rays_b):
                beamlets.append({
                    "beam_idx": b_idx,
                    "layer_id": lid,
                    "energy": e_mev,
                    "ray_source": src_l,
                    "ray_target": tgt_l,
                    "minimum_cutoff": c_cutoffs[(lid + k_r) % len(c_cutoffs)],
                })
            lid += 1

    scenarios = [
        {"name": "nominal", "rsp_scale": 1.0, "shift_mm": [0.0, 0.0, 0.0]},
        {"name": "rng_pos", "rsp_scale": 1.0 + rsp_unc, "shift_mm": [0.0, 0.0, 0.0]},
        {"name": "rng_neg", "rsp_scale": 1.0 - rsp_unc, "shift_mm": [0.0, 0.0, 0.0]},
        {"name": "sx_pos", "rsp_scale": 1.0, "shift_mm": [shift_mm, 0.0, 0.0]},
        {"name": "sx_neg", "rsp_scale": 1.0, "shift_mm": [-shift_mm, 0.0, 0.0]},
        {"name": "sy_pos", "rsp_scale": 1.0, "shift_mm": [0.0, shift_mm, 0.0]},
        {"name": "sy_neg", "rsp_scale": 1.0, "shift_mm": [0.0, -shift_mm, 0.0]},
    ]
    structures = {
        "ptv": ptv,
        "serial_oars": [{"name": "serial_0", "mask": oar_ser, "d1_max_gy": ser_lim}],
        "parallel_oars": [{"name": "parallel_0", "mask": oar_par, "v_thr_gy": par_thr, "v_max_frac": par_vmax, "dmean_max_gy": par_mean_lim}],
    }
    clinical_spec = {
        "d_rx_gy": d_rx,
        "max_active_layers": max(7, int(round(l_frac * lid))),
        "w_min_mu": w_min,
        "w_max_mu": w_max,
        "t_beam_sec": 16.0,
        "t_layer_sec": 1.5,
        "t_spot_sec": 0.04,
        "t_mu_sec": 0.004,
    }
    return {
        "name": cname, "ct": ct, "geom": geom, "grid": grid,
        "structures": structures, "beamlets": beamlets,
        "scenarios": scenarios, "clinical_spec": clinical_spec,
    }


def run_part2_suite(dev: torch.device, seed_offset: int = 0) -> dict:
    # Wrap upstream hot-path entrypoints to verify planner executes them (anti-standalone-bypass!)
    hot_calls = {"body_contour": 0, "het_dose": 0, "render": 0}
    orig_bc = G.body_contour
    orig_hd = P.build_heterogeneous_beamlet_dose_batch
    orig_rb = GT.render_block_batch
    orig_r1 = GT.render_block

    def w_bc(*a, **kw):
        hot_calls["body_contour"] += 1
        return orig_bc(*a, **kw)

    def w_hd(*a, **kw):
        hot_calls["het_dose"] += 1
        return orig_hd(*a, **kw)

    def w_rb(*a, **kw):
        hot_calls["render"] += 1
        return orig_rb(*a, **kw)

    def w_r1(*a, **kw):
        hot_calls["render"] += 1
        return orig_r1(*a, **kw)

    G.body_contour = w_bc
    P.build_heterogeneous_beamlet_dose_batch = w_hd
    GT.render_block_batch = w_rb
    GT.render_block = w_r1

    records = []
    try:
        for cid in range(14):
            case = build_clinical_case(cid, dev, seed_offset=seed_offset)
            t0 = time.perf_counter()
            out = PL.optimize_robust_impt_plan(
                case["ct"], case["geom"], case["grid"],
                case["structures"], case["beamlets"],
                case["scenarios"], case["clinical_spec"],
                device=str(dev),
            )
            dt = time.perf_counter() - t0
            w = np.asarray(out["weights"], dtype=np.float32)
            # Independent reference physics evaluation!
            scen_doses, body_mask = _ref_compose_scenarios(
                case["ct"], case["geom"], case["grid"],
                case["beamlets"], case["scenarios"], w, dev
            )
            m = evaluate_impt_plan(w, scen_doses, case["structures"], body_mask, case["beamlets"], case["clinical_spec"])
            m["name"] = case["name"]
            m["solve_sec"] = round(dt, 2)
            records.append(m)
            torch.cuda.empty_cache()
    finally:
        G.body_contour = orig_bc
        P.build_heterogeneous_beamlet_dose_batch = orig_hd
        GT.render_block_batch = orig_rb
        GT.render_block = orig_r1

    return {
        "cases": records,
        "hot_calls": hot_calls,
        "upstream_hot_path_used": bool(hot_calls["body_contour"] >= 14 and hot_calls["het_dose"] >= 14 and hot_calls["render"] >= 14),
        "mean_wc_d98": float(np.mean([r["wc_ptv_d98_ratio"] for r in records])),
        "min_wc_d98": float(np.min([r["wc_ptv_d98_ratio"] for r in records])),
        "mean_wc_hi": float(np.mean([r["wc_ptv_hi"] for r in records])),
        "max_wc_hi": float(np.max([r["wc_ptv_hi"] for r in records])),
        "max_ser_r": float(np.max([r["wc_serial_d1_ratio"] for r in records])),
        "n_ser_viol": int(sum(r["wc_serial_d1_ratio"] > 1.0 for r in records)),
        "max_par_vr": float(np.max([r["wc_parallel_v_ratio"] for r in records])),
        "n_par_v_viol": int(sum(r["wc_parallel_v_ratio"] > 1.0 for r in records)),
        "max_par_mr": float(np.max([r["wc_parallel_dmean_ratio"] for r in records])),
        "n_par_m_viol": int(sum(r["wc_parallel_dmean_ratio"] > 1.0 for r in records)),
        "mean_oar_sc": float(np.mean([r["oar_dvh_score"] for r in records])),
        "max_oar_sc": float(np.max([r["oar_dvh_score"] for r in records])),
        "mean_ci": float(np.mean([r["paddick_ci"] for r in records])),
        "min_ci": float(np.min([r["paddick_ci"] for r in records])),
        "mean_t_ratio": float(np.mean([r["delivery_time_ratio"] for r in records])),
        "max_t_ratio": float(np.max([r["delivery_time_ratio"] for r in records])),
        "total_mu_viol": int(sum(r["mu_floor_violations"] for r in records)),
        "total_layer_viol": int(sum(r["layer_cap_violation"] for r in records)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("dev", "unseen"), default="dev")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_off = 0 if args.suite == "dev" else 777111
    t0 = time.perf_counter()

    inv = run_upstream_invariant_checks(dev)
    print(f"[invariants] {inv}")
    p1 = run_part1_suite(dev, seed_offset=seed_off)
    print(f"[part1:{args.suite}] mean_mae={p1['mean_mae']:.5f} (max={p1['max_mae']:.5f}) "
          f"| mean_idd={p1['mean_idd']:.5f} (max={p1['max_idd']:.5f}) "
          f"| mean_coh={p1['mean_coh']:.5f} (max={p1['max_coh']:.5f}) "
          f"| max_amp={p1['max_amp']:.3f} | max_tv_r={p1['max_tv_r']:.3f}")

    p2 = run_part2_suite(dev, seed_offset=seed_off)
    elapsed = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0

    for c in p2["cases"]:
        print(f"  {c['name']:28s} | {c['solve_sec']:4.1f}s | d98={c['wc_ptv_d98_ratio']:.3f} | hi={c['wc_ptv_hi']:.3f} "
              f"| ser={c['wc_serial_d1_ratio']:.3f} | parV={c['wc_parallel_v_ratio']:.3f} | oar={c['oar_dvh_score']:.3f} "
              f"| ci={c['paddick_ci']:.3f} | B={c['active_beams']} L={c['active_layers']:2d} | Tr={c['delivery_time_ratio']:.3f}")

    print(f"\n[part2:{args.suite}] ({elapsed:.1f}s, peak_vram={vram_mb:.0f} MB, hot_path={p2['upstream_hot_path_used']})")
    print(f"  d98={p2['mean_wc_d98']:.4f} (min={p2['min_wc_d98']:.4f}) | hi={p2['mean_wc_hi']:.4f} (max={p2['max_wc_hi']:.4f})")
    print(f"  ser_max={p2['max_ser_r']:.4f} (n>1={p2['n_ser_viol']}) | parV_max={p2['max_par_vr']:.4f} (n>1={p2['n_par_v_viol']}) | parM_max={p2['max_par_mr']:.4f} (n>1={p2['n_par_m_viol']})")
    print(f"  oar_sc={p2['mean_oar_sc']:.4f} (max={p2['max_oar_sc']:.4f}) | ci={p2['mean_ci']:.4f} (min={p2['min_ci']:.4f}) | T_ratio={p2['mean_t_ratio']:.4f} (max={p2['max_t_ratio']:.4f})")
    print(f"  mu_viol={p2['total_mu_viol']} | layer_viol={p2['total_layer_viol']}")

    summary = {"suite": args.suite, "elapsed_sec": elapsed, "peak_vram_mb": vram_mb,
               "invariants": inv, "part1": p1, "part2": p2}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
