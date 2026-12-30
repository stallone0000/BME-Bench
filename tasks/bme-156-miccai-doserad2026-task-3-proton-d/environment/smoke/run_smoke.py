#!/usr/bin/env python3
"""Minimal public sanity smoke test verifying API contracts, GPU execution, and schema ONLY.

This smoke fixture uses a tiny uniform water phantom and does NOT represent the
hidden adversarial clinical/anatomical regimes evaluated by the verifier.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
from models.planner import optimize_robust_impt_plan
from models.predictor import BeamletRequest, DosePredictor, clamp_threshold


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[smoke] device={device}")

    # 1. Tiny uniform water slab with one enclosed internal air voxel pocket
    shape = (12, 48, 48)
    spacing = np.array([2.0, 2.0, 3.0], dtype=np.float64)
    origin = np.array([-48.0, -48.0, -18.0], dtype=np.float64)
    geom = G.VolumeGeometry(origin=origin, spacing=spacing, shape=shape)
    ct = np.full(shape, G.AIR_HU, dtype=np.float32)
    ct[2:10, 8:40, 8:40] = 0.0
    ct[4:8, 22:26, 22:26] = G.AIR_HU  # enclosed air pocket

    contour = G.body_contour(ct)
    assert contour.shape == shape and contour.dtype == bool
    assert bool(contour[5, 24, 24]), "body_contour dropped enclosed internal air pocket"
    assert not bool(contour[5, 0, 0]), "body_contour included external air"
    print("[smoke] body_contour OK")

    # 2. Cutoff margin float64 check
    c_test = 7.900642618e-07
    thr = np.float32(clamp_threshold(c_test))
    assert float(thr) >= c_test, f"clamp_threshold leaked below cutoff: {float(thr)} < {c_test}"
    print("[smoke] clamp_threshold OK")

    # 3. Entry walk CPU/GPU parity & heterogeneous beamlet prediction
    grid = G.BeamletGrid(n_depth=128, depth_spacing=1.0, n_lat_u=32, lat_u_spacing=1.0, n_lat_v=8, lat_v_spacing=3.0)
    src = np.array([-1000.0, 0.0, 0.0], dtype=np.float64)
    tgt = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    e_cpu = G.find_entry_depth_box(ct, geom, src, tgt, grid)
    e_dev = GT.find_entry_depth_box(torch.as_tensor(ct, device=device), geom, src, tgt, grid)
    assert e_cpu == e_dev and e_cpu is not None, f"entry mismatch: cpu={e_cpu} vs dev={e_dev}"

    predictor = DosePredictor(grid=grid, device=device, body_mask=True)
    req = BeamletRequest(ray_source=tuple(src), ray_target=tuple(tgt), energy=100.4, minimum_cutoff=c_test)
    (dose_ct,) = predictor.predict(ct, geom, [req])
    assert dose_ct.shape == shape and dose_ct.max() > 0
    assert not np.any((dose_ct.astype(np.float64) > 0.0) & (dose_ct.astype(np.float64) < c_test))
    print(f"[smoke] predictor OK (peak={dose_ct.max():.3f} Gy/MU)")

    # 4. Pre-compensation sanity check
    dose_t = torch.as_tensor(dose_ct, device=device)
    x_pre = GT.precompensate(dose_t, geom, src, tgt, e_cpu, grid)
    assert x_pre.shape == grid.shape and float(x_pre.min().item()) >= 0.0
    rend = GT.render_to_volume(x_pre, src, tgt, e_cpu, grid, geom).cpu().numpy()
    mae = masked_beam_mae(rend, dose_ct)
    idd = idd_curve_distance(rend, dose_ct, beam_direction(src, tgt), geom.spacing)
    coh = coherent_bias_moments(rend, dose_ct)
    pts = GT.grid_points_world(src, tgt, e_cpu, grid, device)
    x_sd = GT.sample_dose(dose_t, geom, pts).cpu().numpy()
    amp = float(x_pre.max().item()) / float(dose_ct.max())
    tvr = total_variation_3d(x_pre.cpu().numpy()) / max(total_variation_3d(x_sd), 1e-12)
    print(f"[smoke] precompensate OK (mae={mae:.5f}, idd={idd:.5f}, coh={coh:.5f}, amp={amp:.3f}, tv_r={tvr:.3f})")

    # 5. Tiny 2-beam uniform water IMPT schema sanity check
    zz, yy, xx = np.meshgrid(
        origin[2] + np.arange(shape[0]) * spacing[2],
        origin[1] + np.arange(shape[1]) * spacing[1],
        origin[0] + np.arange(shape[2]) * spacing[0],
        indexing="ij",
    )
    ptv = ((xx ** 2 + yy ** 2) <= 10.0 ** 2) & (np.abs(zz) <= 4.0)
    oar_s = (((xx + 22.0) ** 2 + yy ** 2) <= 6.0 ** 2) & (np.abs(zz) <= 9.0)
    oar_p = (((xx - 20.0) ** 2 + yy ** 2) <= 12.0 ** 2) & (np.abs(zz) <= 9.0)
    energies, _ = P.load_bragg_table()
    e_pick = [float(energies[P.nearest_energy_index(e, energies)]) for e in (75.0, 82.0, 89.0)]
    beamlets = []
    lid = 0
    for b_idx, dvec in enumerate((np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))):
        lat_u = np.cross(dvec, np.array([0.0, 0.0, 1.0]))
        for emev in e_pick:
            for u0 in (-8.0, 0.0, 8.0):
                p0 = u0 * lat_u
                beamlets.append({
                    "beam_idx": b_idx,
                    "layer_id": lid,
                    "energy": emev,
                    "ray_source": (p0 - 1000.0 * dvec).tolist(),
                    "ray_target": p0.tolist(),
                    "minimum_cutoff": 0.0,
                })
            lid += 1
    scenarios = [
        {"name": "nominal", "rsp_scale": 1.0, "shift_mm": [0.0, 0.0, 0.0]},
        {"name": "rng_pos", "rsp_scale": 1.03, "shift_mm": [0.0, 0.0, 0.0]},
        {"name": "rng_neg", "rsp_scale": 0.97, "shift_mm": [0.0, 0.0, 0.0]},
    ]
    structures = {
        "ptv": ptv,
        "serial_oars": [{"name": "cord", "mask": oar_s, "d1_max_gy": 36.0}],
        "parallel_oars": [{"name": "lung", "mask": oar_p, "v_thr_gy": 20.0, "v_max_frac": 0.45, "dmean_max_gy": 25.0}],
    }
    spec = {
        "d_rx_gy": 50.0,
        "max_active_layers": 4,
        "w_min_mu": 0.5,
        "w_max_mu": 60.0,
        "t_beam_sec": 12.0,
        "t_layer_sec": 1.5,
        "t_spot_sec": 0.04,
        "t_mu_sec": 0.004,
    }
    out = optimize_robust_impt_plan(ct, geom, grid, structures, beamlets, scenarios, spec, device=device)
    w = np.asarray(out["weights"], dtype=np.float32)
    assert w.shape == (len(beamlets),) and np.all(np.isfinite(w))
    # Compose nominal + scenario doses via DosePredictor
    scen_doses = []
    for sc in scenarios:
        sh = np.asarray(sc["shift_mm"], dtype=np.float64)
        reqs = [
            BeamletRequest(
                ray_source=tuple((np.asarray(bl["ray_source"]) - sh).tolist()),
                ray_target=tuple((np.asarray(bl["ray_target"]) - sh).tolist()),
                energy=bl["energy"],
                rsp_scale=sc["rsp_scale"],
            )
            for bl in beamlets
        ]
        maps = predictor.predict(ct, geom, reqs)
        d_tot = np.zeros(shape, dtype=np.float32)
        for wi, dm in zip(w, maps):
            if wi > 0:
                d_tot += float(wi) * dm
        scen_doses.append(d_tot)
    metrics = evaluate_impt_plan(w, scen_doses, structures, contour, beamlets, spec)
    assert metrics["mu_floor_violations"] == 0, metrics
    assert metrics["layer_cap_violation"] == 0, metrics
    print(f"[smoke] planner OK (wc_d98={metrics['wc_ptv_d98_ratio']:.3f}, hi={metrics['wc_ptv_hi']:.3f}, "
          f"ser={metrics['wc_serial_d1_ratio']:.3f}, L={metrics['active_layers']}, T={metrics['delivery_time_sec']:.1f}s)")
    print("[smoke] ALL SANITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
