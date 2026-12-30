#!/usr/bin/env bash
# Control 3: Decoupled / Static baseline:
# - Installs clean physics + geometry fixes, BUT uses upstream approximate-adjoint Landweber-32
#   for precompensate, AND nominal-only IMPT optimization + post-hoc layer/MU truncation!
set -euo pipefail

# Start from reference fixes for geometry/physics/predictor, then replace precompensate & planner
bash /solution/solve.sh

python3 - <<'PY'
from pathlib import Path
# Replace precompensate in geometry_torch.py with upstream approximate-adjoint Landweber-32
p = Path("/workspace/models/geometry_torch.py")
src = p.read_text()
start = src.index("def precompensate(")
end = src.index("def find_entry_depth_box(")
lw32 = '''def precompensate(
    dose: torch.Tensor,
    geom: VolumeGeometry,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    iterations: int = 32,
    relaxation: float = 0.8,
) -> torch.Tensor:
    device = dose.device
    lo, hi = _box_index_bounds(ray_source, ray_target, entry_depth, grid, geom)
    if np.any(hi <= lo):
        return torch.zeros(grid.shape, dtype=torch.float32, device=device)
    dose_sub = dose[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    sub_geom = VolumeGeometry(
        origin=geom.origin + lo * geom.spacing,
        spacing=geom.spacing.copy(),
        shape=tuple(dose_sub.shape),
    )
    points = grid_points_world(ray_source, ray_target, entry_depth, grid, device)
    sample_coords = _world_to_index(sub_geom, points, device)
    _, _, render_coords = render_coordinates(
        ray_source, ray_target, entry_depth, grid, sub_geom, device
    )
    x = _sample_trilinear(dose_sub, sample_coords, 0.0)
    for _ in range(iterations):
        rendered = _sample_trilinear(x, render_coords, 0.0).to(x.dtype)
        residual = dose_sub - rendered
        x = torch.clamp(x + relaxation * _sample_trilinear(residual, sample_coords, 0.0), min=0.0)
    return x


'''
p.write_text(src[:start] + lw32 + src[end:])
PY

cat <<'EOF' > /workspace/models/planner.py
"""Decoupled nominal-only IMPT baseline + post-hoc layer/MU truncation."""
from __future__ import annotations
import collections
import numpy as np
import torch
from . import geometry as G
from . import geometry_torch as GT
from . import physics as P
from .predictor import apply_cutoff_policy, block_window


def optimize_robust_impt_plan(ct, geom, grid, structures, beamlets, scenarios, clinical_spec, device="cuda"):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    body_mask = G.body_contour(ct, G.AIR_HU)
    ptv = np.asarray(structures["ptv"], dtype=bool)
    eval_union = ptv.copy()
    for o in structures.get("serial_oars", []) + structures.get("parallel_oars", []):
        eval_union |= np.asarray(o["mask"], dtype=bool)
    eval_flat = np.flatnonzero(eval_union.ravel())
    g2e = np.full(ct.size, -1, dtype=np.int64); g2e[eval_flat] = np.arange(len(eval_flat))
    ptv_e = torch.as_tensor(g2e[np.flatnonzero(ptv.ravel())], dtype=torch.long, device=dev)
    ser_list = [(torch.as_tensor(g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())], dtype=torch.long, device=dev), float(o["d1_max_gy"])) for o in structures.get("serial_oars", [])]
    par_list = [(torch.as_tensor(g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())], dtype=torch.long, device=dev), float(o["v_thr_gy"])) for o in structures.get("parallel_oars", [])]

    ct_dev = torch.as_tensor(np.ascontiguousarray(ct, dtype=np.float32), device=dev)
    body_dev = torch.as_tensor(np.ascontiguousarray(body_mask), device=dev)
    g2e_dev = torch.as_tensor(g2e.reshape(ct.shape), device=dev)

    ray_groups = collections.OrderedDict()
    for i, bl in enumerate(beamlets):
        rk = (tuple(float(v) for v in bl["ray_source"]), tuple(float(v) for v in bl["ray_target"]))
        ray_groups.setdefault(rk, []).append((i, float(bl["energy"]), float(bl.get("minimum_cutoff", 0.0))))

    n_spots = len(beamlets)
    A0 = torch.zeros((len(eval_flat), n_spots), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        for (src_t, tgt_t), items in ray_groups.items():
            src, tgt = np.asarray(src_t, dtype=np.float64), np.asarray(tgt_t, dtype=np.float64)
            ent = GT.find_entry_depth_box(ct_dev, geom, src, tgt, grid, chunk=64)
            if ent is None: continue
            cbox = GT.sample_ct(ct_dev, geom, GT.grid_points_world(src, tgt, ent, grid, dev))
            lo, hi, coords = GT.render_coordinates(src, tgt, ent, grid, geom, dev)
            if coords is None: continue
            boxes = P.build_heterogeneous_beamlet_dose_batch(cbox, [it[1] for it in items], grid, rsp_scale=1.0)
            blocks = GT.render_block_batch(boxes, coords) * body_dev[block_window(lo, hi)].unsqueeze(0)
            ge_w = g2e_dev[block_window(lo, hi)]; me = ge_w >= 0
            if bool(me.any()):
                A0[ge_w[me][:, None], torch.tensor([it[0] for it in items], device=dev)[None, :]] = blocks[:, me].T

    d_rx = float(clinical_spec["d_rx_gy"])
    w_min, w_max = float(clinical_spec["w_min_mu"]), float(clinical_spec["w_max_mu"])
    l_max = int(clinical_spec["max_active_layers"])
    A0n = A0 / d_rx
    A0n_T = A0n.T.contiguous()
    w = torch.full((n_spots,), 0.6, device=dev)
    for _ in range(120):
        d = A0n @ w
        gD = torch.zeros_like(d)
        gD[ptv_e] += (-200.0 * torch.relu(1.01 - d[ptv_e]) + 100.0 * torch.relu(d[ptv_e] - 1.03)) / max(int(ptv_e.numel()), 1)
        for si, slim in ser_list:
            gD[si] += (220.0 * torch.relu(d[si] - 0.9 * (slim / d_rx))) / max(int(si.numel()), 1)
        for pi, pthr in par_list:
            gD[pi] += (40.0 * torch.relu(d[pi] - 0.9 * (pthr / d_rx))) / max(int(pi.numel()), 1)
        g = A0n_T @ gD
        w = (w - 0.05 * g).clamp(0.0, w_max)

    wn = w.cpu().numpy()
    layer_ids = np.array([int(b["layer_id"]) for b in beamlets], dtype=np.int64)
    uniq_l = sorted(set(layer_ids.tolist()))
    keep_l = {l for _, l in sorted([(float(wn[layer_ids == l].sum()), l) for l in uniq_l], reverse=True)[:l_max]}
    for i in range(n_spots):
        if layer_ids[i] not in keep_l or wn[i] < w_min:
            wn[i] = 0.0
    return {"weights": wn.astype(np.float32)}
EOF
echo "[ctrl_decoupled_static] Installed decoupled static baseline (LW-32 + nominal IMPT)."
