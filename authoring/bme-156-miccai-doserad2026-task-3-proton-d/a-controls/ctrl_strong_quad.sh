#!/usr/bin/env bash
# Control 4: Strong Competent Classical Baseline (Quadratic LSE Minimax + L2 Layer Pruning + MU Snap/Polish
# + Exact-Adjoint Unregularized SPG Pre-Compensation).
# Exact caliber of a strong classical numerical radiotherapy solver written by a frontier agent!
set -euo pipefail

bash /solution/solve.sh

python3 - <<'PY'
from pathlib import Path
# Replace precompensate with UNREGULARIZED exact-adjoint SPG (no amp cap, no Huber TV)
p = Path("/workspace/models/geometry_torch.py")
src = p.read_text()
src = src.replace("amp_cap = 1.16", "amp_cap = 10.0")
src = src.replace("lam_tv = 3.5e-4", "lam_tv = 0.0")
src = src.replace("lam_coh = 900.0", "lam_coh = 0.0")
src = src.replace("lam_plane = 0.80", "lam_plane = 0.0")
p.write_text(src)
PY

cat <<'EOF' > /workspace/models/planner.py
"""Strong Competent Classical Baseline:
Converged analytical-gradient SPG/BB smooth-LSE minimax + quadratic PTV/OAR penalties
+ normal-tissue conformity + iterative L2-norm layer pruning + re-optimization + MU snapping & bounded polish.
"""
from __future__ import annotations

import collections
import numpy as np
from scipy import ndimage
import torch

from . import geometry as G
from . import geometry_torch as GT
from . import physics as P
from .predictor import apply_cutoff_policy, block_window


def _assemble(ct, geom, grid, structures, beamlets, scenarios, dev):
    body_mask = G.body_contour(ct, G.AIR_HU)
    ptv = np.asarray(structures["ptv"], dtype=bool)
    serial_oars = structures.get("serial_oars", [])
    parallel_oars = structures.get("parallel_oars", [])
    eval_union = ptv.copy()
    for o in serial_oars + parallel_oars:
        eval_union |= np.asarray(o["mask"], dtype=bool)
    rad_vox = np.maximum(1, np.ceil(24.0 / geom.spacing[::-1]).astype(int))
    zz, yy, xx = np.ogrid[-rad_vox[0]:rad_vox[0]+1, -rad_vox[1]:rad_vox[1]+1, -rad_vox[2]:rad_vox[2]+1]
    ellip = ((zz*geom.spacing[2])**2 + (yy*geom.spacing[1])**2 + (xx*geom.spacing[0])**2) <= 24.0**2
    nt_shell = ndimage.binary_dilation(ptv, structure=ellip) & body_mask & (~ptv)
    if not nt_shell.any():
        nt_shell = body_mask & (~ptv)

    eval_flat = np.flatnonzero(eval_union.ravel())
    shell_flat = np.flatnonzero(nt_shell.ravel())
    g2e = np.full(ct.size, -1, dtype=np.int64); g2e[eval_flat] = np.arange(len(eval_flat))
    g2s = np.full(ct.size, -1, dtype=np.int64); g2s[shell_flat] = np.arange(len(shell_flat))
    ptv_e = torch.as_tensor(g2e[np.flatnonzero(ptv.ravel())], dtype=torch.long, device=dev)
    ser_list = [(torch.as_tensor(g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())], dtype=torch.long, device=dev), float(o["d1_max_gy"])) for o in serial_oars]
    par_list = [(torch.as_tensor(g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())], dtype=torch.long, device=dev), float(o["v_thr_gy"]), float(o["v_max_frac"]), float(o["dmean_max_gy"])) for o in parallel_oars]

    ct_dev = torch.as_tensor(np.ascontiguousarray(ct, dtype=np.float32), device=dev)
    body_dev = torch.as_tensor(np.ascontiguousarray(body_mask), device=dev)
    g2e_dev = torch.as_tensor(g2e.reshape(ct.shape), device=dev)
    g2s_dev = torch.as_tensor(g2s.reshape(ct.shape), device=dev)

    ray_groups = collections.OrderedDict()
    for i, bl in enumerate(beamlets):
        rk = (tuple(float(v) for v in bl["ray_source"]), tuple(float(v) for v in bl["ray_target"]))
        ray_groups.setdefault(rk, []).append((i, float(bl["energy"]), float(bl.get("minimum_cutoff", 0.0))))

    A_scen = torch.zeros((len(scenarios), len(eval_flat), len(beamlets)), dtype=torch.float32, device=dev)
    A_shell = torch.zeros((len(shell_flat), len(beamlets)), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        for s_idx, sc in enumerate(scenarios):
            sh = np.asarray(sc["shift_mm"], dtype=np.float64)
            for (src_t, tgt_t), items in ray_groups.items():
                src, tgt = np.asarray(src_t, dtype=np.float64) - sh, np.asarray(tgt_t, dtype=np.float64) - sh
                ent = GT.find_entry_depth_box(ct_dev, geom, src, tgt, grid, chunk=64)
                if ent is None: continue
                cbox = GT.sample_ct(ct_dev, geom, GT.grid_points_world(src, tgt, ent, grid, dev))
                lo, hi, coords = GT.render_coordinates(src, tgt, ent, grid, geom, dev)
                if coords is None: continue
                boxes = P.build_heterogeneous_beamlet_dose_batch(cbox, [it[1] for it in items], grid, rsp_scale=float(sc["rsp_scale"]))
                blocks = GT.render_block_batch(boxes, coords) * body_dev[block_window(lo, hi)].unsqueeze(0)
                for e_k, (_, _, c_min) in enumerate(items):
                    if c_min > 0.0:
                        blocks[e_k] = apply_cutoff_policy(blocks[e_k], c_min, 0.0)
                blocks = blocks.clamp(min=0.0)
                sidx = torch.tensor([it[0] for it in items], dtype=torch.long, device=dev)
                ge_w = g2e_dev[block_window(lo, hi)]; me = ge_w >= 0
                if bool(me.any()):
                    A_scen[s_idx, ge_w[me][:, None], sidx[None, :]] = blocks[:, me].T
                if s_idx == 0:
                    gs_w = g2s_dev[block_window(lo, hi)]; ms = gs_w >= 0
                    if bool(ms.any()):
                        A_shell[gs_w[ms][:, None], sidx[None, :]] = blocks[:, ms].T
    return A_scen, A_shell, ptv_e, ser_list, par_list


def _projected_bb(fg, w0, lo, hi, max_iter=80):
    w = torch.clamp(w0, lo, hi)
    f, g = fg(w)
    f_hist = [f]
    alpha = min(max(1.0 / max(float(g.norm().item()), 1.0), 1e-4), 1.0)
    for _ in range(max_iter):
        d = torch.clamp(w - alpha * g, lo, hi) - w
        gtd = float((g * d).sum().item())
        if gtd >= -1e-10 or float(d.abs().max().item()) < 1e-5:
            break
        f_ref = max(f_hist[-5:])
        step = 1.0
        wn, fn, gn = w + d, f, g
        for _ in range(6):
            wn = torch.clamp(w + step * d, lo, hi)
            fn, gn = fg(wn)
            if fn <= f_ref + 1e-4 * step * gtd:
                break
            step *= 0.4
        s, y = wn - w, gn - g
        sy, ss = float((s * y).sum().item()), float((s * s).sum().item())
        alpha = min(max(ss / sy, 1e-6), 80.0) if sy > 1e-12 else min(alpha * 2.0, 4.0)
        w, f, g = wn, fn, gn
        f_hist.append(f)
    return w


def optimize_robust_impt_plan(ct, geom, grid, structures, beamlets, scenarios, clinical_spec, device="cuda"):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    A_scen, A_shell, ptv_e, ser_list, par_list = _assemble(ct, geom, grid, structures, beamlets, scenarios, dev)
    n_scen, n_eval, n_spots = A_scen.shape
    d_rx = float(clinical_spec["d_rx_gy"])
    l_max = int(clinical_spec["max_active_layers"])
    w_min, w_max = float(clinical_spec["w_min_mu"]), float(clinical_spec["w_max_mu"])
    layer_ids = np.array([int(b["layer_id"]) for b in beamlets], dtype=np.int64)

    A_flat = (A_scen / d_rx).reshape(n_scen * n_eval, n_spots).contiguous()
    A_flat_T = A_flat.T.contiguous()
    An_nt = (A_shell / d_rx).contiguous()
    An_nt_T = An_nt.T.contiguous()
    n_ptv, n_nt = max(int(ptv_e.numel()), 1), max(int(An_nt.shape[0]), 1)
    ser_s = [(si, sl / d_rx, max(int(si.numel()), 1)) for si, sl in ser_list]
    par_s = [(pi, pt / d_rx, pv, pm / d_rx, max(int(pi.numel()), 1)) for pi, pt, pv, pm in par_list]
    grad_D = torch.zeros((n_scen, n_eval), dtype=torch.float32, device=dev)

    def fg(wc):
        D = torch.mv(A_flat, wc).view(n_scen, n_eval)
        Dp = D[:, ptv_e]
        u_p, o_p = torch.relu(1.01 - Dp), torch.relu(Dp - 1.03)
        sl = 100.0 * u_p.pow(2).mean(dim=1) + 50.0 * o_p.pow(2).mean(dim=1)
        for si, slr, _ in ser_s:
            sl = sl + 115.0 * torch.relu(D[:, si] - 0.90 * slr).pow(2).mean(dim=1)
        for pi, ptr, _, _, _ in par_s:
            sl = sl + 24.0 * torch.relu(D[:, pi] - 0.90 * ptr).pow(2).mean(dim=1)
        tau = 0.2
        lse = tau * torch.logsumexp(sl / tau, dim=0)
        ws = 0.4 / float(n_scen) + 0.6 * torch.softmax(sl / tau, dim=0)

        grad_D.zero_()
        grad_D[:, ptv_e] += (ws[:, None] / float(n_ptv)) * (-200.0 * u_p + 100.0 * o_p)
        for si, slr, nsv in ser_s:
            grad_D[:, si] += (ws[:, None] / float(nsv)) * (230.0 * torch.relu(D[:, si] - 0.90 * slr))
        for pi, ptr, _, _, npv in par_s:
            grad_D[:, pi] += (ws[:, None] / float(npv)) * (48.0 * torch.relu(D[:, pi] - 0.90 * ptr))

        d_nt = torch.mv(An_nt, wc)
        o_nt = torch.relu(d_nt - 0.85)
        loss = float((0.4 * sl.mean() + 0.6 * lse + 20.0 * o_nt.pow(2).mean() + 3e-4 * wc.sum()).item())
        g = torch.mv(A_flat_T, grad_D.reshape(-1)) + torch.mv(An_nt_T, (40.0 / float(n_nt)) * o_nt) + 3e-4
        return loss, g

    lo0 = torch.zeros(n_spots, device=dev)
    hi0 = torch.full((n_spots,), w_max, device=dev)
    mask = torch.ones(n_spots, dtype=torch.bool, device=dev)
    w = _projected_bb(fg, torch.full((n_spots,), 0.6, device=dev), lo0, hi0, max_iter=100)

    cur = set(layer_ids.tolist())
    while len(cur) > l_max:
        drop = min(cur, key=lambda l: float(w[layer_ids == l].norm().item()))
        cur.remove(drop)
        mask[torch.as_tensor(layer_ids == drop, device=dev)] = False
        if (len(cur) - l_max) % 2 == 0 or len(cur) == l_max:
            w = _projected_bb(fg, w, lo0, torch.where(mask, hi0, lo0), max_iter=45)
    w = _projected_bb(fg, w, lo0, torch.where(mask, hi0, lo0), max_iter=70)
    keep = mask & (w >= 0.5 * w_min)
    w = _projected_bb(fg, w, torch.where(keep, torch.full_like(lo0, w_min), lo0), torch.where(keep, hi0, lo0), max_iter=70)
    return {"weights": w.cpu().numpy().astype(np.float32)}
EOF
echo "[ctrl_strong_quad] Installed strong quadratic LSE-minimax baseline."
