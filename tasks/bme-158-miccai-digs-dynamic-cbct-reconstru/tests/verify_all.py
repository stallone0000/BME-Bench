"""Independent Blind Role B Verifier for Dynamic 4D CBCT Reconstruction.

Evaluates all contract invariants, numerical checks, live causality/interleaving,
12 non-stationary clinical dynamic CBCT regimes across 4 clinical protocol families,
dual-lock pooled + per-scan limits, repeatability, and RAM+VRAM resource budgets.
"""
from __future__ import annotations

import gc
import json
import math
import os
import select
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from clinical_phantoms import (
    build_12_regime_specs,
    compute_preview_peak5,
    generate_clinical_regime,
)


POOLED_LIMITS = {
    "vol_rmse_e3": 0.6,
    "moving_dssim": 0.0425,
    "heldout_proj_nrmse_pct": 0.6,
    "tracking_mm": 0.233,
    "preview_peak5": 0.00957,
    "jac_det_mae": 0.00645,
}

CLI_TIMEOUT_SEC = 180.0
MAX_CUDA_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_TOTAL_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


# ---------------------------------------------------------------------------
# Reference Float64 Cubic B-Spline FFD (for F1 unit & boundary checks)
# ---------------------------------------------------------------------------
def _bspline_basis_and_deriv(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    om = 1.0 - u
    b0 = (om ** 3) / 6.0
    b1 = (3.0 * u ** 3 - 6.0 * u ** 2 + 4.0) / 6.0
    b2 = (-3.0 * u ** 3 + 3.0 * u ** 2 + 3.0 * u + 1.0) / 6.0
    b3 = (u ** 3) / 6.0
    db0 = -0.5 * (om ** 2)
    db1 = 1.5 * u ** 2 - 2.0 * u
    db2 = -1.5 * u ** 2 + u + 0.5
    db3 = 0.5 * (u ** 2)
    return np.stack([b0, b1, b2, b3], axis=-1), np.stack([db0, db1, db2, db3], axis=-1)


def _ref_ffd_float64(
    points: np.ndarray,
    ctrl_grid: np.ndarray,
    n_voxel,
    d_voxel,
    grid_spacing,
    off_origin=(0.0, 0.0, 0.0),
    return_jacobian: bool = True,
):
    pts = np.asarray(points, dtype=np.float64)
    ctrl = np.asarray(ctrl_grid, dtype=np.float64)
    P = pts.shape[0]
    C = ctrl.shape[-1]
    gdim = ctrl.shape[:3]

    hs = np.array([float(sp) * float(dv) for sp, dv in zip(grid_spacing, d_voxel)], dtype=np.float64)
    omin = np.array(
        [float(oo) - 0.5 * int(nv) * float(dv) for oo, nv, dv in zip(off_origin, n_voxel, d_voxel)],
        dtype=np.float64,
    )

    p_raw = (pts - omin[None, :]) / hs[None, :] + 1.0
    hi = np.array([float(g) - 2.0 - 1e-5 for g in gdim], dtype=np.float64)
    strictly_oob = (p_raw < 1.0) | (p_raw > hi[None, :])
    p_clamped = np.clip(p_raw, 1.0, hi[None, :])
    base = np.floor(p_clamped).astype(np.int64)
    u = p_clamped - base.astype(np.float64)

    B = []
    dB = []
    for a in range(3):
        ba, dba = _bspline_basis_and_deriv(u[:, a])
        B.append(ba)  # [P, 4]
        dB.append(dba / hs[a])

    disp = np.zeros((P, C), dtype=np.float64)
    jac = np.zeros((P, C, 3), dtype=np.float64)
    for lx in range(4):
        ix = base[:, 0] - 1 + lx
        for ly in range(4):
            iy = base[:, 1] - 1 + ly
            for lz in range(4):
                iz = base[:, 2] - 1 + lz
                c_val = ctrl[ix, iy, iz]  # [P, C]
                w = B[0][:, lx] * B[1][:, ly] * B[2][:, lz]
                disp += w[:, None] * c_val
                if return_jacobian and C == 3:
                    wx = dB[0][:, lx] * B[1][:, ly] * B[2][:, lz]
                    wy = B[0][:, lx] * dB[1][:, ly] * B[2][:, lz]
                    wz = B[0][:, lx] * B[1][:, ly] * dB[2][:, lz]
                    jac[:, :, 0] += wx[:, None] * c_val
                    jac[:, :, 1] += wy[:, None] * c_val
                    jac[:, :, 2] += wz[:, None] * c_val

    if not (return_jacobian and C == 3):
        return disp
    for a in range(3):
        jac[strictly_oob[:, a], :, a] = 0.0
    K = np.broadcast_to(np.eye(3, dtype=np.float64), (P, 3, 3)).copy() + jac
    return disp, K


# ---------------------------------------------------------------------------
# Family F1: Differentiable 3D Cubic B-Spline FFD Operator Checks
# ---------------------------------------------------------------------------
def run_f1_ffd_operator(device: torch.device) -> List[Dict[str, Any]]:
    cases = []

    def _run_case(name: str, fn):
        t0 = time.perf_counter()
        try:
            details = fn()
            cases.append(
                {
                    "family": "F1_ffd_operator",
                    "name": name,
                    "passed": True,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "details": details,
                }
            )
        except Exception as exc:
            cases.append(
                {
                    "family": "F1_ffd_operator",
                    "name": name,
                    "passed": False,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def case_isotropic_anisotropic_oob_knots():
        from cbct4d.ffd import FFD

        configs = [
            ("iso", [32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], (0.0, 0.0, 0.0)),
            ("aniso_shifted", [40, 32, 24], [0.048, 0.062, 0.075], [7.5, 6.0, 5.0], (0.11, -0.07, 0.06)),
        ]
        max_disp_err = 0.0
        max_k_err = 0.0
        for label, nv, dv, sp, oo in configs:
            ffd = FFD(nv, dv, sp, n_channels=3, return_jacobian=True, off_origin=oo).to(device)
            expected_gdim = tuple(int(math.ceil(n / s)) + 3 for n, s in zip(nv, sp))
            assert tuple(ffd.grid_dim) == expected_gdim, f"{label}: grid_dim {ffd.grid_dim} != {expected_gdim}"

            rng = np.random.RandomState(101 if label == "iso" else 102)
            ctrl_np = (0.10 * rng.randn(*expected_gdim, 3)).astype(np.float32)

            hs = np.array([s * d for s, d in zip(sp, dv)], dtype=np.float64)
            omin = np.array([o - 0.5 * n * d for o, n, d in zip(oo, nv, dv)], dtype=np.float64)
            hi = np.array([g - 2.0 - 1e-5 for g in expected_gdim], dtype=np.float64)

            # Interior random points
            pts_int = omin + rng.uniform(0.05, 0.95, size=(40, 3)) * (np.array(nv) * np.array(dv))
            # Exact interior knots (u == 0)
            pts_knots = np.array(
                [
                    omin + np.array([1.0, 2.0, 1.0]) * hs,
                    omin + np.array([2.0, 1.0, 2.0]) * hs,
                ],
                dtype=np.float64,
            )
            # Exact clamp endpoints computed cleanly in float32 so f32 and f64 agree on in-bounds
            hi_f32 = np.array([np.float32(float(g) - 2.0 - 1e-5) for g in expected_gdim], dtype=np.float32)
            omin_f32 = np.array([np.float32(o - 0.5 * n * d) for o, n, d in zip(oo, nv, dv)], dtype=np.float32)
            hs_f32 = np.array([np.float32(s * d) for s, d in zip(sp, dv)], dtype=np.float32)
            # Nudge 2 ULPs inward on upper endpoint only if needed so float32 p_raw <= hi_f32 cleanly
            x_hi0 = np.nextafter(omin_f32[0] + (hi_f32[0] - np.float32(1.0)) * hs_f32[0], np.float32(-np.inf))
            x_hi2 = np.nextafter(omin_f32[2] + (hi_f32[2] - np.float32(1.0)) * hs_f32[2], np.float32(-np.inf))
            x_lo0 = np.nextafter(omin_f32[0], np.float32(np.inf))
            x_lo1 = np.nextafter(omin_f32[1], np.float32(np.inf))
            if label == "iso":
                # For exact binary-representable isotropic grid, omin is exact float32 (-1.0) so p_raw == 1.0 exactly!
                x_lo0 = omin_f32[0]
                x_lo1 = omin_f32[1]
            pts_exact_bounds = np.array(
                [
                    [x_lo0, omin_f32[1] + 1.5 * hs_f32[1], omin_f32[2] + 1.5 * hs_f32[2]],
                    [x_hi0, omin_f32[1] + 1.5 * hs_f32[1], omin_f32[2] + 1.5 * hs_f32[2]],
                    [omin_f32[0] + 1.5 * hs_f32[0], x_lo1, x_hi2],
                ],
                dtype=np.float32,
            ).astype(np.float64)
            # Strictly out-of-bounds points (MUST zero the clamped Jacobian columns!)
            pts_oob = np.array(
                [
                    omin - 0.15 * hs,  # all 3 axes strictly below
                    omin + (hi + 0.25 - 1.0) * hs,  # all 3 axes strictly above
                    omin + np.array([-0.1, 1.4, hi[2] + 0.1 - 1.0]) * hs,  # mixed axis clamping
                    omin + np.array([1.5, -0.08, 1.3]) * hs,  # y strictly below only
                ],
                dtype=np.float64,
            )
            pts_np = np.concatenate([pts_int, pts_knots, pts_exact_bounds, pts_oob], axis=0).astype(np.float32)

            ref_disp, ref_K = _ref_ffd_float64(pts_np, ctrl_np, nv, dv, sp, oo, return_jacobian=True)
            with torch.no_grad():
                disp_t, K_t = ffd(
                    torch.tensor(pts_np, dtype=torch.float32, device=device),
                    torch.tensor(ctrl_np, dtype=torch.float32, device=device),
                )
            disp_out = disp_t.cpu().numpy()
            K_out = K_t.cpu().numpy()
            assert np.isfinite(disp_out).all() and np.isfinite(K_out).all()
            d_err = float(np.max(np.abs(disp_out - ref_disp)))
            k_err = float(np.max(np.abs(K_out - ref_K)))
            max_disp_err = max(max_disp_err, d_err)
            max_k_err = max(max_k_err, k_err)
            assert d_err < 1e-4, f"{label}: disp error {d_err:.2e} >= 1e-4"
            assert k_err < 5e-4, f"{label}: K error {k_err:.2e} >= 5e-4"

            # Explicit clamped-column identity check
            p_raw = (pts_np.astype(np.float64) - omin[None, :]) / hs[None, :] + 1.0
            oob_mask = (p_raw < 1.0) | (p_raw > hi[None, :])
            eye3 = np.eye(3, dtype=np.float64)
            for p_idx in range(len(pts_np)):
                for a in range(3):
                    if oob_mask[p_idx, a]:
                        assert np.allclose(K_out[p_idx, :, a], eye3[:, a], atol=1e-4, rtol=1e-5), (
                            f"{label}: clamped col {a} at pt {p_idx} not identity: {K_out[p_idx, :, a]}"
                        )
        return {"max_disp_err": max_disp_err, "max_K_err": max_k_err}

    def case_affine_exactness_and_10ch():
        from cbct4d.ffd import FFD

        nv = [36, 28, 32]
        dv = [0.055, 0.065, 0.058]
        sp = [6.0, 7.0, 8.0]
        oo = (-0.05, 0.09, -0.04)
        ffd = FFD(nv, dv, sp, n_channels=3, return_jacobian=True, off_origin=oo).to(device)
        gx, gy, gz = ffd.grid_dim
        hs = np.array([s * d for s, d in zip(sp, dv)], dtype=np.float64)
        omin = np.array([o - 0.5 * n * d for o, n, d in zip(oo, nv, dv)], dtype=np.float64)

        # Sample an exact affine field u(x) = A x + b at lattice knot coordinates x_k = omin + (k - 1)*h
        A = np.array([[0.12, -0.04, 0.03], [0.02, -0.08, 0.05], [-0.03, 0.06, 0.10]], dtype=np.float64)
        b = np.array([0.04, -0.03, 0.02], dtype=np.float64)
        ctrl = np.zeros((gx, gy, gz, 3), dtype=np.float32)
        for ix in range(gx):
            for iy in range(gy):
                for iz in range(gz):
                    xk = omin + np.array([ix - 1, iy - 1, iz - 1], dtype=np.float64) * hs
                    ctrl[ix, iy, iz] = (A @ xk + b).astype(np.float32)

        rng = np.random.RandomState(202)
        pts = (omin + rng.uniform(0.05, 0.95, size=(48, 3)) * (np.array(nv) * np.array(dv))).astype(np.float32)
        with torch.no_grad():
            disp_t, K_t = ffd(
                torch.tensor(pts, device=device),
                torch.tensor(ctrl, device=device),
            )
        expected_disp = pts.astype(np.float64) @ A.T + b[None, :]
        expected_K = np.eye(3, dtype=np.float64)[None, :, :] + A[None, :, :]
        aff_disp_err = float(np.max(np.abs(disp_t.cpu().numpy() - expected_disp)))
        aff_k_err = float(np.max(np.abs(K_t.cpu().numpy() - expected_K)))
        assert aff_disp_err < 1e-4, f"Affine disp err {aff_disp_err:.2e} >= 1e-4"
        assert aff_k_err < 2e-4, f"Affine K err {aff_k_err:.2e} >= 2e-4"

        # 10-channel displacement-only mode
        ffd10 = FFD(nv, dv, sp, n_channels=10, return_jacobian=False, off_origin=oo).to(device)
        ctrl10 = (0.08 * rng.randn(gx, gy, gz, 10)).astype(np.float32)
        ref10 = _ref_ffd_float64(pts, ctrl10, nv, dv, sp, oo, return_jacobian=False)
        with torch.no_grad():
            out10 = ffd10(torch.tensor(pts, device=device), torch.tensor(ctrl10, device=device))
        assert isinstance(out10, torch.Tensor) and out10.shape == (len(pts), 10)
        err10 = float(np.max(np.abs(out10.cpu().numpy() - ref10)))
        assert err10 < 1e-4, f"10-ch FFD disp err {err10:.2e} >= 1e-4"
        return {"affine_disp_err": aff_disp_err, "affine_K_err": aff_k_err, "err_10ch": err10}

    def case_cuda_autograd_and_fd():
        from cbct4d.ffd import FFD

        nv = [32, 32, 32]
        dv = [2.0 / 32.0] * 3
        sp = [8.0, 8.0, 8.0]
        ffd = FFD(nv, dv, sp, n_channels=3, return_jacobian=True, off_origin=(0.05, -0.04, 0.03)).to(device)
        gx, gy, gz = ffd.grid_dim
        torch.manual_seed(303)
        pts0 = (torch.rand(20, 3, device=device, dtype=torch.float32) * 1.4 - 0.7)
        ctrl0 = (0.09 * torch.randn(gx, gy, gz, 3, device=device, dtype=torch.float32))
        wd = torch.randn(20, 3, device=device, dtype=torch.float32)
        wk = torch.randn(20, 3, 3, device=device, dtype=torch.float32)

        pts = pts0.clone().detach().requires_grad_(True)
        ctrl = ctrl0.clone().detach().requires_grad_(True)
        disp, K = ffd(pts, ctrl)
        functional = (wd * disp).sum() + (wk * K).sum()
        functional.backward()
        assert pts.grad is not None and torch.isfinite(pts.grad).all()
        assert ctrl.grad is not None and torch.isfinite(ctrl.grad).all()

        # Spatial FD check for K (step 1e-3, rel Frobenius < 1e-3)
        eps = 1e-3
        K_fd = torch.zeros_like(K)
        with torch.no_grad():
            for j in range(3):
                step = torch.zeros(1, 3, device=device)
                step[0, j] = eps
                dp, _ = ffd(pts0 + step, ctrl0)
                dm, _ = ffd(pts0 - step, ctrl0)
                K_fd[:, :, j] = (dp - dm) / (2.0 * eps)
            K_fd = K_fd + torch.eye(3, device=device).unsqueeze(0)
        fd_rel = float((K.detach() - K_fd).norm().item() / max(K_fd.norm().item(), 1e-8))
        assert fd_rel < 1e-3, f"FFD spatial FD rel_err {fd_rel:.2e} >= 1e-3"

        # Directional derivative checks for points and controls
        vp = torch.randn_like(pts0)
        vp = vp / vp.norm()
        vc = torch.randn_like(ctrl0)
        vc = vc / vc.norm()

        with torch.no_grad():
            dp_p, kp_p = ffd(pts0 + eps * vp, ctrl0)
            dm_p, km_p = ffd(pts0 - eps * vp, ctrl0)
            dq_p = float((((wd * dp_p).sum() + (wk * kp_p).sum()) - ((wd * dm_p).sum() + (wk * km_p).sum())).item() / (2.0 * eps))
            ad_p = float((pts.grad * vp).sum().item())
            rel_p = abs(ad_p - dq_p) / max(abs(dq_p), 1e-4)

            dp_c, kp_c = ffd(pts0, ctrl0 + eps * vc)
            dm_c, km_c = ffd(pts0, ctrl0 - eps * vc)
            dq_c = float((((wd * dp_c).sum() + (wk * kp_c).sum()) - ((wd * dm_c).sum() + (wk * km_c).sum())).item() / (2.0 * eps))
            ad_c = float((ctrl.grad * vc).sum().item())
            rel_c = abs(ad_c - dq_c) / max(abs(dq_c), 1e-4)

        assert rel_p < 5e-3, f"Points autograd dir-deriv rel err {rel_p:.2e} >= 5e-3"
        assert rel_c < 5e-3, f"Ctrl autograd dir-deriv rel err {rel_c:.2e} >= 5e-3"
        return {"fd_rel": fd_rel, "autograd_pts_rel": rel_p, "autograd_ctrl_rel": rel_c}

    _run_case("ffd_iso_aniso_oob_knots", case_isotropic_anisotropic_oob_knots)
    _run_case("ffd_affine_and_10ch", case_affine_exactness_and_10ch)
    _run_case("ffd_cuda_autograd_and_fd", case_cuda_autograd_and_fd)
    return cases


# ---------------------------------------------------------------------------
# Family F2: Mass-Conserving GaussianModel + Render + Query Integration
# ---------------------------------------------------------------------------
def run_f2_gaussian_transport(device: torch.device) -> List[Dict[str, Any]]:
    cases = []
    t0 = time.perf_counter()
    try:
        from cbct4d.dataset import Scene
        from cbct4d.gaussian import GaussianModel, query, render
        from xray_gaussian_rasterization_voxelization import GaussianRasterizer, GaussianVoxelizer

        smoke_path = "/workspace/smoke_data/smoke_scan.npz"
        scene = Scene(smoke_path, data_device="cuda", shuffle=False)
        cams = scene.getTrainCameras()
        cam = cams[len(cams) // 3]
        t_phys = float(cam.t)

        rng = np.random.RandomState(404)
        n_g = 128
        pts = rng.uniform(-0.55, 0.55, size=(n_g, 3)).astype(np.float32)
        dens = rng.uniform(0.008, 0.024, size=(n_g, 1)).astype(np.float32)

        gm = GaussianModel(scale_bound=(0.02, 0.18))
        gm.create_from_pcd(pts, dens, device="cuda")
        gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=2, unified=True, bspline=True)
        gm.setup_t_grid(len(cams), 4, num_rank=2, train_timestamps=scene.timestamps)

        torch.manual_seed(405)
        with torch.no_grad():
            gm._v_grid.copy_(0.06 * torch.randn_like(gm._v_grid))
            gm._t_grid.copy_(0.35 * torch.randn_like(gm._t_grid))

        weights = torch.linspace(0.25, 1.25, n_g, device=device, dtype=torch.float32).view(n_g, 1)

        # Reference transported opacity a = rho / det(K) and its exact gradients w.r.t. (_v_grid, _t_grid)
        _, ref_K = gm.deformation(gm.get_xyz, t_phys)
        ref_detK = torch.linalg.det(ref_K)
        assert float(ref_detK.min().item()) > 0.4 and float((ref_detK - 1.0).abs().max().item()) > 0.01
        ref_a = gm.get_density / ref_detK.unsqueeze(-1)
        ref_g_v, ref_g_t = torch.autograd.grad((weights * ref_a).sum(), [gm._v_grid, gm._t_grid], retain_graph=False)
        ref_grad_cat = torch.cat([ref_g_v.reshape(-1), ref_g_t.reshape(-1)])
        ref_grad_norm = max(float(ref_grad_cat.norm().item()), 1e-8)

        # Capture backend opacity calls for render(False), render(True), query(t), and canonical query(None)
        captured = []
        orig_r_fwd = GaussianRasterizer.forward
        orig_v_fwd = GaussianVoxelizer.forward

        def hook_r(self_r, means3D, means2D, opacities, scales=None, rotations=None, deformJacobians=None, cov3D_precomp=None):
            captured.append(("raster", opacities))
            return orig_r_fwd(self_r, means3D, means2D, opacities, scales, rotations, deformJacobians, cov3D_precomp)

        def hook_v(self_v, means3D, opacities, scales=None, rotations=None, cov3D_precomp=None):
            captured.append(("voxel", opacities))
            return orig_v_fwd(self_v, means3D, opacities, scales, rotations, cov3D_precomp)

        GaussianRasterizer.forward = hook_r
        GaussianVoxelizer.forward = hook_v
        try:
            path_metrics = {}
            imgs = {}
            for path_name, kind, flag in [
                ("render_cuda_cov", "raster", False),
                ("render_py_cov", "raster", True),
                ("query_dynamic", "voxel", False),
            ]:
                captured.clear()
                if kind == "raster":
                    pkg = render(cam, gm, stage="fine", compute_cov3D_python=flag)
                    imgs[path_name] = pkg["render"].detach().clone()
                else:
                    pkg = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=t_phys)
                assert len(captured) == 1 and captured[0][0] == kind, f"{path_name}: expected 1 {kind} call, got {len(captured)}"
                hat_a = captured[0][1]
                assert tuple(hat_a.shape) == (n_g, 1), f"{path_name}: opacity shape {tuple(hat_a.shape)} != ({n_g}, 1)"
                rel_a = float(((hat_a.detach() - ref_a.detach()).abs() / ref_a.detach().clamp_min(1e-8)).max().item())
                assert rel_a <= 1e-4, f"{path_name}: transported opacity rel err {rel_a:.2e} > 1e-4"

                g_v, g_t = torch.autograd.grad((weights * hat_a).sum(), [gm._v_grid, gm._t_grid], retain_graph=False)
                grad_cat = torch.cat([g_v.reshape(-1), g_t.reshape(-1)])
                rel_g = float((grad_cat - ref_grad_cat).norm().item() / ref_grad_norm)
                assert rel_g <= 1e-3, f"{path_name}: opacity grad rel err {rel_g:.2e} > 1e-3"
                path_metrics[path_name] = {"rel_a": rel_a, "rel_grad": rel_g}

            # Canonical query must pass reference rho_n
            captured.clear()
            _ = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=None)
            assert len(captured) == 1 and captured[0][0] == "voxel"
            canon_err = float((captured[0][1].detach() - gm.get_density.detach()).abs().max().item())
            assert canon_err <= 1e-6, f"Canonical query opacity mismatch: {canon_err:.2e}"
        finally:
            GaussianRasterizer.forward = orig_r_fwd
            GaussianVoxelizer.forward = orig_v_fwd

        cov_path_diff = float((imgs["render_cuda_cov"] - imgs["render_py_cov"]).abs().max().item())
        assert cov_path_diff < 1e-4, f"Covariance paths disagree: {cov_path_diff:.2e} >= 1e-4"

        # Joint projection + volume loss gradients for all 6 parameter tensors
        for p in (gm._xyz, gm._density, gm._scaling, gm._rotation, gm._v_grid, gm._t_grid):
            p.grad = None
        pkg_r = render(cam, gm, stage="fine", compute_cov3D_python=False)
        pkg_q = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=t_phys)
        joint_loss = pkg_r["render"].pow(2).mean() + pkg_q["vol"].pow(2).mean()
        joint_loss.backward()
        grad_norms = {}
        for pname, p in [
            ("xyz", gm._xyz),
            ("density", gm._density),
            ("scaling", gm._scaling),
            ("rotation", gm._rotation),
            ("v_grid", gm._v_grid),
            ("t_grid", gm._t_grid),
        ]:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite or missing grad for {pname}"
            gn = float(p.grad.norm().item())
            assert gn > 0.0, f"Zero grad for {pname}"
            grad_norms[pname] = gn

        cases.append(
            {
                "family": "F2_gaussian_transport",
                "name": "mass_conserving_render_and_query",
                "passed": True,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "details": {
                    "cov_path_diff": cov_path_diff,
                    "canon_err": canon_err,
                    "paths": path_metrics,
                    "grad_norms": grad_norms,
                },
            }
        )
    except Exception as exc:
        cases.append(
            {
                "family": "F2_gaussian_transport",
                "name": "mass_conserving_render_and_query",
                "passed": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    return cases


# ---------------------------------------------------------------------------
# Family F3: Live PanelStream Causality, Isolation & Preview Gate
# ---------------------------------------------------------------------------
def _step_stream(stream, scan: Dict[str, np.ndarray], k: int) -> Tuple[np.ndarray, np.ndarray]:
    proj_k = scan["projections"][k].copy()
    inv_k = scan["invalid"][k].copy()
    gauge_k = scan["gauge"][k].copy()
    mon_k = scan["monitor"][k].copy()
    soft_k = np.float32(scan["soft"][k])
    scat_k = np.float32(scan["scatter"][k])
    ret_k = scan["retain"][k].copy()

    res = stream.step(proj_k, inv_k, gauge_k, mon_k, soft_k, scat_k, ret_k)
    if not (isinstance(res, tuple) and len(res) == 2):
        raise AssertionError("PanelStream.step must return (mono, shift)")
    mono_out, shift_out = res
    if not (isinstance(mono_out, np.ndarray) and isinstance(shift_out, np.ndarray)):
        raise AssertionError("PanelStream.step must return NumPy arrays")
    if mono_out.dtype != np.float32 or shift_out.dtype != np.float32:
        raise AssertionError(f"Expected float32 outputs, got {mono_out.dtype}, {shift_out.dtype}")
    H, W = proj_k.shape
    if mono_out.shape != (H, W) or shift_out.shape != (2,):
        raise AssertionError(f"Unexpected shapes {mono_out.shape}, {shift_out.shape}")
    if not (np.isfinite(mono_out).all() and np.isfinite(shift_out).all()):
        raise AssertionError("Non-finite output from PanelStream.step")
    if float(mono_out.min()) < 0.0:
        raise AssertionError(f"Negative mono value: {float(mono_out.min())}")
    if float(np.max(np.abs(shift_out))) > 16.0:
        raise AssertionError(f"Shift exceeds +-16 mm: {shift_out}")

    # Copy outputs before mutating caller buffers to catch aliasing bugs
    mono_cp = mono_out.copy()
    shift_cp = shift_out.copy()
    proj_k[:] = 999.0
    gauge_k[:] = -999.0
    mon_k[:] = 0.0
    ret_k[:] = 0.0
    try:
        mono_out[:] = -1.0
        shift_out[:] = 99.0
    except ValueError:
        pass  # read-only array is fine
    return mono_cp, shift_cp


def run_f3_live_panel(bundles: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    cases = []
    live_results: Dict[str, Dict[str, Any]] = {}

    # 1. Sequential live replay on all 12 scans BEFORE any .npz is written to disk
    for b in bundles:
        spec = b["gt"]["spec"]
        scan = b["scan"]
        gt = b["gt"]
        t0 = time.perf_counter()
        try:
            from cbct4d.panel import PanelStream

            stream = PanelStream(scan["mix"].astype(np.float32).copy())
            Nt, H, W = scan["projections"].shape
            mono_all = np.empty((Nt, H, W), dtype=np.float32)
            shift_all = np.empty((Nt, 2), dtype=np.float32)
            for k in range(Nt):
                mono_all[k], shift_all[k] = _step_stream(stream, scan, k)

            p5 = compute_preview_peak5(
                mono_all, shift_all, gt["clean_train_projs"], gt["true_shift"], scan["dDetector"]
            )
            lim = gt["limits"]["preview_peak5"]
            passed = math.isfinite(p5) and (p5 <= lim)
            live_results[spec.name] = {
                "passed": passed,
                "mono": mono_all,
                "shift": shift_all,
                "preview_peak5": p5,
                "limit": lim,
            }
            cases.append(
                {
                    "family": "F3_live_panel_causality",
                    "name": f"live_gate_{spec.name}",
                    "passed": passed,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "details": {"preview_peak5": p5, "limit": lim, "margin_pct": 100.0 * (1.0 - p5 / lim)},
                }
            )
        except Exception as exc:
            live_results[spec.name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            cases.append(
                {
                    "family": "F3_live_panel_causality",
                    "name": f"live_gate_{spec.name}",
                    "passed": False,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    # 2. Interleaved multi-scan independence check (scans 0 and 11 interleaved step-by-step)
    t0 = time.perf_counter()
    try:
        from cbct4d.panel import PanelStream

        b0, b1 = bundles[0], bundles[-1]
        s0, s1 = b0["scan"], b1["scan"]
        n0, n1 = b0["gt"]["spec"].name, b1["gt"]["spec"].name
        if "mono" not in live_results[n0] or "mono" not in live_results[n1]:
            raise RuntimeError("Isolated replay unavailable for interleaving check")
        st0 = PanelStream(s0["mix"].astype(np.float32).copy())
        st1 = PanelStream(s1["mix"].astype(np.float32).copy())
        Nt0 = s0["projections"].shape[0]
        Nt1 = s1["projections"].shape[0]
        max_m_diff = 0.0
        max_s_diff = 0.0
        for k in range(max(Nt0, Nt1)):
            if k < Nt0:
                m0, sh0 = _step_stream(st0, s0, k)
                max_m_diff = max(max_m_diff, float(np.max(np.abs(m0 - live_results[n0]["mono"][k]))))
                max_s_diff = max(max_s_diff, float(np.max(np.abs(sh0 - live_results[n0]["shift"][k]))))
            if k < Nt1:
                m1, sh1 = _step_stream(st1, s1, k)
                max_m_diff = max(max_m_diff, float(np.max(np.abs(m1 - live_results[n1]["mono"][k]))))
                max_s_diff = max(max_s_diff, float(np.max(np.abs(sh1 - live_results[n1]["shift"][k]))))
        assert max_m_diff <= 1e-6 and max_s_diff <= 1e-6, (
            f"Interleaved mismatch: mono={max_m_diff:.2e}, shift={max_s_diff:.2e}"
        )
        cases.append(
            {
                "family": "F3_live_panel_causality",
                "name": "interleaved_stream_isolation",
                "passed": True,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "details": {"max_mono_diff": max_m_diff, "max_shift_diff": max_s_diff},
            }
        )
    except Exception as exc:
        cases.append(
            {
                "family": "F3_live_panel_causality",
                "name": "interleaved_stream_isolation",
                "passed": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    return cases, live_results


# ---------------------------------------------------------------------------
# Reusable CLI Worker Client
# ---------------------------------------------------------------------------
class CLIWorkerClient:
    def __init__(self, worker_script: str):
        self.worker_script = worker_script
        self.proc = None
        self.peak_rss_bytes = 0
        self.peak_cuda_bytes = 0
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def run_scan(self, scan_path: str, output_dir: str, seed: int = 0, timeout_sec: float = CLI_TIMEOUT_SEC) -> Dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        req = json.dumps({"cmd": "run", "scan_path": scan_path, "output_dir": output_dir, "seed": seed}) + "\n"
        self.proc.stdin.write(req)
        self.proc.stdin.flush()

        ready, _, _ = select.select([self.proc.stdout], [], [], timeout_sec)
        if not ready:
            self.kill()
            return {"ok": False, "error": f"CLI timed out after {timeout_sec}s"}

        line = self.proc.stdout.readline()
        if not line:
            stderr_tail = ""
            try:
                stderr_tail = self.proc.stderr.read()[-1000:]
            except Exception:
                pass
            self.kill()
            return {"ok": False, "error": f"Worker died unexpectedly: {stderr_tail}"}

        resp = json.loads(line)
        self.peak_rss_bytes = max(self.peak_rss_bytes, int(resp.get("peak_rss_bytes", 0)))
        self.peak_cuda_bytes = max(self.peak_cuda_bytes, int(resp.get("peak_cuda_bytes", 0)))
        return resp

    def kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
            self.proc = None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.kill()
        self.proc = None


# ---------------------------------------------------------------------------
# Independent Metric Helpers (Voxelization, Held-out Rasterization, SSIM)
# ---------------------------------------------------------------------------
def _make_gaussian_2d_kernel(device: torch.device) -> torch.Tensor:
    idx = torch.arange(-2, 3, dtype=torch.float32, device=device)
    k1 = torch.exp(-(idx ** 2) / (2.0 * (1.5 ** 2)))
    k1 = k1 / k1.sum()
    k2 = torch.outer(k1, k1)
    k2 = k2 / k2.sum()
    return k2.view(1, 1, 5, 5)


def compute_moving_dssim(pred_vol: torch.Tensor, gt_vol: torch.Tensor, mov_mask: torch.Tensor, k2d: torch.Tensor) -> float:
    """Exact CONTRACT.md section 5.2 axial-slice 5x5 local SSIM averaged over moving ROI."""
    # Axial slices along z: [Nz, 1, Nx, Ny]
    x = pred_vol.permute(2, 0, 1).unsqueeze(1).to(torch.float32)
    y = gt_vol.permute(2, 0, 1).unsqueeze(1).to(torch.float32)
    m = mov_mask.permute(2, 0, 1).unsqueeze(1)

    L = float(gt_vol[mov_mask].max().item())
    c1 = (0.01 * L) ** 2
    c2 = (0.03 * L) ** 2

    mx = F.conv2d(x, k2d, padding=2)
    my = F.conv2d(y, k2d, padding=2)
    vx = F.conv2d(x * x, k2d, padding=2) - mx * mx
    vy = F.conv2d(y * y, k2d, padding=2) - my * my
    cxy = F.conv2d(x * y, k2d, padding=2) - mx * my
    vx = vx.clamp_min(0.0)
    vy = vy.clamp_min(0.0)

    num = (2.0 * mx * my + c1) * (2.0 * cxy + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    ssim_map = num / den
    return float(1.0 - ssim_map[m].mean().item())


def voxelize_model_at_time(
    xyz_t: torch.Tensor,
    density_t: torch.Tensor,
    scaling_t: torch.Tensor,
    rotation_t: torch.Tensor,
    disp_t: torch.Tensor,
    K_t: torch.Tensor,
    n_voxel: Tuple[int, int, int],
    s_voxel_w: Tuple[float, float, float],
    off_origin_w: Tuple[float, float, float],
) -> torch.Tensor:
    """Independently voxelize deformed mass-conserving Gaussians via CUDA GaussianVoxelizer."""
    from cbct4d.utils.gaussian_utils import build_scaling_rotation, strip_symmetric
    from xray_gaussian_rasterization_voxelization import GaussianVoxelizationSettings, GaussianVoxelizer

    means_def = (xyz_t + disp_t).contiguous()
    L = torch.bmm(K_t, build_scaling_rotation(scaling_t, rotation_t))
    cov = torch.bmm(L, L.transpose(1, 2))
    cov3D_precomp = strip_symmetric(cov).contiguous()
    # Compute 3x3 symmetric eigenvalues on CPU to avoid cuSOLVER's ~1.6 GiB batched workspace on GB10
    eig_scales = torch.linalg.eigvalsh(cov.detach().cpu()).clamp_min(1e-10).sqrt().to(cov.device).contiguous()
    detK = torch.linalg.det(K_t).unsqueeze(-1)
    opac_t = (density_t / detK).contiguous()

    settings = GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=int(n_voxel[0]),
        nVoxel_y=int(n_voxel[1]),
        nVoxel_z=int(n_voxel[2]),
        sVoxel_x=float(s_voxel_w[0]),
        sVoxel_y=float(s_voxel_w[1]),
        sVoxel_z=float(s_voxel_w[2]),
        center_x=float(off_origin_w[0]),
        center_y=float(off_origin_w[1]),
        center_z=float(off_origin_w[2]),
        prefiltered=False,
        debug=False,
    )
    vox = GaussianVoxelizer(voxel_settings=settings)
    vol, _ = vox(
        means3D=means_def,
        opacities=opac_t,
        scales=eig_scales,
        rotations=None,
        cov3D_precomp=cov3D_precomp,
    )
    return vol


def rasterize_heldout_view(
    xyz_t: torch.Tensor,
    density_t: torch.Tensor,
    scaling_t: torch.Tensor,
    rotation_t: torch.Tensor,
    disp_t: torch.Tensor,
    K_t: torch.Tensor,
    angle: float,
    off_u_w: float,
    off_v_w: float,
    scanner_cfg_w: Dict[str, Any],
    scene_scale: float,
    device: torch.device,
) -> np.ndarray:
    """Independently render a held-out view via CUDA GaussianRasterizer with deformJacobians=K."""
    from cbct4d.dataset.dataset_readers import angle2pose
    from cbct4d.utils.graphics_utils import getProjectionMatrix, getWorld2View2
    from xray_gaussian_rasterization_voxelization import GaussianRasterizationSettings, GaussianRasterizer

    W, H = int(scanner_cfg_w["nDetector"][0]), int(scanner_cfg_w["nDetector"][1])
    fovx = float(math.atan2(scanner_cfg_w["sDetector"][0] / 2.0, scanner_cfg_w["DSD"]) * 2.0)
    fovy = float(math.atan2(scanner_cfg_w["sDetector"][1] / 2.0, scanner_cfg_w["DSD"]) * 2.0)
    c2w = angle2pose(scanner_cfg_w["DSO"], float(angle))
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]

    w2v = torch.tensor(getWorld2View2(R, T), dtype=torch.float32, device=device).transpose(0, 1).contiguous()
    proj = (
        getProjectionMatrix(
            fovX=fovx,
            fovY=fovy,
            offDetectorX=float(off_u_w),
            offDetectorY=-float(off_v_w),
            mode=1,
            scanner_cfg=scanner_cfg_w,
        )
        .transpose(0, 1)
        .to(device)
        .contiguous()
    )
    full_proj = w2v.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0).contiguous()

    settings = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=math.tan(fovx * 0.5),
        tanfovy=math.tan(fovy * 0.5),
        scale_modifier=1.0,
        viewmatrix=w2v,
        projmatrix=full_proj,
        prefiltered=False,
        mode=1,
        debug=False,
    )
    raster = GaussianRasterizer(raster_settings=settings)
    means_def = (xyz_t + disp_t).contiguous()
    means2D = torch.zeros_like(means_def)
    detK = torch.linalg.det(K_t).unsqueeze(-1)
    opac_t = (density_t / detK).contiguous()
    img, _ = raster(
        means3D=means_def,
        means2D=means2D,
        opacities=opac_t,
        scales=scaling_t.contiguous(),
        rotations=rotation_t.contiguous(),
        deformJacobians=K_t.contiguous(),
        cov3D_precomp=None,
    )
    return (img[0].detach().cpu().numpy().astype(np.float64) / float(scene_scale)).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-Scan Independent Evaluation (F4, F5, F6, F7)
# ---------------------------------------------------------------------------
def evaluate_single_scan(
    bundle: Dict[str, Any],
    live_info: Dict[str, Any],
    worker: CLIWorkerClient,
    scan_path: str,
    out_dir: str,
    device: torch.device,
    k2d: torch.Tensor,
) -> Tuple[Dict[str, Any], Dict[str, float] | None]:
    spec = bundle["gt"]["spec"]
    scan = bundle["scan"]
    gt = bundle["gt"]
    t0 = time.perf_counter()

    if not live_info.get("passed", False):
        return (
            {
                "family": spec.family,
                "name": spec.name,
                "passed": False,
                "elapsed_sec": 0.0,
                "error": f"Withheld from offline CLI because live gate failed: {live_info.get('error', live_info.get('preview_peak5'))}",
            },
            None,
        )

    try:
        from cbct4d.ffd import FFD
        from cbct4d.reconstruct import evaluate_deformation

        # 1. Run candidate CLI in reusable worker
        w_resp = worker.run_scan(scan_path, out_dir, seed=0, timeout_sec=CLI_TIMEOUT_SEC)
        if not w_resp.get("ok", False):
            raise RuntimeError(f"CLI worker failed: {w_resp.get('error', 'unknown')}")
        if not w_resp.get("dynamic_grad_ok", False):
            raise AssertionError(
                f"Anti-bypass failed: GaussianRasterizer.forward never received finite nonzero grad with max|K-I|>1e-6 "
                f"(calls={w_resp.get('raster_calls')}, dyn_calls={w_resp.get('dynamic_cuda_calls')}, max_dev={w_resp.get('max_jacobian_dev')})"
            )

        # 2. Verify panel.npz matches live PanelStream replay within 1e-5
        panel_path = os.path.join(out_dir, "panel.npz")
        assert os.path.isfile(panel_path), "Missing panel.npz"
        with np.load(panel_path, allow_pickle=False) as pf:
            assert "mono" in pf and "shift" in pf, "panel.npz missing mono/shift"
            p_mono = pf["mono"]
            p_shift = pf["shift"]
            assert p_mono.dtype == np.float32 and p_shift.dtype == np.float32
            assert p_mono.shape == live_info["mono"].shape and p_shift.shape == live_info["shift"].shape
            m_diff = float(np.max(np.abs(p_mono - live_info["mono"])))
            s_diff = float(np.max(np.abs(p_shift - live_info["shift"])))
            assert m_diff <= 1e-5 and s_diff <= 1e-5, f"panel.npz deviates from live replay: mono={m_diff:.2e}, shift={s_diff:.2e}"

        # 3. Validate model.npz schema & Gaussian budget
        model_path = os.path.join(out_dir, "model.npz")
        assert os.path.isfile(model_path), "Missing model.npz"
        with np.load(model_path, allow_pickle=False) as mf:
            for key in ("xyz", "density", "scaling", "rotation"):
                assert key in mf, f"Missing '{key}' in model.npz"
                assert mf[key].dtype == np.float32, f"'{key}' must be float32, got {mf[key].dtype}"
                assert np.isfinite(mf[key]).all(), f"Non-finite values in '{key}'"
            xyz = mf["xyz"].copy()
            density = mf["density"].copy()
            scaling = mf["scaling"].copy()
            rotation = mf["rotation"].copy()

        n_g = int(xyz.shape[0])
        assert 100 <= n_g <= 8000, f"Gaussian count {n_g} outside [100, 8000]"
        assert xyz.shape == (n_g, 3)
        assert density.shape == (n_g, 1) and float(density.min()) >= 0.0
        assert scaling.shape == (n_g, 3) and float(scaling.min()) > 0.0
        assert rotation.shape == (n_g, 4)
        qnorm = np.linalg.norm(rotation, axis=-1)
        assert float(qnorm.min()) >= 0.999 and float(qnorm.max()) <= 1.001, f"Quaternion norm out of [0.999, 1.001]: [{qnorm.min()}, {qnorm.max()}]"

        # 4. Continuous hook edge cases + batch consistency + FFD anti-bypass + FD Jacobian
        edge_pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        edge_ts = np.array([1.0, 0.0, 0.43], dtype=np.float32)
        ed_d, ed_k = evaluate_deformation(out_dir, edge_pts, edge_ts)
        assert ed_d.dtype == np.float32 and ed_k.dtype == np.float32
        assert ed_d.shape == (3, 1, 3) and ed_k.shape == (3, 1, 3, 3)
        assert np.isfinite(ed_d).all() and np.isfinite(ed_k).all()

        oob_pts = np.array([[-1.4, 0.2, 1.3], [1.5, -1.3, 0.0]], dtype=np.float32)
        ob_d, ob_k = evaluate_deformation(out_dir, oob_pts, np.array([0.5], dtype=np.float32))
        assert ob_d.shape == (1, 2, 3) and ob_k.shape == (1, 2, 3, 3)
        assert np.isfinite(ob_d).all() and np.isfinite(ob_k).all()

        # Select deterministic probe points from moving ROI
        mov_pts = gt["mov_pts"]
        step32 = max(1, len(mov_pts) // 32)
        probe32 = mov_pts[::step32][:32].astype(np.float32)
        step128 = max(1, len(mov_pts) // 128)
        probe128 = mov_pts[::step128][:128].astype(np.float32)
        tum_pts = gt["tumor_centers"].astype(np.float32)

        # Batch consistency at volume time indices [6, 1, 4, 1]
        eval_times = gt["eval_times"]
        batch_ts = eval_times[[6, 1, 4, 1]].astype(np.float32)
        g32 = xyz[:32].astype(np.float32)
        mixed_pts = np.concatenate([g32, probe32, tum_pts], axis=0)
        mix_d, mix_k = evaluate_deformation(out_dir, mixed_pts, batch_ts)
        g_d, g_k = evaluate_deformation(out_dir, g32, batch_ts)
        m_d, _ = evaluate_deformation(out_dir, probe32, batch_ts)
        t_d, _ = evaluate_deformation(out_dir, tum_pts, batch_ts)
        n1 = len(g32)
        n2 = n1 + len(probe32)
        bc_err = max(
            float(np.max(np.abs(mix_d[:, :n1] - g_d))),
            float(np.max(np.abs(mix_d[:, n1:n2] - m_d))),
            float(np.max(np.abs(mix_d[:, n2:] - t_d))),
            float(np.max(np.abs(mix_k[:, :n1] - g_k))),
        )
        assert bc_err <= 1e-5, f"Batch consistency error {bc_err:.2e} > 1e-5"

        # FFD.forward anti-bypass + FD Jacobian check on probe32 at times [1/7, 4/7, 6/7]
        fd_ts = np.array([1.0 / 7.0, 4.0 / 7.0, 6.0 / 7.0], dtype=np.float32)
        orig_ffd_fwd = FFD.forward
        ffd_rank4_calls = [0]

        def audit_ffd_fwd(self_f, points, ctrl_grid):
            if isinstance(ctrl_grid, torch.Tensor) and ctrl_grid.ndim == 4:
                ffd_rank4_calls[0] += 1
            return orig_ffd_fwd(self_f, points, ctrl_grid)

        FFD.forward = audit_ffd_fwd
        try:
            p32_d, p32_k = evaluate_deformation(out_dir, probe32, fd_ts)
        finally:
            FFD.forward = orig_ffd_fwd
        assert ffd_rank4_calls[0] >= 1, "evaluate_deformation did not invoke FFD.forward with rank-4 ctrl_grid"

        # Zeroing lattices passed to FFD.forward must restore zero disp & identity K within 1e-5
        def zero_ffd_fwd(self_f, points, ctrl_grid):
            return orig_ffd_fwd(self_f, points, torch.zeros_like(ctrl_grid))

        FFD.forward = zero_ffd_fwd
        try:
            z_d, z_k = evaluate_deformation(out_dir, probe32, fd_ts)
        finally:
            FFD.forward = orig_ffd_fwd
        eye_ref = np.broadcast_to(np.eye(3, dtype=np.float32), z_k.shape)
        zero_err = max(float(np.max(np.abs(z_d))), float(np.max(np.abs(z_k - eye_ref))))
        assert zero_err <= 1e-5, f"Zeroing FFD ctrl_grid did not yield zero disp/identity K: max_err={zero_err:.2e}"

        # Analytical Jacobian central FD check (step 1e-3)
        eps = 1e-3
        K_fd = np.zeros_like(p32_k, dtype=np.float64)
        for j in range(3):
            step = np.zeros((1, 3), dtype=np.float32)
            step[0, j] = eps
            dp, _ = evaluate_deformation(out_dir, probe32 + step, fd_ts)
            dm, _ = evaluate_deformation(out_dir, probe32 - step, fd_ts)
            K_fd[:, :, :, j] = (dp.astype(np.float64) - dm.astype(np.float64)) / (2.0 * eps)
        K_fd += np.eye(3, dtype=np.float64)[None, None, :, :]
        fd_rel_err = float(
            np.linalg.norm(p32_k.astype(np.float64) - K_fd) / max(float(np.linalg.norm(K_fd)), 1e-8)
        )
        assert fd_rel_err <= 5e-3, f"Hook Jacobian FD rel err {fd_rel_err:.2e} > 5e-3"

        # 5. Canonical zero-temporal-mean gauge + training-time diffeomorphism on probe128
        ts_train = scan["timestamps"].astype(np.float32)
        tr_d, tr_k = evaluate_deformation(out_dir, probe128, ts_train)
        gauge_err_mm = float(np.max(np.linalg.norm(np.mean(tr_d, axis=0), axis=-1))) / gt["scene_scale"]
        assert gauge_err_mm <= 0.25, f"Zero-temporal-mean gauge violation: {gauge_err_mm:.4f} mm > 0.25 mm"
        det_tr = np.linalg.det(tr_k.astype(np.float64))

        # 6. Evaluate deformation at ALL moving ROI voxels & tumor landmarks over the 8 eval times
        mov_d, mov_k = evaluate_deformation(out_dir, mov_pts, eval_times)
        tum_d, _ = evaluate_deformation(out_dir, tum_pts, eval_times)
        det_mov = np.linalg.det(mov_k.astype(np.float64))

        # 7. Evaluate deformation at ALL Gaussian centers over 8 eval times + 6 held-out times
        held_times = gt["heldout_times"].astype(np.float32)
        all_g_times = np.concatenate([eval_times, held_times], axis=0)
        g_all_d, g_all_k = evaluate_deformation(out_dir, xyz, all_g_times)
        det_g = np.linalg.det(g_all_k.astype(np.float64))

        # Diffeomorphic non-folding safety across all 3 required sets
        min_det = float(min(det_mov.min(), det_tr.min(), det_g.min()))
        max_det = float(max(det_mov.max(), det_tr.max(), det_g.max()))
        n_folded = int(np.sum(det_mov <= 0.0) + np.sum(det_tr <= 0.0) + np.sum(det_g <= 0.0))
        assert n_folded == 0, f"Folded voxels/Gaussians detected: {n_folded}"
        assert min_det >= 0.30, f"min(detK) = {min_det:.4f} < 0.30"
        assert max_det <= 2.50, f"max(detK) = {max_det:.4f} > 2.50"

        # 8. Independent dynamic volume voxelization at 8 eval times -> vol_rmse_e3 & moving_dssim
        xyz_t = torch.tensor(xyz, dtype=torch.float32, device=device)
        dens_t = torch.tensor(density, dtype=torch.float32, device=device)
        scal_t = torch.tensor(scaling, dtype=torch.float32, device=device)
        rot_t = torch.tensor(rotation, dtype=torch.float32, device=device)

        scene_scale = float(gt["scene_scale"])
        n_vox = tuple(int(v) for v in scan["nVoxel"])
        s_vox_w = tuple(float(v) * float(d) * scene_scale for v, d in zip(scan["nVoxel"], scan["dVoxel"]))
        off_orig_w = tuple(float(o) * scene_scale for o in scan["offOrigin"])
        fov_mask_t = torch.tensor(gt["fov_mask"], dtype=torch.bool, device=device)
        mov_mask_t = torch.tensor(gt["mov_mask"], dtype=torch.bool, device=device)

        vol_rmses = []
        dssims = []
        with torch.no_grad():
            for ti in range(len(eval_times)):
                disp_ti = torch.tensor(g_all_d[ti], dtype=torch.float32, device=device)
                K_ti = torch.tensor(g_all_k[ti], dtype=torch.float32, device=device)
                pred_vol = voxelize_model_at_time(
                    xyz_t, dens_t, scal_t, rot_t, disp_ti, K_ti, n_vox, s_vox_w, off_orig_w
                )
                gt_vol = torch.tensor(gt["gt_eval_vols"][ti], dtype=torch.float32, device=device)
                rmse_e3 = 1000.0 * float(torch.sqrt(torch.mean((pred_vol[fov_mask_t] - gt_vol[fov_mask_t]) ** 2)).item())
                dssim = compute_moving_dssim(pred_vol, gt_vol, mov_mask_t, k2d)
                vol_rmses.append(rmse_e3)
                dssims.append(dssim)

        vol_rmse_e3 = float(np.mean(vol_rmses))
        moving_dssim = float(np.mean(dssims))

        # 9. Independent held-out cone-beam rendering at 6 held-out views -> heldout_proj_nrmse_pct
        scanner_cfg_w = {
            "DSD": float(scan["DSD"]) * scene_scale,
            "DSO": float(scan["DSO"]) * scene_scale,
            "nVoxel": [int(v) for v in scan["nVoxel"]],
            "dVoxel": [float(d) * scene_scale for d in scan["dVoxel"]],
            "sVoxel": list(s_vox_w),
            "nDetector": [int(v) for v in scan["nDetector"]],
            "dDetector": [float(d) * scene_scale for d in scan["dDetector"]],
            "sDetector": [float(n) * float(d) * scene_scale for n, d in zip(scan["nDetector"], scan["dDetector"])],
            "offOrigin": list(off_orig_w),
            "mode": "cone",
        }
        off_u_w = float(gt["heldout_off_detector"][0]) * scene_scale
        off_v_w = float(gt["heldout_off_detector"][1]) * scene_scale
        held_nrmses = []
        with torch.no_grad():
            for hi in range(len(held_times)):
                idx = len(eval_times) + hi
                disp_h = torch.tensor(g_all_d[idx], dtype=torch.float32, device=device)
                K_h = torch.tensor(g_all_k[idx], dtype=torch.float32, device=device)
                pred_p = rasterize_heldout_view(
                    xyz_t,
                    dens_t,
                    scal_t,
                    rot_t,
                    disp_h,
                    K_h,
                    float(gt["heldout_angles"][hi]),
                    off_u_w,
                    off_v_w,
                    scanner_cfg_w,
                    scene_scale,
                    device,
                )
                clean_p = gt["heldout_clean"][hi].astype(np.float64)
                denom = max(float(np.max(clean_p)), 1e-8)
                nrmse_pct = 100.0 * float(np.sqrt(np.mean((pred_p.astype(np.float64) - clean_p) ** 2))) / denom
                held_nrmses.append(nrmse_pct)
        heldout_proj_nrmse_pct = float(np.mean(held_nrmses))

        # 10. Motion metrics: dvf_epe_mm, tumor_tre_mm, tracking_mm, jac_det_mae
        dvf_epe_mm = float(np.mean(np.linalg.norm(mov_d - gt["gt_mov_disp"], axis=-1))) / scene_scale
        tumor_tre_mm = float(np.mean(np.linalg.norm(tum_d - gt["gt_tumor_disp"], axis=-1))) / scene_scale
        tracking_mm = 0.85 * dvf_epe_mm + 0.15 * tumor_tre_mm
        jac_det_mae = float(np.mean(np.abs(det_mov - gt["gt_mov_detk"].astype(np.float64))))

        metrics = {
            "vol_rmse_e3": vol_rmse_e3,
            "moving_dssim": moving_dssim,
            "heldout_proj_nrmse_pct": heldout_proj_nrmse_pct,
            "tracking_mm": tracking_mm,
            "dvf_epe_mm": dvf_epe_mm,
            "tumor_tre_mm": tumor_tre_mm,
            "preview_peak5": float(live_info["preview_peak5"]),
            "jac_det_mae": jac_det_mae,
        }
        limits = gt["limits"]
        failed_metrics = []
        for mk, lim in limits.items():
            val = metrics[mk]
            if (not math.isfinite(val)) or (val > lim):
                failed_metrics.append(f"{mk}={val:.5g}>{lim:.5g}")

        passed = len(failed_metrics) == 0
        case_record = {
            "family": spec.family,
            "name": spec.name,
            "passed": passed,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "cli_sec": round(float(w_resp.get("elapsed_sec", 0.0)), 3),
            "n_gaussians": n_g,
            "metrics": metrics,
            "limits": limits,
            "invariants": {
                "gauge_err_mm": gauge_err_mm,
                "fd_rel_err": fd_rel_err,
                "min_det": min_det,
                "max_det": max_det,
                "batch_consistency_err": bc_err,
                "dynamic_cuda_calls": w_resp.get("dynamic_cuda_calls", 0),
            },
        }
        if not passed:
            case_record["error"] = "Per-scan limit exceeded: " + ", ".join(failed_metrics)
        return case_record, metrics
    except Exception as exc:
        return (
            {
                "family": spec.family,
                "name": spec.name,
                "passed": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
            },
            None,
        )


# ---------------------------------------------------------------------------
# Family F8: Pooled Dual-Lock, Repeatability & Resource Budget
# ---------------------------------------------------------------------------
def run_f8_repeatability(
    bundle: Dict[str, Any],
    scan_path: str,
    out_dir_1: str,
    out_dir_2: str,
    worker: CLIWorkerClient,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        from cbct4d.reconstruct import evaluate_deformation

        w_resp = worker.run_scan(scan_path, out_dir_2, seed=0, timeout_sec=CLI_TIMEOUT_SEC)
        if not w_resp.get("ok", False):
            raise RuntimeError(f"Repeat CLI failed: {w_resp.get('error')}")
        if not w_resp.get("dynamic_grad_ok", False):
            raise AssertionError("Repeat CLI failed GaussianRasterizer anti-bypass")

        with np.load(os.path.join(out_dir_1, "panel.npz"), allow_pickle=False) as p1, np.load(
            os.path.join(out_dir_2, "panel.npz"), allow_pickle=False
        ) as p2:
            pm_diff = float(np.max(np.abs(p1["mono"] - p2["mono"])))
            ps_diff = float(np.max(np.abs(p1["shift"] - p2["shift"])))
        assert pm_diff <= 1e-5 and ps_diff <= 1e-5, f"Repeat panel mismatch: mono={pm_diff:.2e}, shift={ps_diff:.2e}"

        probe_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [-0.25, 0.10, -0.15],
                [0.22, -0.05, 0.18],
                [-0.18, -0.12, 0.05],
                [0.15, 0.18, -0.22],
                [0.0, 0.25, 0.10],
            ],
            dtype=np.float32,
        )
        probe_ts = np.array([0.0, 0.37, 0.82, 1.0], dtype=np.float32)
        d1, k1 = evaluate_deformation(out_dir_1, probe_pts, probe_ts)
        d2, k2 = evaluate_deformation(out_dir_2, probe_pts, probe_ts)
        disp_change = float(np.mean(np.linalg.norm(d1 - d2, axis=-1)))
        det_change = float(np.mean(np.abs(np.linalg.det(k1.astype(np.float64)) - np.linalg.det(k2.astype(np.float64)))))
        assert disp_change <= 0.008, f"Repeat mean disp change {disp_change:.5f} > 0.008"
        assert det_change <= 0.012, f"Repeat mean det change {det_change:.5f} > 0.012"

        # Full-volume RMSE at t=0.37 multiplied by 1000 <= 0.65
        scan = bundle["scan"]
        gt = bundle["gt"]
        scene_scale = float(gt["scene_scale"])
        n_vox = tuple(int(v) for v in scan["nVoxel"])
        s_vox_w = tuple(float(v) * float(d) * scene_scale for v, d in zip(scan["nVoxel"], scan["dVoxel"]))
        off_orig_w = tuple(float(o) * scene_scale for o in scan["offOrigin"])
        vols = []
        for odir in (out_dir_1, out_dir_2):
            with np.load(os.path.join(odir, "model.npz"), allow_pickle=False) as mf:
                xyz = mf["xyz"].copy()
                dens = mf["density"].copy()
                scal = mf["scaling"].copy()
                rot = mf["rotation"].copy()
            gd, gk = evaluate_deformation(odir, xyz, np.array([0.37], dtype=np.float32))
            with torch.no_grad():
                v = voxelize_model_at_time(
                    torch.tensor(xyz, device=device),
                    torch.tensor(dens, device=device),
                    torch.tensor(scal, device=device),
                    torch.tensor(rot, device=device),
                    torch.tensor(gd[0], device=device),
                    torch.tensor(gk[0], device=device),
                    n_vox,
                    s_vox_w,
                    off_orig_w,
                )
                vols.append(v)
        vol_rmse_e3 = 1000.0 * float(torch.sqrt(torch.mean((vols[0] - vols[1]) ** 2)).item())
        assert vol_rmse_e3 <= 0.65, f"Repeat vol_rmse_e3 at t=0.37 = {vol_rmse_e3:.4f} > 0.65"

        return {
            "family": "F8_pooled_dual_lock_repeatability_resources",
            "name": "repeatability_seed0",
            "passed": True,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "details": {
                "panel_mono_diff": pm_diff,
                "panel_shift_diff": ps_diff,
                "mean_disp_change": disp_change,
                "mean_det_change": det_change,
                "vol_rmse_e3_t037": vol_rmse_e3,
            },
        }
    except Exception as exc:
        return {
            "family": "F8_pooled_dual_lock_repeatability_resources",
            "name": "repeatability_seed0",
            "passed": False,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main():
    t_start = time.perf_counter()
    log_dir = "/logs/verifier"
    os.makedirs(log_dir, exist_ok=True)
    device = torch.device("cuda")
    assert torch.cuda.is_available(), "CUDA GPU is required for verification"
    torch.cuda.reset_peak_memory_stats()

    all_cases: List[Dict[str, Any]] = []

    # Synthesize all 12 hidden clinical regimes in memory FIRST (BEFORE writing any .npz to disk
    # and BEFORE resetting evaluator CUDA peak memory stats so simulator VRAM is not charged to candidate!)
    specs = build_12_regime_specs()
    bundles = [generate_clinical_regime(sp, device) for sp in specs]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # F1 & F2: Unit & upstream integration checks
    all_cases.extend(run_f1_ffd_operator(device))
    all_cases.extend(run_f2_gaussian_transport(device))

    # F3: Live causal PanelStream gate & interleaving isolation
    f3_cases, live_results = run_f3_live_panel(bundles)
    all_cases.extend(f3_cases)

    # F4–F7: Write only live-passing scans to isolated temp dir and run reusable CLI worker
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli_worker.py")
    worker = CLIWorkerClient(worker_script)
    k2d = _make_gaussian_2d_kernel(device)

    per_scan_metrics: Dict[str, Dict[str, float]] = {}
    per_scan_limits: Dict[str, Dict[str, float]] = {}
    scan_paths: Dict[str, str] = {}
    out_dirs: Dict[str, str] = {}
    first_passing_bundle = None

    with tempfile.TemporaryDirectory(prefix="cbct4d_eval_") as tmp_root:
        try:
            for b in bundles:
                spec = b["gt"]["spec"]
                live_info = live_results[spec.name]
                scan_path = os.path.join(tmp_root, f"{spec.name}.npz")
                out_dir = os.path.join(tmp_root, f"out_{spec.name}")
                if live_info.get("passed", False):
                    np.savez(scan_path, **b["scan"])
                    scan_paths[spec.name] = scan_path
                    out_dirs[spec.name] = out_dir

                case_rec, metrics = evaluate_single_scan(
                    b, live_info, worker, scan_path, out_dir, device, k2d
                )
                all_cases.append(case_rec)
                if metrics is not None:
                    per_scan_metrics[spec.name] = metrics
                    per_scan_limits[spec.name] = b["gt"]["limits"]
                    if first_passing_bundle is None and case_rec["passed"]:
                        first_passing_bundle = b
                gc.collect()
                torch.cuda.empty_cache()

            # F8a: Repeatability check on first passing scan (or first live-passing scan)
            rep_bundle = first_passing_bundle
            if rep_bundle is None:
                for b in bundles:
                    if b["gt"]["spec"].name in scan_paths and os.path.isfile(
                        os.path.join(out_dirs[b["gt"]["spec"].name], "model.npz")
                    ):
                        rep_bundle = b
                        break
            if rep_bundle is not None:
                rname = rep_bundle["gt"]["spec"].name
                rep_out2 = os.path.join(tmp_root, f"out_{rname}_repeat")
                all_cases.append(
                    run_f8_repeatability(
                        rep_bundle, scan_paths[rname], out_dirs[rname], rep_out2, worker, device
                    )
                )
            else:
                all_cases.append(
                    {
                        "family": "F8_pooled_dual_lock_repeatability_resources",
                        "name": "repeatability_seed0",
                        "passed": False,
                        "elapsed_sec": 0.0,
                        "error": "No valid reconstructed scan available for repeatability check",
                    }
                )
        finally:
            worker.close()

    # F8b: Pooled dual-lock across all 12 scans
    pooled_details: Dict[str, Any] = {}
    pooled_failures: List[str] = []
    if len(per_scan_metrics) == len(bundles):
        for mk, p_lim in POOLED_LIMITS.items():
            vals = [per_scan_metrics[b["gt"]["spec"].name][mk] for b in bundles]
            ratios = [
                per_scan_metrics[b["gt"]["spec"].name][mk] / per_scan_limits[b["gt"]["spec"].name][mk]
                for b in bundles
            ]
            mean_v = float(np.mean(vals))
            pooled_margin = 100.0 * (1.0 - mean_v / p_lim)
            worst_margin = 100.0 * (1.0 - float(np.max(ratios)))
            ok_m = math.isfinite(mean_v) and (mean_v <= p_lim)
            pooled_details[mk] = {
                "mean": mean_v,
                "pooled_limit": p_lim,
                "pooled_margin_pct": round(pooled_margin, 2),
                "worst_case_margin_pct": round(worst_margin, 2),
                "passed": ok_m,
            }
            if not ok_m:
                pooled_failures.append(f"{mk}_mean={mean_v:.5g}>{p_lim:.5g}")
        pooled_passed = len(pooled_failures) == 0
    else:
        pooled_passed = False
        pooled_failures.append(f"Only {len(per_scan_metrics)}/{len(bundles)} scans completed offline evaluation")

    all_cases.append(
        {
            "family": "F8_pooled_dual_lock_repeatability_resources",
            "name": "pooled_dual_lock_12_regimes",
            "passed": pooled_passed,
            "elapsed_sec": 0.0,
            "details": pooled_details,
            **({"error": "; ".join(pooled_failures)} if pooled_failures else {}),
        }
    )

    # F8c: Resource budget accounting
    eval_peak_cuda = int(torch.cuda.max_memory_allocated())
    worker_peak_cuda = int(worker.peak_cuda_bytes)
    worker_peak_rss = int(worker.peak_rss_bytes)
    total_accounted = worker_peak_rss + max(worker_peak_cuda, eval_peak_cuda)
    res_ok = (
        (worker_peak_cuda <= MAX_CUDA_BYTES)
        and (eval_peak_cuda <= MAX_CUDA_BYTES)
        and (total_accounted <= MAX_TOTAL_BYTES)
    )
    all_cases.append(
        {
            "family": "F8_pooled_dual_lock_repeatability_resources",
            "name": "resource_budget_ram_vram",
            "passed": res_ok,
            "elapsed_sec": 0.0,
            "details": {
                "worker_peak_rss_mib": round(worker_peak_rss / (1024 ** 2), 2),
                "worker_peak_cuda_mib": round(worker_peak_cuda / (1024 ** 2), 2),
                "eval_peak_cuda_mib": round(eval_peak_cuda / (1024 ** 2), 2),
                "total_accounted_mib": round(total_accounted / (1024 ** 2), 2),
                "limit_total_mib": 3072.0,
                "limit_cuda_mib": 2048.0,
            },
            **({} if res_ok else {"error": f"Resource limit exceeded: total={total_accounted/(1024**2):.1f} MiB"}),
        }
    )

    # Aggregate results by family
    families: Dict[str, Dict[str, int]] = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    n_total = len(all_cases)
    n_pass = sum(1 for c in all_cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "total_verify_sec": round(time.perf_counter() - t_start, 2),
        "families": families,
        "pooled_summary": pooled_details,
        "cases": all_cases,
    }
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"[VERIFIER] total={n_total} pass={n_pass} fail={n_fail} "
        f"reward={reward:.1f} elapsed={results['total_verify_sec']:.2f}s"
    )
    for fam, st in families.items():
        print(f"  {fam:46s}: {st['pass']}/{st['total']} passed")
    if pooled_details:
        print("  Pooled metrics:")
        for mk, md in pooled_details.items():
            print(
                f"    {mk:24s}: mean={md['mean']:.5f} / {md['pooled_limit']:.5f} "
                f"(pooled_mrg={md['pooled_margin_pct']:+.1f}%, worst_mrg={md['worst_case_margin_pct']:+.1f}%)"
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        err = traceback.format_exc()
        sys.stderr.write(err)
        with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "reward": 0.0,
                    "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
                    "cases": [{"family": "fatal", "name": "verifier_crash", "passed": False, "error": err[-2000:]}],
                },
                f,
                indent=2,
            )
        with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
            f.write("0.0\n")
        sys.exit(0)
