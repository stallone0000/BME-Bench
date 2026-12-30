"""Independent Adversarial Hidden Verifier for Dynamic 4D CBCT Reconstruction.

Evaluates:
  - Family 1: FFD exact 64-pt cubic B-spline interpolation, boundary zero-deriv, analytical
              Jacobian, CUDA autograd, and GaussianModel/render/query integration.
  - Families 2-7: 12 hidden non-stationary clinical CBCT regimes with dual-lock
              (pooled mean AND per-regime worst-case) quantitative SLAs and hard invariants.
  - Family 8: Anti-bypass FFD instrumentation, determinism, edge-case queries, and memory budgets.
"""
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

from cbct4d.dataset.dataset_readers import angle2pose
from cbct4d.utils.gaussian_utils import build_scaling_rotation, strip_symmetric
from cbct4d.utils.graphics_utils import getWorld2View2, getProjectionMatrix
from cbct4d.utils.loss_utils import create_window

from phantom_gen import REGIME_SPECS, generate_regime_data


# Exact CONTRACT.md Section 5.2 Dual-Lock Passing Thresholds
POOLED_THRESHOLDS = {
    "vol_rmse_e3": 1.72,
    "moving_dssim": 0.171,
    "heldout_proj_nrmse_pct": 1.71,
    "tracking_mm": 2.04,
    "preview_mae": 0.01365,
    "jac_det_mae": 0.0445,
}

WORST_CASE_CEILINGS = {
    "vol_rmse_e3": 1.8,
    "moving_dssim": 0.207,
    "heldout_proj_nrmse_pct": 2.31,
    "tracking_mm": 3.07,
    "preview_mae": 0.02442,
    "jac_det_mae": 0.0639,
}

HALF_FAN_VOLUME_CEILING = 2.10


def ceiling_for(metric, scan_metrics):
    if metric == "vol_rmse_e3" and scan_metrics["half_fan"]:
        return HALF_FAN_VOLUME_CEILING
    if metric == "preview_mae":
        # Relative line error with an absolute floor for low-attenuation fields.
        return max(WORST_CASE_CEILINGS[metric], 0.0222 * scan_metrics["mean_clean_line"])
    return WORST_CASE_CEILINGS[metric]


MIN_JAC_DET_FLOOR = 0.30
MAX_JAC_DET_CEIL = 2.50
ZERO_MEAN_MAX_MM = 0.25
JAC_FD_REL_TOL = 5.0e-3
PER_REGIME_TIMEOUT_SEC = 180.0
MAX_TOTAL_MEM_GIB = 3.0
MAX_VRAM_GIB = 2.0


def _ref_cubic_bspline_np(points_np, ctrl_np, n_voxel, d_voxel, grid_spacing, off_origin=(0.0, 0.0, 0.0)):
    """Independent float64 NumPy reference implementation of CONTRACT.md Section 3.1."""
    pts = np.asarray(points_np, dtype=np.float64)
    ctrl = np.asarray(ctrl_np, dtype=np.float64)
    P = pts.shape[0]
    C = ctrl.shape[-1]
    dims = [int(math.ceil(nv / sp)) + 3 for nv, sp in zip(n_voxel, grid_spacing)]
    assert list(ctrl.shape[:3]) == dims

    origin_min = [float(o) - 0.5 * float(nv) * float(dv) for o, nv, dv in zip(off_origin, n_voxel, d_voxel)]
    h = [float(sp) * float(dv) for sp, dv in zip(grid_spacing, d_voxel)]

    disp = np.zeros((P, C), dtype=np.float64)
    dudx = np.zeros((P, C, 3), dtype=np.float64)

    def B(u):
        return np.array([
            ((1.0 - u) ** 3) / 6.0,
            (3.0 * u**3 - 6.0 * u**2 + 4.0) / 6.0,
            (-3.0 * u**3 + 3.0 * u**2 + 3.0 * u + 1.0) / 6.0,
            (u**3) / 6.0,
        ], dtype=np.float64)

    def dB(u):
        return np.array([
            -0.5 * (1.0 - u) ** 2,
            1.5 * u**2 - 2.0 * u,
            -1.5 * u**2 + u + 0.5,
            0.5 * u**2,
        ], dtype=np.float64)

    for p_idx in range(P):
        idx_list = []
        w_list = []
        dw_list = []
        for a in range(3):
            raw_p = (pts[p_idx, a] - origin_min[a]) / h[a] + 1.0
            lo = 1.0
            hi = float(dims[a]) - 2.0 - 1e-5
            clamped = (raw_p < lo) or (raw_p > hi)
            pa = min(max(raw_p, lo), hi)
            base = int(math.floor(pa))
            u = pa - base
            idx_list.append([base - 1 + l for l in range(4)])
            w_list.append(B(u))
            dw_list.append(np.zeros(4, dtype=np.float64) if clamped else dB(u) / h[a])

        for lx in range(4):
            ix = idx_list[0][lx]
            for ly in range(4):
                iy = idx_list[1][ly]
                for lz in range(4):
                    iz = idx_list[2][lz]
                    c_val = ctrl[ix, iy, iz]
                    disp[p_idx] += w_list[0][lx] * w_list[1][ly] * w_list[2][lz] * c_val
                    dudx[p_idx, :, 0] += dw_list[0][lx] * w_list[1][ly] * w_list[2][lz] * c_val
                    dudx[p_idx, :, 1] += w_list[0][lx] * dw_list[1][ly] * w_list[2][lz] * c_val
                    dudx[p_idx, :, 2] += w_list[0][lx] * w_list[1][ly] * dw_list[2][lz] * c_val

    if C == 3:
        K = np.broadcast_to(np.eye(3, dtype=np.float64), (P, 3, 3)).copy() + dudx
        return disp, K
    return disp, None


def run_family1_ffd_and_integration() -> List[Dict]:
    """Family 1: Exact FFD math, boundary clamping, autograd, and GaussianModel CUDA integration."""
    cases = []
    device = torch.device("cuda")

    # Case 1.1: Exact 64-pt cubic B-spline & analytical Jacobian across multiple configs
    def _case_ffd_exact():
        from cbct4d.ffd import FFD

        configs = [
            ("iso_origin0", [32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], (0.0, 0.0, 0.0), 3, True),
            ("aniso_shifted", [48, 40, 36], [0.04, 0.05, 0.055], [6.0, 8.0, 6.0], (0.12, -0.08, 0.05), 3, True),
            ("multichan_nojac", [32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], (0.0, 0.0, 0.0), 10, False),
        ]
        max_disp_err = 0.0
        max_jac_err = 0.0
        for tag, nv, dv, sp, off, nc, ret_j in configs:
            ffd = FFD(nv, dv, sp, n_channels=nc, return_jacobian=ret_j, off_origin=off).to(device)
            exp_dim = tuple(int(math.ceil(n / s)) + 3 for n, s in zip(nv, sp))
            assert ffd.grid_dim == exp_dim, f"{tag}: grid_dim {ffd.grid_dim} != {exp_dim}"

            rng = np.random.RandomState(17 + nc)
            ctrl_np = (0.09 * rng.randn(*exp_dim, nc)).astype(np.float32)
            # Include interior + out-of-bounds clamped points
            pts_in = rng.uniform(-0.75, 0.75, size=(18, 3)).astype(np.float32) + np.array(off, dtype=np.float32)
            pts_oob = np.array([[2.2, 0.0, 0.0], [0.0, -2.5, 0.0], [0.0, 0.0, 2.5]], dtype=np.float32)
            pts_np = np.concatenate([pts_in, pts_oob], axis=0)

            ref_disp, ref_K = _ref_cubic_bspline_np(pts_np, ctrl_np, nv, dv, sp, off_origin=off)
            out = ffd(
                torch.tensor(pts_np, device=device, dtype=torch.float32),
                torch.tensor(ctrl_np, device=device, dtype=torch.float32),
            )
            if ret_j:
                disp, K = out
                disp_np = disp.detach().cpu().numpy()
                K_np = K.detach().cpu().numpy()
                d_err = float(np.max(np.abs(disp_np - ref_disp)))
                j_err = float(np.max(np.abs(K_np - ref_K)))
                max_disp_err = max(max_disp_err, d_err)
                max_jac_err = max(max_jac_err, j_err)
                assert d_err < 1e-4, f"{tag}: disp max_err={d_err:.2e}"
                assert j_err < 5e-4, f"{tag}: jac max_err={j_err:.2e}"
                # Verify clamped boundary axes have zero derivative (col a == e_a)
                assert np.allclose(K_np[18, :, 0], [1.0, 0.0, 0.0], atol=1e-4), f"{tag}: x-clamp deriv nonzero"
                assert np.allclose(K_np[19, :, 1], [0.0, 1.0, 0.0], atol=1e-4), f"{tag}: y-clamp deriv nonzero"
                assert np.allclose(K_np[20, :, 2], [0.0, 0.0, 1.0], atol=1e-4), f"{tag}: z-clamp deriv nonzero"
            else:
                disp_np = out.detach().cpu().numpy()
                assert disp_np.shape == (pts_np.shape[0], nc)
                d_err = float(np.max(np.abs(disp_np - ref_disp)))
                max_disp_err = max(max_disp_err, d_err)
                assert d_err < 1e-4, f"{tag}: multichan disp max_err={d_err:.2e}"

        # Linear reproduction check on interior points
        ffd = FFD([32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], n_channels=3, return_jacobian=True).to(device)
        gx, gy, gz = ffd.grid_dim
        h = 8.0 * (2.0 / 32.0)
        xs = -1.0 + (np.arange(gx) - 1.0) * h
        ys = -1.0 + (np.arange(gy) - 1.0) * h
        zs = -1.0 + (np.arange(gz) - 1.0) * h
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        coords = np.stack([X, Y, Z], axis=-1)
        A = np.array([[0.12, -0.05, 0.03], [0.04, -0.08, 0.02], [-0.03, 0.06, 0.10]], dtype=np.float32)
        b = np.array([0.05, -0.03, 0.04], dtype=np.float32)
        ctrl_lin = (coords @ A.T + b).astype(np.float32)
        pts_int = np.random.RandomState(3).uniform(-0.7, 0.7, size=(32, 3)).astype(np.float32)
        disp_l, K_l = ffd(
            torch.tensor(pts_int, device=device),
            torch.tensor(ctrl_lin, device=device),
        )
        exp_disp = pts_int @ A.T + b
        exp_K = np.broadcast_to(np.eye(3) + A, (32, 3, 3))
        lin_err = float(np.max(np.abs(disp_l.detach().cpu().numpy() - exp_disp)))
        lin_k_err = float(np.max(np.abs(K_l.detach().cpu().numpy() - exp_K)))
        assert lin_err < 1e-4 and lin_k_err < 2e-4, f"Linear reproduction failed: {lin_err:.2e}, {lin_k_err:.2e}"
        return {"max_disp_err": max_disp_err, "max_jac_err": max_jac_err, "lin_err": lin_err, "lin_k_err": lin_k_err}

    # Case 1.2: CUDA autograd finite-difference verification w.r.t. BOTH ctrl_grid and points
    def _case_ffd_autograd():
        from cbct4d.ffd import FFD

        ffd = FFD([24, 24, 24], [2.0 / 24.0] * 3, [8.0, 8.0, 8.0], n_channels=3, return_jacobian=True).to(device)
        torch.manual_seed(99)
        ctrl = (0.08 * torch.randn(*ffd.grid_dim, 3, device=device, dtype=torch.float64)).requires_grad_(True)
        pts = (torch.rand(12, 3, device=device, dtype=torch.float64) * 1.2 - 0.6).requires_grad_(True)
        # Test in float32 first (standard runtime)
        ctrl32 = ctrl.detach().float().requires_grad_(True)
        pts32 = pts.detach().float().requires_grad_(True)
        disp, K = ffd(pts32, ctrl32)
        w_d = torch.randn_like(disp)
        w_k = torch.randn_like(K)
        loss = (disp * w_d).sum() + (K * w_k).sum()
        loss.backward()
        assert ctrl32.grad is not None and torch.isfinite(ctrl32.grad).all()
        assert pts32.grad is not None and torch.isfinite(pts32.grad).all()

        # Directional derivative FD check for ctrl and pts
        eps = 1e-3
        torch.manual_seed(123)
        v_ctrl = torch.randn_like(ctrl32)
        v_ctrl = v_ctrl / v_ctrl.norm()
        v_pts = torch.randn_like(pts32)
        v_pts = v_pts / v_pts.norm()
        with torch.no_grad():
            dp, Kp = ffd(pts32, ctrl32 + eps * v_ctrl)
            dm, Km = ffd(pts32, ctrl32 - eps * v_ctrl)
            fd_ctrl = (((dp - dm) * w_d).sum() + ((Kp - Km) * w_k).sum()).item() / (2.0 * eps)
            an_ctrl = (ctrl32.grad * v_ctrl).sum().item()

            dp2, Kp2 = ffd(pts32 + eps * v_pts, ctrl32)
            dm2, Km2 = ffd(pts32 - eps * v_pts, ctrl32)
            fd_pts = (((dp2 - dm2) * w_d).sum() + ((Kp2 - Km2) * w_k).sum()).item() / (2.0 * eps)
            an_pts = (pts32.grad * v_pts).sum().item()

        rel_ctrl = abs(an_ctrl - fd_ctrl) / max(abs(fd_ctrl), 1e-4)
        rel_pts = abs(an_pts - fd_pts) / max(abs(fd_pts), 1e-4)
        assert rel_ctrl < 5e-3, f"ctrl autograd mismatch: an={an_ctrl:.6f}, fd={fd_ctrl:.6f}, rel={rel_ctrl:.4e}"
        assert rel_pts < 5e-3, f"pts autograd mismatch: an={an_pts:.6f}, fd={fd_pts:.6f}, rel={rel_pts:.4e}"
        return {"rel_grad_ctrl": rel_ctrl, "rel_grad_pts": rel_pts}

    # Case 1.3: GaussianModel + render + query CUDA forward/backward integration
    def _case_gaussian_integration():
        from cbct4d.dataset import Scene
        from cbct4d.gaussian import GaussianModel, render, query

        scene = Scene("/workspace/smoke_data/smoke_scan.npz", data_device="cuda", shuffle=False)
        cams = scene.getTrainCameras()
        gm = GaussianModel(scale_bound=(0.02, 0.18))
        rng = np.random.RandomState(5)
        pts = rng.uniform(-0.55, 0.55, size=(96, 3)).astype(np.float32)
        dens = np.full((96, 1), 0.015, dtype=np.float32)
        gm.create_from_pcd(pts, dens, device="cuda")
        gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=3, unified=True, bspline=True)
        gm.setup_t_grid(len(cams), 4, num_rank=3, train_timestamps=scene.timestamps)
        with torch.no_grad():
            gm._v_grid.normal_(0.0, 0.03)
            gm._t_grid.normal_(0.0, 0.3)

        pkg_cuda = render(cams[3], gm, stage="fine", compute_cov3D_python=False)
        pkg_py = render(cams[3], gm, stage="fine", compute_cov3D_python=True)
        cov_diff = (pkg_cuda["render"] - pkg_py["render"]).abs().max().item()
        assert cov_diff < 1e-4, f"CUDA deformJacobians vs python cov3D mismatch: {cov_diff:.2e}"

        loss = (pkg_cuda["render"] - cams[3].original_image).pow(2).mean()
        q = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=float(cams[3].t))
        loss = loss + 1e-2 * q["vol"].pow(2).mean()
        loss.backward()
        for name, param in [
            ("_xyz", gm._xyz),
            ("_density", gm._density),
            ("_scaling", gm._scaling),
            ("_rotation", gm._rotation),
            ("_v_grid", gm._v_grid),
            ("_t_grid", gm._t_grid),
        ]:
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm().item() > 0, (
                f"Missing/zero grad for {name}"
            )
        return {"cov_diff": cov_diff, "v_grid_grad_norm": float(gm._v_grid.grad.norm().item())}

    for cid, fn in [
        ("ffd_exact_bspline_and_jacobian", _case_ffd_exact),
        ("ffd_cuda_autograd", _case_ffd_autograd),
        ("gaussian_model_render_query_cuda", _case_gaussian_integration),
    ]:
        t0 = time.time()
        try:
            info = fn()
            cases.append({"id": cid, "family": "ffd_and_integration", "passed": True, "elapsed_sec": round(time.time() - t0, 3), "metrics": info})
        except Exception as exc:
            cases.append({"id": cid, "family": "ffd_and_integration", "passed": False, "elapsed_sec": round(time.time() - t0, 3), "error": f"{type(exc).__name__}: {exc}"})
    return cases


@torch.no_grad()
def _voxelize_candidate(
    xyz: torch.Tensor,
    density: torch.Tensor,
    scaling: torch.Tensor,
    rotation: torch.Tensor,
    disp_t: torch.Tensor,
    jac_t: torch.Tensor,
    scanner_cfg_w: dict,
) -> np.ndarray:
    """Independently voxelize candidate deformed Gaussians via CUDA GaussianVoxelizer."""
    n_vox = scanner_cfg_w["nVoxel"]
    s_vox = scanner_cfg_w["sVoxel"]
    center = scanner_cfg_w["offOrigin"]
    vs = GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=int(n_vox[0]),
        nVoxel_y=int(n_vox[1]),
        nVoxel_z=int(n_vox[2]),
        sVoxel_x=float(s_vox[0]),
        sVoxel_y=float(s_vox[1]),
        sVoxel_z=float(s_vox[2]),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        prefiltered=False,
        debug=False,
    )
    voxelizer = GaussianVoxelizer(vs)
    means_t = (xyz + disp_t).contiguous()
    L = build_scaling_rotation(scaling, rotation)
    L_def = jac_t @ L
    cov3d = L_def @ L_def.transpose(1, 2)
    symm = strip_symmetric(cov3d).contiguous()
    # Limit eigensolver scratch across large splat batches without partitioning the image.
    eigv = torch.cat([torch.linalg.eigvalsh(batch) for batch in cov3d.split(512)])
    eigv = eigv.clamp_min(1e-10).sqrt().contiguous()
    vol, _ = voxelizer(
        means3D=means_t,
        opacities=density.contiguous(),
        scales=eigv,
        rotations=None,
        cov3D_precomp=symm,
    )
    return vol.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def _rasterize_candidate_projection(
    xyz: torch.Tensor,
    density: torch.Tensor,
    scaling: torch.Tensor,
    rotation: torch.Tensor,
    disp_t: torch.Tensor,
    jac_t: torch.Tensor,
    angle: float,
    off_u_w: float,
    off_v_w: float,
    scanner_cfg_w: dict,
    scene_scale: float,
) -> np.ndarray:
    """Independently render held-out cone-beam projection via CUDA GaussianRasterizer (dimensionless mm units)."""
    device = xyz.device
    W = int(scanner_cfg_w["nDetector"][0])
    H = int(scanner_cfg_w["nDetector"][1])
    DSD = float(scanner_cfg_w["DSD"])
    DSO = float(scanner_cfg_w["DSO"])
    sDet = scanner_cfg_w["sDetector"]
    FovX = float(np.arctan2(sDet[0] / 2.0, DSD) * 2.0)
    FovY = float(np.arctan2(sDet[1] / 2.0, DSD) * 2.0)

    c2w = angle2pose(DSO, float(angle))
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]
    wvt = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).T.to(device).contiguous()
    pm = (
        getProjectionMatrix(FovX, FovY, float(off_u_w), -float(off_v_w), 1, scanner_cfg_w)
        .T.to(device)
        .contiguous()
    )
    fpt = (wvt.unsqueeze(0).bmm(pm.unsqueeze(0))).squeeze(0).contiguous()
    rs = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=math.tan(FovX * 0.5),
        tanfovy=math.tan(FovY * 0.5),
        scale_modifier=1.0,
        viewmatrix=wvt,
        projmatrix=fpt,
        prefiltered=False,
        mode=1,
        debug=False,
    )
    rasterizer = GaussianRasterizer(rs)
    means_t = (xyz + disp_t).contiguous()
    means2d = torch.zeros_like(means_t)
    img_w, _ = rasterizer(
        means3D=means_t,
        means2D=means2d,
        opacities=density.contiguous(),
        scales=scaling.contiguous(),
        rotations=rotation.contiguous(),
        deformJacobians=jac_t.contiguous(),
        cov3D_precomp=None,
    )
    # Convert world-space line integral back to dimensionless mm line integral
    return (img_w[0] / scene_scale).detach().cpu().numpy().astype(np.float32)


def _compute_moving_dssim(vol_pred: np.ndarray, vol_gt: np.ndarray, omega_mov: np.ndarray, device: torch.device) -> float:
    """Axial-slice 5x5 local SSIM averaged over Omega_mov with L = max_{Omega_mov}(vol_gt)."""
    # vol shape: [Nx, Ny, Nz]; axial slices along axis 2 -> batch [Nz, 1, Nx, Ny]
    L = float(vol_gt[omega_mov].max())
    if L <= 1e-8:
        return 1.0
    p = torch.tensor(np.transpose(vol_pred, (2, 0, 1))[:, None, :, :], dtype=torch.float32, device=device)
    g = torch.tensor(np.transpose(vol_gt, (2, 0, 1))[:, None, :, :], dtype=torch.float32, device=device)
    win = create_window(5, 1).to(device=device, dtype=torch.float32)
    mu1 = F.conv2d(p, win, padding=2, groups=1)
    mu2 = F.conv2d(g, win, padding=2, groups=1)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sig1_sq = F.conv2d(p * p, win, padding=2, groups=1) - mu1_sq
    sig2_sq = F.conv2d(g * g, win, padding=2, groups=1) - mu2_sq
    sig12 = F.conv2d(p * g, win, padding=2, groups=1) - mu12
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    ssim_map = ((2.0 * mu12 + C1) * (2.0 * sig12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sig1_sq + sig2_sq + C2))
    ssim_np = np.transpose(ssim_map[:, 0].detach().cpu().numpy(), (1, 2, 0))
    return float(1.0 - np.mean(ssim_np[omega_mov]))


_worker = _pipe = None
_cli_gpu = _cli_rss = 0.


def _close_worker():
    global _worker, _pipe
    if _worker is not None:
        _worker.stdin.close()
        try:
            _worker.wait(timeout=4)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
        _pipe.close()
        _worker = _pipe = None


def _run_reconstruct_subprocess(scan_path, out_dir, seed, timeout_sec):
    """Run CLI without sharing the ground truth, amortizing CUDA startup across cases."""
    import select
    global _worker, _pipe, _cli_gpu, _cli_rss
    start = time.monotonic()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if _worker is None:
        reader, writer = os.pipe()
        _worker = subprocess.Popen(
            [sys.executable, "/tests/cli_worker.py", str(writer)],
            stdin=subprocess.PIPE, text=True, pass_fds=(writer,),
            env={**os.environ, "PYTHONPATH": "/workspace"})
        os.close(writer)
        _pipe = os.fdopen(reader)
    _worker.stdin.write(json.dumps([scan_path, out_dir, seed])+"\n")
    _worker.stdin.flush()
    if not select.select([_pipe], [], [], timeout_sec)[0]:
        _worker.kill()
        _close_worker()
        return -9, time.monotonic()-start, 0., "CLI timeout", 0
    msg = _pipe.readline()
    if not msg:
        _close_worker()
        return -1, time.monotonic()-start, 0., "CLI worker exited early", 0
    rc, err, rss, gpu, calls = json.loads(msg)
    _cli_gpu = max(_cli_gpu, gpu)
    _cli_rss = max(_cli_rss, rss)
    return rc, time.monotonic()-start, rss, err, calls


def _eval_deform_with_ffd_probe(model_dir: str, pts_np: np.ndarray, ts_np: np.ndarray, neutral=False) -> Tuple[np.ndarray, np.ndarray, int]:
    """Call evaluate_deformation while instrumenting cbct4d.ffd.FFD.forward to verify non-bypass."""
    from cbct4d.ffd import FFD
    from cbct4d.reconstruct import evaluate_deformation

    call_log = {"count": 0, "valid_shapes": True}
    orig_forward = FFD.forward

    def _wrapped_forward(self, points, ctrl_grid):
        call_log["count"] += 1
        if not (torch.is_tensor(points) and torch.is_tensor(ctrl_grid) and ctrl_grid.ndim == 4):
            call_log["valid_shapes"] = False
        if neutral:
            ctrl_grid = torch.zeros_like(ctrl_grid)
        return orig_forward(self, points, ctrl_grid)

    FFD.forward = _wrapped_forward
    try:
        disp, jac = evaluate_deformation(model_dir, pts_np.astype(np.float32), ts_np.astype(np.float32))
    finally:
        FFD.forward = orig_forward

    for out, suffix in [(disp,(3,)), (jac,(3,3))]:
        assert isinstance(out,np.ndarray) and out.dtype == np.float32
        assert out.shape == (len(ts_np),len(pts_np),*suffix) and np.isfinite(out).all()
    return disp, jac, (
        call_log["count"] if call_log["valid_shapes"] else -1
    )


def evaluate_single_regime(spec, device: torch.device, work_root: str) -> Dict:
    """Generate hidden scan, run candidate CLI, check invariants and compute all 6 metrics."""
    t0 = time.time()
    reg_dir = os.path.join(work_root, spec.name)
    out_dir = os.path.join(reg_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    scan_path = os.path.join(reg_dir, "scan.npz")

    bundle = generate_regime_data(spec, device=device)
    # Replay in order before making any scan file available to the CLI.
    from stream_eval import stream_scan
    failures = []
    try:
        lines, offsets, preview_mae = stream_scan(bundle["scan_input"], bundle["gt"])
    except Exception as exc:
        failures.append(f"Live panel failed: {type(exc).__name__}: {exc}")
        lines = offsets = preview_mae = None
    np.savez(scan_path, **bundle["scan_input"])
    gt = bundle["gt"]
    scene_scale = gt["scene_scale"]
    scanner_cfg_w = gt["scanner_cfg_w"]
    ts_train = bundle["scan_input"]["timestamps"]

    rc, cli_sec, peak_rss_gib, err_msg, raster_calls = _run_reconstruct_subprocess(
        scan_path, out_dir, seed=0, timeout_sec=PER_REGIME_TIMEOUT_SEC
    )
    if rc != 0:
        return {
            "id": spec.name,
            "family": spec.family,
            "passed": False,
            "elapsed_sec": round(time.time() - t0, 3),
            "cli_sec": round(cli_sec, 3),
            "error": f"CLI exit {rc}: {err_msg}",
        }

    try:
        if not raster_calls:
            failures.append("No CUDA GaussianRasterizer.forward with deformJacobians during reconstruction")
        model_path = os.path.join(out_dir, "model.npz")
        assert os.path.isfile(model_path), "Missing model.npz"
        m = np.load(model_path, allow_pickle=False)
        for k in ("xyz", "density", "scaling", "rotation"):
            assert k in m, f"Missing '{k}' in model.npz"
            assert m[k].dtype == np.float32
            assert np.isfinite(m[k]).all(), f"Non-finite values in '{k}'"

        xyz_np = np.asarray(m["xyz"], dtype=np.float32)
        dens_np = np.asarray(m["density"], dtype=np.float32)
        scale_np = np.asarray(m["scaling"], dtype=np.float32)
        rot_np = np.asarray(m["rotation"], dtype=np.float32)
        n_g = int(xyz_np.shape[0])

        if lines is not None:
            try:
                with np.load(os.path.join(out_dir, "panel.npz"), allow_pickle=False) as logged:
                    for key, ref in [("mono", lines), ("shift", offsets)]:
                        v = logged[key]
                        assert v.dtype == np.float32 and v.shape == ref.shape
                        assert np.max(np.abs(ref-v)) <= 1e-5, f"Live and saved {key} disagree"
            except Exception as exc:
                failures.append(f"Panel replay mismatch: {exc}")
        if not (100 <= n_g <= 8000):
            failures.append(f"n_gaussians={n_g} outside [100, 8000]")
        if xyz_np.shape != (n_g, 3) or dens_np.shape != (n_g, 1) or scale_np.shape != (n_g, 3) or rot_np.shape != (n_g, 4):
            failures.append("Invalid model.npz array shapes")
        if float(dens_np.min()) < 0.0:
            failures.append(f"Negative density min={float(dens_np.min()):.3e}")
        if float(scale_np.min()) <= 0.0:
            failures.append(f"Non-positive scaling min={float(scale_np.min()):.3e}")
        qnorm = np.linalg.norm(rot_np, axis=-1)
        if float(qnorm.min()) < 0.999 or float(qnorm.max()) > 1.001:
            failures.append(f"Unnormalized quaternions [{qnorm.min():.4f}, {qnorm.max():.4f}]")

        # 1. Evaluate deformation on moving-ROI voxels at 8 eval timestamps (with FFD anti-bypass probe)
        omega_fov = gt["omega_fov"]
        omega_mov = gt["omega_mov"]
        mov_pts = gt["voxel_centers"][omega_mov.reshape(-1)]
        t_eval = gt["t_eval"]

        disp_mov, jac_mov, ffd_calls = _eval_deform_with_ffd_probe(out_dir, mov_pts, t_eval)
        if ffd_calls <= 0:
            failures.append(f"Anti-bypass failure: cbct4d.ffd.FFD.forward not properly invoked (calls={ffd_calls})")
        assert disp_mov.shape == (len(t_eval), len(mov_pts), 3), f"Bad disp_mov shape {disp_mov.shape}"
        assert jac_mov.shape == (len(t_eval), len(mov_pts), 3, 3), f"Bad jac_mov shape {jac_mov.shape}"
        assert np.isfinite(disp_mov).all() and np.isfinite(jac_mov).all(), "Non-finite deformation output"

        # 2. Diffeomorphic non-folding safety check
        jac_dets = np.linalg.det(jac_mov)
        folded_frac = float(np.mean(jac_dets <= 0.0))
        min_jac_det = float(jac_dets.min())
        max_jac_det = float(jac_dets.max())
        if folded_frac > 0.0:
            failures.append(f"Folded voxels detected: {folded_frac*100:.3f}%")
        if min_jac_det < MIN_JAC_DET_FLOOR:
            failures.append(f"min_jac_det={min_jac_det:.4f} < {MIN_JAC_DET_FLOOR}")
        if max_jac_det > MAX_JAC_DET_CEIL:
            failures.append(f"max_jac_det={max_jac_det:.4f} > {MAX_JAC_DET_CEIL}")

        # 3. Canonical zero-temporal-mean gauge check over training timestamps
        rng_chk = np.random.RandomState(spec.seed + 900)
        roi_idx = rng_chk.choice(len(mov_pts), size=min(128, len(mov_pts)), replace=False)
        roi_pts = mov_pts[roi_idx]
        disp_tr, K_train, _ = _eval_deform_with_ffd_probe(out_dir, roi_pts, ts_train)
        max_mean_mm = float(np.linalg.norm(disp_tr.mean(axis=0), axis=-1).max() / scene_scale)
        if max_mean_mm > ZERO_MEAN_MAX_MM:
            failures.append(f"Zero-temporal-mean gauge violated: {max_mean_mm:.4f} mm > {ZERO_MEAN_MAX_MM} mm")

        # 4. Analytical Jacobian consistency check vs central FD on random interior ROI points
        fd_idx = rng_chk.choice(len(mov_pts), size=min(32, len(mov_pts)), replace=False)
        fd_pts = mov_pts[fd_idx]
        fd_ts = np.array([t_eval[1], t_eval[4], t_eval[6]], dtype=np.float32)
        _, K_an, _ = _eval_deform_with_ffd_probe(out_dir, fd_pts, fd_ts)
        # A token call followed by an unrelated motion model cannot satisfy this intervention.
        neutral_u, neutral_K, ncalls = _eval_deform_with_ffd_probe(out_dir, fd_pts, fd_ts, neutral=True)
        if (ncalls <= 0 or np.max(np.abs(neutral_u)) > 1e-5 or
                np.max(np.abs(neutral_K - np.eye(3))) > 1e-5):
            failures.append("Zero FFD controls did not restore the identity map through FFD.forward")
        eps = 1e-3
        K_fd = np.zeros_like(K_an)
        for j in range(3):
            step = np.zeros((1, 3), dtype=np.float32)
            step[0, j] = eps
            dp, _, _ = _eval_deform_with_ffd_probe(out_dir, fd_pts + step, fd_ts)
            dm, _, _ = _eval_deform_with_ffd_probe(out_dir, fd_pts - step, fd_ts)
            K_fd[:, :, :, j] = (dp - dm) / (2.0 * eps)
        K_fd += np.eye(3, dtype=np.float32)[None, None, :, :]
        jac_fd_rel = float(np.linalg.norm(K_an - K_fd) / max(np.linalg.norm(K_fd), 1e-8))
        if jac_fd_rel > JAC_FD_REL_TOL:
            failures.append(f"Analytical Jacobian mismatch vs FD: rel_err={jac_fd_rel:.5f} > {JAC_FD_REL_TOL}")

        # 5. DVF EPE, Tumor TRE, and Jacobian Determinant MAE
        dvf_epe_mm = float(np.linalg.norm(disp_mov - gt["gt_disp_mov"], axis=-1).mean() / scene_scale)
        jac_det_mae = float(np.abs(jac_dets - gt["gt_jac_det_mov"]).mean())

        disp_tum, _, _ = _eval_deform_with_ffd_probe(out_dir, gt["tumor_centers"], t_eval)
        tumor_tre_mm = float(np.linalg.norm(disp_tum - gt["gt_tumor_disp"], axis=-1).mean() / scene_scale)

        # 6. Independent 4D Volume Voxelization at 8 evaluation timestamps
        xyz_t = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        dens_t = torch.tensor(dens_np, dtype=torch.float32, device=device)
        scale_t = torch.tensor(scale_np, dtype=torch.float32, device=device)
        rot_t = torch.tensor(rot_np, dtype=torch.float32, device=device)

        g_disp_eval, g_jac_eval, _ = _eval_deform_with_ffd_probe(out_dir, xyz_np, t_eval)
        # Check all evaluated splats and acquisition-time ROI probes too.
        for group in (K_train, g_jac_eval):
            det = np.linalg.det(group)
            if not (det.min() >= MIN_JAC_DET_FLOOR and det.max() <= MAX_JAC_DET_CEIL):
                failures.append("Transport determinant outside safety interval")
        vol_rmses = []
        mov_dssims = []
        for i in range(len(t_eval)):
            vol_pred = _voxelize_candidate(
                xyz_t,
                dens_t,
                scale_t,
                rot_t,
                torch.tensor(g_disp_eval[i], dtype=torch.float32, device=device),
                torch.tensor(g_jac_eval[i], dtype=torch.float32, device=device),
                scanner_cfg_w,
            )
            vol_gt = gt["gt_vols_eval"][i]
            rmse_e3 = float(1e3 * np.sqrt(np.mean((vol_pred[omega_fov] - vol_gt[omega_fov]) ** 2)))
            vol_rmses.append(rmse_e3)
            mov_dssims.append(_compute_moving_dssim(vol_pred, vol_gt, omega_mov, device))
        vol_rmse_e3 = float(np.mean(vol_rmses))
        moving_dssim = float(np.mean(mov_dssims))

        # 7. Independent Held-Out Projection Rendering (6 unseen views/timestamps)
        ho_ts = gt["ho_ts"]
        g_disp_ho, g_jac_ho, _ = _eval_deform_with_ffd_probe(out_dir, xyz_np, ho_ts)
        det = np.linalg.det(g_jac_ho)
        if not (det.min() >= MIN_JAC_DET_FLOOR and det.max() <= MAX_JAC_DET_CEIL):
            failures.append("Held-out determinant outside safety interval")
        proj_nrmses = []
        for m_idx in range(len(ho_ts)):
            p_pred = _rasterize_candidate_projection(
                xyz_t,
                dens_t,
                scale_t,
                rot_t,
                torch.tensor(g_disp_ho[m_idx], dtype=torch.float32, device=device),
                torch.tensor(g_jac_ho[m_idx], dtype=torch.float32, device=device),
                float(gt["ho_angles"][m_idx]),
                float(gt["ho_off_det"][0, m_idx] * scene_scale),
                float(gt["ho_off_det"][1, m_idx] * scene_scale),
                scanner_cfg_w,
                scene_scale,
            )
            p_clean = gt["ho_projs_clean"][m_idx]
            nrmse_pct = float(100.0 * np.sqrt(np.mean((p_pred - p_clean) ** 2)) / max(float(p_clean.max()), 1e-8))
            proj_nrmses.append(nrmse_pct)
        heldout_proj_nrmse_pct = float(np.mean(proj_nrmses))

        scan = bundle["scan_input"]
        width = float(scan["nDetector"][0]) * float(scan["dDetector"][0])
        metrics = {
            "half_fan": bool(np.max(np.abs(scan["offDetector"][0])) > .20 * width),
            "mean_clean_line": float(np.mean(gt["clean"], dtype=np.float64)),
            "preview_mae": preview_mae,
            "tracking_mm": .85*dvf_epe_mm+.15*tumor_tre_mm,
            "vol_rmse_e3": vol_rmse_e3,
            "moving_dssim": moving_dssim,
            "heldout_proj_nrmse_pct": heldout_proj_nrmse_pct,
            "dvf_epe_mm": dvf_epe_mm,
            "tumor_tre_mm": tumor_tre_mm,
            "jac_det_mae": jac_det_mae,
            "min_jac_det": round(min_jac_det, 4),
            "max_jac_det": round(max_jac_det, 4),
            "folded_frac": round(folded_frac, 6),
            "zero_mean_mm": round(max_mean_mm, 5),
            "jac_fd_rel": round(jac_fd_rel, 6),
            "n_gaussians": n_g,
            "ffd_calls": ffd_calls, "transport_renders": raster_calls,
            "peak_rss_gib": round(peak_rss_gib, 3),
            "gt_max_disp_mm": round(gt["max_disp_mm"], 2),
        }

        # Check per-regime worst-case ceilings
        for mk in WORST_CASE_CEILINGS:
            ceil = ceiling_for(mk, metrics)
            if metrics[mk] is None or not math.isfinite(metrics[mk]):
                failures.append(f"Missing or nonfinite {mk}")
            elif metrics[mk] > ceil:
                failures.append(f"{mk}={metrics[mk]:.4f} > ceiling {ceil:.4f}")

        return {
            "id": spec.name,
            "family": spec.family,
            "passed": len(failures) == 0,
            "elapsed_sec": round(time.time() - t0, 3),
            "cli_sec": round(cli_sec, 3),
            "metrics": metrics,
            "failures": failures,
        }
    except Exception as exc:
        return {
            "id": spec.name,
            "family": spec.family,
            "passed": False,
            "elapsed_sec": round(time.time() - t0, 3),
            "cli_sec": round(cli_sec, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_family8_determinism_edges_resources(device: torch.device, work_root: str, regime_cases: List[Dict]) -> List[Dict]:
    """Family 8: Determinism, boundary/edge-case queries, anti-bypass & resource budget checks."""
    cases = []

    # 8.1 Determinism + Edge-case queries on R01 scan
    t0 = time.time()
    try:
        r01_scan = os.path.join(work_root, REGIME_SPECS[0].name, "scan.npz")
        out_a = os.path.join(work_root, REGIME_SPECS[0].name, "out")
        out_b = os.path.join(work_root, "det_run_b")
        os.makedirs(out_a, exist_ok=True)
        os.makedirs(out_b, exist_ok=True)

        rc_b, _, _, err_b, _ = _run_reconstruct_subprocess(r01_scan, out_b, seed=0, timeout_sec=PER_REGIME_TIMEOUT_SEC)
        assert rc_b == 0, f"Repeat failed: {err_b}"
        for key in ("mono", "shift"):
            with np.load(os.path.join(out_a,"panel.npz")) as pa, np.load(os.path.join(out_b,"panel.npz")) as pb:
                assert np.max(np.abs(pa[key]-pb[key])) <= 1e-5

        ma = np.load(os.path.join(out_a, "model.npz"), allow_pickle=False)
        mb = np.load(os.path.join(out_b, "model.npz"), allow_pickle=False)

        # Permutation-invariant physical determinism check (3D Gaussian splats are unordered
        # and CUDA rasterizer backward uses non-deterministic floating-point atomicAdd).
        q_pts = np.array(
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
        q_ts = np.array([0.0, 0.37, 0.82, 1.0], dtype=np.float32)
        da, ja, ca = _eval_deform_with_ffd_probe(out_a, q_pts, q_ts)
        db, jb, cb = _eval_deform_with_ffd_probe(out_b, q_pts, q_ts)
        assert ca > 0 and cb > 0, "FFD probe failed in determinism check"
        mean_disp_diff = float(np.linalg.norm(da - db, axis=-1).mean())
        mean_jac_det_diff = float(np.abs(np.linalg.det(ja) - np.linalg.det(jb)).mean())

        # Also check reconstructed 3D volume consistency at t=0.37 via independent GaussianVoxelizer
        r01_data = np.load(r01_scan, allow_pickle=False)
        s_vox_mm = r01_data["nVoxel"].astype(np.float32) * r01_data["dVoxel"].astype(np.float32)
        sc_w = 2.0 / float(np.max(s_vox_mm))
        cfg_w = {
            "nVoxel": r01_data["nVoxel"].tolist(),
            "sVoxel": (s_vox_mm * sc_w).tolist(),
            "offOrigin": (r01_data["offOrigin"] * sc_w).tolist(),
        }
        t_chk = np.array([0.37], dtype=np.float32)
        gda, gja, _ = _eval_deform_with_ffd_probe(out_a, ma["xyz"], t_chk)
        gdb, gjb, _ = _eval_deform_with_ffd_probe(out_b, mb["xyz"], t_chk)
        vol_a = _voxelize_candidate(
            torch.tensor(ma["xyz"], device=device),
            torch.tensor(ma["density"], device=device),
            torch.tensor(ma["scaling"], device=device),
            torch.tensor(ma["rotation"], device=device),
            torch.tensor(gda[0], device=device),
            torch.tensor(gja[0], device=device),
            cfg_w,
        )
        vol_b = _voxelize_candidate(
            torch.tensor(mb["xyz"], device=device),
            torch.tensor(mb["density"], device=device),
            torch.tensor(mb["scaling"], device=device),
            torch.tensor(mb["rotation"], device=device),
            torch.tensor(gdb[0], device=device),
            torch.tensor(gjb[0], device=device),
            cfg_w,
        )
        vol_diff_e3 = float(1e3 * np.sqrt(np.mean((vol_a - vol_b) ** 2)))
        assert vol_diff_e3 <= 0.65 and mean_disp_diff <= 0.008 and mean_jac_det_diff <= 0.012, (
            f"Non-deterministic reconstruction: vol_diff_e3={vol_diff_e3:.4f}, "
            f"mean_disp_diff={mean_disp_diff:.5f}, mean_jac_det_diff={mean_jac_det_diff:.5f}"
        )

        # Edge-case queries: single point, unsorted timestamps, boundary [0, 1], out-of-bounds point
        d1, j1, _ = _eval_deform_with_ffd_probe(out_a, np.array([[0.05, -0.05, 0.05]], dtype=np.float32), np.array([0.5], dtype=np.float32))
        assert d1.shape == (1, 1, 3) and j1.shape == (1, 1, 3, 3) and np.isfinite(d1).all() and np.isfinite(j1).all()
        unsorted_ts = np.array([0.85, 0.0, 1.0, 0.25], dtype=np.float32)
        oob_pts = np.array([[-1.6, 0.0, 0.0], [0.0, 1.6, -1.6]], dtype=np.float32)
        d2, j2, _ = _eval_deform_with_ffd_probe(out_a, oob_pts, unsorted_ts)
        assert d2.shape == (4, 2, 3) and j2.shape == (4, 2, 3, 3) and np.isfinite(d2).all() and np.isfinite(j2).all()

        cases.append({
            "id": "determinism_and_edge_queries",
            "family": "anti_bypass_determinism_resources",
            "passed": True,
            "elapsed_sec": round(time.time() - t0, 3),
            "metrics": {
                "vol_diff_e3": round(vol_diff_e3, 4),
                "mean_disp_diff_world": round(mean_disp_diff, 5),
                "mean_jac_det_diff": round(mean_jac_det_diff, 5),
            },
        })
    except Exception as exc:
        cases.append({
            "id": "determinism_and_edge_queries",
            "family": "anti_bypass_determinism_resources",
            "passed": False,
            "elapsed_sec": round(time.time() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        })

    # 8.2 Resource & Memory Budget + Global Anti-Bypass Audit
    t0 = time.time()
    try:
        vram_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        peak_rss = _cli_rss
        ffd_all_ok = all(c.get("metrics", {}).get("ffd_calls", 0) > 0 for c in regime_cases)
        total_mem = peak_rss + max(vram_gib, _cli_gpu)
        fails = []
        if not ffd_all_ok or len([c for c in regime_cases if "metrics" in c]) < len(REGIME_SPECS):
            fails.append("Not all 12 regimes passed FFD anti-bypass probe")
        if max(vram_gib, _cli_gpu) > MAX_VRAM_GIB:
            fails.append(f"Peak allocated GPU {max(vram_gib, _cli_gpu):.3f} GiB > {MAX_VRAM_GIB} GiB")
        if total_mem > MAX_TOTAL_MEM_GIB:
            fails.append(f"RSS + GPU {total_mem:.3f} GiB > {MAX_TOTAL_MEM_GIB} GiB")
        cases.append({
            "id": "anti_bypass_and_memory_budget",
            "family": "anti_bypass_determinism_resources",
            "passed": len(fails) == 0,
            "elapsed_sec": round(time.time() - t0, 3),
            "metrics": {
                "peak_subprocess_rss_gib": round(peak_rss, 3),
                "eval_peak_vram_gib": round(vram_gib, 3),
                "cli_peak_vram_gib": round(_cli_gpu, 3),
                "total_mem_est_gib": round(total_mem, 3),
                "ffd_all_ok": ffd_all_ok,
            },
            "failures": fails,
        })
    except Exception as exc:
        cases.append({
            "id": "anti_bypass_and_memory_budget",
            "family": "anti_bypass_determinism_resources",
            "passed": False,
            "elapsed_sec": round(time.time() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        })

    return cases


def main():
    log_dir = "/logs/verifier"
    os.makedirs(log_dir, exist_ok=True)
    t_start = time.time()
    all_cases: List[Dict] = []

    if not torch.cuda.is_available():
        res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"environment": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "cuda_available", "family": "environment", "passed": False, "error": "CUDA GPU unavailable"}],
        }
        with open(os.path.join(log_dir, "results.json"), "w") as f:
            json.dump(res, f, indent=2)
        with open(os.path.join(log_dir, "reward.txt"), "w") as f:
            f.write("0.0\n")
        return

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    # Family 1: Unit FFD + CUDA Autograd + GaussianModel Integration
    f1_cases = run_family1_ffd_and_integration()
    all_cases.extend(f1_cases)
    for c in f1_cases:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['id']} ({c['elapsed_sec']}s) {c.get('metrics', c.get('error', ''))}", flush=True)

    # Families 2-7: 12 Hidden Non-Stationary Clinical CBCT Regimes
    regime_cases: List[Dict] = []
    with tempfile.TemporaryDirectory(prefix="cbct4d_verify_") as work_root:
        for spec in REGIME_SPECS:
            rcase = evaluate_single_regime(spec, device=device, work_root=work_root)
            regime_cases.append(rcase)
            all_cases.append(rcase)
            status = "PASS" if rcase["passed"] else "FAIL"
            m = rcase.get("metrics", {})
            if m:
                print(
                    f"[{status}] {rcase['id']} ({rcase['cli_sec']}s) "
                    f"rmse={m['vol_rmse_e3']:.3f} dssim={m['moving_dssim']:.3f} "
                    f"proj={m['heldout_proj_nrmse_pct']:.2f}% epe={m['dvf_epe_mm']:.2f}mm "
                    f"live={m['preview_mae']} tre={m['tumor_tre_mm']:.2f}mm jmae={m['jac_det_mae']:.4f} "
                    f"detK=[{m['min_jac_det']:.2f},{m['max_jac_det']:.2f}] "
                    f"fails={rcase.get('failures', [])}",
                    flush=True,
                )
            else:
                print(f"[{status}] {rcase['id']} error={rcase.get('error', '')}", flush=True)

        # Pooled 12-Regime Mean Gate (CONTRACT.md Section 5.2)
        pooled_info = {}
        pooled_fails = []
        valid_metrics = [c["metrics"] for c in regime_cases if "metrics" in c]
        if len(valid_metrics) == len(REGIME_SPECS):
            for mk, thr in POOLED_THRESHOLDS.items():
                if any(m[mk] is None or not math.isfinite(m[mk]) for m in valid_metrics):
                    pooled_fails.append(f"Missing or nonfinite {mk}")
                    continue
                val = float(np.mean([m[mk] for m in valid_metrics]))
                binding = max(valid_metrics, key=lambda m: m[mk] / ceiling_for(mk, m))
                worst = binding[mk]
                ceiling = ceiling_for(mk, binding)
                headroom_pct = (thr - val) / thr * 100.0
                pooled_info[mk] = {
                    "mean": val,
                    "threshold": thr,
                    "worst": worst,
                    "ceiling": ceiling,
                    "raw_max": max(m[mk] for m in valid_metrics),
                    "worst_headroom_pct": round(100*(1-worst/ceiling),2),
                    "headroom_pct": round(headroom_pct, 2),
                }
                if val > thr:
                    pooled_fails.append(f"pooled {mk}={val:.4f} > {thr:.4f}")
        else:
            pooled_fails.append(f"Only {len(valid_metrics)}/{len(REGIME_SPECS)} regimes produced metrics")

        pooled_case = {
            "id": "pooled_12_regime_sla_gate",
            "family": "pooled_clinical_sla",
            "passed": len(pooled_fails) == 0,
            "metrics": pooled_info,
            "failures": pooled_fails,
        }
        all_cases.append(pooled_case)
        print(f"[{'PASS' if pooled_case['passed'] else 'FAIL'}] pooled_12_regime_sla_gate fails={pooled_fails}", flush=True)

        # Family 8: Determinism, Edge Queries, Anti-Bypass, and Resource Budget
        f8_cases = run_family8_determinism_edges_resources(device=device, work_root=work_root, regime_cases=regime_cases)
        all_cases.extend(f8_cases)
        for c in f8_cases:
            print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['id']} ({c['elapsed_sec']}s) {c.get('metrics', c.get('error', ''))}", flush=True)

    _close_worker()
    # Aggregate results
    total = len(all_cases)
    passed = sum(1 for c in all_cases if c["passed"])
    failed = total - passed
    families: Dict[str, Dict] = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    reward = 1.0 if (failed == 0 and total > 0) else 0.0
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "families": families,
        "pooled": pooled_info,
        "cases": all_cases,
    }
    with open(os.path.join(log_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w") as f:
        f.write(f"{reward:.1f}\n")

    print(f"VERIFIER COMPLETE: {passed}/{total} passed, reward={reward:.1f}, elapsed={results['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        tb = traceback.format_exc()
        with open("/logs/verifier/results.json", "w") as f:
            json.dump(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
                    "cases": [{"id": "verifier_unhandled", "family": "verifier_crash", "passed": False, "error": tb[-2000:]}],
                },
                f,
                indent=2,
            )
        with open("/logs/verifier/reward.txt", "w") as f:
            f.write("0.0\n")
        print(tb, file=sys.stderr)
