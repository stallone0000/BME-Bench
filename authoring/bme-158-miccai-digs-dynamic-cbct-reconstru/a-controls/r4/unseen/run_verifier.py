"""Independent mass-transport verifier for Dynamic 4D Cone-Beam CT Reconstruction.

Implements all mandatory checks from CONTRACT.md:
  - Unit FFD float64 reference (isotropic, anisotropic, shifted origin, OOB clamped, 10-ch, affine)
  - FFD CUDA autograd directional derivatives
  - GaussianModel + render (2 covariance paths) + query joint gradient integration
  - PanelStream live sequential replay, causality, cross-scan isolation, and panel.npz parity
  - Reusable persistent CLI worker execution with GaussianRasterizer CUDA deformJacobians instrumentation
  - evaluate_deformation edge cases, FFD.forward anti-bypass & zero-lattice counterfactual
  - 12 non-stationary clinical dynamic CBCT regimes across 6 adversarial families
  - Hard physical invariants (FD Jacobian consistency, canonical zero-temporal-mean gauge, diffeomorphic safety)
  - Independent volume (GaussianVoxelizer) and held-out projection (GaussianRasterizer) rendering
  - Dual-lock quantitative SLAs (pooled mean AND per-scan worst case, including five-view peak error)
  - Repeatability check (same scan, seed=0) and resource budget (RSS + CUDA <= 3 GiB, each CUDA <= 2 GiB)
"""
import gc
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Tuple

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
from cbct4d.dataset.cameras import Camera
from cbct4d.utils.gaussian_utils import build_scaling_rotation, strip_symmetric

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phantom_sim import get_12_regime_specs, generate_hidden_case


# CONTRACT §5.2 Dual-Lock Limits
LIMITS_MEAN = {
    "vol_rmse_e3": 0.6,
    "moving_dssim": 0.0425,
    "heldout_proj_nrmse_pct": 0.6,
    "tracking_mm": 0.233,
    "preview_peak5": 0.00957,
    "jac_det_mae": 0.00645
}

LIMITS_SCAN = {
    "vol_rmse_e3": 0.622,
    "moving_dssim": 0.046,
    "heldout_proj_nrmse_pct": 0.65,
    "tracking_mm": 0.271,
    "preview_peak5": 0.0106,
    "jac_det_mae": 0.00855
}

HALF_FAN_LIMITS = {
    "vol_rmse_e3": 0.669,
    "moving_dssim": 0.0485,
    "heldout_proj_nrmse_pct": 0.76,
    "tracking_mm": 0.355,
    "preview_peak5": 0.0088,
    "jac_det_mae": 0.0094
}

SHORT_ARC_LIMITS = {
    "tracking_mm": 0.265,
    "jac_det_mae": 0.00745,
    "preview_peak5": 0.0109
}

HIGH_LAG_LIMITS = {
    "preview_peak5": 0.01535
}


def scan_limit(metric, half_fan, short_arc, high_lag, nt):
    if high_lag and metric in HIGH_LAG_LIMITS:
        return HIGH_LAG_LIMITS[metric]
    if short_arc and metric in SHORT_ARC_LIMITS:

        # Mean inter-exposure interval relative to a 48-view scan.
        if metric == "tracking_mm":
            return SHORT_ARC_LIMITS[metric] * 47 / (nt - 1)
        return SHORT_ARC_LIMITS[metric]
    if half_fan and metric in HALF_FAN_LIMITS:
        return HALF_FAN_LIMITS[metric]
    return LIMITS_SCAN[metric]


CLI_TIMEOUT_SEC = 180.0
MAX_TOTAL_MEM_BYTES = 3 * (1024**3)
MAX_CUDA_MEM_BYTES = 2 * (1024**3)


# ---------------------------------------------------------------------------
# Reference math helpers
# ---------------------------------------------------------------------------
def _bspline_basis_f64(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform cubic B-spline basis B_l(u) and derivative B'_l(u) for l=0..3 in float64."""
    u2 = u * u
    u3 = u2 * u
    om = 1.0 - u
    B = np.stack(
        [
            (om * om * om) / 6.0,
            (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
            (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
            u3 / 6.0,
        ],
        axis=-1,
    )
    dB = np.stack(
        [
            -0.5 * om * om,
            1.5 * u2 - 2.0 * u,
            -1.5 * u2 + u + 0.5,
            0.5 * u2,
        ],
        axis=-1,
    )
    return B, dB


def ffd_reference_f64(
    points: np.ndarray,
    ctrl_grid: np.ndarray,
    n_voxel,
    d_voxel,
    grid_spacing,
    off_origin=(0.0, 0.0, 0.0),
    return_jacobian: bool = True,
):
    """Exact float64 reference implementation of CONTRACT §3.1 FFD."""
    pts = np.asarray(points, dtype=np.float64)
    ctrl = np.asarray(ctrl_grid, dtype=np.float64)
    P = pts.shape[0]
    C = ctrl.shape[-1]
    dims = [int(math.ceil(nv / sp)) + 3 for nv, sp in zip(n_voxel, grid_spacing)]
    assert tuple(ctrl.shape[:3]) == tuple(dims), f"Shape mismatch {ctrl.shape[:3]} vs {dims}"

    origin_min = [
        float(off_origin[a]) - 0.5 * float(n_voxel[a]) * float(d_voxel[a])
        for a in range(3)
    ]
    h = [float(grid_spacing[a]) * float(d_voxel[a]) for a in range(3)]

    idx_list = []
    B_list = []
    dB_list = []
    clamped = []
    for a in range(3):
        lo = 1.0
        hi = float(dims[a]) - 2.0 - 1e-5
        p_raw = (pts[:, a] - origin_min[a]) / h[a] + 1.0
        is_clamped = (p_raw < lo) | (p_raw > hi)
        p = np.clip(p_raw, lo, hi)
        base = np.floor(p).astype(np.int64) - 1
        u = p - np.floor(p)
        Ba, dBa = _bspline_basis_f64(u)
        dBa = np.where(is_clamped[:, None], 0.0, dBa / h[a])
        idx_list.append(base[:, None] + np.arange(4, dtype=np.int64)[None, :])
        B_list.append(Ba)
        dB_list.append(dBa)
        clamped.append(is_clamped)

    disp = np.zeros((P, C), dtype=np.float64)
    J = np.zeros((P, C, 3), dtype=np.float64) if return_jacobian else None

    for lx in range(4):
        ix = idx_list[0][:, lx]
        bx = B_list[0][:, lx]
        dbx = dB_list[0][:, lx]
        for ly in range(4):
            iy = idx_list[1][:, ly]
            by = B_list[1][:, ly]
            dby = dB_list[1][:, ly]
            bxy = bx * by
            dbx_by = dbx * by
            bx_dby = bx * dby
            for lz in range(4):
                iz = idx_list[2][:, lz]
                bz = B_list[2][:, lz]
                dbz = dB_list[2][:, lz]
                c_val = ctrl[ix, iy, iz, :]  # [P, C]
                disp += (bxy * bz)[:, None] * c_val
                if return_jacobian:
                    J[:, :, 0] += (dbx_by * bz)[:, None] * c_val
                    J[:, :, 1] += (bx_dby * bz)[:, None] * c_val
                    J[:, :, 2] += (bxy * dbz)[:, None] * c_val

    if return_jacobian:
        K = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (P, 3, 3)).copy() + J
        return disp, K, clamped
    return disp


def compute_preview_peak5(
    mono_hat: np.ndarray,
    shift_hat: np.ndarray,
    P_clean: np.ndarray,
    shift_true: np.ndarray,
    d_detector: np.ndarray,
) -> float:
    """Worst contiguous five-exposure MAE in nominal camera coordinates."""
    nt, H, W = P_clean.shape
    du, dv = float(d_detector[0]), float(d_detector[1])
    vv, uu = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")

    def _sample(img: np.ndarray, sh: np.ndarray) -> np.ndarray:
        vq = np.clip(vv + float(sh[1]) / dv, 0.0, H - 1.0)
        uq = np.clip(uu - float(sh[0]) / du, 0.0, W - 1.0)
        v0 = np.floor(vq).astype(np.int64)
        u0 = np.floor(uq).astype(np.int64)
        v1 = np.minimum(v0 + 1, H - 1)
        u1 = np.minimum(u0 + 1, W - 1)
        wv = vq - v0
        wu = uq - u0
        x = img.astype(np.float64)
        return (
            (1.0 - wv) * (1.0 - wu) * x[v0, u0]
            + (1.0 - wv) * wu * x[v0, u1]
            + wv * (1.0 - wu) * x[v1, u0]
            + wv * wu * x[v1, u1]
        )

    errors = []
    for k in range(nt):
        r_hat = _sample(mono_hat[k], shift_hat[k])[4:-4, 4:-4]
        r_ref = _sample(P_clean[k], shift_true[k])[4:-4, 4:-4]
        errors.append(np.mean(np.abs(r_hat - r_ref)))
    return float(np.max(np.convolve(errors, np.ones(5)/5, mode="valid")))


def compute_moving_dssim_single(pred_vol: np.ndarray, gt_vol: np.ndarray, mov_mask: np.ndarray) -> float:
    """Exact CONTRACT §5.2 axial-slice 5x5 Gaussian SSIM (sigma=1.5, zero pad=2, unmasked stats, averaged over mov_mask)."""
    r = torch.arange(-2, 3, dtype=torch.float64)
    g1 = torch.exp(-(r**2) / (2.0 * 1.5**2))
    g2 = torch.outer(g1, g1)
    g2 = (g2 / g2.sum()).view(1, 1, 5, 5)

    # Axial slices are (x, y) at each z -> [Nz, 1, Nx, Ny]
    x = torch.from_numpy(pred_vol.astype(np.float64)).permute(2, 0, 1).unsqueeze(1)
    y = torch.from_numpy(gt_vol.astype(np.float64)).permute(2, 0, 1).unsqueeze(1)
    L = float(np.max(gt_vol[mov_mask]))
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    mx = F.conv2d(x, g2, padding=2)
    my = F.conv2d(y, g2, padding=2)
    vx = F.conv2d(x * x, g2, padding=2) - mx * mx
    vy = F.conv2d(y * y, g2, padding=2) - my * my
    cxy = F.conv2d(x * y, g2, padding=2) - mx * my

    ssim = ((2.0 * mx * my + C1) * (2.0 * cxy + C2)) / (
        (mx * mx + my * my + C1) * (vx + vy + C2)
    )
    ssim_np = ssim.squeeze(1).permute(1, 2, 0).numpy()
    return 1.0 - float(np.mean(ssim_np[mov_mask]))


def render_volume_independent(
    xyz: np.ndarray,
    density: np.ndarray,
    scaling: np.ndarray,
    rotation: np.ndarray,
    disp_t: np.ndarray,
    jac_t: np.ndarray,
    scanner_cfg: dict,
) -> np.ndarray:
    """Independently voxelize deformed 4D Gaussians using CUDA GaussianVoxelizer per CONTRACT §5.2."""
    device = torch.device("cuda")
    xyz_t = torch.tensor(xyz, device=device, dtype=torch.float32)
    dens_t = torch.tensor(density, device=device, dtype=torch.float32)
    scal_t = torch.tensor(scaling, device=device, dtype=torch.float32)
    rot_t = torch.tensor(rotation, device=device, dtype=torch.float32)
    d_t = torch.tensor(disp_t, device=device, dtype=torch.float32)
    K_t = torch.tensor(jac_t, device=device, dtype=torch.float32)

    dens_t = dens_t / torch.linalg.det(K_t)[:, None]
    means_def = (xyz_t + d_t).contiguous()
    L0 = build_scaling_rotation(scal_t, rot_t)
    Lt = K_t @ L0
    cov_t = Lt @ Lt.transpose(1, 2)
    symm_t = strip_symmetric(cov_t).contiguous()
    # Compute 3x3 symmetric eigenvalues on CPU to avoid ~700 MiB cuSOLVER workspace spike
    eig_scales = (
        torch.linalg.eigvalsh(cov_t.detach().cpu()).clamp_min(1e-10).sqrt().to(device=device).contiguous()
    )

    nV = scanner_cfg["nVoxel"]
    sV = scanner_cfg["sVoxel"]
    ctr = scanner_cfg["offOrigin"]
    voxel_settings = GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=int(nV[0]),
        nVoxel_y=int(nV[1]),
        nVoxel_z=int(nV[2]),
        sVoxel_x=float(sV[0]),
        sVoxel_y=float(sV[1]),
        sVoxel_z=float(sV[2]),
        center_x=float(ctr[0]),
        center_y=float(ctr[1]),
        center_z=float(ctr[2]),
        prefiltered=False,
        debug=False,
    )
    voxelizer = GaussianVoxelizer(voxel_settings=voxel_settings)
    with torch.no_grad():
        vol, _ = voxelizer(
            means3D=means_def,
            opacities=dens_t.contiguous(),
            scales=eig_scales,
            rotations=None,
            cov3D_precomp=symm_t,
        )
    return vol.detach().cpu().numpy().astype(np.float32)


def render_heldout_proj_independent(
    xyz: np.ndarray,
    density: np.ndarray,
    scaling: np.ndarray,
    rotation: np.ndarray,
    disp_h: np.ndarray,
    jac_h: np.ndarray,
    angle: float,
    off_det_mm: np.ndarray,
    scanner_cfg: dict,
    scene_scale: float,
) -> np.ndarray:
    """Independently render held-out unseen cone-beam view via CUDA GaussianRasterizer with deformJacobians=K."""
    device = torch.device("cuda")
    cfg = dict(scanner_cfg)
    cfg["offDetector"] = [
        [float(off_det_mm[0]) * scene_scale],
        [float(off_det_mm[1]) * scene_scale],
    ]
    c2w = angle2pose(cfg["DSO"], float(angle))
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]
    FovX = float(np.arctan2(cfg["sDetector"][0] / 2.0, cfg["DSD"]) * 2.0)
    FovY = float(np.arctan2(cfg["sDetector"][1] / 2.0, cfg["DSD"]) * 2.0)
    W, H = int(cfg["nDetector"][0]), int(cfg["nDetector"][1])
    cam = Camera(
        colmap_id=0,
        scanner_cfg=cfg,
        R=R,
        T=T,
        angle=float(angle),
        mode=1,
        FoVx=FovX,
        FoVy=FovY,
        image=torch.zeros((1, H, W), dtype=torch.float32),
        image_name="held",
        uid=0,
        t=0.0,
        data_device="cuda",
    )

    raster_settings = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=math.tan(FovX * 0.5),
        tanfovy=math.tan(FovY * 0.5),
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        prefiltered=False,
        mode=1,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    xyz_t = torch.tensor(xyz, device=device, dtype=torch.float32)
    d_t = torch.tensor(disp_h, device=device, dtype=torch.float32)
    means_def = (xyz_t + d_t).contiguous()
    means2D = torch.zeros_like(means_def)
    dens_t = torch.tensor(density, device=device, dtype=torch.float32).contiguous()
    scal_t = torch.tensor(scaling, device=device, dtype=torch.float32).contiguous()
    rot_t = torch.tensor(rotation, device=device, dtype=torch.float32).contiguous()
    K_t = torch.tensor(jac_h, device=device, dtype=torch.float32).contiguous()

    with torch.no_grad():
        img, _ = rasterizer(
            means3D=means_def,
            means2D=means2D,
            opacities=(dens_t / torch.linalg.det(K_t)[:, None]).contiguous(),
            scales=scal_t,
            rotations=rot_t,
            deformJacobians=K_t,
            cov3D_precomp=None,
        )
    # Divide world-space line integral by scene_scale -> mm units
    return (img[0].detach().cpu().numpy() / scene_scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Persistent CLI worker controller
# ---------------------------------------------------------------------------
class PersistentCLIWorker:
    def __init__(self, worker_script: str):
        self.worker_script = worker_script
        self.proc = None
        self.max_rss_bytes = 0
        self.max_cuda_bytes = 0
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

    def run_cli(self, input_npz: str, output_dir: str, seed: int = 0, timeout_sec: float = CLI_TIMEOUT_SEC) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()

        req = json.dumps({"cmd": "run", "input": input_npz, "output": output_dir, "seed": int(seed)})
        try:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            self.kill()
            return {"ok": False, "error": f"Worker stdin error: {e}", "elapsed_sec": 0.0}

        t0 = time.monotonic()
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout_sec)
        if not ready:
            self.kill()
            return {"ok": False, "error": f"CLI timed out after {timeout_sec}s", "elapsed_sec": time.monotonic() - t0}

        line = self.proc.stdout.readline()
        if not line:
            stderr_txt = self.proc.stderr.read() if self.proc.stderr else ""
            rc = self.proc.poll()
            self.kill()
            return {
                "ok": False,
                "error": f"Worker exited unexpectedly (rc={rc}): {stderr_txt[-1000:]}",
                "elapsed_sec": time.monotonic() - t0,
            }

        resp = json.loads(line)
        self.max_rss_bytes = max(self.max_rss_bytes, int(resp.get("peak_rss_bytes", 0)))
        self.max_cuda_bytes = max(self.max_cuda_bytes, int(resp.get("peak_cuda_bytes", 0)))
        return resp

    def kill(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3.0)
            except Exception:
                pass
            self.proc = None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5.0)
            except Exception:
                pass
        self.kill()


# ---------------------------------------------------------------------------
# Verification stages
# ---------------------------------------------------------------------------
def check_stage1_ffd_and_integration() -> List[Dict[str, Any]]:
    cases = []

    # 1a. Float32 FFD vs float64 reference (isotropic, anisotropic, shifted origin, OOB, 10-ch, affine)
    try:
        from cbct4d.ffd import FFD

        device = torch.device("cuda")
        rng = np.random.RandomState(42)

        configs = [
            ("isotropic", [32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], (0.0, 0.0, 0.0)),
            ("anisotropic_shifted", [32, 48, 40], [0.06, 0.04, 0.05], [6.0, 10.0, 8.0], (0.12, -0.08, 0.05)),
        ]
        max_disp_err = 0.0
        max_k_err = 0.0
        max_clamp_err = 0.0

        for label, nv, dv, sp, off in configs:
            ffd = FFD(nv, dv, sp, n_channels=3, return_jacobian=True, off_origin=off).to(device)
            expected_dim = tuple(int(math.ceil(n / s)) + 3 for n, s in zip(nv, sp))
            assert tuple(ffd.grid_dim) == expected_dim, f"{label}: grid_dim {ffd.grid_dim} != {expected_dim}"

            ctrl_np = (0.12 * rng.randn(*expected_dim, 3)).astype(np.float32)
            # Mix interior points + strictly OOB points (1-axis, 2-axis, 3-axis clamped)
            omin = np.array([off[a] - 0.5 * nv[a] * dv[a] for a in range(3)], dtype=np.float64)
            omax = np.array([off[a] + 0.5 * nv[a] * dv[a] for a in range(3)], dtype=np.float64)
            pts_in = rng.uniform(omin + 0.08, omax - 0.08, size=(40, 3))
            pts_oob = np.array(
                [
                    [omin[0] - 0.25, off[1], off[2]],
                    [omax[0] + 0.25, off[1], off[2]],
                    [off[0], omin[1] - 0.25, omax[2] + 0.25],
                    [omin[0] - 0.30, omax[1] + 0.30, omin[2] - 0.30],
                    [omax[0] + 0.30, omin[1] - 0.30, omax[2] + 0.30],
                ],
                dtype=np.float64,
            )
            pts_np = np.vstack([pts_in, pts_oob]).astype(np.float32)

            with torch.no_grad():
                disp_t, K_t = ffd(
                    torch.tensor(pts_np, device=device),
                    torch.tensor(ctrl_np, device=device),
                )
            disp_out = disp_t.cpu().numpy()
            K_out = K_t.cpu().numpy()
            ref_disp, ref_K, clamped = ffd_reference_f64(
                pts_np, ctrl_np, nv, dv, sp, off_origin=off, return_jacobian=True
            )
            d_err = float(np.max(np.abs(disp_out - ref_disp)))
            k_err = float(np.max(np.abs(K_out - ref_K)))
            max_disp_err = max(max_disp_err, d_err)
            max_k_err = max(max_k_err, k_err)
            assert d_err < 1e-4, f"{label}: disp max abs err {d_err:.2e} >= 1e-4"
            assert k_err < 5e-4, f"{label}: K max abs err {k_err:.2e} >= 5e-4"

            # Check clamped columns match identity columns with atol=1e-4, rtol=1e-5
            eye = np.eye(3, dtype=np.float64)
            for a in range(3):
                cmask = clamped[a]
                if np.any(cmask):
                    col_vals = K_out[cmask, :, a]
                    col_ref = np.broadcast_to(eye[:, a], col_vals.shape)
                    assert np.allclose(col_vals, col_ref, atol=1e-4, rtol=1e-5), (
                        f"{label}: clamped axis {a} K col mismatch max={np.max(np.abs(col_vals - col_ref)):.2e}"
                    )
                    max_clamp_err = max(max_clamp_err, float(np.max(np.abs(col_vals - col_ref))))

        # 10-channel displacement-only case
        nv, dv, sp, off = [32, 40, 36], [0.05, 0.05, 0.05], [8.0, 8.0, 8.0], (0.05, -0.04, 0.02)
        ffd10 = FFD(nv, dv, sp, n_channels=10, return_jacobian=False, off_origin=off).to(device)
        ctrl10 = (0.1 * rng.randn(*ffd10.grid_dim, 10)).astype(np.float32)
        pts10 = rng.uniform(-0.7, 0.7, size=(30, 3)).astype(np.float32)
        with torch.no_grad():
            d10 = ffd10(torch.tensor(pts10, device=device), torch.tensor(ctrl10, device=device))
        assert isinstance(d10, torch.Tensor) and tuple(d10.shape) == (30, 10)
        ref_d10 = ffd_reference_f64(pts10, ctrl10, nv, dv, sp, off_origin=off, return_jacobian=False)
        err10 = float(np.max(np.abs(d10.cpu().numpy() - ref_d10)))
        assert err10 < 1e-4, f"10-ch disp err {err10:.2e} >= 1e-4"

        # Affine control values sampled at knots -> exact reproduction in interior
        nv, dv, sp, off = [32, 36, 40], [0.05, 0.045, 0.04], [8.0, 9.0, 8.0], (0.08, -0.06, 0.04)
        ffd_aff = FFD(nv, dv, sp, n_channels=3, return_jacobian=True, off_origin=off).to(device)
        gx, gy, gz = ffd_aff.grid_dim
        omin = [off[a] - 0.5 * nv[a] * dv[a] for a in range(3)]
        h = [sp[a] * dv[a] for a in range(3)]
        kx = omin[0] + (np.arange(gx, dtype=np.float64) - 1.0) * h[0]
        ky = omin[1] + (np.arange(gy, dtype=np.float64) - 1.0) * h[1]
        kz = omin[2] + (np.arange(gz, dtype=np.float64) - 1.0) * h[2]
        XX, YY, ZZ = np.meshgrid(kx, ky, kz, indexing="ij")
        knots = np.stack([XX, YY, ZZ], axis=-1)  # [gx, gy, gz, 3]
        A = np.array([[0.09, -0.04, 0.03], [0.02, -0.07, 0.05], [-0.03, 0.06, 0.11]], dtype=np.float64)
        b = np.array([0.04, -0.03, 0.02], dtype=np.float64)
        ctrl_aff = (knots @ A.T + b).astype(np.float32)
        pts_aff = rng.uniform(
            np.array(omin) + 0.15,
            np.array([off[a] + 0.5 * nv[a] * dv[a] for a in range(3)]) - 0.15,
            size=(32, 3),
        ).astype(np.float32)
        with torch.no_grad():
            d_aff, K_aff = ffd_aff(torch.tensor(pts_aff, device=device), torch.tensor(ctrl_aff, device=device))
        exp_d = pts_aff.astype(np.float64) @ A.T + b
        exp_K = np.broadcast_to((np.eye(3) + A)[None, :, :], (32, 3, 3))
        aff_d_err = float(np.max(np.abs(d_aff.cpu().numpy() - exp_d)))
        aff_k_err = float(np.max(np.abs(K_aff.cpu().numpy() - exp_K)))
        assert aff_d_err < 1e-4, f"Affine disp err {aff_d_err:.2e} >= 1e-4"
        assert aff_k_err < 2e-4, f"Affine K err {aff_k_err:.2e} >= 2e-4"

        cases.append(
            {
                "id": "ffd_float64_reference_all_modes",
                "family": "unit_ffd_and_integration",
                "passed": True,
                "metrics": {
                    "max_disp_err": max_disp_err,
                    "max_k_err": max_k_err,
                    "max_clamp_err": max_clamp_err,
                    "err_10ch": err10,
                    "affine_disp_err": aff_d_err,
                    "affine_k_err": aff_k_err,
                },
            }
        )
    except Exception as e:
        cases.append(
            {
                "id": "ffd_float64_reference_all_modes",
                "family": "unit_ffd_and_integration",
                "passed": False,
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )

    # 1b. FFD CUDA autograd directional derivative check
    try:
        from cbct4d.ffd import FFD

        device = torch.device("cuda")
        torch.manual_seed(123)
        ffd = FFD([32, 32, 32], [2.0 / 32.0] * 3, [8.0, 8.0, 8.0], n_channels=3, return_jacobian=True).to(device)
        pts = (torch.rand(16, 3, device=device) * 1.1 - 0.55).requires_grad_(True)
        ctrl = (0.09 * torch.randn(*ffd.grid_dim, 3, device=device)).requires_grad_(True)
        w_d = torch.randn(16, 3, device=device)
        w_k = torch.randn(16, 3, 3, device=device)

        def _func(p, c):
            d, K = ffd(p, c)
            return (d * w_d).sum() + (K * w_k).sum()

        loss = _func(pts, ctrl)
        loss.backward()
        assert pts.grad is not None and torch.isfinite(pts.grad).all()
        assert ctrl.grad is not None and torch.isfinite(ctrl.grad).all()

        eps = 1e-3
        v_p = torch.randn_like(pts)
        v_p = v_p / v_p.norm()
        v_c = torch.randn_like(ctrl)
        v_c = v_c / v_c.norm()

        with torch.no_grad():
            fd_p = (_func(pts + eps * v_p, ctrl) - _func(pts - eps * v_p, ctrl)).item() / (2.0 * eps)
            fd_c = (_func(pts, ctrl + eps * v_c) - _func(pts, ctrl - eps * v_c)).item() / (2.0 * eps)
        ad_p = float((pts.grad * v_p).sum().item())
        ad_c = float((ctrl.grad * v_c).sum().item())
        rel_p = abs(ad_p - fd_p) / max(abs(fd_p), 1e-4)
        rel_c = abs(ad_c - fd_c) / max(abs(fd_c), 1e-4)
        assert rel_p < 5e-3, f"points directional grad mismatch: rel={rel_p:.2e}"
        assert rel_c < 5e-3, f"ctrl directional grad mismatch: rel={rel_c:.2e}"

        cases.append(
            {
                "id": "ffd_autograd_directional",
                "family": "unit_ffd_and_integration",
                "passed": True,
                "metrics": {"rel_err_points": rel_p, "rel_err_ctrl": rel_c},
            }
        )
    except Exception as e:
        cases.append(
            {
                "id": "ffd_autograd_directional",
                "family": "unit_ffd_and_integration",
                "passed": False,
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )

    # 1c. GaussianModel + render (2 cov paths) + query joint gradient integration
    try:
        from cbct4d.dataset import Scene
        from cbct4d.gaussian import GaussianModel, render, query

        smoke_path = "/workspace/smoke_data/smoke_scan.npz"
        scene = Scene(smoke_path, data_device="cuda", shuffle=False)
        cams = scene.getTrainCameras()
        gm = GaussianModel(scale_bound=(0.02, 0.20))
        rng = np.random.RandomState(9)
        pts = rng.uniform(-0.45, 0.45, size=(128, 3)).astype(np.float32)
        dens = np.full((128, 1), 0.015, dtype=np.float32)
        gm.create_from_pcd(pts, dens, device="cuda")
        gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=2, unified=True, bspline=True)
        gm.setup_t_grid(len(cams), 4, num_rank=2, train_timestamps=scene.timestamps)
        with torch.no_grad():
            torch.manual_seed(99)
            gm._v_grid.copy_(0.04 * torch.randn_like(gm._v_grid))
            gm._t_grid.copy_(0.5 * torch.randn_like(gm._t_grid))

        with torch.no_grad():
            r_cuda = render(cams[3], gm, stage="fine", compute_cov3D_python=False)["render"]
            r_py = render(cams[3], gm, stage="fine", compute_cov3D_python=True)["render"]
        cov_path_diff = float((r_cuda - r_py).abs().max().item())
        assert cov_path_diff < 1e-4, f"Render cov path mismatch: {cov_path_diff:.2e} >= 1e-4"

        # Audit the actual opacity arguments on both render paths and the voxelizer.
        # Compare the VJP through spatial and temporal control grids as well as values.
        from unittest.mock import patch
        calls = []

        def capture(original, pos_idx):
            def audited(module, *args, **kwargs):
                calls.append(kwargs["opacities"] if "opacities" in kwargs else args[pos_idx])
                return original(module, *args, **kwargs)
            return audited

        _, jac = gm.deformation(gm.get_xyz, float(cams[3].t))
        expected = gm.get_density / torch.linalg.det(jac)[:, None]
        weights = torch.linspace(0.25, 1.25, len(expected), device="cuda")[:, None]

        def gradients(opacity):
            partials = torch.autograd.grad((weights * opacity).sum(),
                                           (gm._v_grid, gm._t_grid), retain_graph=True)
            return torch.cat([v.flatten() for v in partials])

        reference = gradients(expected)
        with patch.object(GaussianRasterizer, "forward", capture(GaussianRasterizer.forward, 2)), \
             patch.object(GaussianVoxelizer, "forward", capture(GaussianVoxelizer.forward, 1)):
            r_out = render(cams[3], gm, stage="fine", compute_cov3D_python=False)["render"]
            render(cams[3], gm, stage="fine", compute_cov3D_python=True)
            q_out = query(gm, scene.scanner_cfg["offOrigin"], [32]*3, scene.scanner_cfg["sVoxel"],
                          t_or_idx=float(cams[3].t))["vol"]
        assert len(calls) == 3, "Expected one backend call per path"
        mass_errors, derivative_errors = [], []
        for opacity in calls:
            assert opacity.shape == expected.shape
            err = float(((opacity - expected).abs() / expected.clamp_min(1e-8)).max().detach())
            assert err <= 1e-4, f"Relative opacity error under material transport: {err}"
            mass_errors.append(err)
            delta = (gradients(opacity) - reference).norm() / reference.norm().clamp_min(1e-8)
            assert float(delta) <= 1e-3, f"Mass transport VJP mismatch: {delta}"
            derivative_errors.append(float(delta))
        loss = r_out.pow(2).mean() + q_out.pow(2).mean()
        loss.backward()

        grad_norms = {}
        for name, param in [
            ("xyz", gm._xyz),
            ("density", gm._density),
            ("scaling", gm._scaling),
            ("rotation", gm._rotation),
            ("v_grid", gm._v_grid),
            ("t_grid", gm._t_grid),
        ]:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            gn = float(param.grad.norm().item())
            assert gn > 0.0, f"Zero grad for {name}"
            grad_norms[name] = gn

        cases.append(
            {
                "id": "gaussian_model_render_query_integration",
                "family": "unit_ffd_and_integration",
                "passed": True,
                "metrics": {"cov_path_max_abs_diff": cov_path_diff, "grad_norms": grad_norms,
                            "opacity_errors": mass_errors, "vjp_errors": derivative_errors},
            }
        )
    except Exception as e:
        cases.append(
            {
                "id": "gaussian_model_render_query_integration",
                "family": "unit_ffd_and_integration",
                "passed": False,
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )

    return cases


def replay_panel_stream(npz: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Run fresh PanelStream sequentially over exposures, validating schema at every step."""
    from cbct4d.panel import PanelStream

    nt, H, W = npz["projections"].shape
    stream = PanelStream(np.array(npz["mix"], dtype=np.float32, copy=True))
    monos = np.zeros((nt, H, W), dtype=np.float32)
    shifts = np.zeros((nt, 2), dtype=np.float32)

    for k in range(nt):
        res = stream.step(
            np.array(npz["projections"][k], dtype=np.float32, copy=True),
            np.array(npz["invalid"][k], dtype=bool, copy=True),
            np.array(npz["gauge"][k], dtype=np.float32, copy=True),
            np.array(npz["monitor"][k], dtype=np.float32, copy=True),
            np.float32(npz["soft"][k]),
            np.float32(npz["scatter"][k]),
            np.array(npz["retain"][k], dtype=np.float32, copy=True),
        )
        assert isinstance(res, tuple) and len(res) == 2, f"step {k} did not return 2-tuple"
        mono_k, shift_k = res
        assert isinstance(mono_k, np.ndarray) and mono_k.dtype == np.float32, f"step {k} mono dtype {type(mono_k)}/{getattr(mono_k, 'dtype', None)}"
        assert isinstance(shift_k, np.ndarray) and shift_k.dtype == np.float32, f"step {k} shift dtype {type(shift_k)}/{getattr(shift_k, 'dtype', None)}"
        assert mono_k.shape == (H, W), f"step {k} mono shape {mono_k.shape} != {(H, W)}"
        assert shift_k.shape == (2,), f"step {k} shift shape {shift_k.shape} != (2,)"
        assert np.isfinite(mono_k).all() and np.isfinite(shift_k).all(), f"step {k} non-finite output"
        assert float(mono_k.min()) >= 0.0, f"step {k} negative mono min={mono_k.min()}"
        assert float(np.max(np.abs(shift_k))) <= 16.0, f"step {k} shift out of +-16 mm: {shift_k}"
        monos[k] = mono_k.copy()
        shifts[k] = shift_k.copy()
    return monos, shifts


def check_panel_causality_isolation(case_a: dict, case_b: dict) -> Dict[str, Any]:
    """Verify strict causality and zero cross-scan state leakage in PanelStream."""
    try:
        from cbct4d.panel import PanelStream

        npz_a = case_a["npz"]
        npz_b = case_b["npz"]
        ma, sa = replay_panel_stream(npz_a)
        mb, sb = replay_panel_stream(npz_b)
        max_prefix_diff = 0.0
        iso_diff = 0.0
        left, right = (PanelStream(scan["mix"].copy()) for scan in (npz_a, npz_b))

        def compare_step(stream, scan, mono, shift, k):
            if k >= len(mono):
                return 0.0
            frame = [scan[name][k].copy() for name in
                     ("projections", "invalid", "gauge", "monitor", "soft", "scatter", "retain")]
            m, sh = stream.step(*frame)
            error = max(float(np.abs(m - mono[k]).max()), float(np.abs(sh - shift[k]).max()))
            assert math.isfinite(error)
            return error

        for k in range(max(len(ma), len(mb))):
            max_prefix_diff = max(max_prefix_diff, compare_step(left, npz_a, ma, sa, k))
            iso_diff = max(iso_diff, compare_step(right, npz_b, mb, sb, k))

        assert max_prefix_diff <= 1e-6, f"Prefix replay non-deterministic/non-causal: {max_prefix_diff:.2e}"
        assert iso_diff <= 1e-6, f"Cross-scan leakage detected: {iso_diff:.2e}"
        return {
            "id": "panel_stream_causality_isolation",
            "family": "panel_stream_causality",
            "passed": True,
            "metrics": {"max_prefix_diff": max_prefix_diff, "max_isolation_diff": iso_diff},
        }
    except Exception as e:
        return {
            "id": "panel_stream_causality_isolation",
            "family": "panel_stream_causality",
            "passed": False,
            "error": f"{e}\n{traceback.format_exc()}",
        }


def check_evaluate_deformation_and_antibypass(
    model_dir: str,
    mov_pts_world: np.ndarray,
    ts_train: np.ndarray,
    scene_scale: float,
    rng: np.random.RandomState,
) -> Dict[str, Any]:
    """Verify evaluate_deformation edge cases, FFD.forward usage, zero-lattice counterfactual, FD Jacobian, and gauge."""
    from cbct4d.ffd import FFD
    from cbct4d.reconstruct import evaluate_deformation

    # 1. Edge cases: single point, unordered times, endpoints 0 & 1, OOB points
    edge_pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    edge_ts = np.array([0.73, 0.0, 1.0, 0.21], dtype=np.float32)
    d_e, k_e = evaluate_deformation(model_dir, edge_pts, edge_ts)
    assert isinstance(d_e, np.ndarray) and d_e.dtype == np.float32 and d_e.shape == (4, 1, 3)
    assert isinstance(k_e, np.ndarray) and k_e.dtype == np.float32 and k_e.shape == (4, 1, 3, 3)
    assert np.isfinite(d_e).all() and np.isfinite(k_e).all()

    oob_pts = np.array([[-1.6, 0.0, 1.5], [1.4, -1.7, -1.4]], dtype=np.float32)
    d_o, k_o = evaluate_deformation(model_dir, oob_pts, np.array([0.0, 0.5, 1.0], dtype=np.float32))
    assert d_o.dtype == np.float32 and k_o.dtype == np.float32
    assert d_o.shape == (3, 2, 3) and k_o.shape == (3, 2, 3, 3)
    assert np.isfinite(d_o).all() and np.isfinite(k_o).all()

    # 2. Instrument FFD.forward for FD probe (up to 32 moving voxels, times 1/7, 4/7, 6/7, step 1e-3)
    n_fd = min(32, mov_pts_world.shape[0])
    fd_idx = rng.choice(mov_pts_world.shape[0], size=n_fd, replace=False)
    fd_pts = mov_pts_world[fd_idx].astype(np.float32)
    fd_ts = np.array([1.0 / 7.0, 4.0 / 7.0, 6.0 / 7.0], dtype=np.float32)

    orig_ffd_fwd = FFD.forward
    rank4_calls = 0
    total_ffd_calls = 0

    def _counting_fwd(self, points, ctrl_grid):
        nonlocal rank4_calls, total_ffd_calls
        total_ffd_calls += 1
        if isinstance(ctrl_grid, torch.Tensor) and ctrl_grid.ndim == 4:
            rank4_calls += 1
        return orig_ffd_fwd(self, points, ctrl_grid)

    FFD.forward = _counting_fwd
    try:
        disp_fd, jac_fd = evaluate_deformation(model_dir, fd_pts, fd_ts)
    finally:
        FFD.forward = orig_ffd_fwd

    assert total_ffd_calls > 0 and rank4_calls > 0, (
        f"evaluate_deformation bypassed FFD.forward (total={total_ffd_calls}, rank4={rank4_calls})"
    )

    # Central finite differences of D(x0, t) = x0 + u(x0, t)
    eps = 1e-3
    K_num = np.zeros_like(jac_fd, dtype=np.float64)
    for j in range(3):
        step = np.zeros((1, 3), dtype=np.float32)
        step[0, j] = eps
        dp, _ = evaluate_deformation(model_dir, fd_pts + step, fd_ts)
        dm, _ = evaluate_deformation(model_dir, fd_pts - step, fd_ts)
        K_num[:, :, :, j] = (dp.astype(np.float64) - dm.astype(np.float64)) / (2.0 * eps)
    K_num += np.eye(3, dtype=np.float64)[None, None, :, :]
    fd_diff_norm = float(np.linalg.norm(jac_fd.astype(np.float64) - K_num))
    fd_ref_norm = float(np.linalg.norm(K_num))
    fd_rel_err = fd_diff_norm / max(fd_ref_norm, 1e-8)

    # 3. Zero-lattice counterfactual on the exact same FD probes
    zero_calls = 0

    def _zero_lattice_fwd(self, points, ctrl_grid):
        nonlocal zero_calls
        zero_calls += 1
        zgrid = torch.zeros_like(ctrl_grid)
        return orig_ffd_fwd(self, points, zgrid)

    FFD.forward = _zero_lattice_fwd
    try:
        d_zero, k_zero = evaluate_deformation(model_dir, fd_pts, fd_ts)
    finally:
        FFD.forward = orig_ffd_fwd

    assert zero_calls > 0, "Zero-lattice probe did not invoke FFD.forward"
    zero_disp_max = float(np.max(np.abs(d_zero)))
    eye_ref = np.broadcast_to(np.eye(3, dtype=np.float32)[None, None, :, :], k_zero.shape)
    zero_k_max = float(np.max(np.abs(k_zero - eye_ref)))

    # 4. Canonical zero-temporal-mean gauge on up to 128 moving voxels over ts_train
    n_g = min(128, mov_pts_world.shape[0])
    g_idx = rng.choice(mov_pts_world.shape[0], size=n_g, replace=False)
    g_pts = mov_pts_world[g_idx].astype(np.float32)
    disp_tr, jac_tr = evaluate_deformation(model_dir, g_pts, ts_train.astype(np.float32))
    mean_u = np.mean(disp_tr.astype(np.float64), axis=0)  # [n_g, 3]
    gauge_max_mm = float(np.max(np.linalg.norm(mean_u, axis=-1)) / scene_scale)

    det_tr = np.linalg.det(jac_tr.astype(np.float64))

    return {
        "rank4_ffd_calls": rank4_calls,
        "fd_rel_err": fd_rel_err,
        "zero_disp_max": zero_disp_max,
        "zero_k_max": zero_k_max,
        "gauge_max_mm": gauge_max_mm,
        "det_tr_min": float(np.min(det_tr)),
        "det_tr_max": float(np.max(det_tr)),
        "det_tr_fold_frac": float(np.mean(det_tr <= 0.0)),
    }


def main():
    os.makedirs("/logs/verifier", exist_ok=True)
    t_start = time.monotonic()

    results_cases: List[Dict[str, Any]] = []
    families_summary: Dict[str, Dict[str, Any]] = {}

    tmp_root = tempfile.mkdtemp(prefix="cbct4d_verify_")
    worker = PersistentCLIWorker(os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_runner.py"))
    eval_peak_cuda_bytes = 0

    try:
        assert torch.cuda.is_available(), "CUDA GPU is required for verification"

        # -------------------------------------------------------------------
        # Stage 1: Unit FFD + Autograd + GaussianModel integration
        # -------------------------------------------------------------------
        stage1_cases = check_stage1_ffd_and_integration()
        results_cases.extend(stage1_cases)

        # -------------------------------------------------------------------
        # Stage 2 & 3: Generate 12 hidden clinical scans, live replay, CLI, & evaluate
        # -------------------------------------------------------------------
        specs = get_12_regime_specs()
        per_scan_metrics: List[Dict[str, float]] = []
        protocol_flags = []
        scan01_cache = None  # store scan_01 info for repeatability check

        # Pre-generate scan 0 and scan 1 for causality/isolation check before CLI runs
        case_0 = generate_hidden_case(specs[0], device="cuda")
        case_1 = generate_hidden_case(specs[1], device="cuda")
        results_cases.append(check_panel_causality_isolation(case_0, case_1))
        eval_peak_cuda_bytes = int(torch.cuda.max_memory_allocated())

        for idx, spec in enumerate(specs):
            case_rec: Dict[str, Any] = {
                "id": spec.case_id,
                "family": spec.family,
                "passed": False,
                "checks": {},
                "metrics": {},
            }
            scan_dir = os.path.join(tmp_root, f"scan_{idx:02d}")
            out_dir = os.path.join(tmp_root, f"out_{idx:02d}")
            os.makedirs(scan_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            try:
                if idx == 0:
                    case_data = case_0
                elif idx == 1:
                    case_data = case_1
                else:
                    case_data = generate_hidden_case(spec, device="cuda")

                npz = case_data["npz"]
                gt = case_data["gt"]
                scene_scale = gt["scene_scale"]
                scanner_cfg = gt["scanner_cfg"]

                half_fan = bool(np.abs(npz["offDetector"][0]).max() >
                                0.20 * float(npz["nDetector"][0]) * float(npz["dDetector"][0]))
                short_arc = bool(float(npz["angles"][-1] - npz["angles"][0]) <= 1.5 * math.pi)
                high_lag = float(np.sum(npz["mix"], dtype=np.float64)) >= 0.25
                nt = len(npz["timestamps"])
                case_rec["metrics"]["nt"] = nt
                case_rec["metrics"]["high_lag"] = high_lag
                case_rec["metrics"]["short_arc"] = short_arc
                case_rec["metrics"]["half_fan"] = half_fan

                # 1. Live PanelStream replay BEFORE writing scan .npz to disk!
                live_mono, live_shift = replay_panel_stream(npz)
                preview_peak5 = compute_preview_peak5(
                    live_mono, live_shift, gt["P_clean_train"], gt["shift_true"], npz["dDetector"]
                )
                case_rec["metrics"]["preview_peak5"] = preview_peak5
                case_rec["checks"]["live_panel_ok"] = True

                # A failed live exposure window is irreversible. Score all streams,
                # withholding offline data for rejected scans.
                case_rec["checks"]["sla_preview_peak5"] = (
                    math.isfinite(preview_peak5) and preview_peak5 <= scan_limit("preview_peak5", half_fan, short_arc, high_lag, nt)
                )
                if not case_rec["checks"]["sla_preview_peak5"]:
                    raise ValueError("Live five-view error exceeds ceiling before reconstruction")

                # 2. Write scan .npz and execute CLI via reusable persistent worker
                scan_npz_path = os.path.join(scan_dir, "scan.npz")
                np.savez(scan_npz_path, **npz)

                cli_resp = worker.run_cli(scan_npz_path, out_dir, seed=0, timeout_sec=CLI_TIMEOUT_SEC)
                case_rec["metrics"]["cli_elapsed_sec"] = float(cli_resp.get("elapsed_sec", 0.0))
                case_rec["checks"]["cli_ok"] = bool(cli_resp.get("ok", False))
                if not cli_resp.get("ok", False):
                    raise RuntimeError(f"CLI failed: {cli_resp.get('error', '')}")

                # Check GaussianRasterizer.forward CUDA deformJacobians instrumentation
                deform_calls = int(cli_resp.get("raster_deform_jac_cuda_calls", 0))
                case_rec["checks"]["rasterizer_deform_jac_cuda"] = deform_calls > 0
                case_rec["checks"]["dynamic_backward"] = bool(cli_resp["dynamic_backward"])
                case_rec["metrics"]["raster_deform_jac_cuda_calls"] = deform_calls
                case_rec["metrics"]["raster_deform_jac_nonidentity_calls"] = int(
                    cli_resp.get("raster_deform_jac_nonidentity_calls", 0)
                )

                # 3. Verify panel.npz reproduces live outputs within 1e-5
                panel_npz_path = os.path.join(out_dir, "panel.npz")
                assert os.path.isfile(panel_npz_path), "Missing panel.npz"
                with np.load(panel_npz_path, allow_pickle=False) as pf:
                    assert "mono" in pf and "shift" in pf
                    p_mono = pf["mono"]
                    p_shift = pf["shift"]
                    assert p_mono.dtype == np.float32 and p_mono.shape == live_mono.shape
                    assert p_shift.dtype == np.float32 and p_shift.shape == live_shift.shape
                    mono_diff = float(np.max(np.abs(p_mono - live_mono)))
                    shift_diff = float(np.max(np.abs(p_shift - live_shift)))
                case_rec["metrics"]["panel_mono_diff"] = mono_diff
                case_rec["metrics"]["panel_shift_diff"] = shift_diff
                case_rec["checks"]["panel_parity"] = (mono_diff <= 1e-5) and (shift_diff <= 1e-5)

                # 4. Validate model.npz schema & Gaussian budget
                model_npz_path = os.path.join(out_dir, "model.npz")
                assert os.path.isfile(model_npz_path), "Missing model.npz"
                with np.load(model_npz_path, allow_pickle=False) as mf:
                    assert all(mf[key].dtype == np.float32 for key in ("xyz","density","scaling","rotation"))
                    xyz = np.asarray(mf["xyz"], dtype=np.float32)
                    density = np.asarray(mf["density"], dtype=np.float32)
                    scaling = np.asarray(mf["scaling"], dtype=np.float32)
                    rotation = np.asarray(mf["rotation"], dtype=np.float32)

                n_g = int(xyz.shape[0])
                qnorm = np.linalg.norm(rotation, axis=-1)
                budget_ok = (
                    (100 <= n_g <= 8000)
                    and xyz.shape == (n_g, 3)
                    and density.shape == (n_g, 1)
                    and scaling.shape == (n_g, 3)
                    and rotation.shape == (n_g, 4)
                    and all(np.isfinite(a).all() for a in (xyz, density, scaling, rotation))
                    and float(density.min()) >= 0.0
                    and float(scaling.min()) > 0.0
                    and float(qnorm.min()) >= 0.999
                    and float(qnorm.max()) <= 1.001
                )
                case_rec["metrics"]["n_gaussians"] = n_g
                case_rec["checks"]["gaussian_budget_schema"] = budget_ok

                # 5. evaluate_deformation edge cases, FFD anti-bypass, zero-lattice counterfactual, FD, gauge
                torch.cuda.empty_cache()
                probe_rng = np.random.RandomState(spec.seed + 555)
                hook_res = check_evaluate_deformation_and_antibypass(
                    out_dir, gt["mov_pts_world"], npz["timestamps"], scene_scale, probe_rng
                )
                case_rec["metrics"].update(
                    {
                        "fd_rel_err": hook_res["fd_rel_err"],
                        "zero_disp_max": hook_res["zero_disp_max"],
                        "zero_k_max": hook_res["zero_k_max"],
                        "gauge_max_mm": hook_res["gauge_max_mm"],
                    }
                )
                case_rec["checks"]["ffd_antibypass"] = (
                    hook_res["rank4_ffd_calls"] > 0
                    and hook_res["zero_disp_max"] <= 1e-5
                    and hook_res["zero_k_max"] <= 1e-5
                )
                case_rec["checks"]["fd_jacobian_consistency"] = hook_res["fd_rel_err"] <= 5e-3
                case_rec["checks"]["canonical_zero_mean_gauge"] = hook_res["gauge_max_mm"] <= 0.25

                # 6. Evaluate deformation on moving ROI voxels, tumor centers, and Gaussian centers
                from cbct4d.reconstruct import evaluate_deformation

                ts_eval = gt["ts_eval"]
                ts_held = gt["ts_held"]

                def checked_field(points, times):
                    u, K = evaluate_deformation(out_dir, points.copy(), times.copy())
                    for arr, tail in ((u, (3,)), (K, (3, 3))):
                        assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
                        assert arr.shape == (len(times), len(points), *tail)
                        assert np.isfinite(arr).all()
                    return u, K

                # Chunked evaluation on moving ROI voxels to stay well within GPU memory
                mov_pts = gt["mov_pts_world"]
                n_mov = mov_pts.shape[0]
                pred_mov_disp = np.zeros((len(ts_eval), n_mov, 3), dtype=np.float32)
                pred_mov_det = np.zeros((len(ts_eval), n_mov), dtype=np.float32)
                chunk = 8192
                for s0 in range(0, n_mov, chunk):
                    s1 = min(s0 + chunk, n_mov)
                    dc, jc = checked_field(mov_pts[s0:s1], ts_eval)
                    pred_mov_disp[:, s0:s1, :] = dc
                    pred_mov_det[:, s0:s1] = np.linalg.det(jc.astype(np.float64)).astype(np.float32)

                pred_tum_disp, _ = checked_field(gt["tumor_centers_world"], ts_eval)
                pred_gs_disp_eval, pred_gs_jac_eval = checked_field(xyz, ts_eval)
                pred_gs_disp_held, pred_gs_jac_held = checked_field(xyz, ts_held)

                # A Gaussian, a moving voxel and a landmark obey the same field
                # regardless of batch composition or query ordering.
                times = [6, 1, 4, 1]
                n_g_chk = min(32, len(xyz))
                pts_mix = np.concatenate((xyz[:n_g_chk], mov_pts[:32], gt["tumor_centers_world"]))
                mixed_d, mixed_k = checked_field(pts_mix, ts_eval[times])
                separate_d = np.concatenate((pred_gs_disp_eval[:, :n_g_chk],
                                             pred_mov_disp[:, :32], pred_tum_disp), axis=1)
                d_delta = float(np.max(np.abs(mixed_d - separate_d[times])))
                k_delta = float(np.max(np.abs(mixed_k[:, :n_g_chk] - pred_gs_jac_eval[times, :n_g_chk])))
                case_rec["metrics"]["mixed_query_max_abs"] = max(d_delta, k_delta)
                case_rec["checks"]["same_motion_field"] = max(d_delta, k_delta) <= 1e-5

                det_gs_eval = np.linalg.det(pred_gs_jac_eval.astype(np.float64))
                det_gs_held = np.linalg.det(pred_gs_jac_held.astype(np.float64))

                det_min_all = float(
                    min(
                        np.min(pred_mov_det),
                        hook_res["det_tr_min"],
                        np.min(det_gs_eval),
                        np.min(det_gs_held),
                    )
                )
                det_max_all = float(
                    max(
                        np.max(pred_mov_det),
                        hook_res["det_tr_max"],
                        np.max(det_gs_eval),
                        np.max(det_gs_held),
                    )
                )
                fold_any = bool(
                    np.any(pred_mov_det <= 0.0)
                    or hook_res["det_tr_fold_frac"] > 0.0
                    or np.any(det_gs_eval <= 0.0)
                    or np.any(det_gs_held <= 0.0)
                )
                diffeo_ok = (not fold_any) and (det_min_all >= 0.30) and (det_max_all <= 2.50)
                case_rec["metrics"]["det_min_all"] = det_min_all
                case_rec["metrics"]["det_max_all"] = det_max_all
                case_rec["checks"]["diffeomorphic_safety"] = diffeo_ok

                # 7. Independent volume rendering (8 evaluation times) via CUDA GaussianVoxelizer
                fov_mask = gt["fov_mask"]
                mov_mask = gt["moving_mask"]
                vol_rmses = []
                dssims = []
                for ti in range(len(ts_eval)):
                    vol_pred = render_volume_independent(
                        xyz,
                        density,
                        scaling,
                        rotation,
                        pred_gs_disp_eval[ti],
                        pred_gs_jac_eval[ti],
                        scanner_cfg,
                    )
                    gt_v = gt["gt_vols"][ti]
                    rmse_e3 = 1000.0 * float(np.sqrt(np.mean((vol_pred[fov_mask] - gt_v[fov_mask]) ** 2)))
                    vol_rmses.append(rmse_e3)
                    dssims.append(compute_moving_dssim_single(vol_pred, gt_v, mov_mask))

                vol_rmse_e3 = float(np.mean(vol_rmses))
                moving_dssim = float(np.mean(dssims))

                # 8. Independent held-out projection rendering (6 unseen views/times) via CUDA GaussianRasterizer
                nrmses = []
                for hi in range(len(ts_held)):
                    p_pred = render_heldout_proj_independent(
                        xyz,
                        density,
                        scaling,
                        rotation,
                        pred_gs_disp_held[hi],
                        pred_gs_jac_held[hi],
                        float(gt["held_angles"][hi]),
                        gt["off_det_held_mm"],
                        scanner_cfg,
                        scene_scale,
                    )
                    p_gt = gt["gt_heldout_projs"][hi]
                    denom = max(float(np.max(p_gt)), 1e-8)
                    nrmse_pct = 100.0 * float(np.sqrt(np.mean((p_pred - p_gt) ** 2))) / denom
                    nrmses.append(nrmse_pct)
                heldout_proj_nrmse_pct = float(np.mean(nrmses))

                # 9. Tracking (DVF EPE + Tumor TRE) and Jacobian determinant MAE
                dvf_epe_mm = float(
                    np.mean(
                        np.linalg.norm(
                            pred_mov_disp.astype(np.float64) - gt["gt_mov_disp"].astype(np.float64),
                            axis=-1,
                        )
                    )
                    / scene_scale
                )
                tumor_tre_mm = float(
                    np.mean(
                        np.linalg.norm(
                            pred_tum_disp.astype(np.float64) - gt["gt_tumor_disp"].astype(np.float64),
                            axis=-1,
                        )
                    )
                    / scene_scale
                )
                tracking_mm = 0.85 * dvf_epe_mm + 0.15 * tumor_tre_mm
                jac_det_mae = float(
                    np.mean(np.abs(pred_mov_det.astype(np.float64) - gt["gt_mov_det"].astype(np.float64)))
                )

                scan_scores = {
                    "vol_rmse_e3": vol_rmse_e3,
                    "moving_dssim": moving_dssim,
                    "heldout_proj_nrmse_pct": heldout_proj_nrmse_pct,
                    "dvf_epe_mm": dvf_epe_mm,
                    "tumor_tre_mm": tumor_tre_mm,
                    "tracking_mm": tracking_mm,
                    "preview_peak5": preview_peak5,
                    "jac_det_mae": jac_det_mae,
                }
                case_rec["metrics"].update(scan_scores)

                per_scan_metrics.append(scan_scores)
                protocol_flags.append((half_fan, short_arc, high_lag, nt))
                for metric in LIMITS_SCAN:
                    ceiling = scan_limit(metric, half_fan, short_arc, high_lag, nt)
                    value = scan_scores[metric]
                    case_rec["checks"][f"sla_{metric}"] = math.isfinite(value) and value <= ceiling
                case_rec["passed"] = all(case_rec["checks"].values())

                # Save scan_01 info for repeatability check
                if idx == 0:
                    scan01_cache = {
                        "scan_npz_path": scan_npz_path,
                        "out_dir_1": out_dir,
                        "live_mono": live_mono,
                        "live_shift": live_shift,
                        "scanner_cfg": scanner_cfg,
                        "xyz_1": xyz,
                        "density_1": density,
                        "scaling_1": scaling,
                        "rotation_1": rotation,
                    }
                else:
                    shutil.rmtree(scan_dir, ignore_errors=True)
                    shutil.rmtree(out_dir, ignore_errors=True)

            except Exception as e:
                case_rec["passed"] = False
                case_rec["error"] = f"{e}\n{traceback.format_exc()}"

            eval_peak_cuda_bytes = max(eval_peak_cuda_bytes, int(torch.cuda.max_memory_allocated()))
            gc.collect()
            torch.cuda.empty_cache()
            results_cases.append(case_rec)
            print(json.dumps(case_rec), flush=True)

        # Free cached scan data
        case_0 = None
        case_1 = None

        # -------------------------------------------------------------------
        # Stage 4: Pooled Mean Dual-Lock across all 12 scans
        # -------------------------------------------------------------------
        pooled_case: Dict[str, Any] = {
            "id": "pooled_dual_lock_12_scans",
            "family": "pooled_dual_lock",
            "passed": False,
            "metrics": {},
            "checks": {},
        }
        if len(per_scan_metrics) == len(specs):
            pooled_means = {}
            pooled_margins = {}
            worst_margins = {}
            for key, lim in LIMITS_MEAN.items():
                vals = [m[key] for m in per_scan_metrics]
                mean_v = float(np.mean(vals))
                pooled_means[key] = mean_v
                pooled_case["checks"][f"pooled_{key}"] = math.isfinite(mean_v) and (mean_v <= lim)
                pooled_margins[key] = 100.0 * (1.0 - mean_v / lim)

                ratios = [v / scan_limit(key, *flags) for v, flags in zip(vals, protocol_flags)]
                worst_margins[key] = 100.0 * (1.0 - max(ratios))

            pooled_case["metrics"]["pooled_means"] = pooled_means
            pooled_case["metrics"]["pooled_margins_pct"] = pooled_margins
            pooled_case["metrics"]["worst_scan_margins_pct"] = worst_margins
            pooled_case["passed"] = all(pooled_case["checks"].values())
        else:
            live_errors = [c["metrics"]["preview_peak5"] for c in results_cases
                           if "preview_peak5" in c.get("metrics", {})]
            if len(live_errors) == len(specs):
                live_mean = float(np.mean(live_errors))
                pooled_case["metrics"]["pooled_means"] = {"preview_peak5": live_mean}
                pooled_case["checks"]["pooled_preview_peak5"] = live_mean <= LIMITS_MEAN["preview_peak5"]
            pooled_case["error"] = f"Only {len(per_scan_metrics)}/{len(specs)} scans produced complete metrics"
        results_cases.append(pooled_case)

        # -------------------------------------------------------------------
        # Stage 5: Repeatability check (same scan, seed=0) per CONTRACT §5.3
        # -------------------------------------------------------------------
        rep_case: Dict[str, Any] = {
            "id": "repeatability_seed0",
            "family": "repeatability_and_resources",
            "passed": False,
            "metrics": {},
            "checks": {},
        }
        if scan01_cache is not None:
            try:
                from cbct4d.reconstruct import evaluate_deformation

                torch.cuda.empty_cache()

                out_dir_2 = os.path.join(tmp_root, "out_00_repeat")
                os.makedirs(out_dir_2, exist_ok=True)
                cli_rep = worker.run_cli(scan01_cache["scan_npz_path"], out_dir_2, seed=0, timeout_sec=CLI_TIMEOUT_SEC)
                assert cli_rep.get("ok", False), f"Repeat CLI failed: {cli_rep.get('error', '')}"

                with np.load(os.path.join(out_dir_2, "panel.npz"), allow_pickle=False) as pf2:
                    rep_mono_diff = float(np.max(np.abs(pf2["mono"] - scan01_cache["live_mono"])))
                    rep_shift_diff = float(np.max(np.abs(pf2["shift"] - scan01_cache["live_shift"])))

                rep_pts = np.array(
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
                rep_ts = np.array([0.0, 0.37, 0.82, 1.0], dtype=np.float32)

                d1, k1 = evaluate_deformation(scan01_cache["out_dir_1"], rep_pts, rep_ts)
                d2, k2 = evaluate_deformation(out_dir_2, rep_pts, rep_ts)
                disp_change = float(np.mean(np.linalg.norm(d1.astype(np.float64) - d2.astype(np.float64), axis=-1)))
                det_change = float(
                    np.mean(np.abs(np.linalg.det(k1.astype(np.float64)) - np.linalg.det(k2.astype(np.float64))))
                )

                # Full-volume RMSE at t = 0.37 * 1000 <= 0.65
                t037 = np.array([0.37], dtype=np.float32)
                with np.load(os.path.join(out_dir_2, "model.npz"), allow_pickle=False) as mf2:
                    xyz2 = np.asarray(mf2["xyz"], dtype=np.float32)
                    dens2 = np.asarray(mf2["density"], dtype=np.float32)
                    scal2 = np.asarray(mf2["scaling"], dtype=np.float32)
                    rot2 = np.asarray(mf2["rotation"], dtype=np.float32)

                dg1, kg1 = evaluate_deformation(scan01_cache["out_dir_1"], scan01_cache["xyz_1"], t037)
                dg2, kg2 = evaluate_deformation(out_dir_2, xyz2, t037)
                v1 = render_volume_independent(
                    scan01_cache["xyz_1"],
                    scan01_cache["density_1"],
                    scan01_cache["scaling_1"],
                    scan01_cache["rotation_1"],
                    dg1[0],
                    kg1[0],
                    scan01_cache["scanner_cfg"],
                )
                v2 = render_volume_independent(
                    xyz2, dens2, scal2, rot2, dg2[0], kg2[0], scan01_cache["scanner_cfg"]
                )
                vol_rep_rmse_e3 = 1000.0 * float(np.sqrt(np.mean((v1 - v2) ** 2)))

                rep_case["metrics"] = {
                    "rep_mono_diff": rep_mono_diff,
                    "rep_shift_diff": rep_shift_diff,
                    "mean_disp_change_world": disp_change,
                    "mean_det_change": det_change,
                    "full_vol_rmse_e3_t037": vol_rep_rmse_e3,
                }
                rep_case["checks"] = {
                    "panel_repeat": (rep_mono_diff <= 1e-5) and (rep_shift_diff <= 1e-5),
                    "disp_repeat": disp_change <= 0.008,
                    "det_repeat": det_change <= 0.012,
                    "vol_repeat": vol_rep_rmse_e3 <= 0.65,
                }
                rep_case["passed"] = all(rep_case["checks"].values())
            except Exception as e:
                rep_case["passed"] = False
                rep_case["error"] = f"{e}\n{traceback.format_exc()}"
        else:
            rep_case["error"] = "scan_01 failed; repeatability check skipped"
        results_cases.append(rep_case)

        # -------------------------------------------------------------------
        # Stage 6: Resource Budget Check per CONTRACT §5.3
        # -------------------------------------------------------------------
        eval_peak_cuda_bytes = max(eval_peak_cuda_bytes, int(torch.cuda.max_memory_allocated()))
        worker_rss_bytes = worker.max_rss_bytes
        worker_cuda_bytes = worker.max_cuda_bytes
        combined_mem_bytes = worker_rss_bytes + max(worker_cuda_bytes, eval_peak_cuda_bytes)

        res_case = {
            "id": "resource_memory_budget",
            "family": "repeatability_and_resources",
            "metrics": {
                "worker_peak_rss_gib": worker_rss_bytes / (1024**3),
                "worker_peak_cuda_gib": worker_cuda_bytes / (1024**3),
                "eval_peak_cuda_gib": eval_peak_cuda_bytes / (1024**3),
                "combined_mem_gib": combined_mem_bytes / (1024**3),
                "total_verifier_sec": time.monotonic() - t_start,
            },
            "checks": {
                "combined_le_3gib": combined_mem_bytes <= MAX_TOTAL_MEM_BYTES,
                "worker_cuda_le_2gib": worker_cuda_bytes <= MAX_CUDA_MEM_BYTES,
                "eval_cuda_le_2gib": eval_peak_cuda_bytes <= MAX_CUDA_MEM_BYTES,
            },
        }
        res_case["passed"] = all(res_case["checks"].values())
        results_cases.append(res_case)

    except Exception as e:
        results_cases.append(
            {
                "id": "verifier_fatal",
                "family": "verifier_internal",
                "passed": False,
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )
    finally:
        worker.close()
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Aggregate families & counts
    for c in results_cases:
        fam = c.get("family", "other")
        if fam not in families_summary:
            families_summary[fam] = {"total": 0, "pass": 0, "fail": 0}
        families_summary[fam]["total"] += 1
        if c.get("passed", False):
            families_summary[fam]["pass"] += 1
        else:
            families_summary[fam]["fail"] += 1

    total = len(results_cases)
    n_pass = sum(1 for c in results_cases if c.get("passed", False))
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    summary = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": time.monotonic() - t_start,
        "families": families_summary,
        "cases": results_cases,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"[VERIFIER] total={total} pass={n_pass} fail={n_fail} reward={reward:.1f} "
        f"elapsed={summary['elapsed_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
