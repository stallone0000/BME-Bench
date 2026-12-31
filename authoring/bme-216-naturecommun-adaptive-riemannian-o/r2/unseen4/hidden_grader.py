#!/usr/bin/env python3
"""GPU service verifier for 3D multi-resolution fluorescence registration."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
START = time.monotonic()
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Exact SHA-256 digests of the preserved public prefix and sensor.py
REG_MARKER = b"    # Editable extension"
REG_PREFIX_LEN = 3521
REG_PREFIX_SHA256 = "c71bce64043c1314b42767a417da7d883d500dedc253e0c7b29b99ad68017737"
SENSOR_SHA256 = "56199d6aed764bd62394f967ba158af7baeade2e544e32fd3874fad1d62167e2"

SCHEDULE = [(4, 14, 3), (2, 16, 5), (1, 22, 5)]
SMOOTH_DR = 0.0006

# Acceptance thresholds verbatim from CONTRACT.md
LIMITS = {
    "pooled": {
        "A": 0.021394,
        "B": 0.045753,
        "C": 0.113172,
        "D": 0.019967,
        "E": 0.121514,
        "F": 0.024771
    },
    "low_slip": {
        "A": 0.02084,
        "B": 0.043518,
        "C": 0.106228,
        "D": 0.019553,
        "E": 0.120400,
        "F": 0.023713
    },
    "high_slip": {
        "A": 0.022549,
        "B": 0.050500,
        "C": 0.128038,
        "D": 0.021393,
        "E": 0.125628,
        "F": 0.027236
    },
    "strong_attenuation": {
        "A": 0.023737,
        "B": 0.051633,
        "C": 0.12974,
        "D": 0.021879,
        "E": 0.119431,
        "F": 0.027337
    },
    "mild_attenuation": {
        "A": 0.020215,
        "B": 0.042623,
        "C": 0.105093,
        "D": 0.01923,
        "E": 0.126174,
        "F": 0.023309
    },
    "high_precision": {
        "A": 0.019899,
        "B": 0.041221,
        "C": 0.10178,
        "D": 0.019139,
        "E": 0.126707,
        "F": 0.022244
    },
    "low_precision": {
        "A": 0.024362,
        "B": 0.054156,
        "C": 0.134709,
        "D": 0.022015,
        "E": 0.118631,
        "F": 0.029043
    }
}

REGIME_BLOCKS = {
    "pooled": [
        1,
        2,
        3,
        4,
        5
    ],
    "low_slip": [
        1,
        2,
        4
    ],
    "high_slip": [
        3,
        5
    ],
    "strong_attenuation": [
        2,
        5
    ],
    "mild_attenuation": [
        1,
        3,
        4
    ],
    "high_precision": [
        1,
        2,
        3
    ],
    "low_precision": [
        4,
        5
    ]
}

WALL_LIMIT_SEC = 480.0
MAX_RSS_BYTES = 3 * 1024**3
MAX_CUDA_BYTES = 2 * 1024**3


# ---------------------------------------------------------------------------
# Independent reference implementation of sensor operators (no reliance on
# candidate workspace sensor.py at runtime)
# ---------------------------------------------------------------------------

class _RefBox(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: int) -> torch.Tensor:
        ctx.k = k
        return F.avg_pool3d(x, k, 1, k // 2)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        k = ctx.k
        return F.avg_pool3d(dy, k, 1, k // 2), None


class _RefScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, factor: float) -> torch.Tensor:
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad * ctx.factor, None


def ref_lncc_forward(pred: torch.Tensor, target: torch.Tensor, k: int, smooth_dr: float) -> torch.Tensor:
    if target.requires_grad and not pred.requires_grad:
        pred, target = target, pred
    p, t, pp, tt, pt = _RefBox.apply(
        torch.cat((pred, target, pred.square(), target.square(), pred * target), dim=1), k
    ).chunk(5, dim=1)
    vp = (pp - p.square()).clamp_min(0)
    vt = (tt - t.square()).clamp_min(0)
    loss = 1.0 - ((pt - p * t) / ((vp + smooth_dr) * (vt + smooth_dr)).sqrt()).mean()
    return _RefScaleGrad.apply(loss, pred.numel() / (k ** 3)) - 1.0


def ref_lattice(d: int, h: int, w: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    eye = torch.eye(3, 4, device=device, dtype=dtype)[None]
    return F.affine_grid(eye, (1, 1, d, h, w), align_corners=True)[0]


def ref_observe(engine: Any, pair: torch.Tensor, field: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        u = field.detach().requires_grad_()
        scale_vec = u.new_tensor([2.0 / (n - 1) for n in u.shape[:3][::-1]])
        grid = base + u * scale_vec
        warped = F.grid_sample(pair[1:2], grid[None], padding_mode="border", align_corners=True)
        loss = engine.forward(warped, pair[:1])
        return torch.autograd.grad(loss, u)[0]


def ref_pyramid(pair: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return pair
    r = scale
    k = torch.arange(-r, r + 1, device=pair.device, dtype=torch.float32)
    k = torch.softmax(-2.0 * (k / scale) ** 2, dim=0)
    x = pair.flatten(0, 1)[:, None]
    for i in range(3):
        shape = [1] * 5
        shape[2 + i] = 2 * r + 1
        pad = [0] * 6
        pad[4 - 2 * i : 6 - 2 * i] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[:, 0, ::scale, ::scale, ::scale].unflatten(0, pair.shape[:2])


def ref_rectify_scan(pair: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    _, _, d, h, w = pair.shape
    base = ref_lattice(d, h, w, pair.device, pair.dtype)
    intercept, x, y = offsets[:, :, :, None, None, :].unbind(2)
    delta = intercept + x * base[..., :1] + y * base[..., 1:2]
    grid = base[None] + F.pad(delta * delta.new_tensor([2/(w-1),2/(h-1)]), (0,1))
    aligned = F.grid_sample(pair[1, :, None], grid, padding_mode="border", align_corners=True)[:, 0]
    return torch.stack((pair[0], aligned))


def upsample_field(field: torch.Tensor, next_shape: Tuple[int, int, int]) -> torch.Tensor:
    # field: [d, h, w, 3] -> trilinear align_corners=True * 2
    x = field.permute(3, 0, 1, 2).unsqueeze(0)
    y = F.interpolate(x, size=next_shape, mode="trilinear", align_corners=True) * 2.0
    return y[0].permute(1, 2, 3, 0).contiguous()


# ---------------------------------------------------------------------------
# Exact hard checks and float64 measurement formulas (verbatim from CONTRACT.md)
# ---------------------------------------------------------------------------

def check_tensor_contract(
    t: Any, expected_shape: Tuple[int, ...], device: torch.device, name: str
) -> Optional[str]:
    if type(t) is not torch.Tensor:
        return f"{name}: expected plain torch.Tensor, got {type(t)}"
    if t.device != device:
        return f"{name}: expected device {device}, got {t.device}"
    if t.dtype != torch.float32:
        return f"{name}: expected float32, got {t.dtype}"
    if tuple(t.shape) != expected_shape:
        return f"{name}: expected shape {expected_shape}, got {tuple(t.shape)}"
    if not bool(torch.isfinite(t).all().item()):
        return f"{name}: contains non-finite values"
    return None


def max_outer_face_abs(field: torch.Tensor) -> float:
    vals = [
        field[0].abs().max(),
        field[-1].abs().max(),
        field[:, 0].abs().max(),
        field[:, -1].abs().max(),
        field[:, :, 0].abs().max(),
        field[:, :, -1].abs().max(),
    ]
    return float(torch.stack(vals).max().item())


def check_discrete_volume_ratios(field: torch.Tensor) -> Tuple[bool, float, float]:
    """Check all 8 corners of every elementary voxel cell in [0.05, 6.0]."""
    w = field.detach().to(dtype=torch.float64)
    d, h, nx = w.shape[:3]
    zz = torch.arange(d, device=w.device, dtype=torch.float64)[:, None, None]
    yy = torch.arange(h, device=w.device, dtype=torch.float64)[None, :, None]
    xx = torch.arange(nx, device=w.device, dtype=torch.float64)[None, None, :]
    phi_x = xx + w[..., 0]
    phi_y = yy + w[..., 1]
    phi_z = zz + w[..., 2]
    phi = torch.stack((phi_x, phi_y, phi_z), dim=-1)  # [D, H, W, 3]

    # Forward differences along x, y, z
    dx_all = phi[:, :, 1:, :] - phi[:, :, :-1, :]  # [D, H, W-1, 3]
    dy_all = phi[:, 1:, :, :] - phi[:, :-1, :, :]  # [D, H-1, W, 3]
    dz_all = phi[1:, :, :, :] - phi[:-1, :, :, :]  # [D-1, H, W, 3]

    min_det = float("inf")
    max_det = float("-inf")
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                ex = dx_all[cz : d - 1 + cz, cy : h - 1 + cy, :, :]
                ey = dy_all[cz : d - 1 + cz, :, cx : nx - 1 + cx, :]
                ez = dz_all[:, cy : h - 1 + cy, cx : nx - 1 + cx, :]
                # det([ex, ey, ez]) = ex . (ey x ez)
                cross_yz = torch.cross(ey, ez, dim=-1)
                det = (ex * cross_yz).sum(dim=-1)
                mn = float(det.min().item())
                mx = float(det.max().item())
                if mn < min_det:
                    min_det = mn
                if mx > max_det:
                    max_det = mx
    ok = (min_det >= 0.05) and (max_det <= 6.0)
    return ok, min_det, max_det


def physical_jacobian_f64(w: torch.Tensor, spacing: Tuple[float, float, float]) -> torch.Tensor:
    """Compute physical Jacobian J(w) [D, H, W, 3, 3] in float64 per CONTRACT.md."""
    sx, sy, sz = [float(s) for s in spacing]
    svec = torch.tensor([sx, sy, sz], device=w.device, dtype=torch.float64)
    # dw/dx along axis 2, dw/dy along axis 1, dw/dz along axis 0
    dwx = torch.empty_like(w)
    dwx[:, :, 1:-1] = (w[:, :, 2:] - w[:, :, :-2]) / (2.0 * sx)
    dwx[:, :, 0] = (w[:, :, 1] - w[:, :, 0]) / sx
    dwx[:, :, -1] = (w[:, :, -1] - w[:, :, -2]) / sx

    dwy = torch.empty_like(w)
    dwy[:, 1:-1, :] = (w[:, 2:, :] - w[:, :-2, :]) / (2.0 * sy)
    dwy[:, 0, :] = (w[:, 1, :] - w[:, 0, :]) / sy
    dwy[:, -1, :] = (w[:, -1, :] - w[:, -2, :]) / sy

    dwz = torch.empty_like(w)
    dwz[1:-1, :, :] = (w[2:, :, :] - w[:-2, :, :]) / (2.0 * sz)
    dwz[0, :, :] = (w[1, :, :] - w[0, :, :]) / sz
    dwz[-1, :, :] = (w[-1, :, :] - w[-2, :, :]) / sz

    col0 = dwx * svec
    col0[..., 0] += 1.0
    col1 = dwy * svec
    col1[..., 1] += 1.0
    col2 = dwz * svec
    col2[..., 2] += 1.0
    return torch.stack((col0, col1, col2), dim=-1)  # [D, H, W, 3, 3]


def eval_table_R_f64(q: torch.Tensor, table: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Evaluate R(c, q, table) for both channels c=0,1.
    q: [..., 3] (x, y, z) float64; table: [2, D, 3, 2] float64.
    Returns [2, ..., 3] float64.
    """
    d = table.shape[1]
    qz = q[..., 2].clamp(0.0, float(d - 1))
    z0 = torch.floor(qz).to(torch.long)
    z1 = (z0 + 1).clamp_max(d - 1)
    frac = (qz - z0.to(torch.float64)).unsqueeze(-1)  # [..., 1]
    out_list = []
    for c in (0, 1):
        row = torch.lerp(table[c][z0], table[c][z1], frac[..., None])
        bxy = (row[..., 0, :] + row[..., 1, :]*(2*q[..., :1]/(w-1)-1)
               + row[..., 2, :]*(2*q[..., 1:2]/(h-1)-1))
        shifted = q.clone()
        shifted[..., 0] = shifted[..., 0] + bxy[..., 0]
        shifted[..., 1] = shifted[..., 1] + bxy[..., 1]
        out_list.append(shifted)
    return torch.stack(out_list, dim=0)


def trilinear_sample_field_f64(field: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Exact float64 trilinear interpolation of field [D, H, W, 3] at pts [..., 3] (x,y,z), clamped."""
    d, h, w = field.shape[:3]
    x = pts[..., 0].clamp(0.0, float(w - 1))
    y = pts[..., 1].clamp(0.0, float(h - 1))
    z = pts[..., 2].clamp(0.0, float(d - 1))

    x0 = torch.floor(x).to(torch.long)
    y0 = torch.floor(y).to(torch.long)
    z0 = torch.floor(z).to(torch.long)
    x1 = (x0 + 1).clamp_max(w - 1)
    y1 = (y0 + 1).clamp_max(h - 1)
    z1 = (z0 + 1).clamp_max(d - 1)

    fx = (x - x0.to(torch.float64)).unsqueeze(-1)
    fy = (y - y0.to(torch.float64)).unsqueeze(-1)
    fz = (z - z0.to(torch.float64)).unsqueeze(-1)

    c000 = field[z0, y0, x0]
    c001 = field[z0, y0, x1]
    c010 = field[z0, y1, x0]
    c011 = field[z0, y1, x1]
    c100 = field[z1, y0, x0]
    c101 = field[z1, y0, x1]
    c110 = field[z1, y1, x0]
    c111 = field[z1, y1, x1]

    c00 = c000 + fx * (c001 - c000)
    c01 = c010 + fx * (c011 - c010)
    c10 = c100 + fx * (c101 - c100)
    c11 = c110 + fx * (c111 - c110)

    c0 = c00 + fy * (c01 - c00)
    c1 = c10 + fy * (c11 - c10)
    return c0 + fz * (c1 - c0)


def compute_pair_metrics(
    u_f32: torch.Tensor,
    v_f32: torch.Tensor,
    offsets_list_f32: List[torch.Tensor],
    t_true_f64: torch.Tensor,
    b_true_f64: torch.Tensor,
    genuine: torch.Tensor,
    spacing: Tuple[float, float, float],
) -> Dict[str, float]:
    device = u_f32.device
    u = u_f32.detach().to(torch.float64)
    v = v_f32.detach().to(torch.float64)
    t = t_true_f64.to(device=device, dtype=torch.float64)
    b = b_true_f64.to(device=device, dtype=torch.float64)
    *a_list, confidence = [a.detach().double() for a in offsets_list_f32]
    metric_C = float((confidence - genuine.double()).square().mean())

    d, h, w = u.shape[:3]
    sx, sy, sz = [float(s) for s in spacing]
    svec = torch.tensor([sx, sy, sz], device=device, dtype=torch.float64)
    sxy = torch.tensor([sx, sy], device=device, dtype=torch.float64)

    cz, cy, cx = d // 8, h // 8, w // 8
    slz = slice(cz, d - cz)
    sly = slice(cy, h - cy)
    slx = slice(cx, w - cx)

    # A: mean ||S(u[p] - t[p])||_2 over cropped interior
    diff_crop = (u[slz, sly, slx] - t[slz, sly, slx]) * svec
    metric_A = float(torch.linalg.vector_norm(diff_crop, dim=-1).mean().item())

    # Coordinates grid
    zz = torch.arange(d, device=device, dtype=torch.float64)[:, None, None].expand(d, h, w)
    yy = torch.arange(h, device=device, dtype=torch.float64)[None, :, None].expand(d, h, w)
    xx = torch.arange(w, device=device, dtype=torch.float64)[None, None, :].expand(d, h, w)
    p_grid = torch.stack((xx, yy, zz), dim=-1)  # [D, H, W, 3]

    # B: 95th percentile raw localization error over both channels & cropped centers
    p_crop = p_grid[slz, sly, slx]
    q_est = p_crop + u[slz, sly, slx]
    q_tru = p_crop + t[slz, sly, slx]
    r_est = eval_table_R_f64(q_est, a_list[2], h, w)  # [2, Dc, Hc, Wc, 3]
    r_tru = eval_table_R_f64(q_tru, b, h, w)
    loc_err = torch.linalg.vector_norm((r_est - r_tru) * svec, dim=-1).reshape(-1)
    loc_sorted, _ = torch.sort(loc_err)
    m = loc_sorted.numel()
    rank = 0.95 * (m - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, m - 1)
    frac = rank - lo
    metric_B = float((loc_sorted[lo] * (1.0 - frac) + loc_sorted[hi] * frac).item())

    # D: physical Jacobian J(u), J(t) computed BEFORE cropping
    Ju = physical_jacobian_f64(u, spacing)[slz, sly, slx]
    Jt = physical_jacobian_f64(t, spacing)[slz, sly, slx]
    eye3 = torch.eye(3, device=device, dtype=torch.float64)
    Eu = 0.5 * (Ju.transpose(-1, -2) @ Ju - eye3)
    Et = 0.5 * (Jt.transpose(-1, -2) @ Jt - eye3)
    metric_D = float(torch.linalg.matrix_norm(Eu - Et, ord="fro").mean().item())

    # E: two-way round-trip RMS over ALL native centers and BOTH orders (u,v), (v,u)
    vu = u + trilinear_sample_field_f64(v, p_grid + u)
    uv = v + trilinear_sample_field_f64(u, p_grid + v)
    sq_uv = ((vu * svec) ** 2).sum(dim=-1)
    sq_vu = ((uv * svec) ** 2).sum(dim=-1)
    metric_E = float(torch.sqrt(0.5 * (sq_uv.mean() + sq_vu.mean())).item())

    # Normalize by physical bending at the sampling scale.
    curvature = sum((torch.diff(t, n=2, dim=i)*svec).square().sum(-1).mean()
                    for i in range(3))
    metric_E /= max(1e-8, float(curvature.sqrt()))

    # F: RMS over the detector footprint, at each slice and acquisition.
    # Uniform normalized detector coordinates have zero mean and E[x^2]=(W+1)/(3(W-1)).
    variance = sxy.new_tensor([1., (w+1)/(3*(w-1)), (h+1)/(3*(h-1))])
    pixel_mse = ((torch.stack(a_list) - b)*sxy).square().sum(-1) @ variance
    metric_F = float(pixel_mse.sqrt().mean())

    return {
        "A": metric_A,
        "B": metric_B,
        "C": metric_C,
        "D": metric_D,
        "E": metric_E,
        "F": metric_F,
    }


# ---------------------------------------------------------------------------
# Independent 3D fluorescence tissue, diffeomorphism, drift & bead generator
# ---------------------------------------------------------------------------

@dataclass
class PairConfig:
    pair_id: int
    block: int
    seed: int
    shape: Tuple[int, int, int]  # (D, H, W), all 1 mod 4 in [21, 57]
    spacing: Tuple[float, float, float]  # (sx, sy, sz) in um


def build_pair_configs() -> List[PairConfig]:
    """Deterministic 60-pair schedule: 5 blocks x 12 pairs covering full contract range."""
    # Prespecified microscope geometry panel, independent of phantom seed.
    rng = np.random.default_rng(418297)
    # Shapes covering 21..57 (1 mod 4), balanced for fast thorough GPU verification
    size_pool = [
        (25, 33, 33),
        (29, 37, 33),
        (33, 33, 37),
        (29, 41, 41),
        (37, 37, 37),
        (25, 45, 41),
        (33, 41, 45),
        (41, 37, 33),
        (21, 37, 45),
        (37, 45, 41),
        (29, 49, 45),
        (33, 37, 57),
    ]
    configs: List[PairConfig] = []
    pid = 0
    for block in range(1, 6):
        # Two balanced sets of scanner settings, the second reserved for
        # calibration. Only the first twelve contribute to verification.
        for idx in range(24):
            if idx % len(size_pool) == 0:
                perm = rng.permutation(len(size_pool))
            shape = size_pool[int(perm[idx % len(size_pool)])]
            # Ensure block 3 tests high axial anisotropy (small sx,sy, large sz)
            if block == 3:
                sx = float(rng.uniform(0.14, 0.165))
                sy = float(rng.uniform(0.14, 0.165))
                sz = float(rng.uniform(0.41, 0.48))
            elif block == 5:
                sx = float(rng.uniform(0.145, 0.185))
                sy = float(rng.uniform(0.145, 0.185))
                sz = float(rng.uniform(0.36, 0.46))
            else:
                sx = float(rng.uniform(0.14, 0.20))
                sy = float(rng.uniform(0.14, 0.20))
                sz = float(rng.uniform(0.28, 0.42))
            if idx >= 12:
                continue
            seed = 14378169 + block * 1000 + idx * 37
            configs.append(PairConfig(pair_id=pid, block=block, seed=seed, shape=shape, spacing=(sx, sy, sz)))
            pid += 1
    return configs


def _eval_velocity_field(
    pts: torch.Tensor,
    shape: Tuple[int, int, int],
    modes: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate smooth boundary-vanishing stationary velocity field v(p) at pts [..., 3] (x,y,z)."""
    d, h, w = shape
    xn = pts[..., 0] / float(w - 1)
    yn = pts[..., 1] / float(h - 1)
    zn = pts[..., 2] / float(d - 1)

    # Smooth boundary clamp strictly 0 on all 6 outer faces
    wb = (
        torch.sin(math.pi * xn.clamp(0.0, 1.0))
        * torch.sin(math.pi * yn.clamp(0.0, 1.0))
        * torch.sin(math.pi * zn.clamp(0.0, 1.0))
    )  # [...]

    # Multi-frequency Fourier modes
    # freqs: [M, 3], phases: [M], amps: [M, 3]
    freqs = modes["freqs"]
    phases = modes["phases"]
    amps = modes["amps"]
    # pts_n: [..., 3]
    pts_n = torch.stack((xn, yn, zn), dim=-1)
    arg = 2.0 * math.pi * (pts_n.unsqueeze(-2) * freqs).sum(dim=-1) + phases  # [..., M]
    # Add low-order non-zero-mean baseline + oscillatory modes
    vel = torch.einsum("...m,mc->...c", torch.cos(arg), amps) + modes["dc_amp"]

    # Localized radial expansion / compression pockets
    centers = modes["blob_centers"]  # [K, 3] in normalized coords
    widths = modes["blob_widths"]    # [K]
    strengths = modes["blob_strengths"]  # [K]
    diff = pts_n.unsqueeze(-2) - centers  # [..., K, 3]
    r2 = (diff ** 2).sum(dim=-1)  # [..., K]
    gauss = torch.exp(-0.5 * r2 / (widths ** 2))  # [..., K]
    vel = vel + torch.einsum("...k,...kc->...c", strengths * gauss, diff / widths.unsqueeze(-1))

    # Scale by voxel extents and boundary window
    return vel * wb.unsqueeze(-1)


def generate_diffeomorphism(
    cfg: PairConfig, rng: np.random.Generator, device: torch.device
) -> torch.Tensor:
    """Generate smooth boundary-clamped diffeomorphic tissue displacement t [D, H, W, 3] float64."""
    d, h, w = cfg.shape
    block = cfg.block

    # Scale smoothly with smallest dimension so D=21 volumes don't get unphysically steep curvature
    size_damp = 0.76 * min(1.0, (min(d, h, w) / 31.0) ** 0.75)

    if block == 1:
        # Local expansion emphasis
        fourier_scale = np.array([0.85, 0.85, 0.44]) * size_damp
        dc_scale = np.array([0.75, 0.75, 0.34]) * size_damp
        n_blobs = 4
        blob_amp = 1.25 * size_damp
        blob_w_range = (0.25, 0.35)
    elif block == 2:
        # Chromatic drift & uneven staining
        fourier_scale = np.array([0.82, 0.82, 0.42]) * size_damp
        dc_scale = np.array([0.72, 0.72, 0.32]) * size_damp
        n_blobs = 3
        blob_amp = 0.90 * size_damp
        blob_w_range = (0.26, 0.36)
    elif block == 3:
        # Axial anisotropy & slip (stronger axial motion)
        fourier_scale = np.array([0.78, 0.78, 0.56]) * size_damp
        dc_scale = np.array([0.68, 0.68, 0.46]) * size_damp
        n_blobs = 3
        blob_amp = 0.92 * size_damp
        blob_w_range = (0.26, 0.36)
    elif block == 4:
        # Mismatched optical blur
        fourier_scale = np.array([0.78, 0.78, 0.42]) * size_damp
        dc_scale = np.array([0.68, 0.68, 0.32]) * size_damp
        n_blobs = 3
        blob_amp = 0.88 * size_damp
        blob_w_range = (0.26, 0.36)
    else:
        # Block 5: combined stress
        fourier_scale = np.array([0.86, 0.86, 0.54]) * size_damp
        dc_scale = np.array([0.74, 0.74, 0.44]) * size_damp
        n_blobs = 4
        blob_amp = 1.12 * size_damp
        blob_w_range = (0.25, 0.35)

    n_modes = 8
    freqs_np = rng.uniform(0.28, 0.80, size=(n_modes, 3))
    phases_np = rng.uniform(0.0, 2.0 * math.pi, size=(n_modes,))
    freq_norm = np.linalg.norm(freqs_np, axis=1, keepdims=True)
    amps_np = rng.normal(0.0, 1.0, size=(n_modes, 3)) / (freq_norm ** 1.6)
    amps_np = amps_np / (np.linalg.norm(amps_np, axis=0, keepdims=True) + 1e-8) * fourier_scale

    # Guaranteed non-zero smooth DC bulge (non-zero slice mean in x,y so t_xy and b_xy mix!)
    dc_signs = rng.choice([-1.0, 1.0], size=(3,))
    dc_amp_np = dc_signs * rng.uniform(0.55, 1.05, size=(3,)) * dc_scale

    blob_centers_np = rng.uniform(0.25, 0.75, size=(n_blobs, 3))
    blob_widths_np = rng.uniform(blob_w_range[0], blob_w_range[1], size=(n_blobs,))
    blob_strengths_np = rng.choice([-1.0, 1.0], size=(n_blobs,)) * rng.uniform(0.55, 1.0, size=(n_blobs,)) * blob_amp
    if block == 1:
        blob_strengths_np[: n_blobs // 2 + 1] = np.abs(blob_strengths_np[: n_blobs // 2 + 1])

    zz = torch.arange(d, device=device, dtype=torch.float64)[:, None, None].expand(d, h, w)
    yy = torch.arange(h, device=device, dtype=torch.float64)[None, :, None].expand(d, h, w)
    xx = torch.arange(w, device=device, dtype=torch.float64)[None, None, :].expand(d, h, w)
    p0 = torch.stack((xx, yy, zz), dim=-1)

    scale_factor = 1.0
    for _attempt in range(6):
        modes = {
            "freqs": torch.tensor(freqs_np, device=device, dtype=torch.float64),
            "phases": torch.tensor(phases_np, device=device, dtype=torch.float64),
            "amps": torch.tensor(amps_np * scale_factor, device=device, dtype=torch.float64),
            "dc_amp": torch.tensor(dc_amp_np * scale_factor, device=device, dtype=torch.float64),
            "blob_centers": torch.tensor(blob_centers_np, device=device, dtype=torch.float64),
            "blob_widths": torch.tensor(blob_widths_np, device=device, dtype=torch.float64),
            "blob_strengths": torch.tensor(blob_strengths_np * scale_factor, device=device, dtype=torch.float64),
        }
        pts = p0.clone()
        n_steps = 12
        dt = 1.0 / n_steps
        for _ in range(n_steps):
            k1 = _eval_velocity_field(pts, cfg.shape, modes)
            k2 = _eval_velocity_field(pts + 0.5 * dt * k1, cfg.shape, modes)
            k3 = _eval_velocity_field(pts + 0.5 * dt * k2, cfg.shape, modes)
            k4 = _eval_velocity_field(pts + dt * k3, cfg.shape, modes)
            pts = pts + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = pts - p0
        t[0] = 0.0; t[-1] = 0.0
        t[:, 0] = 0.0; t[:, -1] = 0.0
        t[:, :, 0] = 0.0; t[:, :, -1] = 0.0

        ok, mn, mx = check_discrete_volume_ratios(t.to(torch.float32))
        if ok and mn >= 0.52 and mx <= 2.10:
            return t
        scale_factor *= 0.80

    return t


def generate_detector_offsets(
    cfg: PairConfig, rng: np.random.Generator, device: torch.device
) -> torch.Tensor:
    """Generate detector offset table b [2, D, 3, 2] float64 in native voxels, |b| <= 3.0."""
    d = cfg.shape[0]
    block = cfg.block
    zn = np.linspace(0.0, 1.0, d)

    # 1. Common stage wander (smooth drift shared by both channels)
    c_lin = rng.uniform(-0.7, 0.7, size=(2,))
    c_quad = rng.uniform(-0.5, 0.5, size=(2,))
    c_sin_amp = rng.uniform(-0.45, 0.45, size=(2,))
    c_sin_freq = rng.uniform(0.8, 1.9, size=(2,))
    c_sin_phase = rng.uniform(0.0, 2.0 * math.pi, size=(2,))
    c_base = rng.uniform(-0.4, 0.4, size=(2,))
    common = (
        c_base[None, :]
        + c_lin[None, :] * (zn[:, None] - 0.5)
        + c_quad[None, :] * ((zn[:, None] - 0.5) ** 2 - 1.0 / 12.0) * 4.0
        + c_sin_amp[None, :] * np.sin(2.0 * math.pi * c_sin_freq[None, :] * zn[:, None] + c_sin_phase[None, :])
    )  # [D, 2]

    # 2. Color-dependent chromatic runout
    chrom_scale = 1.15 if block in (2, 5) else 0.45
    b = np.zeros((2, d, 2), dtype=np.float64)
    for c in (0, 1):
        sign = 1.0 if c == 0 else -1.0
        ch_base = sign * rng.uniform(0.15, 0.55, size=(2,)) * chrom_scale
        ch_lin = sign * rng.uniform(-0.65, 0.65, size=(2,)) * chrom_scale
        ch_quad = rng.uniform(-0.45, 0.45, size=(2,)) * chrom_scale
        ch_sin = rng.uniform(-0.35, 0.35, size=(2,)) * chrom_scale
        ch_freq = rng.uniform(0.9, 2.2, size=(2,))
        ch_phase = rng.uniform(0.0, 2.0 * math.pi, size=(2,))
        chrom = (
            ch_base[None, :]
            + ch_lin[None, :] * (zn[:, None] - 0.5)
            + ch_quad[None, :] * ((zn[:, None] - 0.5) ** 2) * 3.0
            + ch_sin[None, :] * np.sin(2.0 * math.pi * ch_freq[None, :] * zn[:, None] + ch_phase[None, :])
        )
        # 3. Per-slice jitter
        jit_std = 0.045 if block in (3, 5) else 0.025
        jitter = rng.normal(0.0, jit_std, size=(d, 2))
        b[c] = common + chrom + jitter

    # 4. Abrupt slips at different depths in each channel
    if block in (3, 5):
        # High slip regime: 1-2 sharp slips per channel at distinct depths
        for c in (0, 1):
            n_slips = 1 + (cfg.pair_id+c)%2
            # Avoid very first/last 3 slices
            z_cuts = sorted(rng.choice(np.arange(4, d - 4), size=n_slips, replace=False).tolist())
            for zc in z_cuts:
                angle = rng.uniform(0.0, 2.0 * math.pi)
                mag = rng.uniform(0.85, 1.65)
                step = np.array([math.cos(angle) * mag, math.sin(angle) * mag])
                b[c, zc:, :] += step[None, :]
    else:
        # Low slip regime: 0 or 1 small slip per channel
        for c in (0, 1):
            if (cfg.pair_id+c)%2:
                zc = int(rng.integers(4, d - 4))
                angle = rng.uniform(0.0, 2.0 * math.pi)
                mag = rng.uniform(0.25, 0.55)
                step = np.array([math.cos(angle) * mag, math.sin(angle) * mag])
                b[c, zc:, :] += step[None, :]

    # Center overall mean lightly and enforce strict bound |b| <= 2.85 (<= 3.0 contract)
    max_abs = float(np.max(np.abs(b)))
    if max_abs > 2.85:
        b = b * (2.85 / max_abs)
    # The two scanner axes have coupled focus-dependent scale and shear.
    # Galvo gain resets can occur independently of stage slips.
    base = np.zeros((2,d,3,2))
    base[:,:,0] = b
    def runout():
        phase = rng.uniform(-math.pi, math.pi, (1,2,2))
        omega = rng.uniform(.55,1.65,(1,2,2))*2*math.pi
        z = zn[:,None,None]
        return (.4*rng.normal(size=(1,2,2)) + (z-.5)*rng.normal(size=(1,2,2))
                + .6*np.sin(z*omega + phase))
    common_gain = runout()
    for c in range(2):
        slope = .65*common_gain + (.85 if block in (2,5) else .52)*runout()
        if block in (3,4,5):
            cut = int(rng.integers(d//4,3*d//4))
            slope[cut:] += rng.uniform(-.88,.88,(2,2))
        slope += rng.normal(0, .012, slope.shape)
        base[c,:,1:] = np.clip(slope,-1.85,1.85)
    return torch.tensor(base, device=device, dtype=torch.float64)


def _eval_fluorescence_scene(
    q: torch.Tensor,
    spacing: Tuple[float, float, float],
    scene: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Evaluate continuous 2-channel 3D fluorescence tissue density at voxel coordinates q [..., 3] (x,y,z).
    Returns [2, ...] float32 with rich multi-scale cellular/filamentous/vesicular contrast (std ~ 0.65).
    """
    flat_q = q.to(torch.float32).reshape(-1, 3)  # [N, 3] in native voxels
    n_pts = flat_q.shape[0]

    proj = flat_q @ scene["wave_k"].T + scene["wave_phi"]  # [N, K]
    cos_p = torch.cos(proj)
    sin_p = torch.sin(proj)

    out_channels = []
    for c in (0, 1):
        # Multi-scale cellular / organelle wave texture
        tex = cos_p @ scene["wave_w"][c]  # [N]
        # Sharp 3D filamentous / membrane ridge network
        f1 = cos_p @ scene["ridge1_w"][c]
        f2 = sin_p @ scene["ridge2_w"][c]
        filaments = torch.exp(-((f1 ** 2 + f2 ** 2) / 0.16))

        # Dense 3D fluorescent puncta / nuclei / vesicles (chunked)
        centers = scene["puncta_c"][c]  # [P, 3]
        inv_r2 = scene["puncta_inv_r2"][c]  # [P, 3]
        amps = scene["puncta_a"][c]  # [P]
        puncta = torch.zeros(n_pts, device=q.device, dtype=torch.float32)
        chunk = 16384
        for s0 in range(0, n_pts, chunk):
            xc = flat_q[s0 : s0 + chunk]  # [B, 3]
            d2 = (((xc[:, None, :] - centers[None, :, :]) ** 2) * inv_r2[None, :, :]).sum(dim=-1)
            puncta[s0 : s0 + chunk] = (torch.exp(-0.5 * d2) * amps[None, :]).sum(dim=-1)

        raw = 0.25 + 0.85 * tex + 1.45 * filaments + 1.25 * puncta
        val = F.softplus(raw * 2.5) / 2.5
        out_channels.append(val.reshape(q.shape[:-1]))
    return torch.stack(out_channels, dim=0)


def _separable_gauss3d(vol: torch.Tensor, sigmas_zyx: Tuple[float, float, float]) -> torch.Tensor:
    """Apply separable 3D Gaussian blur to vol [C, D, H, W] with replicate padding."""
    x = vol[:, None]  # [C, 1, D, H, W]
    for axis, sig in enumerate(sigmas_zyx):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=vol.device, dtype=torch.float32)
        w = torch.exp(-0.5 * (k / sig) ** 2)
        w = w / w.sum()
        shape = [1] * 5
        shape[2 + axis] = 2 * r + 1
        pad = [0] * 6
        pad[4 - 2 * axis : 6 - 2 * axis] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode="replicate"), w.view(shape))
    return x[:, 0]


def generate_pair_data(
    cfg: PairConfig, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (raw_pair [2, 2, D, H, W], tracks [2, 16*D, 6], t_true [D, H, W, 3] f64, b_true [2, D, 3, 2] f64, genuine mask)."""
    rng = np.random.default_rng(cfg.seed)
    d, h, w = cfg.shape
    sx, sy, sz = cfg.spacing
    block = cfg.block

    t_true = generate_diffeomorphism(cfg, rng, device)
    b_true = generate_detector_offsets(cfg, rng, device)

    # Multi-scale 3D fluorescence tissue scene in native voxel coordinates
    # Three octave bands aligned with multi-res scales s=4, s=2, s=1
    k_list = []
    w_band_list = []
    for n_w, lam_lo, lam_hi, amp in [
        (16, 10.0, 18.0, 0.55),
        (24, 4.8, 9.6, 0.65),
        (28, 2.5, 4.8, 0.55),
    ]:
        dirs = rng.normal(0.0, 1.0, size=(n_w, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
        lams = rng.uniform(lam_lo, lam_hi, size=(n_w, 1))
        k_list.append((2.0 * math.pi / lams) * dirs)
        w_band_list.append(np.full((n_w,), amp / math.sqrt(n_w), dtype=np.float32))
    wave_k = np.concatenate(k_list, axis=0).astype(np.float32)  # [68, 3]
    band_amp = np.concatenate(w_band_list, axis=0).astype(np.float32)
    n_waves = wave_k.shape[0]
    wave_phi = rng.uniform(0.0, 2.0 * math.pi, size=(n_waves,)).astype(np.float32)

    w_shared = rng.normal(0.0, 1.0, size=(n_waves,)).astype(np.float32) * band_amp
    w_ch0 = 0.68 * w_shared + 0.73 * rng.normal(0.0, 1.0, size=(n_waves,)).astype(np.float32) * band_amp
    w_ch1 = 0.68 * w_shared + 0.73 * rng.normal(0.0, 1.0, size=(n_waves,)).astype(np.float32) * band_amp

    ridge_mask = np.zeros((n_waves,), dtype=np.float32)
    ridge_mask[:40] = 1.0 / math.sqrt(40.0)
    r1_shared = rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask
    r2_shared = rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask
    r1_w = np.stack([
        0.60 * r1_shared + 0.80 * rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask,
        0.60 * r1_shared + 0.80 * rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask,
    ], axis=0)
    r2_w = np.stack([
        0.60 * r2_shared + 0.80 * rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask,
        0.60 * r2_shared + 0.80 * rng.normal(0.0, 1.25, size=(n_waves,)).astype(np.float32) * ridge_mask,
    ], axis=0)

    # Dense 3D fluorescent puncta / organelles in voxel coords
    vox_ext = np.array([w - 1.0, h - 1.0, d - 1.0], dtype=np.float32)
    n_puncta = 96
    n_coloc = 36
    c_coloc = rng.uniform(0.05, 0.95, size=(n_coloc, 3)).astype(np.float32) * vox_ext[None, :]
    c_p0 = np.concatenate([c_coloc, rng.uniform(0.03, 0.97, size=(n_puncta - n_coloc, 3)).astype(np.float32) * vox_ext[None, :]], axis=0)
    c_p1 = np.concatenate([c_coloc, rng.uniform(0.03, 0.97, size=(n_puncta - n_coloc, 3)).astype(np.float32) * vox_ext[None, :]], axis=0)
    r_p0 = rng.uniform(1.15, 2.85, size=(n_puncta, 3)).astype(np.float32)
    r_p1 = rng.uniform(1.15, 2.85, size=(n_puncta, 3)).astype(np.float32)
    a_p0 = rng.uniform(0.65, 1.55, size=(n_puncta,)).astype(np.float32)
    a_p1 = rng.uniform(0.65, 1.55, size=(n_puncta,)).astype(np.float32)

    scene = {
        "wave_k": torch.tensor(wave_k, device=device),
        "wave_phi": torch.tensor(wave_phi, device=device),
        "wave_w": torch.tensor(np.stack([w_ch0, w_ch1], axis=0), device=device),
        "ridge1_w": torch.tensor(r1_w, device=device),
        "ridge2_w": torch.tensor(r2_w, device=device),
        "puncta_c": torch.tensor(np.stack([c_p0, c_p1], axis=0), device=device),
        "puncta_inv_r2": torch.tensor(np.stack([1.0 / (r_p0 ** 2), 1.0 / (r_p1 ** 2)], axis=0), device=device),
        "puncta_a": torch.tensor(np.stack([a_p0, a_p1], axis=0), device=device),
    }

    zz = torch.arange(d, device=device, dtype=torch.float64)[:, None, None].expand(d, h, w)
    yy = torch.arange(h, device=device, dtype=torch.float64)[None, :, None].expand(d, h, w)
    xx = torch.arange(w, device=device, dtype=torch.float64)[None, None, :].expand(d, h, w)
    p_grid = torch.stack((xx, yy, zz), dim=-1)

    fixed_clean = _eval_fluorescence_scene(p_grid + t_true, cfg.spacing, scene)  # [2, D, H, W]

    pad_xy = 11
    hp, wp = h + 2 * pad_xy, w + 2 * pad_xy
    zzp = torch.arange(d, device=device, dtype=torch.float64)[:, None, None].expand(d, hp, wp)
    yyp = (torch.arange(hp, device=device, dtype=torch.float64) - pad_xy)[None, :, None].expand(d, hp, wp)
    xxp = (torch.arange(wp, device=device, dtype=torch.float64) - pad_xy)[None, None, :].expand(d, hp, wp)
    q_pad_grid = torch.stack((xxp, yyp, zzp), dim=-1)
    mov_clean_pad = _eval_fluorescence_scene(q_pad_grid, cfg.spacing, scene)

    # Optical PSF blur (mismatched across frames & channels, emphasized in Block 4 & 5)
    psf_f0 = (float(rng.uniform(0.18, 0.30)), float(rng.uniform(0.22, 0.36)), float(rng.uniform(0.22, 0.36)))
    psf_f1 = (float(rng.uniform(0.20, 0.32)), float(rng.uniform(0.24, 0.38)), float(rng.uniform(0.24, 0.38)))
    if block in (4, 5):
        psf_m0 = (float(rng.uniform(0.30, 0.44)), float(rng.uniform(0.38, 0.54)), float(rng.uniform(0.38, 0.54)))
        psf_m1 = (float(rng.uniform(0.32, 0.46)), float(rng.uniform(0.40, 0.56)), float(rng.uniform(0.40, 0.56)))
    else:
        psf_m0 = (float(rng.uniform(0.22, 0.36)), float(rng.uniform(0.28, 0.44)), float(rng.uniform(0.28, 0.44)))
        psf_m1 = (float(rng.uniform(0.24, 0.38)), float(rng.uniform(0.30, 0.46)), float(rng.uniform(0.30, 0.46)))

    fixed_img = torch.stack([
        _separable_gauss3d(fixed_clean[0:1], psf_f0)[0],
        _separable_gauss3d(fixed_clean[1:2], psf_f1)[0],
    ], dim=0)
    mov_blur_pad = torch.stack([
        _separable_gauss3d(mov_clean_pad[0:1], psf_m0)[0],
        _separable_gauss3d(mov_clean_pad[1:2], psf_m1)[0],
    ], dim=0)

    def _make_attenuation(
        grid_norm_zyx: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], strong: bool
    ) -> Tuple[torch.Tensor, List[Tuple[float, float, float, float]]]:
        zn_t, yn_t, xn_t = grid_norm_zyx
        att = []
        dim_pockets = []
        for c in (0, 1):
            decay = float(rng.uniform(0.65, 1.20) if strong else rng.uniform(0.12, 0.30))
            grad_x = float(rng.uniform(-0.28, 0.28) if strong else rng.uniform(-0.12, 0.12))
            grad_y = float(rng.uniform(-0.28, 0.28) if strong else rng.uniform(-0.12, 0.12))
            a = torch.exp(-decay * zn_t) * (1.0 + grad_x * (xn_t - 0.5) + grad_y * (yn_t - 0.5))
            if strong:
                for _ in range(2):
                    pz = float(rng.uniform(0.18, 0.82))
                    py = float(rng.uniform(0.18, 0.82))
                    px = float(rng.uniform(0.18, 0.82))
                    pr = float(rng.uniform(0.18, 0.28))
                    depth_drop = float(rng.uniform(0.50, 0.72))
                    r2 = ((zn_t - pz) ** 2 + (yn_t - py) ** 2 + (xn_t - px) ** 2) / (pr ** 2)
                    a = a * (1.0 - depth_drop * torch.exp(-0.5 * r2))
                    dim_pockets.append((c, px, py, pz, pr))
            att.append(a.clamp(0.14, 1.35))
        return torch.stack(att, dim=0), dim_pockets

    strong_att = block in (2, 5)
    zn_p = torch.linspace(0.0, 1.0, d, device=device)[:, None, None]
    yn_p = ((torch.arange(hp, device=device, dtype=torch.float32) - pad_xy) / float(h - 1))[None, :, None].clamp(0.0, 1.0)
    xn_p = ((torch.arange(wp, device=device, dtype=torch.float32) - pad_xy) / float(w - 1))[None, None, :].clamp(0.0, 1.0)
    att_mov_pad, dim_pockets = _make_attenuation((zn_p, yn_p, xn_p), strong=strong_att)

    zn_f = torch.linspace(0.0, 1.0, d, device=device)[:, None, None]
    yn_f = torch.linspace(0.0, 1.0, h, device=device)[None, :, None]
    xn_f = torch.linspace(0.0, 1.0, w, device=device)[None, None, :]
    att_fix, _ = _make_attenuation((zn_f, yn_f, xn_f), strong=False)

    for c in (0, 1):
        gf = float(rng.uniform(0.85, 1.25))
        gam_f = float(rng.uniform(0.92, 1.08))
        bg_f = float(rng.uniform(0.04, 0.14))
        fixed_img[c] = gf * (fixed_img[c].clamp_min(1e-4) ** gam_f) * att_fix[c] + bg_f

        gm = float(rng.uniform(0.80, 1.30))
        gam_m = float(rng.uniform(0.86, 1.16))
        bg_m = float(rng.uniform(0.05, 0.18))
        mov_blur_pad[c] = gm * (mov_blur_pad[c].clamp_min(1e-4) ** gam_m) * att_mov_pad[c] + bg_m

    raw_mov = torch.empty((2, d, h, w), device=device, dtype=torch.float32)
    ys_base = torch.arange(h, device=device, dtype=torch.float32) + pad_xy
    xs_base = torch.arange(w, device=device, dtype=torch.float32) + pad_xy
    yy_2d, xx_2d = torch.meshgrid(ys_base, xs_base, indexing="ij")
    for c in (0, 1):
        # Render raw pixels by inverting the affine map at each native plane.
        half = b_true.new_tensor([(w-1)/2,(h-1)/2])
        M = torch.eye(2,device=device,dtype=torch.float64) + b_true[c,:,1:]/half[:,None]
        raw = torch.stack((xx_2d,yy_2d),-1).double() - pad_xy
        centered = raw - half - b_true[c,:,None,None,0,:]
        ideal = torch.einsum("dhwi,dij->dhwj",centered,torch.linalg.inv(M)) + half + pad_xy
        gx,gy = (2*ideal.float()/ideal.new_tensor([wp-1,hp-1]).float()-1).unbind(-1)
        grid2d = torch.stack((gx, gy), dim=-1)
        sampled = F.grid_sample(
            mov_blur_pad[c, :, None], grid2d, mode="bicubic", padding_mode="border", align_corners=True
        )[:, 0]
        raw_mov[c] = sampled

    g_torch = torch.Generator(device=device)
    g_torch.manual_seed(int(cfg.seed) * 13 + 7)
    shot_f = 0.012 if strong_att else 0.008
    read_f = 0.009 if strong_att else 0.006
    shot_m = 0.022 if strong_att else (0.012 if block in (4, 5) else 0.009)
    read_m = 0.028 if strong_att else 0.008

    n_f = torch.randn(fixed_img.shape, generator=g_torch, device=device, dtype=torch.float32)
    n_m = torch.randn(raw_mov.shape, generator=g_torch, device=device, dtype=torch.float32)
    fixed_noisy = fixed_img + n_f * torch.sqrt((shot_f * fixed_img.clamp_min(0.0)) ** 2 + read_f ** 2)
    mov_noisy = raw_mov + n_m * torch.sqrt((shot_m * raw_mov.clamp_min(0.0)) ** 2 + read_m ** 2)
    raw_pair = torch.stack((fixed_noisy, mov_noisy), dim=0).contiguous()

    # ------------------------------------------------------------------
    # Sparse bead tracks [2, N, 6] with N = 16 * D per channel
    # ------------------------------------------------------------------
    n_beads = 16 * d
    att_mov_core = att_mov_pad[:, :, pad_xy : pad_xy + h, pad_xy : pad_xy + w].detach().cpu().numpy()
    tracks_np = np.zeros((2, n_beads, 6), dtype=np.float32)

    # Smooth relative motion of the fiducial-bearing matrix before transport.
    matrix_rng = np.random.default_rng(cfg.seed+80593)
    axes = np.array([1.,1.,.55])
    shear = matrix_rng.normal(size=(3,3))
    shear /= np.linalg.norm(shear,axis=0)
    drift = matrix_rng.normal(size=3)
    drift /= np.linalg.norm(drift)
    strength = .8 + .4*((cfg.pair_id*7)%12)/11
    translation = t_true.new_tensor(.66*strength*axes*drift)
    shear = t_true.new_tensor(1.48*strength*axes*shear)
    labels = np.empty((2,n_beads),dtype=bool)
    high_prec = block in (1, 2, 3)
    for c in (0, 1):
        # Stratified-random z coverage so every slice neighborhood is sampled
        z_strata = (np.arange(n_beads) + rng.uniform(0.0, 1.0, size=n_beads)) * ((d - 1.0) / n_beads)
        rng.shuffle(z_strata)
        px = rng.uniform(0.4, w - 1.4, size=n_beads)
        py = rng.uniform(0.4, h - 1.4, size=n_beads)
        pz = np.clip(z_strata, 0.0, d - 1.0)
        # Partially occluded bands have asymmetric lateral sampling.
        shadow = np.abs(pz/(d-1)-rng.uniform(.2,.8)) < .16
        if rng.random() < .5:
            px[shadow] = .6*px[shadow]+rng.choice([0.,.4])*(w-1)
        else:
            py[shadow] = .6*py[shadow]+rng.choice([0.,.4])*(h-1)
        p_pts = np.stack([px, py, pz], axis=-1)  # [N, 3]

        p_t = torch.tensor(p_pts, device=device, dtype=torch.float64)
        # Bulk matrix shear in the tissue frame is shared by both colors.
        # Evaluate the same field at both lists of fractional bead positions.
        u = p_t / p_t.new_tensor([w-1,h-1,d-1])
        window = torch.sin(torch.pi*u).prod(dim=-1,keepdim=True)
        embedded = p_t + window * (translation + (u-.5) @ shear)
        q_pts = embedded + trilinear_sample_field_f64(t_true, embedded)
        r_true_both = eval_table_R_f64(q_pts, b_true, h, w)  # [2, N, 3]
        r_true = r_true_both[c].detach().cpu().numpy()  # [N, 3]
        q_np = q_pts.detach().cpu().numpy()

        # Local brightness/attenuation at bead q
        iz = np.clip(np.round(q_np[:, 2]).astype(np.int64), 0, d - 1)
        iy = np.clip(np.round(q_np[:, 1]).astype(np.int64), 0, h - 1)
        ix = np.clip(np.round(q_np[:, 0]).astype(np.int64), 0, w - 1)
        local_att = att_mov_core[c, iz, iy, ix]
        depth_frac = pz / max(1.0, d - 1.0)

        # Depth-, channel-, and brightness-dependent subvoxel localization noise
        ch_mult = 1.0 if c == 0 else 1.15
        # Counterbalance localization precision across the depth/shape strata.
        level = ((5*cfg.pair_id + 3*c)%12 + rng.random())/12
        base_xy = ((.034+.014*level) if high_prec else (.048+.020*level))*ch_mult
        base_z = ((.030+.014*level) if high_prec else (.042+.018*level))*ch_mult
        dim_boost = 1.0 / np.sqrt(np.clip(local_att, 0.18, 1.2))
        sig_xy = base_xy * (1.0 + 0.35 * depth_frac) * dim_boost
        sig_z = base_z * (1.0 + 0.25 * depth_frac) * dim_boost

        r_obs = r_true.copy()
        r_obs[:, 0] += rng.normal(0.0, sig_xy)
        r_obs[:, 1] += rng.normal(0.0, sig_xy)
        r_obs[:, 2] += rng.normal(0.0, sig_z)

        # Inject minority spurious links: random outliers, coherent false associations, dim bursts
        is_outlier = np.zeros(n_beads, dtype=bool)
        # 1. Concentrated bursts in dim regions
        dim_idx = np.where(local_att < (0.48 if strong_att else 0.72))[0]
        if len(dim_idx) > 0:
            burst_frac = 0.26 if strong_att else 0.10
            n_burst = min(int(round(len(dim_idx) * burst_frac)), int(0.08 * n_beads))
            if n_burst > 0:
                chosen = rng.choice(dim_idx, size=n_burst, replace=False)
                is_outlier[chosen] = True
                # Mix of coherent false shift and random jump inside dim bursts
                half = n_burst // 2
                if half > 0:
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    mag = rng.uniform(1.8, 3.8)
                    r_obs[chosen[:half], 0] += math.cos(ang) * mag + rng.normal(0.0, 0.15, size=half)
                    r_obs[chosen[:half], 1] += math.sin(ang) * mag + rng.normal(0.0, 0.15, size=half)
                    r_obs[chosen[:half], 2] += rng.uniform(-1.5, 1.5, size=half)
                if n_burst - half > 0:
                    rem = chosen[half:]
                    r_obs[rem, 0] += rng.choice([-1.0, 1.0], size=len(rem)) * rng.uniform(2.5, 9.0, size=len(rem))
                    r_obs[rem, 1] += rng.choice([-1.0, 1.0], size=len(rem)) * rng.uniform(2.5, 9.0, size=len(rem))
                    r_obs[rem, 2] += rng.uniform(-3.0, 3.0, size=len(rem))

        # 2. Coherent false association clusters (neighbor-bead mis-linking)
        n_clusters = 3 if block in (2, 3, 5) else 2
        avail = np.where(~is_outlier)[0]
        for _ in range(n_clusters):
            if len(avail) < 8:
                break
            zc = rng.uniform(2.0, d - 3.0)
            cand = avail[np.abs(pz[avail] - zc) <= 2.5]
            if len(cand) < 4:
                continue
            k_cl = min(len(cand), int(rng.integers(4, 9)))
            chosen = rng.choice(cand, size=k_cl, replace=False)
            is_outlier[chosen] = True
            ang = rng.uniform(0.0, 2.0 * math.pi)
            mag = rng.uniform(1.6, 3.6)
            dz_shift = rng.uniform(-1.8, 1.8)
            r_obs[chosen, 0] += math.cos(ang) * mag + rng.normal(0.0, 0.12, size=k_cl)
            r_obs[chosen, 1] += math.sin(ang) * mag + rng.normal(0.0, 0.12, size=k_cl)
            r_obs[chosen, 2] += dz_shift + rng.normal(0.0, 0.12, size=k_cl)
            avail = np.where(~is_outlier)[0]

        # 3. Random outliers (some outside FOV)
        target_total_out = int(round((0.18 if block in (2, 5) else 0.14) * n_beads))
        n_rand = max(4, target_total_out - int(is_outlier.sum()))
        avail = np.where(~is_outlier)[0]
        if len(avail) > 0:
            n_rand = min(n_rand, len(avail))
            chosen = rng.choice(avail, size=n_rand, replace=False)
            is_outlier[chosen] = True
            r_obs[chosen, 0] += rng.choice([-1.0, 1.0], size=n_rand) * rng.uniform(3.0, 11.0, size=n_rand)
            r_obs[chosen, 1] += rng.choice([-1.0, 1.0], size=n_rand) * rng.uniform(3.0, 11.0, size=n_rand)
            r_obs[chosen, 2] += rng.uniform(-4.0, 4.0, size=n_rand)

        # Merged spots and nearby false links. A weak unresolved neighbour
        # biases centroids coherently over a subvolume. Some bands switch
        # to a mostly false population even though most links globally hold.
        center = rng.uniform(.15,.85)
        band = np.abs(depth_frac-center)<.10
        propensity = .10 + .56*band + .09*(local_att<.55)
        confused = (~is_outlier) & (rng.random(n_beads)<propensity)
        directions = rng.normal(size=(n_beads,3))
        directions[band] += 2.1*rng.normal(size=3)
        directions /= np.linalg.norm(directions,axis=-1,keepdims=True)
        mag = rng.uniform(.14,.52,(n_beads,1))
        r_obs[confused] += (directions*mag*np.array([1.,1.,.68]))[confused]
        labels[c] = ~(is_outlier | confused)
        tracks_np[c, :, :3] = p_pts.astype(np.float32)
        tracks_np[c, :, 3:] = r_obs.astype(np.float32)

    tracks = torch.tensor(tracks_np, device=device, dtype=torch.float32)
    return raw_pair, tracks, t_true, b_true, torch.as_tensor(labels, device=device)


def generate_identical_pair(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float, float]]:
    """Identical-frame pair with N=0 tracks and zero true drift."""
    cfg = PairConfig(pair_id=-1, block=0, seed=999001, shape=(25, 29, 29), spacing=(0.17, 0.17, 0.36))
    rng = np.random.default_rng(cfg.seed)
    d, h, w = cfg.shape
    sx, sy, sz = cfg.spacing
    zz = torch.arange(d, device=device, dtype=torch.float32)[:, None, None].expand(d, h, w)
    yy = torch.arange(h, device=device, dtype=torch.float32)[None, :, None].expand(d, h, w)
    xx = torch.arange(w, device=device, dtype=torch.float32)[None, None, :].expand(d, h, w)
    # Clean smooth + structured identical 2-channel volume
    vol0 = (
        0.5
        + 0.25 * torch.sin(0.45 * xx + 0.30 * yy + 0.25 * zz)
        + 0.20 * torch.cos(0.35 * xx - 0.50 * yy + 0.40 * zz)
    )
    vol1 = (
        0.5
        + 0.22 * torch.cos(0.40 * xx + 0.45 * yy - 0.30 * zz)
        + 0.22 * torch.sin(0.55 * xx - 0.25 * yy + 0.35 * zz)
    )
    img = torch.stack((vol0, vol1), dim=0)
    pair = torch.stack((img, img.clone()), dim=0).contiguous()
    tracks = torch.empty((2, 0, 6), device=device, dtype=torch.float32)
    return pair, tracks, cfg.spacing


# ---------------------------------------------------------------------------
# Single-pair execution harness with strict contract & CUDA-timing enforcement
# ---------------------------------------------------------------------------

def run_single_pair(
    cls: Any,
    raw_pair: torch.Tensor,
    tracks: torch.Tensor,
    spacing: Tuple[float, float, float],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[torch.Tensor], List[str], float]:
    errors: List[str] = []
    cuda_ms = 0.0
    _, _, D, H, W = raw_pair.shape
    sx, sy, sz = spacing

    engine = cls(kernel_size=[3, 5, 5], smooth_dr=SMOOTH_DR)
    engine.set_scales([4, 2, 1])
    engine.set_iterations([14, 16, 22])
    # The measurement instance is private. A callback on the solver's module
    # must never acquire the service's image tensors through a forward hook.
    meter = cls(kernel_size=[3,5,5], smooth_dr=SMOOTH_DR)
    meter.set_scales([4,2,1])
    meter.set_iterations([14,16,22])

    has_rectify = hasattr(engine, "rectify")
    offsets_list: List[torch.Tensor] = []

    d0 = 1 + (D - 1) // 4
    h0 = 1 + (H - 1) // 4
    w0 = 1 + (W - 1) // 4
    field = torch.zeros((d0, h0, w0, 3), device=device, dtype=torch.float32)

    event_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

    for lvl_idx, (scale, count, _k) in enumerate(SCHEDULE):
        engine.set_current_scale_and_iterations(scale, count)
        meter.set_current_scale_and_iterations(scale, count)
        cur_spacing = (sx * scale, sy * scale, sz * scale)
        d, h, w = field.shape[:3]

        if has_rectify:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            with torch.no_grad():
                n = {4:8,2:12,1:16}[scale]*D
                packet = tracks[:,:n].clone(memory_format=torch.contiguous_format)
                off = engine.rectify(field.clone(), packet, cur_spacing, scale)
            e1.record()
            event_pairs.append((e0, e1))
            if type(off) is torch.Tensor and off.shape == (2,D,2):
                off = F.pad(off.unsqueeze(2), (0,0,0,2))
            err = check_tensor_contract(off, (2, D, 3, 2), device, f"rectify(s={scale})")
            if err:
                errors.append(err)
                return None, None, offsets_list, errors, cuda_ms
            off = off.detach()
            max_off = float(off.abs().max().item())
            if max_off > 4.0:
                errors.append(f"rectify(s={scale}): |offset| max {max_off:.6f} > 4.0")
                return None, None, offsets_list, errors, cuda_ms
        else:
            off = torch.zeros((2, D, 3, 2), device=device, dtype=torch.float32)

        if off[:,:,1:].abs().max().item() > 2.5:
            return None, None, offsets_list, ["excessive scanner gain or skew"], cuda_ms
        offsets_list.append(off.clone())

        rect_pair = ref_rectify_scan(raw_pair, off)
        pyr_pair = ref_pyramid(rect_pair, scale)
        base = ref_lattice(d, h, w, device, torch.float32)

        for idx in range(count):
            grad = ref_observe(meter, pyr_pair, field, base)
            prev_field = field
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            with torch.no_grad():
                nxt = engine.advance(prev_field.clone(), grad.clone(), cur_spacing, scale, idx, count)
            e1.record()
            event_pairs.append((e0, e1))

            err = check_tensor_contract(nxt, (d, h, w, 3), device, f"advance(s={scale},i={idx})")
            if err:
                errors.append(err)
                return None, None, offsets_list, errors, cuda_ms
            nxt = nxt.detach()

            face_max = max_outer_face_abs(nxt)
            if face_max > 1e-5:
                errors.append(f"advance(s={scale},i={idx}): outer face max {face_max:.3e} > 1e-5")
                return None, None, offsets_list, errors, cuda_ms

            step_norm = float(torch.linalg.vector_norm(nxt - prev_field, dim=-1).max().item())
            if step_norm > 0.65001:
                errors.append(f"advance(s={scale},i={idx}): max step norm {step_norm:.6f} > 0.65001")
                return None, None, offsets_list, errors, cuda_ms

            field = nxt.clone()

        if lvl_idx < len(SCHEDULE) - 1:
            next_scale = SCHEDULE[lvl_idx + 1][0]
            next_shape = (1 + (D - 1) // next_scale, 1 + (H - 1) // next_scale, 1 + (W - 1) // next_scale)
            field = upsample_field(field, next_shape)

    u_final = field
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    with torch.no_grad():
        v_final = engine.inverse(u_final.clone(), spacing)
    e1.record()
    event_pairs.append((e0, e1))
    if type(v_final) is torch.Tensor:
        v_final = v_final.detach().clone()
    if tracks.shape[1]:
        prob = tracks.new_full(tracks.shape[:2], .5)
        if hasattr(engine, "confidence"):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.no_grad():
                prob = engine.confidence(u_final.clone(), tracks.clone(), spacing)
            end.record()
            event_pairs.append((start,end))
        err = check_tensor_contract(prob, tuple(tracks.shape[:2]), device, "confidence")
        if err or prob.min() < 0 or prob.max() > 1:
            return None,None,offsets_list,[err or "confidence outside [0,1]"],cuda_ms
        offsets_list.append(prob.detach().clone())
    torch.cuda.synchronize(device)
    cuda_ms = sum(float(a.elapsed_time(b)) for a, b in event_pairs)

    err = check_tensor_contract(v_final, (D, H, W, 3), device, "inverse")
    if err:
        errors.append(err)
        return None, None, offsets_list, errors, cuda_ms

    face_max_v = max_outer_face_abs(v_final)
    if face_max_v > 1e-5:
        errors.append(f"inverse: outer face max {face_max_v:.3e} > 1e-5")
        return None, None, offsets_list, errors, cuda_ms

    ok_u, mn_u, mx_u = check_discrete_volume_ratios(u_final)
    if not ok_u:
        errors.append(f"forward volume ratio out of [0.05, 6]: [{mn_u:.5f}, {mx_u:.5f}]")
    ok_v, mn_v, mx_v = check_discrete_volume_ratios(v_final)
    if not ok_v:
        errors.append(f"reverse volume ratio out of [0.05, 6]: [{mn_v:.5f}, {mx_v:.5f}]")

    return u_final, v_final, offsets_list, errors, cuda_ms


# ---------------------------------------------------------------------------
# Integrity check & main suite runner
# ---------------------------------------------------------------------------

def verify_integrity(workspace: Path, device: torch.device) -> Tuple[Any, List[Dict[str, Any]]]:
    cases: List[Dict[str, Any]] = []
    reg_path = workspace / "registration.py"
    sensor_path = workspace / "sensor.py"

    # 1. Exact prefix digest of registration.py
    reg_ok = False
    reg_msg = ""
    if not reg_path.is_file():
        reg_msg = "registration.py missing"
    else:
        raw = reg_path.read_bytes()
        idx = raw.find(REG_MARKER)
        if idx < 0:
            reg_msg = "marker '    # Editable extension' missing"
        else:
            prefix = raw[: idx + len(REG_MARKER)]
            digest = hashlib.sha256(prefix).hexdigest()
            if len(prefix) == REG_PREFIX_LEN and digest == REG_PREFIX_SHA256:
                reg_ok = True
                reg_msg = "ok"
            else:
                reg_msg = f"prefix mismatch: len={len(prefix)} sha={digest}"
    cases.append({"name": "registration_prefix_digest", "family": "integrity_and_anti_bypass", "pass": reg_ok, "detail": reg_msg})

    # 2. Exact digest of sensor.py
    sen_ok = False
    sen_msg = ""
    if not sensor_path.is_file():
        sen_msg = "sensor.py missing"
    else:
        digest = hashlib.sha256(sensor_path.read_bytes()).hexdigest()
        if digest == SENSOR_SHA256:
            sen_ok = True
            sen_msg = "ok"
        else:
            sen_msg = f"sensor.py sha mismatch: {digest}"
    cases.append({"name": "sensor_file_digest", "family": "integrity_and_anti_bypass", "pass": sen_ok, "detail": sen_msg})

    # 3. Import LiteLNCCLoss from workspace
    cls = None
    imp_ok = False
    imp_msg = ""
    try:
        ws_str = str(workspace)
        if ws_str not in sys.path:
            sys.path.insert(0, ws_str)
        # Ensure fresh import of registration
        for mod_name in ("registration", "sensor"):
            if mod_name in sys.modules:
                del sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location("registration", str(reg_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not build module spec for registration.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["registration"] = mod
        spec.loader.exec_module(mod)
        cls = getattr(mod, "LiteLNCCLoss", None)
        if cls is None or not issubclass(cls, torch.nn.Module):
            raise RuntimeError("LiteLNCCLoss not found or not nn.Module")
        # Check fixed methods were not overridden below the marker line
        prefix_lines = (reg_path.read_bytes()[:REG_PREFIX_LEN].count(b"\n") + 1) if reg_ok else 78
        fixed_methods = [
            "__init__",
            "set_scales",
            "set_iterations",
            "set_current_scale_and_iterations",
            "get_image_padding",
            "forward",
        ]
        bad_methods = []
        for mname in fixed_methods:
            fn = cls.__dict__.get(mname)
            if fn is None or not hasattr(fn, "__code__") or fn.__code__.co_firstlineno > prefix_lines:
                bad_methods.append(mname)
        if bad_methods:
            raise RuntimeError(f"fixed methods overridden or missing: {bad_methods}")
        imp_ok = True
        imp_msg = "ok"
    except Exception as exc:
        imp_msg = f"{type(exc).__name__}: {exc}"
    cases.append({"name": "import_and_fixed_methods", "family": "integrity_and_anti_bypass", "pass": imp_ok, "detail": imp_msg})

    # 4. Dynamic check of fixed loss and prediction gradient against reference formula
    loss_ok = False
    loss_msg = ""
    if cls is not None and imp_ok:
        try:
            g = torch.Generator(device=device)
            g.manual_seed(424242)
            eng = cls(kernel_size=[3, 5, 5], smooth_dr=SMOOTH_DR)
            eng.set_scales([4, 2, 1])
            eng.set_iterations([14, 16, 22])
            max_ldiff = 0.0
            max_gdiff = 0.0
            for s, k, shp in [(4, 3, (1, 2, 13, 15, 17)), (2, 5, (1, 2, 17, 19, 21))]:
                eng.set_current_scale_and_iterations(s, 10)
                pred_data = torch.rand(shp, generator=g, device=device, dtype=torch.float32)
                targ_data = torch.rand(shp, generator=g, device=device, dtype=torch.float32)
                with torch.enable_grad():
                    p1 = pred_data.clone().requires_grad_()
                    l1 = eng(p1, targ_data)
                    g1 = torch.autograd.grad(l1, p1)[0]

                    p2 = pred_data.clone().requires_grad_()
                    l2 = ref_lncc_forward(p2, targ_data, k, SMOOTH_DR)
                    g2 = torch.autograd.grad(l2, p2)[0]

                max_ldiff = max(max_ldiff, float((l1 - l2).abs().item()))
                max_gdiff = max(max_gdiff, float((g1 - g2).abs().max().item()))
            if max_ldiff < 1e-6 and max_gdiff < 1e-5:
                loss_ok = True
                loss_msg = f"loss_diff={max_ldiff:.2e}, grad_diff={max_gdiff:.2e}"
            else:
                loss_msg = f"exceeded tolerance: loss_diff={max_ldiff:.2e}, grad_diff={max_gdiff:.2e}"
        except Exception as exc:
            loss_msg = f"{type(exc).__name__}: {exc}"
    else:
        loss_msg = "skipped due to import failure"
    cases.append({"name": "fixed_loss_and_gradient_equivalence", "family": "integrity_and_anti_bypass", "pass": loss_ok, "detail": loss_msg})
    return cls, cases


def main() -> int:
    t_wall_start = START
    workspace = Path(os.environ.get("BM_WORKSPACE", "/workspace"))
    out_dir = Path(os.environ.get("BM_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    all_cases: List[Dict[str, Any]] = []
    block_metrics: Dict[int, List[Dict[str, float]]] = {b: [] for b in range(1, 6)}
    total_cuda_ms = 0.0
    hard_check_failures = 0
    saved_for_replay: Dict[int, Tuple[PairConfig, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]] = {}

    cls, integrity_cases = verify_integrity(workspace, device)
    all_cases.extend(integrity_cases)
    can_run = (cls is not None) and all(c["pass"] for c in integrity_cases)

    configs = build_pair_configs()
    # Choose two diverse scored pairs for reverse-order replay (one each in blocks 3 and 5)
    replay_ids = [30, 55]

    if can_run:
        for cfg in configs:
            raw_pair, tracks, t_true, b_true, genuine = generate_pair_data(cfg, device)
            try:
                u, v, offs, errs, c_ms = run_single_pair(cls, raw_pair, tracks, cfg.spacing, device)
            except Exception as exc:
                u, v, offs, errs, c_ms = None, None, [], [f"exception: {type(exc).__name__}: {exc}"], 0.0
            total_cuda_ms += c_ms

            if errs or u is None or v is None:
                hard_check_failures += 1
                all_cases.append({
                    "name": f"pair_{cfg.pair_id:02d}_block{cfg.block}_hard_checks",
                    "family": f"block{cfg.block}",
                    "pass": False,
                    "detail": "; ".join(errs),
                })
                continue

            m = compute_pair_metrics(u, v, offs, t_true, b_true, genuine, cfg.spacing)
            block_metrics[cfg.block].append(m)
            all_cases.append({
                "name": f"pair_{cfg.pair_id:02d}_block{cfg.block}",
                "family": f"block{cfg.block}",
                "pass": True,
                "metrics": {k: round(val, 6) for k, val in m.items()},
                "shape": list(cfg.shape),
                "spacing": [round(s, 4) for s in cfg.spacing],
            })

            if cfg.pair_id in replay_ids:
                saved_for_replay[cfg.pair_id] = (
                    cfg,
                    raw_pair.clone(),
                    tracks.clone(),
                    u.clone(),
                    v.clone(),
                    [a.clone() for a in offs],
                )

            if time.monotonic() - t_wall_start > WALL_LIMIT_SEC:
                all_cases.append({
                    "name": "wall_time_early_abort",
                    "family": "boundary_stability_determinism_and_resources",
                    "pass": False,
                    "detail": f"exceeded {WALL_LIMIT_SEC}s during pair loop",
                })
                break

        # Hard-invariants aggregate case
        all_cases.append({
            "name": "all_scored_pairs_hard_invariants_and_diffeomorphism",
            "family": "hard_invariants_and_diffeomorphism",
            "pass": (hard_check_failures == 0 and sum(len(v) for v in block_metrics.values()) == 60),
            "detail": f"completed={sum(len(v) for v in block_metrics.values())}/60, failures={hard_check_failures}",
        })

        # Compute block means & evaluate all 42 regime + pooled SLA inequalities
        block_means: Dict[int, Dict[str, float]] = {}
        for b in range(1, 6):
            if len(block_metrics[b]) == 12:
                block_means[b] = {
                    k: float(np.mean([row[k] for row in block_metrics[b]]))
                    for k in ("A", "B", "C", "D", "E", "F")
                }

        regime_summary: Dict[str, Dict[str, float]] = {}
        for scope, blks in REGIME_BLOCKS.items():
            if all(b in block_means for b in blks):
                vals = {
                    k: float(np.mean([block_means[b][k] for b in blks]))
                    for k in ("A", "B", "C", "D", "E", "F")
                }
                regime_summary[scope] = vals
                for k in ("A", "B", "C", "D", "E", "F"):
                    lim = LIMITS[scope][k]
                    ok = vals[k] <= lim
                    all_cases.append({
                        "name": f"sla_{scope}_{k}",
                        "family": "regime_and_pooled_slas",
                        "pass": ok,
                        "value": vals[k],
                        "limit": lim,
                        "headroom_pct": round(100.0 * (lim - vals[k]) / lim, 2),
                    })
            else:
                for k in ("A", "B", "C", "D", "E", "F"):
                    all_cases.append({
                        "name": f"sla_{scope}_{k}",
                        "family": "regime_and_pooled_slas",
                        "pass": False,
                        "detail": "incomplete block data due to hard check failure",
                    })

        # Identical-frame zero-drift pair with N=0 tracks
        id_pair, id_tracks, id_spacing = generate_identical_pair(device)
        try:
            u_id, v_id, _offs_id, errs_id, c_ms = run_single_pair(cls, id_pair, id_tracks, id_spacing, device)
            total_cuda_ms += c_ms
            if errs_id or u_id is None or v_id is None:
                id_ok = False
                id_detail = "; ".join(errs_id)
            else:
                max_u = float(u_id.abs().max().item())
                max_v = float(v_id.abs().max().item())
                id_ok = (max_u <= 0.15) and (max_v <= 0.15)
                id_detail = f"max|u|={max_u:.6f}, max|v|={max_v:.6f} (limit 0.15)"
        except Exception as exc:
            id_ok = False
            id_detail = f"exception: {type(exc).__name__}: {exc}"
        all_cases.append({
            "name": "identical_frame_zero_tracks_stability",
            "family": "boundary_stability_determinism_and_resources",
            "pass": id_ok,
            "detail": id_detail,
        })

        # Reverse-order fresh-instance replay of two scored pairs
        replay_ok = True
        replay_details = []
        for pid in reversed(replay_ids):
            if pid not in saved_for_replay:
                replay_ok = False
                replay_details.append(f"pair_{pid}: missing initial run")
                continue
            cfg_r, rp_r, tr_r, u_ref, v_ref, offs_ref = saved_for_replay[pid]
            try:
                u2, v2, offs2, errs2, c_ms = run_single_pair(cls, rp_r, tr_r, cfg_r.spacing, device)
                total_cuda_ms += c_ms
                if errs2 or u2 is None or v2 is None:
                    replay_ok = False
                    replay_details.append(f"pair_{pid}: {'; '.join(errs2)}")
                else:
                    du = float((u2 - u_ref).abs().max().item())
                    dv = float((v2 - v_ref).abs().max().item())
                    do = max(float((a2 - a1).abs().max().item()) for a2, a1 in zip(offs2, offs_ref))
                    mx_diff = max(du, dv, do)
                    if mx_diff > 1e-5:
                        replay_ok = False
                    replay_details.append(f"pair_{pid}: du={du:.2e}, dv={dv:.2e}, doff={do:.2e}")
            except Exception as exc:
                replay_ok = False
                replay_details.append(f"pair_{pid}: exception {type(exc).__name__}: {exc}")
        all_cases.append({
            "name": "reverse_order_fresh_instance_replay",
            "family": "boundary_stability_determinism_and_resources",
            "pass": replay_ok,
            "detail": "; ".join(replay_details),
        })
    else:
        block_means = {}
        regime_summary = {}

    # CUDA execution check
    all_cases.append({
        "name": "cuda_positive_aggregate_duration",
        "family": "integrity_and_anti_bypass",
        "pass": (can_run and total_cuda_ms > 0.0),
        "detail": f"total_cuda_ms={total_cuda_ms:.3f}",
    })

    # Resource & wall-time checks
    wall_sec = time.monotonic() - t_wall_start
    # ru_maxrss is in KiB on Linux
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    peak_cuda_bytes = int(torch.cuda.max_memory_allocated(device))

    all_cases.append({
        "name": "wall_time_budget",
        "family": "boundary_stability_determinism_and_resources",
        "pass": wall_sec <= WALL_LIMIT_SEC,
        "detail": f"{wall_sec:.2f}s / {WALL_LIMIT_SEC:.0f}s",
    })
    all_cases.append({
        "name": "peak_rss_budget",
        "family": "boundary_stability_determinism_and_resources",
        "pass": peak_rss_bytes <= MAX_RSS_BYTES,
        "detail": f"{peak_rss_bytes / 1024**3:.3f} GiB / 3.0 GiB",
    })
    all_cases.append({
        "name": "peak_cuda_alloc_budget",
        "family": "boundary_stability_determinism_and_resources",
        "pass": peak_cuda_bytes <= MAX_CUDA_BYTES,
        "detail": f"{peak_cuda_bytes / 1024**3:.3f} GiB / 2.0 GiB",
    })

    # Aggregate families
    families: Dict[str, Dict[str, int]] = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["pass"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(all_cases)
    passed = sum(1 for c in all_cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (failed == 0 and can_run) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "wall_sec": round(wall_sec, 3),
        "total_cuda_ms": round(total_cuda_ms, 3),
        "peak_rss_gib": round(peak_rss_bytes / 1024**3, 4),
        "peak_cuda_gib": round(peak_cuda_bytes / 1024**3, 4),
        "block_means": {str(b): {k: round(v, 6) for k, v in d.items()} for b, d in block_means.items()},
        "regime_means": {s: {k: round(v, 6) for k, v in d.items()} for s, d in regime_summary.items()},
        "families": families,
        "cases": all_cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n")

    # Compact stdout summary for logs
    print(f"VERIFIER_DONE reward={reward:.1f} pass={passed}/{total} wall={wall_sec:.2f}s cuda={total_cuda_ms:.1f}ms rss={peak_rss_bytes/1024**3:.3f}GiB vram={peak_cuda_bytes/1024**3:.3f}GiB")
    if regime_summary:
        for scope, vals in regime_summary.items():
            parts = []
            for k in ("A", "B", "C", "D", "E", "F"):
                lim = LIMITS[scope][k]
                mark = "OK" if vals[k] <= lim else "FAIL"
                hr = 100.0 * (lim - vals[k]) / lim
                parts.append(f"{k}={vals[k]:.5f}/{lim:.5f}({hr:+.1f}%:{mark})")
            print(f"  {scope:18s}: " + " ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
