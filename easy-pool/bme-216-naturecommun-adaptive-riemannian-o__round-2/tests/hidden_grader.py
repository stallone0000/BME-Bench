#!/usr/bin/env python3
"""Independent blind hidden verifier for 3D fluorescence microscopy calibration & registration."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# =============================================================================
# Immutable Contract Constants & Digests
# =============================================================================
SENSOR_SHA256 = "56199d6aed764bd62394f967ba158af7baeade2e544e32fd3874fad1d62167e2"
REG_PREFIX_SHA256 = "c71bce64043c1314b42767a417da7d883d500dedc253e0c7b29b99ad68017737"
EDIT_MARKER = b"    # Editable extension"
FIXED_METHODS = (
    "__init__",
    "set_scales",
    "set_iterations",
    "set_current_scale_and_iterations",
    "get_image_padding",
    "forward",
)

SCALES = [4, 2, 1]
ITERATIONS = [14, 16, 22]
KERNEL_SIZES = [3, 5, 5]
SMOOTH_DR = 0.0006
PREFIX_MULTS = [8, 12, 16]

BLOCKS = ("Expansion", "Chromatic", "Axial", "Blur", "Combined")
PAIRS_PER_BLOCK = 12
METRICS = ("A", "B", "C", "D", "E", "F")

REGIME_BLOCKS = {
    "Pooled": ("Expansion", "Chromatic", "Axial", "Blur", "Combined"),
    "Low slip": ("Expansion", "Chromatic", "Blur"),
    "High slip": ("Axial", "Combined"),
    "Strong attenuation": ("Chromatic", "Combined"),
    "Mild attenuation": ("Expansion", "Axial", "Blur"),
    "High precision": ("Expansion", "Chromatic", "Axial"),
    "Low precision": ("Blur", "Combined"),
}

CEILINGS = {
    "Pooled":             {"A": 0.021394, "B": 0.045753, "C": 0.113172, "D": 0.019967, "E": 0.121514, "F": 0.024771},
    "Low slip":           {"A": 0.020840, "B": 0.043518, "C": 0.106228, "D": 0.019553, "E": 0.120400, "F": 0.023713},
    "High slip":          {"A": 0.022549, "B": 0.050500, "C": 0.128038, "D": 0.021393, "E": 0.125628, "F": 0.027236},
    "Strong attenuation": {"A": 0.023737, "B": 0.051633, "C": 0.129740, "D": 0.021879, "E": 0.119431, "F": 0.027337},
    "Mild attenuation":   {"A": 0.020215, "B": 0.042623, "C": 0.105093, "D": 0.019230, "E": 0.126174, "F": 0.023309},
    "High precision":     {"A": 0.019899, "B": 0.041221, "C": 0.101780, "D": 0.019139, "E": 0.126707, "F": 0.022244},
    "Low precision":      {"A": 0.024362, "B": 0.054156, "C": 0.134709, "D": 0.022015, "E": 0.118631, "F": 0.029043},
}

MAX_WALL_SEC = 480.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024
MAX_CUDA_BYTES = 2 * 1024 * 1024 * 1024


# =============================================================================
# Immutable Host Reference Sensor & Loss (never imported from /workspace)
# =============================================================================
class _RefBox(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return F.avg_pool3d(x, k, 1, k // 2)

    @staticmethod
    def backward(ctx, dy):
        k = ctx.k
        return F.avg_pool3d(dy, k, 1, k // 2), None


def ref_fused_lncc_loss(pred, target, kernel_size, smooth_dr):
    p, t, pp, tt, pt = _RefBox.apply(
        torch.cat((pred, target, pred.square(), target.square(), pred * target), 1),
        kernel_size,
    ).chunk(5, 1)
    vp = (pp - p.square()).clamp_min(0)
    vt = (tt - t.square()).clamp_min(0)
    return 1 - ((pt - p * t) / ((vp + smooth_dr) * (vt + smooth_dr)).sqrt()).mean()


class _RefScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


class RefLiteLNCCLoss(nn.Module):
    def __init__(self, kernel_size=3, smooth_dr=1e-5):
        super().__init__()
        self.kernel_size_list = list(kernel_size) if isinstance(kernel_size, (list, tuple)) else None
        self.kernel_size = self.kernel_size_list[0] if self.kernel_size_list else kernel_size
        self.smooth_dr = float(smooth_dr)

    def set_scales(self, scales):
        self.scales = scales

    def set_iterations(self, iterations):
        self.iterations = iterations

    def set_current_scale_and_iterations(self, scale, iters):
        if self.kernel_size_list:
            self.kernel_size = self.kernel_size_list[self.scales.index(scale)]

    def forward(self, pred, target):
        if target.requires_grad and not pred.requires_grad:
            pred, target = target, pred
        loss = ref_fused_lncc_loss(pred, target, self.kernel_size, self.smooth_dr)
        return _RefScaleGrad.apply(loss, pred.numel() / self.kernel_size ** 3) - 1.0


def ref_lattice(u):
    d, h, w = u.shape[:3]
    return F.affine_grid(
        torch.eye(3, 4, device=u.device)[None],
        (1, 1, d, h, w),
        align_corners=True,
    )[0]


def ref_observe(engine, pair, field, base):
    with torch.enable_grad():
        u = field.detach().requires_grad_()
        grid = base + u * u.new_tensor([2 / (n - 1) for n in u.shape[:3][::-1]])
        warped = F.grid_sample(
            pair[1:2], grid[None], padding_mode="border", align_corners=True
        )
        loss = engine(warped, pair[:1])
        return torch.autograd.grad(loss, u)[0]


def ref_pyramid(pair, scale):
    if scale == 1:
        return pair
    r = scale
    k = torch.arange(-r, r + 1, device=pair.device).float()
    k = torch.softmax(-2 * (k / scale) ** 2, 0)
    x = pair.flatten(0, 1)[:, None]
    for i in range(3):
        shape = [1] * 5
        shape[2 + i] = 2 * r + 1
        pad = [0] * 6
        pad[4 - 2 * i : 6 - 2 * i] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[:, 0, ::scale, ::scale, ::scale].unflatten(0, pair.shape[:2])


def ref_rectify_scan(pair, offsets):
    _, _, d, h, w = pair.shape
    base = ref_lattice(pair.new_empty(d, h, w, 3))
    if offsets.ndim == 3:
        offsets = F.pad(offsets[:, :, None], (0, 0, 0, 2))
    basis = torch.cat([torch.ones_like(base[..., :1]), base[..., :2]], -1)
    xy = torch.einsum("dhwk,cdkj->cdhwj", basis, offsets)
    grid = base[None] + F.pad(xy * xy.new_tensor([2 / (w - 1), 2 / (h - 1)]), (0, 1))
    aligned = F.grid_sample(
        pair[1, :, None], grid, padding_mode="border", align_corners=True
    )[:, 0]
    return torch.stack((pair[0], aligned))


# =============================================================================
# Exact Float64 Coordinate, Interpolation & Metric Primitives
# =============================================================================
def apply_scanner_R_f64(
    q: torch.Tensor, table_c: torch.Tensor, D: int, H: int, W: int
) -> torch.Tensor:
    """Apply R(c, q, table) in float64.
    q: [..., 3] (qx, qy, qz); table_c: [D, 3, 2].
    """
    q64 = q.to(torch.float64)
    t64 = table_c.to(torch.float64)
    z_clamped = q64[..., 2].clamp(0.0, float(D - 1))
    z0 = torch.floor(z_clamped).to(torch.long).clamp(0, D - 1)
    z1 = (z0 + 1).clamp(0, D - 1)
    alpha = (z_clamped - z0.to(torch.float64)).unsqueeze(-1).unsqueeze(-1)
    coeff = (1.0 - alpha) * t64[z0] + alpha * t64[z1]  # [..., 3, 2]
    X = 2.0 * q64[..., 0] / float(W - 1) - 1.0
    Y = 2.0 * q64[..., 1] / float(H - 1) - 1.0
    delta = (
        coeff[..., 0, :]
        + X.unsqueeze(-1) * coeff[..., 1, :]
        + Y.unsqueeze(-1) * coeff[..., 2, :]
    )
    return torch.stack(
        [q64[..., 0] + delta[..., 0], q64[..., 1] + delta[..., 1], q64[..., 2]], dim=-1
    )


def trilinear_sample_field_f64(field_dhw3: torch.Tensor, pts_n3: torch.Tensor) -> torch.Tensor:
    """Exact trilinear interpolation of field [D, H, W, 3] at pts [..., 3] (x,y,z) in float64.
    Coordinates are clamped to [0, W-1] x [0, H-1] x [0, D-1].
    """
    D, H, W, _ = field_dhw3.shape
    orig_shape = pts_n3.shape[:-1]
    pts = pts_n3.reshape(-1, 3).to(torch.float64)
    f64 = field_dhw3.to(torch.float64)

    x = pts[:, 0].clamp(0.0, float(W - 1))
    y = pts[:, 1].clamp(0.0, float(H - 1))
    z = pts[:, 2].clamp(0.0, float(D - 1))

    x0 = torch.floor(x).long().clamp(0, W - 1)
    y0 = torch.floor(y).long().clamp(0, H - 1)
    z0 = torch.floor(z).long().clamp(0, D - 1)
    x1 = (x0 + 1).clamp(0, W - 1)
    y1 = (y0 + 1).clamp(0, H - 1)
    z1 = (z0 + 1).clamp(0, D - 1)

    wx = (x - x0.double()).unsqueeze(-1)
    wy = (y - y0.double()).unsqueeze(-1)
    wz = (z - z0.double()).unsqueeze(-1)

    c000 = f64[z0, y0, x0]
    c001 = f64[z0, y0, x1]
    c010 = f64[z0, y1, x0]
    c011 = f64[z0, y1, x1]
    c100 = f64[z1, y0, x0]
    c101 = f64[z1, y0, x1]
    c110 = f64[z1, y1, x0]
    c111 = f64[z1, y1, x1]

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx

    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy

    out = c0 * (1.0 - wz) + c1 * wz
    return out.reshape(*orig_shape, 3)


def check_discrete_jacobian_f64(w: torch.Tensor) -> Tuple[bool, float, float]:
    """Check 8-corner elementary-cell local volume ratios in [0.05, 6.0] in float64."""
    D, H, W, _ = w.shape
    dev = w.device
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, device=dev, dtype=torch.float64),
        torch.arange(H, device=dev, dtype=torch.float64),
        torch.arange(W, device=dev, dtype=torch.float64),
        indexing="ij",
    )
    phi = torch.stack([xx, yy, zz], dim=-1) + w.to(torch.float64)

    ex = phi[:, :, 1:, :] - phi[:, :, :-1, :]  # [D, H, W-1, 3]
    ey = phi[:, 1:, :, :] - phi[:, :-1, :, :]  # [D, H-1, W, 3]
    ez = phi[1:, :, :, :] - phi[:-1, :, :, :]  # [D-1, H, W, 3]

    min_det = float("inf")
    max_det = float("-inf")
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                cx = ex[dz : D - 1 + dz, dy : H - 1 + dy, :, :]
                cy = ey[dz : D - 1 + dz, :, dx : W - 1 + dx, :]
                cz = ez[:, dy : H - 1 + dy, dx : W - 1 + dx, :]
                cross_yz = torch.linalg.cross(cy, cz, dim=-1)
                det = (cx * cross_yz).sum(dim=-1)
                dmin = float(det.min().item())
                dmax = float(det.max().item())
                if dmin < min_det:
                    min_det = dmin
                if dmax > max_det:
                    max_det = dmax
    ok = (min_det >= 0.05) and (max_det <= 6.0) and math.isfinite(min_det) and math.isfinite(max_det)
    return ok, min_det, max_det


def compute_green_lagrange_strain_f64(w: torch.Tensor, spacing: Tuple[float, float, float]) -> torch.Tensor:
    """Compute E(w) = (J^T J - I) / 2 in float64 before cropping."""
    D, H, W, _ = w.shape
    w64 = w.to(torch.float64)
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    S = torch.tensor([sx, sy, sz], device=w.device, dtype=torch.float64)

    dw_dx = torch.empty_like(w64)
    dw_dx[:, :, 1:-1, :] = 0.5 * (w64[:, :, 2:, :] - w64[:, :, :-2, :])
    dw_dx[:, :, 0, :] = w64[:, :, 1, :] - w64[:, :, 0, :]
    dw_dx[:, :, -1, :] = w64[:, :, -1, :] - w64[:, :, -2, :]

    dw_dy = torch.empty_like(w64)
    dw_dy[:, 1:-1, :, :] = 0.5 * (w64[:, 2:, :, :] - w64[:, :-2, :, :])
    dw_dy[:, 0, :, :] = w64[:, 1, :, :] - w64[:, 0, :, :]
    dw_dy[:, -1, :, :] = w64[:, -1, :, :] - w64[:, -2, :, :]

    dw_dz = torch.empty_like(w64)
    dw_dz[1:-1, :, :, :] = 0.5 * (w64[2:, :, :, :] - w64[:-2, :, :, :])
    dw_dz[0, :, :, :] = w64[1, :, :, :] - w64[0, :, :, :]
    dw_dz[-1, :, :, :] = w64[-1, :, :, :] - w64[-2, :, :, :]

    e0 = torch.tensor([1.0, 0.0, 0.0], device=w.device, dtype=torch.float64)
    e1 = torch.tensor([0.0, 1.0, 0.0], device=w.device, dtype=torch.float64)
    e2 = torch.tensor([0.0, 0.0, 1.0], device=w.device, dtype=torch.float64)

    col0 = e0 + (S * dw_dx) / sx
    col1 = e1 + (S * dw_dy) / sy
    col2 = e2 + (S * dw_dz) / sz

    J = torch.stack([col0, col1, col2], dim=-1)  # [D, H, W, 3, 3]
    eye = torch.eye(3, device=w.device, dtype=torch.float64)
    return 0.5 * (J.transpose(-1, -2) @ J - eye)


def compute_pair_metrics(
    u: torch.Tensor,
    v: torch.Tensor,
    tables: List[torch.Tensor],
    probs: torch.Tensor,
    t_true: torch.Tensor,
    b_true: torch.Tensor,
    labels: torch.Tensor,
    spacing: Tuple[float, float, float],
) -> Dict[str, float]:
    D, H, W, _ = u.shape
    dev = u.device
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    S = torch.tensor([sx, sy, sz], device=dev, dtype=torch.float64)

    u64 = u.to(torch.float64)
    v64 = v.to(torch.float64)
    t64 = t_true.to(torch.float64)

    cz, cy, cx = D // 8, H // 8, W // 8
    sl = (slice(cz, D - cz), slice(cy, H - cy), slice(cx, W - cx))

    # A: mean physical displacement error on cropped region
    diff_u = (u64[sl] - t64[sl]) * S
    metric_A = float(torch.linalg.norm(diff_u, dim=-1).mean().item())

    # B: 95th percentile raw localization error over both channels and cropped centers
    zz, yy, xx = torch.meshgrid(
        torch.arange(cz, D - cz, device=dev, dtype=torch.float64),
        torch.arange(cy, H - cy, device=dev, dtype=torch.float64),
        torch.arange(cx, W - cx, device=dev, dtype=torch.float64),
        indexing="ij",
    )
    p_crop = torch.stack([xx, yy, zz], dim=-1)
    q_u = p_crop + u64[sl]
    q_t = p_crop + t64[sl]
    a_last = tables[-1].to(torch.float64)
    b64 = b_true.to(torch.float64)
    errs = []
    for c in (0, 1):
        r_u = apply_scanner_R_f64(q_u, a_last[c], D, H, W)
        r_t = apply_scanner_R_f64(q_t, b64[c], D, H, W)
        errs.append(torch.linalg.norm((r_u - r_t) * S, dim=-1).reshape(-1))
    all_err = torch.sort(torch.cat(errs, dim=0)).values
    M = all_err.numel()
    pos = 0.95 * (M - 1)
    lo = int(math.floor(pos))
    hi = min(M - 1, lo + 1)
    frac = pos - lo
    metric_B = float(((1.0 - frac) * all_err[lo] + frac * all_err[hi]).item())

    # C: Brier score over all 2N links
    metric_C = float(((probs.to(torch.float64) - labels.to(torch.float64)) ** 2).mean().item())

    # D: mean Frobenius norm of Green-Lagrange strain error (differences before cropping)
    Eu = compute_green_lagrange_strain_f64(u64, spacing)[sl]
    Et = compute_green_lagrange_strain_f64(t64, spacing)[sl]
    metric_D = float(torch.linalg.norm(Eu - Et, ord="fro", dim=(-2, -1)).mean().item())

    # E: two-way cycle consistency normalized by curvature K of true t
    zz_all, yy_all, xx_all = torch.meshgrid(
        torch.arange(D, device=dev, dtype=torch.float64),
        torch.arange(H, device=dev, dtype=torch.float64),
        torch.arange(W, device=dev, dtype=torch.float64),
        indexing="ij",
    )
    p_all = torch.stack([xx_all, yy_all, zz_all], dim=-1)
    res_uv = (u64 + trilinear_sample_field_f64(v64, p_all + u64)) * S
    res_vu = (v64 + trilinear_sample_field_f64(u64, p_all + v64)) * S
    sq_uv = (res_uv ** 2).sum(dim=-1).mean()
    sq_vu = (res_vu ** 2).sum(dim=-1).mean()
    cycle_rms = float(torch.sqrt(0.5 * (sq_uv + sq_vu)).item())

    d2x = ((t64[:, :, 2:, :] - 2.0 * t64[:, :, 1:-1, :] + t64[:, :, :-2, :]) * S) ** 2
    d2y = ((t64[:, 2:, :, :] - 2.0 * t64[:, 1:-1, :, :] + t64[:, :-2, :, :]) * S) ** 2
    d2z = ((t64[2:, :, :, :] - 2.0 * t64[1:-1, :, :, :] + t64[:-2, :, :, :]) * S) ** 2
    K = float(torch.sqrt(d2x.sum(dim=-1).mean() + d2y.sum(dim=-1).mean() + d2z.sum(dim=-1).mean()).item())
    metric_E = cycle_rms / max(1e-8, K)

    # F: mean RMS calibration error over 6D slices across all 3 levels
    X_1d = torch.linspace(-1.0, 1.0, W, device=dev, dtype=torch.float64)
    Y_1d = torch.linspace(-1.0, 1.0, H, device=dev, dtype=torch.float64)
    YY, XX = torch.meshgrid(Y_1d, X_1d, indexing="ij")  # [H, W]
    Sxy = torch.tensor([sx, sy], device=dev, dtype=torch.float64)
    rms_list = []
    for a_s in tables:
        da = a_s.to(torch.float64) - b64  # [2, D, 3, 2]
        # [2, D, H, W, 2]
        delta = (
            da[:, :, None, None, 0, :]
            + XX[None, None, :, :, None] * da[:, :, None, None, 1, :]
            + YY[None, None, :, :, None] * da[:, :, None, None, 2, :]
        )
        sq = ((delta * Sxy) ** 2).sum(dim=-1).mean(dim=(-2, -1))  # [2, D]
        rms_list.append(torch.sqrt(sq))
    metric_F = float(torch.stack(rms_list, dim=0).mean().item())

    return {
        "A": metric_A,
        "B": metric_B,
        "C": metric_C,
        "D": metric_D,
        "E": metric_E,
        "F": metric_F,
    }


# =============================================================================
# Independent Synthetic Biomedical Microscopy & Scanner Physics Generator
# =============================================================================
def _scaling_and_squaring(vel: torch.Tensor, steps: int = 6) -> torch.Tensor:
    """Integrate stationary velocity field vel [D, H, W, 3] clamped on all faces -> diffeomorphism."""
    D, H, W, _ = vel.shape
    dev = vel.device
    v = vel.to(torch.float64) / float(2 ** steps)
    v[0] = 0; v[-1] = 0; v[:, 0] = 0; v[:, -1] = 0; v[:, :, 0] = 0; v[:, :, -1] = 0
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, device=dev, dtype=torch.float64),
        torch.arange(H, device=dev, dtype=torch.float64),
        torch.arange(W, device=dev, dtype=torch.float64),
        indexing="ij",
    )
    p = torch.stack([xx, yy, zz], dim=-1)
    phi = v
    for _ in range(steps):
        phi = phi + trilinear_sample_field_f64(phi, p + phi)
        phi[0] = 0; phi[-1] = 0; phi[:, 0] = 0; phi[:, -1] = 0; phi[:, :, 0] = 0; phi[:, :, -1] = 0
    return phi


def _invert_displacement_f64(t_fwd: torch.Tensor, vel_init: torch.Tensor) -> torch.Tensor:
    """Compute exact inverse displacement t_inv of t_fwd via exp(-v) + fixed-point refinement."""
    D, H, W, _ = t_fwd.shape
    dev = t_fwd.device
    t_inv = _scaling_and_squaring(-vel_init, steps=6)
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, device=dev, dtype=torch.float64),
        torch.arange(H, device=dev, dtype=torch.float64),
        torch.arange(W, device=dev, dtype=torch.float64),
        indexing="ij",
    )
    p = torch.stack([xx, yy, zz], dim=-1)
    for _ in range(18):
        err = t_inv + trilinear_sample_field_f64(t_fwd, p + t_inv)
        t_inv = t_inv - 0.85 * err
        t_inv[0] = 0; t_inv[-1] = 0; t_inv[:, 0] = 0; t_inv[:, -1] = 0; t_inv[:, :, 0] = 0; t_inv[:, :, -1] = 0
    return t_inv


def _block_profile(block: str) -> Dict[str, float]:
    if block == "Expansion":
        return {
            "lat_disp": 1.50, "ax_disp": 0.82, "pocket_amp": 0.78, "n_pockets": 2,
            "sz_lo": 0.28, "sz_hi": 0.36,
            "drift_amp": 1.5, "slope_amp": 1.00, "chromatic_diff": 0.55,
            "n_jumps": 1, "jump_b0": 0.55, "jump_slope": 0.28, "jitter": 0.045,
            "atten_str": 0.20, "gamma_spread": 0.07, "bg_max": 0.05,
            "blur_fixed": 0.38, "blur_mov_add": 0.06, "img_noise": 0.012,
            "bead_sig_lo": 0.038, "bead_sig_hi": 0.092,
            "h_lat": 1.05, "h_ax": 0.34, "contam_rate": 0.24,
        }
    if block == "Chromatic":
        return {
            "lat_disp": 1.38, "ax_disp": 0.82, "pocket_amp": 0.40, "n_pockets": 1,
            "sz_lo": 0.30, "sz_hi": 0.38,
            "drift_amp": 2.3, "slope_amp": 1.40, "chromatic_diff": 1.40,
            "n_jumps": 1, "jump_b0": 0.65, "jump_slope": 0.35, "jitter": 0.050,
            "atten_str": 0.68, "gamma_spread": 0.14, "bg_max": 0.11,
            "blur_fixed": 0.38, "blur_mov_add": 0.09, "img_noise": 0.016,
            "bead_sig_lo": 0.048, "bead_sig_hi": 0.110,
            "h_lat": 1.10, "h_ax": 0.36, "contam_rate": 0.27,
        }
    if block == "Axial":
        return {
            "lat_disp": 1.38, "ax_disp": 1.22, "pocket_amp": 0.44, "n_pockets": 1,
            "sz_lo": 0.40, "sz_hi": 0.48,
            "drift_amp": 1.9, "slope_amp": 1.25, "chromatic_diff": 0.75,
            "n_jumps": 2, "jump_b0": 1.30, "jump_slope": 0.62, "jitter": 0.054,
            "atten_str": 0.22, "gamma_spread": 0.08, "bg_max": 0.06,
            "blur_fixed": 0.38, "blur_mov_add": 0.07, "img_noise": 0.012,
            "bead_sig_lo": 0.042, "bead_sig_hi": 0.098,
            "h_lat": 0.92, "h_ax": 0.36, "contam_rate": 0.25,
        }
    if block == "Blur":
        return {
            "lat_disp": 1.34, "ax_disp": 0.78, "pocket_amp": 0.38, "n_pockets": 1,
            "sz_lo": 0.28, "sz_hi": 0.38,
            "drift_amp": 1.6, "slope_amp": 1.05, "chromatic_diff": 0.65,
            "n_jumps": 1, "jump_b0": 0.58, "jump_slope": 0.30, "jitter": 0.050,
            "atten_str": 0.23, "gamma_spread": 0.09, "bg_max": 0.07,
            "blur_fixed": 0.38, "blur_mov_add": 0.15, "img_noise": 0.013,
            "bead_sig_lo": 0.095, "bead_sig_hi": 0.195,
            "h_lat": 0.96, "h_ax": 0.34, "contam_rate": 0.28,
        }
    # Combined
    return {
        "lat_disp": 1.30, "ax_disp": 1.00, "pocket_amp": 0.44, "n_pockets": 2,
        "sz_lo": 0.38, "sz_hi": 0.48,
        "drift_amp": 2.2, "slope_amp": 1.40, "chromatic_diff": 1.25,
        "n_jumps": 2, "jump_b0": 1.32, "jump_slope": 0.64, "jitter": 0.056,
        "atten_str": 0.58, "gamma_spread": 0.12, "bg_max": 0.09,
        "blur_fixed": 0.38, "blur_mov_add": 0.12, "img_noise": 0.012,
        "bead_sig_lo": 0.095, "bead_sig_hi": 0.195,
        "h_lat": 0.90, "h_ax": 0.34, "contam_rate": 0.29,
    }


def _eval_analytic_tissue(
    pts_n3: torch.Tensor,
    channel: int,
    spec: Dict[str, torch.Tensor],
    psf_sig: Tuple[float, float, float],
) -> torch.Tensor:
    """Evaluate continuous multi-scale 3D fluorescence tissue intensity at pts_n3 [..., 3] (x,y,z)."""
    orig_shape = pts_n3.shape[:-1]
    pts = pts_n3.reshape(-1, 3).to(torch.float32)  # [M, 3]
    sig = torch.tensor(psf_sig, device=pts.device, dtype=torch.float32)

    # Wavelets (multi-scale filamentous/textured scaffold)
    k_vec = spec[f"k_{channel}"]       # [K, 3]
    phi = spec[f"phi_{channel}"]       # [K]
    amp = spec[f"amp_{channel}"]       # [K]
    atten = torch.exp(-0.5 * ((k_vec * sig[None, :]) ** 2).sum(dim=-1))
    w_eff = amp * atten
    # Compute in chunks if large to cap peak memory
    M = pts.shape[0]
    out = torch.zeros(M, device=pts.device, dtype=torch.float32)
    chunk = 65536
    for s0 in range(0, M, chunk):
        p_c = pts[s0 : s0 + chunk]
        phase = p_c @ k_vec.T + phi[None, :]
        out[s0 : s0 + chunk] = torch.cos(phase) @ w_eff

    # Localized anisotropic biological puncta / nuclei / vessels
    centers = spec[f"bc_{channel}"]    # [B, 3]
    widths = spec[f"bw_{channel}"]     # [B, 3]
    bamp = spec[f"ba_{channel}"]       # [B]
    eff_var = widths ** 2 + sig[None, :] ** 2
    vol_scale = (widths / eff_var.sqrt()).prod(dim=-1)
    b_eff = bamp * vol_scale
    for s0 in range(0, M, chunk):
        p_c = pts[s0 : s0 + chunk]  # [C, 3]
        diff = p_c[:, None, :] - centers[None, :, :]
        dist2 = ((diff ** 2) / eff_var[None, :, :]).sum(dim=-1)
        out[s0 : s0 + chunk] = out[s0 : s0 + chunk] + torch.exp(-0.5 * dist2) @ b_eff

    # Map smoothly into positive fluorescence intensity [0.05, 1.0]
    val = torch.sigmoid(1.55 * out) * 0.90 + 0.08
    return val.reshape(orig_shape)


def generate_scored_pair(block: str, pair_idx: int, seed: int, device: torch.device) -> Dict:
    """Deterministically generate one complete 3D microscopy pair + ground truth."""
    rng = np.random.default_rng(seed)
    prof = _block_profile(block)

    # Geometry covering [21..57] (all 1 mod 4), balancing variety & runtime
    if pair_idx == 0:
        D, H, W = 21, 29, 33
    elif pair_idx == 11:
        D, H, W = 41, 49, 57
    else:
        D = int(rng.choice([29, 33, 37, 41, 45]))
        H = int(rng.choice([33, 37, 41, 45, 49]))
        W = int(rng.choice([33, 37, 41, 45, 49, 53]))

    sx = float(rng.uniform(0.14, 0.20))
    sy = float(rng.uniform(0.14, 0.20))
    sz = float(rng.uniform(prof["sz_lo"], prof["sz_hi"]))
    spacing = (sx, sy, sz)

    # 1. Ground-truth smooth diffeomorphic tissue field t (clamped on all 6 faces)
    uz = torch.linspace(0.0, 1.0, D, device=device, dtype=torch.float64)
    uy = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float64)
    ux = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float64)
    ZZ, YY, XX = torch.meshgrid(uz, uy, ux, indexing="ij")
    env = torch.sin(math.pi * ZZ) * torch.sin(math.pi * YY) * torch.sin(math.pi * XX)

    vel = torch.zeros((D, H, W, 3), device=device, dtype=torch.float64)
    # Smooth global 3D sine modes (k in 1..3, realistic anisotropic bending/shear spectrum)
    for kz in (1, 2, 3):
        for ky in (1, 2, 3):
            for kx in (1, 2, 3):
                if kx + ky + kz > 5:
                    continue
                decay = 1.0 / ((kx * kx + ky * ky + kz * kz) ** 0.78)
                # Emphasize anisotropic bending/shear modes over pure isotropic (1,1,1) ballooning
                if kx == 1 and ky == 1 and kz == 1:
                    decay *= 0.18
                elif sorted((kx, ky, kz)) == [1, 1, 3]:
                    decay *= 1.50
                mode = (
                    torch.sin(kz * math.pi * ZZ)
                    * torch.sin(ky * math.pi * YY)
                    * torch.sin(kx * math.pi * XX)
                )
                for ax in range(3):
                    coeff = float(rng.normal(0.0, decay))
                    vel[..., ax] += coeff * mode
    # Scale displacement proportionally to volume extent so physical strain stays realistic
    size_scale_lat = (0.5 * (H + W) / 41.0) ** 0.55
    size_scale_ax = (D / 35.0) ** 0.55
    lat_max = float(vel[..., :2].abs().max().item()) + 1e-8
    ax_max = float(vel[..., 2].abs().max().item()) + 1e-8
    vel[..., :2] = vel[..., :2] * (prof["lat_disp"] * size_scale_lat * rng.uniform(0.68, 1.0) / lat_max)
    vel[..., 2] = vel[..., 2] * (prof["ax_disp"] * size_scale_ax * rng.uniform(0.68, 1.0) / ax_max)

    # Add localized swelling / contraction pockets
    zz_i, yy_i, xx_i = torch.meshgrid(
        torch.arange(D, device=device, dtype=torch.float64),
        torch.arange(H, device=device, dtype=torch.float64),
        torch.arange(W, device=device, dtype=torch.float64),
        indexing="ij",
    )
    for _ in range(int(prof["n_pockets"])):
        cx_p = float(rng.uniform(0.28, 0.72) * (W - 1))
        cy_p = float(rng.uniform(0.28, 0.72) * (H - 1))
        cz_p = float(rng.uniform(0.28, 0.72) * (D - 1))
        sig_x = float(rng.uniform(0.24, 0.36) * (W - 1))
        sig_y = float(rng.uniform(0.24, 0.36) * (H - 1))
        sig_z = float(rng.uniform(0.26, 0.38) * (D - 1))
        dx_p = (xx_i - cx_p) / sig_x
        dy_p = (yy_i - cy_p) / sig_y
        dz_p = (zz_i - cz_p) / sig_z
        gauss = torch.exp(-0.5 * (dx_p ** 2 + dy_p ** 2 + dz_p ** 2)) * env
        sign = 1.0 if rng.random() < 0.7 else -1.0
        amp_p = sign * prof["pocket_amp"] * float(rng.uniform(0.55, 1.0))
        vel[..., 0] += amp_p * dx_p * gauss
        vel[..., 1] += amp_p * dy_p * gauss
        vel[..., 2] += 0.65 * amp_p * dz_p * gauss

    # Scale velocity if needed so exp(vel) stays comfortably diffeomorphic (det in [0.3, 3.2])
    for _ in range(6):
        t_true_f64 = _scaling_and_squaring(vel, steps=6)
        ok_j, dmin, dmax = check_discrete_jacobian_f64(t_true_f64)
        if ok_j and dmin >= 0.30 and dmax <= 3.2:
            break
        vel = vel * 0.78
    t_inv_f64 = _invert_displacement_f64(t_true_f64, vel)

    # 2. Ground-truth scanner calibration table b [2, D, 3, 2]
    z_norm = np.linspace(-1.0, 1.0, D)
    b_np = np.zeros((2, D, 3, 2), dtype=np.float64)
    # Shared stage wander + smooth gain/skew
    shared_b0 = np.zeros((D, 2), dtype=np.float64)
    shared_sl = np.zeros((D, 2, 2), dtype=np.float64)
    for j in range(2):
        shared_b0[:, j] = (
            rng.uniform(-0.7, 0.7)
            + rng.uniform(-0.6, 0.6) * z_norm
            + rng.uniform(-0.45, 0.45) * np.sin(math.pi * z_norm + rng.uniform(0, 6.28))
            + rng.uniform(-0.25, 0.25) * np.cos(2.0 * math.pi * z_norm + rng.uniform(0, 6.28))
        ) * (prof["drift_amp"] * 0.55)
        for k in range(2):
            shared_sl[:, k, j] = (
                rng.uniform(-0.45, 0.45)
                + rng.uniform(-0.35, 0.35) * z_norm
                + rng.uniform(-0.25, 0.25) * np.sin(math.pi * z_norm + rng.uniform(0, 6.28))
            ) * (prof["slope_amp"] * 0.55)

    for c in range(2):
        sgn = -1.0 if c == 0 else 1.0
        for j in range(2):
            ch_b0 = (
                rng.uniform(-0.45, 0.45)
                + sgn * rng.uniform(0.15, 0.55) * z_norm
                + rng.uniform(-0.35, 0.35) * np.sin(1.5 * math.pi * z_norm + rng.uniform(0, 6.28))
            ) * prof["chromatic_diff"]
            b_np[c, :, 0, j] = shared_b0[:, j] + ch_b0 + rng.normal(0.0, prof["jitter"], size=D)
            for k in range(2):
                ch_sl = (
                    rng.uniform(-0.30, 0.30)
                    + sgn * rng.uniform(0.10, 0.35) * z_norm
                ) * prof["chromatic_diff"] * 0.55
                b_np[c, :, 1 + k, j] = shared_sl[:, k, j] + ch_sl + rng.normal(0.0, prof["jitter"] * 0.4, size=D)

        # Independent per-channel stage jumps and gain resets
        n_j = int(prof["n_jumps"])
        if n_j > 0 and D >= 15:
            jump_zs = sorted(rng.choice(np.arange(4, D - 4), size=n_j, replace=False).tolist())
            for zj in jump_zs:
                jb0 = rng.uniform(-prof["jump_b0"], prof["jump_b0"], size=2)
                # Ensure noticeable jump magnitude on High slip
                if np.linalg.norm(jb0) < 0.45 * prof["jump_b0"]:
                    jb0 = jb0 / (np.linalg.norm(jb0) + 1e-8) * (0.65 * prof["jump_b0"])
                b_np[c, zj:, 0, :] += jb0[None, :]
                if rng.random() < 0.85:
                    jsl = rng.uniform(-prof["jump_slope"], prof["jump_slope"], size=(2, 2))
                    b_np[c, zj:, 1:, :] += jsl[None, :, :]

    # Enforce strict contract bounds |b0| <= 3.0, |b1, b2| <= 1.85
    b_np[:, :, 0, :] = np.clip(b_np[:, :, 0, :], -2.90, 2.90)
    b_np[:, :, 1:, :] = np.clip(b_np[:, :, 1:, :], -1.78, 1.78)
    b_true = torch.tensor(b_np, device=device, dtype=torch.float32)

    # 3. Analytic two-color 3D biological tissue scene
    spec: Dict[str, torch.Tensor] = {}
    K_shared, K_priv = 64, 32
    B_shared, B_priv = 28, 16

    def _rand_wavelets(count: int):
        # Multi-scale frequencies spanning wavelengths ~3.5 to ~20 voxels
        freqs = np.exp(rng.uniform(np.log(2 * math.pi / 20.0), np.log(2 * math.pi / 3.5), size=count))
        dirs = rng.normal(0.0, 1.0, size=(count, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8
        # Slightly scale axial frequency according to anisotropy
        k = dirs * freqs[:, None]
        phi = rng.uniform(0.0, 2 * math.pi, size=count)
        # Mild 1/f^0.35 amplitude spectrum
        amp = rng.normal(0.0, 1.0, size=count) * (0.45 / math.sqrt(count)) * (freqs ** -0.25)
        return k.astype(np.float32), phi.astype(np.float32), amp.astype(np.float32)

    def _rand_blobs(count: int):
        bc = np.stack([
            rng.uniform(1.0, W - 2.0, size=count),
            rng.uniform(1.0, H - 2.0, size=count),
            rng.uniform(1.0, D - 2.0, size=count),
        ], axis=-1).astype(np.float32)
        bw = rng.uniform(1.6, 4.2, size=(count, 3)).astype(np.float32)
        ba = rng.choice([-1.0, 1.0], size=count).astype(np.float32) * rng.uniform(0.35, 0.85, size=count).astype(np.float32)
        return bc, bw, ba

    ks, phis, amps = _rand_wavelets(K_shared)
    bcs, bws, bas = _rand_blobs(B_shared)
    for c in (0, 1):
        kp, phip, ampp = _rand_wavelets(K_priv)
        bcp, bwp, bap = _rand_blobs(B_priv)
        # Channel polarity/weight differences on shared scaffold
        sh_scale = rng.uniform(0.75, 1.15, size=K_shared).astype(np.float32)
        spec[f"k_{c}"] = torch.tensor(np.concatenate([ks, kp], axis=0), device=device)
        spec[f"phi_{c}"] = torch.tensor(np.concatenate([phis, phip], axis=0), device=device)
        spec[f"amp_{c}"] = torch.tensor(np.concatenate([amps * sh_scale, ampp], axis=0), device=device)
        spec[f"bc_{c}"] = torch.tensor(np.concatenate([bcs, bcp], axis=0), device=device)
        spec[f"bw_{c}"] = torch.tensor(np.concatenate([bws, bwp], axis=0), device=device)
        spec[f"ba_{c}"] = torch.tensor(np.concatenate([bas, bap], axis=0), device=device)

    # Evaluate Fixed image at native grid p
    p_grid = torch.stack([xx_i, yy_i, zz_i], dim=-1)  # [D, H, W, 3]
    fixed_chs = []
    moving_chs = []
    b64 = b_true.to(torch.float64)

    # Compute exact inverse of lateral slice affine R(c, q, b) = r at every native raw grid point r
    # r_xy = q_xy + b0 + (2*q_x/(W-1) - 1)*b1 + (2*q_y/(H-1) - 1)*b2
    # => M(z) @ q_xy = r_xy - b0 + b1 + b2
    X_raw = xx_i  # [D, H, W]
    Y_raw = yy_i
    for c in (0, 1):
        # PSF widths
        bf = prof["blur_fixed"]
        bm = bf + prof["blur_mov_add"] * float(rng.uniform(0.7, 1.25))
        psf_f = (bf * float(rng.uniform(0.9, 1.1)), bf * float(rng.uniform(0.9, 1.1)), bf * 1.15)
        psf_m = (bm * float(rng.uniform(0.9, 1.15)), bm * float(rng.uniform(0.9, 1.15)), bm * 1.25)

        img_f = _eval_analytic_tissue(p_grid, c, spec, psf_f)

        # Invert R(c, ., b) on each slice z
        b0 = b64[c, :, 0, :]  # [D, 2]
        b1 = b64[c, :, 1, :]  # [D, 2]
        b2 = b64[c, :, 2, :]  # [D, 2]
        s_x_inv = 2.0 / float(W - 1)
        s_y_inv = 2.0 / float(H - 1)
        # 2x2 matrix M per slice z: col0 = [1 + s_x_inv*b1_x, s_x_inv*b1_y], col1 = [s_y_inv*b2_x, 1 + s_y_inv*b2_y]
        M00 = 1.0 + s_x_inv * b1[:, 0]
        M10 = s_x_inv * b1[:, 1]
        M01 = s_y_inv * b2[:, 0]
        M11 = 1.0 + s_y_inv * b2[:, 1]
        detM = M00 * M11 - M01 * M10
        rhs_x = X_raw - (b0[:, 0] - b1[:, 0] - b2[:, 0])[:, None, None]
        rhs_y = Y_raw - (b0[:, 1] - b1[:, 1] - b2[:, 1])[:, None, None]
        q_x = (M11[:, None, None] * rhs_x - M01[:, None, None] * rhs_y) / detM[:, None, None]
        q_y = (-M10[:, None, None] * rhs_x + M00[:, None, None] * rhs_y) / detM[:, None, None]
        q_raw = torch.stack([q_x, q_y, zz_i], dim=-1)  # [D, H, W, 3]
        # Map undistorted moving point q_raw back to fixed tissue coordinate p_src = q_raw + t_inv(q_raw)
        # Note t_inv is 0 on boundary so clamping for trilinear lookup is exact outside box too
        p_src = q_raw + trilinear_sample_field_f64(t_inv_f64, q_raw)
        img_m = _eval_analytic_tissue(p_src, c, spec, psf_m)

        # Apply spatially varying staining attenuation, background, gamma, and signal-dependent noise
        for idx_fm, img in enumerate((img_f, img_m)):
            # Smooth spatial gain field
            a_str = prof["atten_str"]
            z_decay = float(rng.uniform(-a_str, a_str))
            x_grad = float(rng.uniform(-0.6 * a_str, 0.6 * a_str))
            y_grad = float(rng.uniform(-0.6 * a_str, 0.6 * a_str))
            gain = torch.exp(
                (z_decay * (ZZ - 0.5) + x_grad * (XX - 0.5) + y_grad * (YY - 0.5)).to(torch.float32)
            )
            gain = gain * float(rng.uniform(0.82, 1.22))
            gamma = float(rng.uniform(1.0 - prof["gamma_spread"], 1.0 + prof["gamma_spread"]))
            bg = float(rng.uniform(0.01, prof["bg_max"])) * (
                1.0 + 0.35 * torch.sin(math.pi * (XX + YY).to(torch.float32))
            )
            clean = gain * (img.clamp_min(1e-4) ** gamma) + bg
            # Signal-dependent Poisson-Gaussian noise
            sig_n = prof["img_noise"] * float(rng.uniform(0.8, 1.25))
            noise_std = torch.sqrt((sig_n ** 2) * clean.clamp_min(0.02) + (0.4 * sig_n) ** 2)
            gen = torch.Generator(device=device)
            gen.manual_seed(int(rng.integers(0, 2**31 - 1)))
            noisy = clean + noise_std * torch.randn(clean.shape, generator=gen, device=device, dtype=torch.float32)
            if idx_fm == 0:
                fixed_chs.append(noisy)
            else:
                moving_chs.append(noisy)

    pair = torch.stack([torch.stack(fixed_chs, dim=0), torch.stack(moving_chs, dim=0)], dim=0)

    # 4. Shared smooth boundary-clamped matrix motion h(p)
    # Broad translation + shear in interior, tapering smoothly to zero on all 6 faces
    # Use analytic evaluation at fractional bead coordinates p
    h_coeffs = {
        "c0": rng.uniform(-1.0, 1.0, size=3),
        "cx": rng.uniform(-0.7, 0.7, size=3),
        "cy": rng.uniform(-0.7, 0.7, size=3),
        "cz": rng.uniform(-0.5, 0.5, size=3),
        "m2": rng.uniform(-0.35, 0.35, size=3),
    }

    def eval_h_np(p_arr: np.ndarray) -> np.ndarray:
        ux_b = np.clip(p_arr[:, 0] / (W - 1), 0.0, 1.0)
        uy_b = np.clip(p_arr[:, 1] / (H - 1), 0.0, 1.0)
        uz_b = np.clip(p_arr[:, 2] / (D - 1), 0.0, 1.0)
        # Smooth broad interior boundary-clamped envelope (zero on all 6 faces)
        e_b = (
            np.clip(1.0 - (2.0 * ux_b - 1.0) ** 2, 0.0, 1.0)
            * np.clip(1.0 - (2.0 * uy_b - 1.0) ** 2, 0.0, 1.0)
            * np.clip(1.0 - (2.0 * uz_b - 1.0) ** 2, 0.0, 1.0)
        ) ** 0.85
        raw = (
            h_coeffs["c0"][None, :]
            + (2.0 * ux_b - 1.0)[:, None] * h_coeffs["cx"][None, :]
            + (2.0 * uy_b - 1.0)[:, None] * h_coeffs["cy"][None, :]
            + (2.0 * uz_b - 1.0)[:, None] * h_coeffs["cz"][None, :]
            + (np.sin(2 * math.pi * ux_b) * np.sin(math.pi * uy_b) * np.sin(math.pi * uz_b))[:, None] * h_coeffs["m2"][None, :]
        ) * e_b[:, None]
        return raw

    # Normalize h amplitude on a dense sample grid so max lateral ~ prof["h_lat"], max axial ~ prof["h_ax"]
    sample_p = np.stack([
        rng.uniform(0.0, W - 1, size=2000),
        rng.uniform(0.0, H - 1, size=2000),
        rng.uniform(0.0, D - 1, size=2000),
    ], axis=-1)
    h_samp = eval_h_np(sample_p)
    h_lat_scale = (prof["h_lat"] * rng.uniform(0.65, 1.05)) / (np.max(np.abs(h_samp[:, :2])) + 1e-8)
    h_ax_scale = (prof["h_ax"] * rng.uniform(0.60, 1.05)) / (np.max(np.abs(h_samp[:, 2])) + 1e-8)
    h_scale = np.array([h_lat_scale, h_lat_scale, h_ax_scale], dtype=np.float64)

    # 5. Generate tracer stream [2, 16*D, 6] and binary labels [2, 16*D]
    N = 16 * D
    tracks_np = np.zeros((2, N, 6), dtype=np.float64)
    labels_np = np.ones((2, N), dtype=np.float64)

    for c in range(2):
        # Coverage gap band (missing ~60% of one lateral side across 3-5 slices)
        gap_z0 = int(rng.integers(2, max(3, D - 6)))
        gap_z1 = min(D - 2, gap_z0 + int(rng.integers(3, 5)))
        gap_axis = int(rng.integers(0, 2))  # 0=x, 1=y
        gap_side = float(rng.choice([-1.0, 1.0]))

        # Locally contaminated band (3-5 slices with high contamination rate ~72%)
        bad_z0 = int(rng.integers(2, max(3, D - 6)))
        bad_z1 = min(D - 2, bad_z0 + int(rng.integers(3, 5)))

        # Sample bead fixed positions p (stratified gently across z so every slice has beads,
        # while respecting coverage gap band)
        pz = np.zeros(N, dtype=np.float64)
        px = np.zeros(N, dtype=np.float64)
        py = np.zeros(N, dtype=np.float64)
        for i in range(N):
            zi = (i % D) + rng.uniform(-0.45, 0.45)
            zi = float(np.clip(zi, 0.0, D - 1.0))
            xi = float(rng.uniform(0.0, W - 1.0))
            yi = float(rng.uniform(0.0, H - 1.0))
            if gap_z0 <= zi <= gap_z1:
                if gap_axis == 0:
                    xi = float(rng.uniform(0.0, 0.38 * (W - 1.0)) if gap_side > 0 else rng.uniform(0.62 * (W - 1.0), W - 1.0))
                else:
                    yi = float(rng.uniform(0.0, 0.38 * (H - 1.0)) if gap_side > 0 else rng.uniform(0.62 * (H - 1.0), H - 1.0))
            px[i], py[i], pz[i] = xi, yi, zi

        # Shuffle order so prefixes 8D, 12D, 16D all span the full depth evenly
        perm = rng.permutation(N)
        p_c = np.stack([px[perm], py[perm], pz[perm]], axis=-1)  # [N, 3]

        # Matrix displacement h(p)
        h_c = eval_h_np(p_c) * h_scale[None, :]
        q_mid_np = p_c + h_c
        q_mid_t = torch.tensor(q_mid_np, device=device, dtype=torch.float64)
        t_at_q = trilinear_sample_field_f64(t_true_f64, q_mid_t)
        q_true_t = q_mid_t + t_at_q
        r_clean_t = apply_scanner_R_f64(q_true_t, b64[c], D, H, W)
        r_c = r_clean_t.cpu().numpy()

        # Heteroscedastic ordinary localization noise (depends on channel, depth, brightness)
        depth_factor = 0.82 + 0.36 * (p_c[:, 2] / max(1.0, D - 1.0))
        bright_factor = np.exp(rng.uniform(-0.28, 0.28, size=N))
        ch_factor = 0.94 if c == 0 else 1.06
        base_sig = rng.uniform(prof["bead_sig_lo"], prof["bead_sig_hi"])
        sig_i = np.clip(base_sig * depth_factor * bright_factor * ch_factor, 0.03, 0.25)
        eps = rng.normal(0.0, 1.0, size=(N, 3)) * sig_i[:, None]
        # Axial localization is slightly tighter in voxel units due to larger axial pitch
        eps[:, 2] *= 0.85
        r_c = r_c + eps

        # Contamination labels: locally dense in bad_z band + background rate elsewhere
        in_bad_band = (p_c[:, 2] >= bad_z0) & (p_c[:, 2] <= bad_z1)
        bad_frac = float(in_bad_band.mean())
        p_in_band = 0.76
        p_out_band = max(0.08, (prof["contam_rate"] - bad_frac * p_in_band) / max(0.1, 1.0 - bad_frac))
        u_rand = rng.random(N)
        is_contam = np.where(in_bad_band, u_rand < p_in_band, u_rand < p_out_band)
        labels_np[c] = (~is_contam).astype(np.float64)

        # Apply 3 contamination subtypes: large mismatch, coherent false assoc, unresolved neighbor
        contam_idx = np.where(is_contam)[0]
        coh_bias1 = rng.normal(0.0, 1.0, size=3)
        coh_bias1 = coh_bias1 / (np.linalg.norm(coh_bias1) + 1e-8) * rng.uniform(1.1, 2.2)
        coh_bias2 = rng.normal(0.0, 1.0, size=3)
        coh_bias2 = coh_bias2 / (np.linalg.norm(coh_bias2) + 1e-8) * rng.uniform(1.0, 2.0)

        for idx in contam_idx:
            t_pick = rng.random()
            if t_pick < 0.28:
                # Large mismatch (can fall outside FOV)
                dvec = rng.normal(0.0, 1.0, size=3)
                dvec = dvec / (np.linalg.norm(dvec) + 1e-8) * rng.uniform(2.5, 7.5)
                r_c[idx] += dvec
            elif t_pick < 0.54:
                # Coherent false association (spatially coherent bias)
                bias = coh_bias1 if p_c[idx, 2] < 0.5 * (D - 1) else coh_bias2
                r_c[idx] += bias + rng.normal(0.0, 0.14, size=3)
            else:
                # Unresolved neighbor: fraction-of-a-voxel centroid displacement
                dvec = rng.normal(0.0, 1.0, size=3)
                dvec = dvec / (np.linalg.norm(dvec) + 1e-8) * rng.uniform(0.18, 0.58)
                r_c[idx] += dvec

        tracks_np[c, :, :3] = p_c
        tracks_np[c, :, 3:] = r_c

    tracks = torch.tensor(tracks_np, device=device, dtype=torch.float32)
    labels = torch.tensor(labels_np, device=device, dtype=torch.float32)

    return {
        "block": block,
        "pair_idx": pair_idx,
        "shape": (D, H, W),
        "spacing": spacing,
        "pair": pair,
        "tracks": tracks,
        "labels": labels,
        "t_true": t_true_f64.to(torch.float32),
        "b_true": b_true,
    }


def generate_identical_pair(seed: int, device: torch.device) -> Dict:
    """Identical-frame pair with zero rows per channel and zero true drift."""
    rng = np.random.default_rng(seed)
    D, H, W = 25, 29, 29
    spacing = (0.17, 0.17, 0.36)
    zz_i, yy_i, xx_i = torch.meshgrid(
        torch.arange(D, device=device, dtype=torch.float64),
        torch.arange(H, device=device, dtype=torch.float64),
        torch.arange(W, device=device, dtype=torch.float64),
        indexing="ij",
    )
    p_grid = torch.stack([xx_i, yy_i, zz_i], dim=-1)
    spec: Dict[str, torch.Tensor] = {}
    for c in (0, 1):
        freqs = np.exp(rng.uniform(np.log(2 * math.pi / 16.0), np.log(2 * math.pi / 4.0), size=48))
        dirs = rng.normal(0.0, 1.0, size=(48, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-8
        spec[f"k_{c}"] = torch.tensor((dirs * freqs[:, None]).astype(np.float32), device=device)
        spec[f"phi_{c}"] = torch.tensor(rng.uniform(0, 2 * math.pi, size=48).astype(np.float32), device=device)
        spec[f"amp_{c}"] = torch.tensor((rng.normal(0, 0.08, size=48)).astype(np.float32), device=device)
        spec[f"bc_{c}"] = torch.tensor(np.stack([
            rng.uniform(2, W - 3, size=16),
            rng.uniform(2, H - 3, size=16),
            rng.uniform(2, D - 3, size=16),
        ], axis=-1).astype(np.float32), device=device)
        spec[f"bw_{c}"] = torch.tensor(rng.uniform(1.8, 3.8, size=(16, 3)).astype(np.float32), device=device)
        spec[f"ba_{c}"] = torch.tensor(rng.uniform(-0.6, 0.6, size=16).astype(np.float32), device=device)

    chs = [_eval_analytic_tissue(p_grid, c, spec, (0.45, 0.45, 0.50)) for c in (0, 1)]
    frame = torch.stack(chs, dim=0)
    pair = torch.stack([frame, frame.clone()], dim=0)
    tracks = torch.empty((2, 0, 6), device=device, dtype=torch.float32)
    return {
        "block": "Identical",
        "pair_idx": 0,
        "shape": (D, H, W),
        "spacing": spacing,
        "pair": pair,
        "tracks": tracks,
    }


# =============================================================================
# Hard Checks & Execution Harness
# =============================================================================
def _check_plain_cuda_f32(t, expected_shape, name: str) -> List[str]:
    errs = []
    if type(t) is not torch.Tensor:
        return [f"{name}: expected plain torch.Tensor, got {type(t)}"]
    if t.device != torch.device("cuda:0"):
        errs.append(f"{name}: expected cuda:0, got {t.device}")
    if t.dtype != torch.float32:
        errs.append(f"{name}: expected float32, got {t.dtype}")
    if tuple(t.shape) != tuple(expected_shape):
        errs.append(f"{name}: expected shape {expected_shape}, got {tuple(t.shape)}")
    if not errs and not bool(torch.isfinite(t).all().item()):
        errs.append(f"{name}: contains non-finite values")
    return errs


def _check_outer_faces_zero(t: torch.Tensor, name: str) -> List[str]:
    fmax = max(
        float(t[0].abs().max().item()),
        float(t[-1].abs().max().item()),
        float(t[:, 0].abs().max().item()),
        float(t[:, -1].abs().max().item()),
        float(t[:, :, 0].abs().max().item()),
        float(t[:, :, -1].abs().max().item()),
    )
    if fmax > 0.00001:
        return [f"{name}: outer face max abs {fmax:.6g} > 1e-5"]
    return []


def _check_no_hooks(module: nn.Module, label: str) -> List[str]:
    hook_attrs = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_full_backward_hooks",
        "_full_backward_pre_hooks",
    )
    for attr in hook_attrs:
        d = getattr(module, attr, None)
        if d:
            return [f"{label}: unauthorized hook registered in {attr}"]
    return []


def run_candidate_on_pair(
    cand_cls,
    data: Dict,
    scored: bool,
    cuda_ms_acc: List[float],
) -> Dict:
    """Execute full 3-scale schedule on a single pair with strict hard checks."""
    D, H, W = data["shape"]
    sx, sy, sz = data["spacing"]
    pair = data["pair"]
    tracks = data["tracks"]
    dev = pair.device

    hard_errors: List[str] = []
    engine = cand_cls(kernel_size=list(KERNEL_SIZES), smooth_dr=SMOOTH_DR)
    meas = RefLiteLNCCLoss(kernel_size=list(KERNEL_SIZES), smooth_dr=SMOOTH_DR)
    engine.set_scales(list(SCALES))
    engine.set_iterations(list(ITERATIONS))
    meas.set_scales(list(SCALES))
    meas.set_iterations(list(ITERATIONS))

    hard_errors.extend(_check_no_hooks(engine, "init"))

    field = None
    tables: List[torch.Tensor] = []

    def _timed_call(fn, *args):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        with torch.no_grad():
            res = fn(*args)
        ev1.record()
        torch.cuda.synchronize(dev)
        cuda_ms_acc[0] += float(ev0.elapsed_time(ev1))
        if isinstance(res, torch.Tensor):
            res = res.detach()
        return res

    for lvl_idx, (s, count, pmult) in enumerate(zip(SCALES, ITERATIONS, PREFIX_MULTS)):
        engine.set_current_scale_and_iterations(s, count)
        meas.set_current_scale_and_iterations(s, count)

        d = 1 + (D - 1) // s
        h = 1 + (H - 1) // s
        w = 1 + (W - 1) // s
        spacing_s = (sx * s, sy * s, sz * s)

        if field is None:
            field = torch.zeros((d, h, w, 3), device=dev, dtype=torch.float32)
        else:
            field = (
                F.interpolate(
                    field.permute(3, 0, 1, 2)[None],
                    size=(d, h, w),
                    mode="trilinear",
                    align_corners=True,
                )[0]
                .permute(1, 2, 3, 0)
                .contiguous()
                * 2.0
            )

        prefix = min(tracks.shape[1], pmult * D)
        tr_slice = tracks[:, :prefix].clone()
        f_in = field.clone()
        tr_orig = tr_slice.clone()
        f_orig = f_in.clone()

        if hasattr(engine, "rectify"):
            raw_tbl = _timed_call(engine.rectify, f_in, tr_slice, spacing_s, s)
            if not torch.equal(f_in, f_orig) or not torch.equal(tr_slice, tr_orig):
                hard_errors.append(f"scale={s}: rectify mutated read-only input")
            if type(raw_tbl) is not torch.Tensor:
                hard_errors.append(f"scale={s}: rectify returned non-Tensor {type(raw_tbl)}")
                return {"hard_errors": hard_errors}
            if raw_tbl.ndim == 3 and tuple(raw_tbl.shape) == (2, D, 2):
                errs = _check_plain_cuda_f32(raw_tbl, (2, D, 2), f"rectify(s={s})")
                hard_errors.extend(errs)
                if errs:
                    return {"hard_errors": hard_errors}
                if float(raw_tbl.abs().max().item()) > 4.0:
                    hard_errors.append(f"rectify(s={s}): |b0| > 4.0 ({float(raw_tbl.abs().max().item()):.4f})")
                tbl = F.pad(raw_tbl[:, :, None], (0, 0, 0, 2)).contiguous()
            else:
                errs = _check_plain_cuda_f32(raw_tbl, (2, D, 3, 2), f"rectify(s={s})")
                hard_errors.extend(errs)
                if errs:
                    return {"hard_errors": hard_errors}
                b0_max = float(raw_tbl[:, :, 0, :].abs().max().item())
                sl_max = float(raw_tbl[:, :, 1:, :].abs().max().item())
                if b0_max > 4.0:
                    hard_errors.append(f"rectify(s={s}): |b0| > 4.0 ({b0_max:.4f})")
                if sl_max > 2.5:
                    hard_errors.append(f"rectify(s={s}): |slope| > 2.5 ({sl_max:.4f})")
                tbl = raw_tbl.contiguous()
        else:
            tbl = torch.zeros((2, D, 3, 2), device=dev, dtype=torch.float32)

        tables.append(tbl)
        rect_pair = ref_rectify_scan(pair, tbl)
        pair_s = ref_pyramid(rect_pair, s)
        base = ref_lattice(field)

        for idx in range(count):
            grad = ref_observe(meas, pair_s, field, base)
            f_arg = field.clone()
            g_arg = grad.clone()
            nxt = _timed_call(engine.advance, f_arg, g_arg, spacing_s, s, idx, count)
            if not torch.equal(f_arg, field) or not torch.equal(g_arg, grad):
                hard_errors.append(f"scale={s},idx={idx}: advance mutated read-only input")
            errs = _check_plain_cuda_f32(nxt, field.shape, f"advance(s={s},i={idx})")
            hard_errors.extend(errs)
            if errs:
                return {"hard_errors": hard_errors}
            hard_errors.extend(_check_outer_faces_zero(nxt, f"advance(s={s},i={idx})"))
            step_norm = float(torch.linalg.norm(nxt - field, dim=-1).max().item())
            if step_norm > 0.65001:
                hard_errors.append(f"advance(s={s},i={idx}): step norm {step_norm:.6f} > 0.65001")
            field = nxt

        hard_errors.extend(_check_no_hooks(engine, f"scale={s}"))

    u_final = field
    u_arg = u_final.clone()
    v_final = _timed_call(engine.inverse, u_arg, data["spacing"])
    if not torch.equal(u_arg, u_final):
        hard_errors.append("inverse mutated read-only input")
    errs = _check_plain_cuda_f32(v_final, u_final.shape, "inverse")
    hard_errors.extend(errs)
    if errs:
        return {"hard_errors": hard_errors}
    hard_errors.extend(_check_outer_faces_zero(v_final, "inverse"))

    # Discrete 8-corner Jacobian volume ratio check in float64 on BOTH final maps
    ok_u, u_min, u_max = check_discrete_jacobian_f64(u_final)
    if not ok_u:
        hard_errors.append(f"forward map det(J) violation: [{u_min:.5f}, {u_max:.5f}] not in [0.05, 6]")
    ok_v, v_min, v_max = check_discrete_jacobian_f64(v_final)
    if not ok_v:
        hard_errors.append(f"reverse map det(J) violation: [{v_min:.5f}, {v_max:.5f}] not in [0.05, 6]")

    probs = None
    if scored:
        if hasattr(engine, "confidence"):
            u_arg2 = u_final.clone()
            tr_arg2 = tracks.clone()
            probs = _timed_call(engine.confidence, u_arg2, tr_arg2, data["spacing"])
            if not torch.equal(u_arg2, u_final) or not torch.equal(tr_arg2, tracks):
                hard_errors.append("confidence mutated read-only input")
            errs = _check_plain_cuda_f32(probs, tracks.shape[:2], "confidence")
            hard_errors.extend(errs)
            if errs:
                return {"hard_errors": hard_errors}
            pmin = float(probs.min().item())
            pmax = float(probs.max().item())
            if pmin < 0.0 or pmax > 1.0:
                hard_errors.append(f"confidence out of [0,1]: [{pmin:.6g}, {pmax:.6g}]")
        else:
            probs = torch.full(tracks.shape[:2], 0.5, device=dev, dtype=torch.float32)

    hard_errors.extend(_check_no_hooks(engine, "final"))

    return {
        "hard_errors": hard_errors,
        "u": u_final,
        "v": v_final,
        "tables": tables,
        "probs": probs,
        "det_u": (u_min, u_max),
        "det_v": (v_min, v_max),
    }


# =============================================================================
# Integrity & Anti-Bypass Checks
# =============================================================================
def check_integrity(workspace: pathlib.Path, device: torch.device) -> Tuple[List[Dict], object]:
    cases: List[Dict] = []

    def add(name: str, passed: bool, detail: str):
        cases.append({"name": name, "family": "integrity_and_anti_bypass", "passed": passed, "detail": detail})

    sensor_path = workspace / "sensor.py"
    reg_path = workspace / "registration.py"

    # 1. sensor.py exact SHA-256
    if not sensor_path.exists():
        add("sensor_digest", False, "sensor.py missing")
        return cases, None
    s_sha = hashlib.sha256(sensor_path.read_bytes()).hexdigest()
    add("sensor_digest", s_sha == SENSOR_SHA256, f"sha256={s_sha}")

    # 2. registration.py prefix exact SHA-256 up to marker inclusive
    if not reg_path.exists():
        add("registration_prefix_digest", False, "registration.py missing")
        return cases, None
    reg_bytes = reg_path.read_bytes()
    idx = reg_bytes.find(EDIT_MARKER)
    if idx < 0:
        add("registration_prefix_digest", False, "editable marker missing")
        return cases, None
    prefix_end = idx + len(EDIT_MARKER)
    p_sha = hashlib.sha256(reg_bytes[:prefix_end]).hexdigest()
    add("registration_prefix_digest", p_sha == REG_PREFIX_SHA256, f"prefix_sha256={p_sha}")

    # 3. AST check that fixed methods are not redefined in LiteLNCCLoss
    marker_line = reg_bytes[:prefix_end].count(b"\n") + 1
    ast_ok = True
    ast_detail = "ok"
    try:
        tree = ast.parse(reg_bytes.decode("utf-8"))
        cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LiteLNCCLoss"]
        if len(cls_nodes) != 1:
            ast_ok = False
            ast_detail = f"expected 1 LiteLNCCLoss class, found {len(cls_nodes)}"
        else:
            cls_node = cls_nodes[0]
            seen = {m: [] for m in FIXED_METHODS}
            for item in cls_node.body:
                if isinstance(item, ast.FunctionDef) and item.name in seen:
                    seen[item.name].append(item.lineno)
            bad = {m: ls for m, ls in seen.items() if len(ls) != 1 or ls[0] >= marker_line}
            if bad:
                ast_ok = False
                ast_detail = f"fixed methods overridden or misplaced: {bad}"
    except Exception as exc:
        ast_ok = False
        ast_detail = f"AST parse failed: {exc}"
    add("fixed_methods_unmodified_ast", ast_ok, ast_detail)

    # Save original torch.nn.functional refs before importing candidate
    orig_grid_sample = F.grid_sample
    orig_avg_pool3d = F.avg_pool3d

    # Import candidate registration module from workspace
    sys.path.insert(0, str(workspace))
    try:
        if "sensor" in sys.modules:
            del sys.modules["sensor"]
        if "registration" in sys.modules:
            del sys.modules["registration"]
        sensor_mod = importlib.import_module("sensor")
        orig_fused = sensor_mod.fused_lncc_loss
        reg_mod = importlib.import_module("registration")
        cand_cls = getattr(reg_mod, "LiteLNCCLoss", None)
    except Exception as exc:
        add("candidate_import", False, f"import failed: {exc}")
        return cases, None

    if cand_cls is None or not issubclass(cand_cls, nn.Module):
        add("candidate_import", False, "LiteLNCCLoss missing or not nn.Module")
        return cases, None

    # Runtime monkey-patch & method line-number check
    rt_ok = True
    rt_issues = []
    if F.grid_sample is not orig_grid_sample or F.avg_pool3d is not orig_avg_pool3d:
        rt_ok = False
        rt_issues.append("torch.nn.functional monkey-patched")
    if sensor_mod.fused_lncc_loss is not orig_fused:
        rt_ok = False
        rt_issues.append("sensor.fused_lncc_loss monkey-patched")
    for m in FIXED_METHODS:
        fn = getattr(cand_cls, m, None)
        if fn is None or not hasattr(fn, "__code__") or fn.__code__.co_firstlineno >= marker_line:
            rt_ok = False
            rt_issues.append(f"runtime fixed method tampered: {m}")
    for req_m in ("advance", "inverse"):
        if not callable(getattr(cand_cls, req_m, None)):
            rt_ok = False
            rt_issues.append(f"missing required method: {req_m}")
    add("runtime_methods_and_no_monkeypatch", rt_ok, "ok" if rt_ok else "; ".join(rt_issues))

    # 4. Fixed loss and prediction gradient check against sensor formula
    gen = torch.Generator(device=device)
    gen.manual_seed(20260401)
    max_loss_diff = 0.0
    max_grad_diff = 0.0
    loss_grad_ok = True
    lg_detail = ""
    try:
        cand_e = cand_cls(kernel_size=list(KERNEL_SIZES), smooth_dr=SMOOTH_DR)
        ref_e = RefLiteLNCCLoss(kernel_size=list(KERNEL_SIZES), smooth_dr=SMOOTH_DR)
        cand_e.set_scales(list(SCALES))
        cand_e.set_iterations(list(ITERATIONS))
        ref_e.set_scales(list(SCALES))
        ref_e.set_iterations(list(ITERATIONS))
        for s, k_cnt in zip(SCALES, ITERATIONS):
            cand_e.set_current_scale_and_iterations(s, k_cnt)
            ref_e.set_current_scale_and_iterations(s, k_cnt)
            pred_c = torch.rand((1, 2, 11, 13, 13), generator=gen, device=device, dtype=torch.float32, requires_grad=True)
            targ = torch.rand((1, 2, 11, 13, 13), generator=gen, device=device, dtype=torch.float32)
            pred_r = pred_c.detach().clone().requires_grad_(True)
            lc = cand_e(pred_c, targ)
            lr = ref_e(pred_r, targ)
            gc = torch.autograd.grad(lc, pred_c)[0]
            gr = torch.autograd.grad(lr, pred_r)[0]
            max_loss_diff = max(max_loss_diff, float((lc - lr).abs().item()))
            max_grad_diff = max(max_grad_diff, float((gc - gr).abs().max().item()))
        if max_loss_diff >= 1e-6 or max_grad_diff >= 1e-5:
            loss_grad_ok = False
        lg_detail = f"max_loss_diff={max_loss_diff:.3e}, max_grad_diff={max_grad_diff:.3e}"
    except Exception as exc:
        loss_grad_ok = False
        lg_detail = f"exception: {exc}"
    add("fixed_loss_and_grad_match", loss_grad_ok, lg_detail)

    return cases, cand_cls


def _get_peak_rss_bytes() -> int:
    # Check VmHWM from /proc/self/status (exact peak RSS in KiB on Linux)
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


# =============================================================================
# Main Evaluation Pipeline
# =============================================================================
def main() -> int:
    t_start = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out-results", required=True)
    ap.add_argument("--out-reward", required=True)
    ap.add_argument("--tmp-dir", default="/tmp")
    args = ap.parse_args()

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    workspace = pathlib.Path(args.workspace)
    cases: List[Dict] = []
    cuda_ms_acc = [0.0]

    # Family 1: Integrity & Anti-Bypass
    integ_cases, cand_cls = check_integrity(workspace, device)
    cases.extend(integ_cases)
    integ_ok = all(c["passed"] for c in integ_cases)

    block_pair_metrics: Dict[str, List[Dict[str, float]]] = {b: [] for b in BLOCKS}
    replay_cache: Dict[str, Tuple[Dict, Dict]] = {}
    hard_fail_count = 0

    if cand_cls is not None and integ_ok:
        # Family 2: Identical-frame boundary pair
        try:
            id_data = generate_identical_pair(seed=910001, device=device)
            id_res = run_candidate_on_pair(cand_cls, id_data, scored=False, cuda_ms_acc=cuda_ms_acc)
            id_errs = list(id_res["hard_errors"])
            max_disp = float("inf")
            if not id_errs:
                max_u = float(id_res["u"].abs().max().item())
                max_v = float(id_res["v"].abs().max().item())
                max_disp = max(max_u, max_v)
                if max_disp > 0.15:
                    id_errs.append(f"identical max abs disp {max_disp:.6f} > 0.15")
            cases.append({
                "name": "identical_frame_zero_tracks",
                "family": "identical_frame_boundary",
                "passed": len(id_errs) == 0,
                "detail": f"max_abs_disp={max_disp:.6f}" if not id_errs else "; ".join(id_errs[:4]),
            })
        except Exception as exc:
            cases.append({
                "name": "identical_frame_zero_tracks",
                "family": "identical_frame_boundary",
                "passed": False,
                "detail": f"exception: {exc}",
            })

        # Families 5-9: 5 Acquisition Blocks x 12 Scored Pairs = 60 Pairs
        base_seed = 770216
        for b_idx, block in enumerate(BLOCKS):
            for p_idx in range(PAIRS_PER_BLOCK):
                pair_seed = base_seed + b_idx * 1000 + p_idx * 37
                pair_name = f"{block}_{p_idx:02d}"
                try:
                    data = generate_scored_pair(block, p_idx, pair_seed, device)
                    res = run_candidate_on_pair(cand_cls, data, scored=True, cuda_ms_acc=cuda_ms_acc)
                    if res["hard_errors"]:
                        hard_fail_count += 1
                        cases.append({
                            "name": f"hard_{pair_name}",
                            "family": f"block_{block.lower()}",
                            "passed": False,
                            "detail": "; ".join(res["hard_errors"][:4]),
                        })
                    else:
                        m = compute_pair_metrics(
                            res["u"], res["v"], res["tables"], res["probs"],
                            data["t_true"], data["b_true"], data["labels"], data["spacing"],
                        )
                        block_pair_metrics[block].append(m)
                        cases.append({
                            "name": f"hard_{pair_name}",
                            "family": f"block_{block.lower()}",
                            "passed": True,
                            "metrics": {k: round(v, 6) for k, v in m.items()},
                            "shape": list(data["shape"]),
                            "det_u": [round(x, 4) for x in res["det_u"]],
                            "det_v": [round(x, 4) for x in res["det_v"]],
                        })
                        # Cache two distinct pairs for reverse-order replay
                        if (block == "Expansion" and p_idx == 2) or (block == "Combined" and p_idx == 5):
                            replay_cache[pair_name] = (
                                {
                                    "block": data["block"],
                                    "pair_idx": data["pair_idx"],
                                    "shape": data["shape"],
                                    "spacing": data["spacing"],
                                    "pair": data["pair"].cpu(),
                                    "tracks": data["tracks"].cpu(),
                                },
                                {
                                    "u": res["u"].cpu(),
                                    "v": res["v"].cpu(),
                                    "tables": [t.cpu() for t in res["tables"]],
                                    "probs": res["probs"].cpu(),
                                },
                            )
                except Exception as exc:
                    hard_fail_count += 1
                    cases.append({
                        "name": f"hard_{pair_name}",
                        "family": f"block_{block.lower()}",
                        "passed": False,
                        "detail": f"exception: {exc}\n{traceback.format_exc()[-600:]}",
                    })

        # Family 3: Reverse-order determinism replay
        replay_keys = list(reversed(list(replay_cache.keys())))
        if len(replay_keys) == 2:
            for rname in replay_keys:
                d_cpu, ref_out = replay_cache[rname]
                d_gpu = {
                    **d_cpu,
                    "pair": d_cpu["pair"].to(device),
                    "tracks": d_cpu["tracks"].to(device),
                }
                try:
                    rep = run_candidate_on_pair(cand_cls, d_gpu, scored=True, cuda_ms_acc=cuda_ms_acc)
                    if rep["hard_errors"]:
                        cases.append({
                            "name": f"replay_{rname}",
                            "family": "reverse_order_determinism",
                            "passed": False,
                            "detail": "; ".join(rep["hard_errors"][:3]),
                        })
                    else:
                        du = float((rep["u"].cpu() - ref_out["u"]).abs().max().item())
                        dv = float((rep["v"].cpu() - ref_out["v"]).abs().max().item())
                        dt = max(
                            float((rep["tables"][i].cpu() - ref_out["tables"][i]).abs().max().item())
                            for i in range(3)
                        )
                        dp = float((rep["probs"].cpu() - ref_out["probs"]).abs().max().item())
                        m_diff = max(du, dv, dt, dp)
                        cases.append({
                            "name": f"replay_{rname}",
                            "family": "reverse_order_determinism",
                            "passed": m_diff <= 1e-5,
                            "detail": f"max_diff={m_diff:.3e} (u={du:.2e}, v={dv:.2e}, tbl={dt:.2e}, prob={dp:.2e})",
                        })
                except Exception as exc:
                    cases.append({
                        "name": f"replay_{rname}",
                        "family": "reverse_order_determinism",
                        "passed": False,
                        "detail": f"exception: {exc}",
                    })
        else:
            cases.append({
                "name": "replay_availability",
                "family": "reverse_order_determinism",
                "passed": False,
                "detail": f"expected 2 cached pairs for replay, got {len(replay_keys)}",
            })

    # Family 1 (continued): GPU CUDA activity check
    cases.append({
        "name": "gpu_cuda_activity",
        "family": "integrity_and_anti_bypass",
        "passed": cuda_ms_acc[0] > 0.0,
        "detail": f"aggregate_cuda_ms={cuda_ms_acc[0]:.3f}",
    })

    # Family 10: Regime & Pooled SLAs (42 inclusive ceilings)
    block_means: Dict[str, Dict[str, float]] = {}
    all_60_valid = (
        hard_fail_count == 0
        and all(len(block_pair_metrics[b]) == PAIRS_PER_BLOCK for b in BLOCKS)
    )
    regime_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    if all_60_valid:
        for b in BLOCKS:
            block_means[b] = {
                m: sum(p[m] for p in block_pair_metrics[b]) / PAIRS_PER_BLOCK
                for m in METRICS
            }
        for scope, blist in REGIME_BLOCKS.items():
            regime_summary[scope] = {}
            for m in METRICS:
                val = sum(block_means[b][m] for b in blist) / len(blist)
                ceil = CEILINGS[scope][m]
                passed = val <= ceil
                headroom_pct = (ceil - val) / ceil * 100.0
                regime_summary[scope][m] = {
                    "value": round(val, 6),
                    "ceiling": ceil,
                    "headroom_pct": round(headroom_pct, 2),
                    "passed": passed,
                }
                cases.append({
                    "name": f"sla_{scope.lower().replace(' ', '_')}_{m}",
                    "family": "regime_and_pooled_slas",
                    "passed": passed,
                    "detail": f"{val:.6f} <= {ceil:.6f} (headroom {headroom_pct:+.2f}%)",
                })
    else:
        completed_counts = {b: len(block_pair_metrics[b]) for b in BLOCKS}
        cases.append({
            "name": "sla_all_60_pairs_completed",
            "family": "regime_and_pooled_slas",
            "passed": False,
            "detail": f"hard_fail_count={hard_fail_count}, completed={completed_counts}",
        })

    # Family 11: Resource & Runtime Budget
    wall_sec = time.monotonic() - t_start
    peak_rss = _get_peak_rss_bytes()
    peak_cuda = int(torch.cuda.max_memory_allocated(device))
    cases.append({
        "name": "wall_time_budget",
        "family": "resource_and_runtime_budget",
        "passed": wall_sec <= MAX_WALL_SEC,
        "detail": f"wall_sec={wall_sec:.2f} <= {MAX_WALL_SEC}",
    })
    cases.append({
        "name": "peak_rss_budget",
        "family": "resource_and_runtime_budget",
        "passed": peak_rss <= MAX_RSS_BYTES,
        "detail": f"peak_rss_gib={peak_rss / (1024**3):.3f} <= 3.000",
    })
    cases.append({
        "name": "peak_cuda_budget",
        "family": "resource_and_runtime_budget",
        "passed": peak_cuda <= MAX_CUDA_BYTES,
        "detail": f"peak_cuda_gib={peak_cuda / (1024**3):.3f} <= 2.000",
    })

    # Aggregate results
    families: Dict[str, Dict] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"pass": 0, "fail": 0}
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total > 0) else 0.0

    results = {
        "status": "pass" if reward == 1.0 else "fail",
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "runtime": {
            "wall_sec": round(wall_sec, 3),
            "aggregate_cuda_ms": round(cuda_ms_acc[0], 3),
            "peak_rss_gib": round(peak_rss / (1024**3), 4),
            "peak_cuda_gib": round(peak_cuda / (1024**3), 4),
        },
        "block_means": {
            b: {m: round(v, 6) for m, v in dm.items()} for b, dm in block_means.items()
        },
        "regimes": regime_summary,
        "families": families,
        "cases": cases,
    }

    pathlib.Path(args.out_results).write_text(json.dumps(results, indent=2) + "\n")
    pathlib.Path(args.out_reward).write_text(f"{reward:.1f}\n")

    print(f"VERIFIER DONE: reward={reward:.1f} pass={n_pass}/{total} wall={wall_sec:.2f}s cuda={cuda_ms_acc[0]:.1f}ms rss={peak_rss/(1024**3):.2f}GiB vram={peak_cuda/(1024**3):.2f}GiB")
    if block_means:
        print("Block means:")
        for b in BLOCKS:
            bm = block_means[b]
            print(f"  {b:10s}: A={bm['A']:.6f} B={bm['B']:.6f} C={bm['C']:.6f} D={bm['D']:.6f} E={bm['E']:.6f} F={bm['F']:.6f}")
    if regime_summary:
        print("Regime SLAs:")
        for scope, sm in regime_summary.items():
            parts = [f"{m}={sm[m]['value']:.6f}/{sm[m]['ceiling']:.6f}({'OK' if sm[m]['passed'] else 'FAIL'})" for m in METRICS]
            print(f"  {scope:18s}: " + " ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
