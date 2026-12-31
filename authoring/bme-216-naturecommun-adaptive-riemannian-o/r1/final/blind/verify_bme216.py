#!/usr/bin/env python3
"""Independent blind verifier for 3D two-channel microscopy diffeomorphic registration."""
import hashlib
import ast
import json
import math
import os
import resource
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


START = time.perf_counter()

import torch
from torch.nn import functional as F

# Expected digests of untouched fixed portions from environment/
EXPECTED_SENSOR_SHA256 = "d0e8a8103a7934a1cb3cd9e29e17dbacde4eea8e3aa474d52bbbd51d311ac139"
EXPECTED_REG_PREFIX_LEN = 3521
EXPECTED_REG_PREFIX_SHA256 = "c71bce64043c1314b42767a417da7d883d500dedc253e0c7b29b99ad68017737"
EDITABLE_MARKER = b"    # Editable extension"

# Fixed contract schedule and limits
SCHEDULE = (
    (4, 14, 3),
    (2, 16, 5),
    (1, 22, 5),
)
SMOOTH_DR = 0.0006

POOLED_LIMITS = dict(zip("ABCDEF", [0.02621, 0.05335, 0.02107, 0.03758, 0.001594, 0.01584]))
REGIME_LIMITS = [dict(zip("ABCDEF", row)) for row in (
    [0.02557, 0.04622, 0.02133, 0.03624, 0.00142, 0.01416],
    [0.02823, 0.0662, 0.02153, 0.0411, 0.001905, 0.01899],
    [0.03129, 0.06498, 0.02439, 0.04323, 0.001639, 0.01715],
    [0.02354, 0.04703, 0.01942, 0.03482, 0.001607, 0.01543],
    [0.02447, 0.05003, 0.01986, 0.0355, 0.001641, 0.01527],
)]

# Exposure regimes overlap. Each has a separate ceiling for each measurement.
EXPOSURES = {
    "Low slip": (1, 2, 4),
    "High slip": (3, 5),
    "Strong attenuation": (2, 5),
    "Mild attenuation": (1, 3, 4),
    "High precision": (1, 2, 3),
}


def exposure_scores(blocks):
    ordered = [blocks[spec.name] for spec in REGIME_SPECS]
    return {name: {k: sum(ordered[i-1][k] for i in indices)/len(indices)
                   for k in POOLED_LIMITS} for name, indices in EXPOSURES.items()}


FACE_LIMIT = 0.00001
STEP_LIMIT = 0.65001
VOL_MIN = 0.05
VOL_MAX = 6.0
WALL_BUDGET_SEC = 480.0
GPU_MEM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
RSS_MEM_LIMIT_BYTES = 3 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    shapes: Tuple[Tuple[int, int, int], ...]
    lat_range: Tuple[float, float]
    ax_range: Tuple[float, float]
    swell_amp: float
    curl_amp: float
    fourier_amp: float
    axial_amp: float
    midfreq_amp: float
    gain_contrast: float
    bg_amp: float
    ch_asym: float
    noise_fixed: float
    noise_moving: float
    blur_fixed: Tuple[float, float]
    blur_moving: Tuple[float, float]
    base_std: float = 0.13
    gamma_moving: float = 1.0
    e_true_cap: float = 0.0020


REGIME_SPECS: Tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_strong_local_expansion",
        description="Large localized hydrogel expansion pockets and compensatory compression ridges.",
        shapes=((33, 41, 41), (37, 45, 41), (33, 45, 45), (37, 41, 45)),
        lat_range=(0.15, 0.18), ax_range=(0.30, 0.40),
        swell_amp=2.65, curl_amp=0.78, fourier_amp=0.95, axial_amp=0.58, midfreq_amp=0.14,
        gain_contrast=0.85, bg_amp=0.04, ch_asym=0.25,
        noise_fixed=0.008, noise_moving=0.011,
        blur_fixed=(0.30, 0.22), blur_moving=(0.34, 0.26),
        e_true_cap=0.0022,
    ),
    RegimeSpec(
        name="R02_channel_asymmetry_dropout",
        description="Complementary regional bleaching and mismatched inter-channel staining gains across frames.",
        shapes=((33, 41, 41), (29, 45, 41), (37, 41, 45), (33, 45, 45)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.42),
        swell_amp=1.50, curl_amp=0.85, fourier_amp=0.88, axial_amp=0.52, midfreq_amp=0.12,
        gain_contrast=1.20, bg_amp=0.05, ch_asym=0.75,
        noise_fixed=0.0055, noise_moving=0.0075,
        blur_fixed=(0.28, 0.20), blur_moving=(0.32, 0.24),
        base_std=0.11,
        e_true_cap=0.0022,
    ),
    RegimeSpec(
        name="R03_extreme_axial_anisotropy",
        description="Extreme axial-to-lateral pitch ratio (~3.3x) with prominent z-axis tissue bowing.",
        shapes=((25, 45, 45), (29, 49, 45), (25, 49, 49), (29, 45, 49)),
        lat_range=(0.14, 0.15), ax_range=(0.45, 0.48),
        swell_amp=1.50, curl_amp=0.82, fourier_amp=0.90, axial_amp=1.60, midfreq_amp=0.14,
        gain_contrast=0.85, bg_amp=0.04, ch_asym=0.25,
        noise_fixed=0.008, noise_moving=0.011,
        blur_fixed=(0.30, 0.20), blur_moving=(0.34, 0.24),
        e_true_cap=0.0022,
    ),
    RegimeSpec(
        name="R04_interframe_psf_mismatch",
        description="Asymmetric optical PSF blur and axial spherical aberration between fixed and moving scans.",
        shapes=((33, 41, 41), (37, 41, 45), (33, 45, 41), (37, 45, 45)),
        lat_range=(0.15, 0.19), ax_range=(0.30, 0.42),
        swell_amp=1.50, curl_amp=0.82, fourier_amp=0.90, axial_amp=0.55, midfreq_amp=0.13,
        gain_contrast=0.85, bg_amp=0.05, ch_asym=0.25,
        noise_fixed=0.008, noise_moving=0.011,
        blur_fixed=(0.24, 0.16), blur_moving=(0.56, 0.46),
        e_true_cap=0.0022,
    ),
    RegimeSpec(
        name="R05_combined_adversarial_stress",
        description="Simultaneous strong swelling, shear, axial anisotropy, uneven staining, noise and gamma shift.",
        shapes=((29, 45, 45), (33, 49, 45), (33, 45, 49), (37, 49, 49)),
        lat_range=(0.14, 0.165), ax_range=(0.40, 0.47),
        swell_amp=1.45, curl_amp=0.90, fourier_amp=0.78, axial_amp=0.90, midfreq_amp=0.13,
        gain_contrast=1.50, bg_amp=0.05, ch_asym=0.54,
        noise_fixed=0.0075, noise_moving=0.010,
        blur_fixed=(0.26, 0.18), blur_moving=(0.40, 0.32),
        base_std=0.11,
        gamma_moving=1.15,
        e_true_cap=0.0022,
    ),
)

# Clean reference implementation of the fixed LNCC objective for anti-tampering verification
class _RefBox(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return F.avg_pool3d(x, k, 1, k // 2)

    @staticmethod
    def backward(ctx, dy):
        return F.avg_pool3d(dy, ctx.k, 1, ctx.k // 2), None


class _RefScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


def _ref_lncc_forward(pred: torch.Tensor, target: torch.Tensor, kernel_size: int, smooth_dr: float) -> torch.Tensor:
    p, t, pp, tt, pt = _RefBox.apply(
        torch.cat((pred, target, pred.square(), target.square(), pred * target), 1),
        kernel_size,
    ).chunk(5, 1)
    vp = (pp - p.square()).clamp_min(0)
    vt = (tt - t.square()).clamp_min(0)
    loss = 1 - ((pt - p * t) / ((vp + smooth_dr) * (vt + smooth_dr)).sqrt()).mean()
    return _RefScaleGrad.apply(loss, pred.numel() / (kernel_size ** 3)) - 1.0


def _ref_lattice(u: torch.Tensor) -> torch.Tensor:
    d, h, w = u.shape[:3]
    return F.affine_grid(
        torch.eye(3, 4, device=u.device)[None],
        (1, 1, d, h, w),
        align_corners=True,
    )[0]


def _ref_pyramid(pair: torch.Tensor, scale: int) -> torch.Tensor:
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
        pad[4 - 2 * i:6 - 2 * i] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[:, 0, ::scale, ::scale, ::scale].unflatten(0, pair.shape[:2])


def _sep_gauss_blur_5d(x: torch.Tensor, sigma_xy: float, sigma_z: float) -> torch.Tensor:
    sigmas = (sigma_z, sigma_xy, sigma_xy)
    out = x
    for axis, sig in enumerate(sigmas):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (k / sig) ** 2)
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[4 - 2 * axis:6 - 2 * axis] = [r, r]
        c = out.shape[1]
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape).expand(c, 1, -1, -1, -1), groups=c)
    return out


def _eval_velocity_field(x_phys: torch.Tensor, box_phys: torch.Tensor, vparams: Dict[str, torch.Tensor]) -> torch.Tensor:
    u = x_phys / box_phys
    uc = u.clamp(0.0, 1.0)
    win = (torch.sin(math.pi * uc[..., 0]) * torch.sin(math.pi * uc[..., 1]) * torch.sin(math.pi * uc[..., 2])).unsqueeze(-1)
    vel = torch.zeros_like(x_phys)

    for k in range(vparams["sw_centers"].shape[0]):
        diff = x_phys - vparams["sw_centers"][k]
        r2 = (diff * diff).sum(dim=-1, keepdim=True)
        vel = vel + vparams["sw_amps"][k] * diff * torch.exp(-0.5 * r2 / (vparams["sw_radii"][k] ** 2))

    for k in range(vparams["cu_centers"].shape[0]):
        diff = x_phys - vparams["cu_centers"][k]
        r2 = (diff * diff).sum(dim=-1, keepdim=True)
        omega = vparams["cu_omega"][k].expand_as(diff)
        vel = vel + torch.cross(omega, diff, dim=-1) * torch.exp(-0.5 * r2 / (vparams["cu_radii"][k] ** 2))

    vel = vel + torch.matmul(torch.sin(torch.matmul(u, vparams["lo_k"].t()) + vparams["lo_phase"]), vparams["lo_amp"])
    vel = vel + torch.matmul(torch.sin(torch.matmul(u, vparams["mid_k"].t()) + vparams["mid_phase"]), vparams["mid_amp"])
    vel[..., 2] = vel[..., 2] + torch.matmul(torch.sin(torch.matmul(u, vparams["ax_k"].t()) + vparams["ax_phase"]), vparams["ax_amp"])
    return vel * win


def _rk4_flow(X0: torch.Tensor, box_phys: torch.Tensor, vparams: Dict[str, torch.Tensor], scale_factor: float, n_steps: int) -> torch.Tensor:
    X = X0.clone()
    dt = scale_factor / n_steps
    for _ in range(n_steps):
        k1 = _eval_velocity_field(X, box_phys, vparams)
        k2 = _eval_velocity_field(X + 0.5 * dt * k1, box_phys, vparams)
        k3 = _eval_velocity_field(X + 0.5 * dt * k2, box_phys, vparams)
        k4 = _eval_velocity_field(X + dt * k3, box_phys, vparams)
        X = X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return X


def cell_volume_ratios_minmax(w: torch.Tensor) -> Tuple[float, float]:
    w64 = w.to(torch.float64)
    D, H, W = w64.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=w64.device)
    yy = torch.arange(H, dtype=torch.float64, device=w64.device)
    xx = torch.arange(W, dtype=torch.float64, device=w64.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    Phi = torch.stack([gx, gy, gz], dim=-1) + w64

    ex = Phi[:, :, 1:, :] - Phi[:, :, :-1, :]
    ey = Phi[:, 1:, :, :] - Phi[:, :-1, :, :]
    ez = Phi[1:, :, :, :] - Phi[:-1, :, :, :]

    min_det = float("inf")
    max_det = float("-inf")
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                dx = ex[cz:D - 1 + cz, cy:H - 1 + cy, :, :]
                dy = ey[cz:D - 1 + cz, :, cx:W - 1 + cx, :]
                dz = ez[:, cy:H - 1 + cy, cx:W - 1 + cx, :]
                det = (dx * torch.cross(dy, dz, dim=-1)).sum(dim=-1)
                mn = float(det.min().item())
                mx = float(det.max().item())
                if mn < min_det:
                    min_det = mn
                if mx > max_det:
                    max_det = mx
    return min_det, max_det


def trilinear_sample_f64(b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    D, H, W = b.shape[:3]
    qx = q[..., 0].clamp(0.0, float(W - 1))
    qy = q[..., 1].clamp(0.0, float(H - 1))
    qz = q[..., 2].clamp(0.0, float(D - 1))

    x0 = torch.floor(qx).long().clamp(0, W - 2)
    y0 = torch.floor(qy).long().clamp(0, H - 2)
    z0 = torch.floor(qz).long().clamp(0, D - 2)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
    fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
    fz = (qz - z0.to(torch.float64)).unsqueeze(-1)

    c00 = b[z0, y0, x0] * (1.0 - fx) + b[z0, y0, x1] * fx
    c01 = b[z0, y1, x0] * (1.0 - fx) + b[z0, y1, x1] * fx
    c10 = b[z1, y0, x0] * (1.0 - fx) + b[z1, y0, x1] * fx
    c11 = b[z1, y1, x0] * (1.0 - fx) + b[z1, y1, x1] * fx
    return (c00 * (1.0 - fy) + c01 * fy) * (1.0 - fz) + (c10 * (1.0 - fy) + c11 * fy) * fz


def physical_jacobian_f64(w: torch.Tensor, spacing: Tuple[float, float, float]) -> torch.Tensor:
    w64 = w.to(torch.float64)
    sx, sy, sz = (float(s) for s in spacing)
    S = torch.tensor([sx, sy, sz], dtype=torch.float64, device=w64.device)

    dw_dx = torch.empty_like(w64)
    dw_dx[:, :, 1:-1, :] = (w64[:, :, 2:, :] - w64[:, :, :-2, :]) * 0.5
    dw_dx[:, :, 0, :] = w64[:, :, 1, :] - w64[:, :, 0, :]
    dw_dx[:, :, -1, :] = w64[:, :, -1, :] - w64[:, :, -2, :]

    dw_dy = torch.empty_like(w64)
    dw_dy[:, 1:-1, :, :] = (w64[:, 2:, :, :] - w64[:, :-2, :, :]) * 0.5
    dw_dy[:, 0, :, :] = w64[:, 1, :, :] - w64[:, 0, :, :]
    dw_dy[:, -1, :, :] = w64[:, -1, :, :] - w64[:, -2, :, :]

    dw_dz = torch.empty_like(w64)
    dw_dz[1:-1, :, :, :] = (w64[2:, :, :, :] - w64[:-2, :, :, :]) * 0.5
    dw_dz[0, :, :, :] = w64[1, :, :, :] - w64[0, :, :, :]
    dw_dz[-1, :, :, :] = w64[-1, :, :, :] - w64[-2, :, :, :]

    e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=w64.device)
    e1 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=w64.device)
    e2 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=w64.device)

    return torch.stack([e0 + (dw_dx * S) / sx, e1 + (dw_dy * S) / sy, e2 + (dw_dz * S) / sz], dim=-1)


def compute_metrics(
    u_f32: torch.Tensor,
    v_f32: torch.Tensor,
    t_true_f64: torch.Tensor,
    fitted, offsets,
    spacing: Tuple[float, float, float],
) -> Dict[str, float]:
    u = u_f32.to(torch.float64)
    v = v_f32.to(torch.float64)
    t = t_true_f64.to(torch.float64)
    D, H, W = u.shape[:3]
    S = torch.tensor(spacing, dtype=torch.float64, device=u.device)

    Ju = physical_jacobian_f64(u, spacing)
    Jt = physical_jacobian_f64(t, spacing)

    mz, my, mx = D // 8, H // 8, W // 8
    sl = (slice(mz, D - mz), slice(my, H - my), slice(mx, W - mx))

    err = torch.linalg.vector_norm((u[sl] - t[sl]) * S, dim=-1).reshape(-1)
    A = float(err.mean().item())
    def raw(w, drift):
        z = torch.arange(D, device=w.device)[:,None,None] + w[...,2]
        z = z[sl].clamp(0, D-1)
        i = z.long().clamp_max(D-2)
        xy = torch.lerp(drift[:,i], drift[:,i+1], (z-i)[None,...,None])
        return w[sl][None] + F.pad(xy, (0,1))
    delta = (raw(u, fitted[-1].double()) - raw(t, offsets.double())) * S
    err_sorted, _ = torch.sort(delta.norm(dim=-1).flatten())
    F_val = float(((fitted.double()-offsets.double())*S[:2]).norm(dim=-1).mean())
    N = err_sorted.numel()
    pos = 0.95 * (N - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, N - 1)
    frac = pos - lo
    B = float((err_sorted[lo] * (1.0 - frac) + err_sorted[hi] * frac).item())

    det_u = torch.linalg.det(Ju[sl]).clamp_min(1e-10)
    det_t = torch.linalg.det(Jt[sl]).clamp_min(1e-10)
    C = float(torch.abs(torch.log(det_u) - torch.log(det_t)).mean().item())

    I3 = torch.eye(3, dtype=torch.float64, device=u.device)
    Eu = 0.5 * (Ju[sl].transpose(-1, -2) @ Ju[sl] - I3)
    Et = 0.5 * (Jt[sl].transpose(-1, -2) @ Jt[sl] - I3)
    D_val = float(torch.linalg.matrix_norm(Eu - Et, ord="fro", dim=(-2, -1)).mean().item())

    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)

    r_uv = (u + trilinear_sample_f64(v, P + u)) * S
    r_vu = (v + trilinear_sample_f64(u, P + v)) * S
    ms_uv = float((r_uv * r_uv).sum(dim=-1).mean().item())
    ms_vu = float((r_vu * r_vu).sum(dim=-1).mean().item())
    E_val = math.sqrt(0.5 * (ms_uv + ms_vu))

    return {"A": A, "B": B, "C": C, "D": D_val, "E": E_val, "F": F_val}


def generate_diffeomorphism(
    shape: Tuple[int, int, int],
    spacing: Tuple[float, float, float],
    spec: RegimeSpec,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    D, H, W = shape
    S = torch.tensor(spacing, dtype=torch.float64, device=device)
    box_phys = torch.tensor([(W - 1) * spacing[0], (H - 1) * spacing[1], (D - 1) * spacing[2]],
                            dtype=torch.float64, device=device)
    box_min = float(box_phys.min().item())

    def r_uniform(sh, lo, hi):
        return lo + (hi - lo) * torch.rand(sh, generator=gen, dtype=torch.float64).to(device)

    def r_normal(sh):
        return torch.randn(sh, generator=gen, dtype=torch.float64).to(device)

    n_sw = 3
    sw_centers = r_uniform((n_sw, 3), 0.25, 0.75) * box_phys
    sw_signs = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=device)
    sw_radii = r_uniform((n_sw,), 0.30, 0.44) * box_min
    sw_amps = sw_signs * r_uniform((n_sw,), 0.7, 1.0) * (spec.swell_amp / sw_radii)

    n_cu = 2
    cu_centers = r_uniform((n_cu, 3), 0.28, 0.72) * box_phys
    cu_radii = r_uniform((n_cu,), 0.32, 0.46) * box_min
    cu_dir = r_normal((n_cu, 3))
    cu_dir = cu_dir / cu_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cu_omega = cu_dir * (r_uniform((n_cu, 1), 0.7, 1.0) * spec.curl_amp / cu_radii.unsqueeze(-1))

    n_lo = 5
    lo_k = r_uniform((n_lo, 3), -1.15 * math.pi, 1.15 * math.pi)
    lo_phase = r_uniform((n_lo,), 0.0, 2.0 * math.pi)
    lo_amp = r_normal((n_lo, 3)) * (spec.fourier_amp / math.sqrt(n_lo * 3.0))

    n_mid = 5
    mid_k = r_uniform((n_mid, 3), 1.3 * math.pi, 2.0 * math.pi) * torch.sign(r_normal((n_mid, 3)))
    mid_phase = r_uniform((n_mid,), 0.0, 2.0 * math.pi)
    mid_amp = r_normal((n_mid, 3)) * (spec.midfreq_amp / math.sqrt(n_mid * 3.0))

    n_ax = 3
    ax_k = r_uniform((n_ax, 3), -1.15 * math.pi, 1.15 * math.pi)
    ax_phase = r_uniform((n_ax,), 0.0, 2.0 * math.pi)
    ax_amp = r_normal((n_ax,)) * (spec.axial_amp / math.sqrt(n_ax))

    vparams64 = {
        "sw_centers": sw_centers, "sw_amps": sw_amps, "sw_radii": sw_radii,
        "cu_centers": cu_centers, "cu_omega": cu_omega, "cu_radii": cu_radii,
        "lo_k": lo_k, "lo_phase": lo_phase, "lo_amp": lo_amp,
        "mid_k": mid_k, "mid_phase": mid_phase, "mid_amp": mid_amp,
        "ax_k": ax_k, "ax_phase": ax_phase, "ax_amp": ax_amp,
    }
    vparams32 = {k: v.float() for k, v in vparams64.items()}

    zz = torch.arange(D, dtype=torch.float64, device=device)
    yy = torch.arange(H, dtype=torch.float64, device=device)
    xx = torch.arange(W, dtype=torch.float64, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P_idx = torch.stack([gx, gy, gz], dim=-1)
    X0 = P_idx * S
    X0_32 = X0.float()
    box32 = box_phys.float()
    S32 = S.float()

    # Fast float32 scale search, followed by exact float64 RK4 integration
    scale_factor = 1.0
    for _ in range(10):
        Xf = _rk4_flow(X0_32, box32, vparams32, scale_factor, n_steps=8)
        Xi = _rk4_flow(X0_32, box32, vparams32, -scale_factor, n_steps=8)
        t_tmp = ((Xf - X0_32) / S32).double()
        v_tmp = ((Xi - X0_32) / S32).double()
        for arr in (t_tmp, v_tmp):
            arr[0] = 0.0; arr[-1] = 0.0
            arr[:, 0] = 0.0; arr[:, -1] = 0.0
            arr[:, :, 0] = 0.0; arr[:, :, -1] = 0.0
        min_d, max_d = cell_volume_ratios_minmax(t_tmp)
        r_uv = (t_tmp + trilinear_sample_f64(v_tmp, P_idx + t_tmp)) * S
        r_vu = (v_tmp + trilinear_sample_f64(t_tmp, P_idx + v_tmp)) * S
        e_floor = math.sqrt(0.5 * (
            float((r_uv * r_uv).sum(-1).mean().item()) +
            float((r_vu * r_vu).sum(-1).mean().item())
        ))
        if min_d >= 0.34 and max_d <= 2.9 and e_floor <= spec.e_true_cap:
            break
        scale_factor *= 0.84

    X_fwd = _rk4_flow(X0, box_phys, vparams64, scale_factor, n_steps=12)
    t_vox = (X_fwd - X0) / S
    t_vox[0] = 0.0; t_vox[-1] = 0.0
    t_vox[:, 0] = 0.0; t_vox[:, -1] = 0.0
    t_vox[:, :, 0] = 0.0; t_vox[:, :, -1] = 0.0
    return t_vox


def _eval_tissue_channels(x_phys: torch.Tensor, tparams: Dict[str, torch.Tensor]) -> torch.Tensor:
    flat = x_phys.reshape(-1, 3)
    N = flat.shape[0]
    D, H, W = x_phys.shape[:3]

    ch0 = torch.zeros(N, dtype=torch.float32, device=x_phys.device)
    ch1 = torch.zeros(N, dtype=torch.float32, device=x_phys.device)

    chunk = 65536
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        pts = flat[start:end]
        s = torch.cos(torch.matmul(pts, tparams["k_waves"].t()) + tparams["ph_waves"])
        ch0[start:end] = torch.matmul(s, tparams["w0"])
        ch1[start:end] = torch.matmul(s, tparams["w1"])

        ridges = torch.exp(-6.0 * torch.sin(torch.matmul(pts, tparams["ridge_k"].t()) + tparams["ridge_ph"]).square())
        ch0[start:end] = ch0[start:end] + torch.matmul(ridges, tparams["ridge_w"])

        diff = pts[:, None, :] - tparams["puncta_c"][None, :, :]
        dist2 = (diff.square() * tparams["puncta_inv_r2"][None, :, :]).sum(dim=-1)
        blobs = torch.exp(-0.5 * dist2)
        ch1[start:end] = ch1[start:end] + torch.matmul(blobs, tparams["puncta_a1"])
        ch0[start:end] = ch0[start:end] + torch.matmul(blobs, tparams["puncta_a0"])

    c0 = F.softplus(1.15 * ch0 + 0.35).view(D, H, W)
    c1 = F.softplus(1.15 * ch1 + 0.35).view(D, H, W)
    return torch.stack([c0, c1], dim=0)


def acquisition(t, regime, gen):
    """Stage wander, filter-dependent runout and unreliable bead associations."""
    d, h, w = t.shape[:3]
    dev = t.device

    def rand(*size):
        return torch.rand(size, generator=gen).to(dev)

    def noise(*size):
        return torch.randn(size, generator=gen).to(dev)

    z = torch.linspace(0, 1, d, device=dev)[None, :, None]
    common = (0.55 * noise(1, 1, 2) + 0.55 * (2*z-1) * noise(1, 1, 2)
              + .47 * torch.sin(2*math.pi*(z*(.7+rand(1,1,2)) + rand(1,1,2))))
    color = .46 * noise(2, 1, 2) + .39 * torch.cos(2*math.pi*(z*(1+rand(2,1,2))+rand(2,1,2)))
    change = (z > .25 + .5*rand(2, 1, 1)).float() - .5
    slip = change * (.5+rand(2, 1, 2)) * noise(2, 1, 2).sign()
    # Vary severity, chromaticity and abrupt scan interruptions.
    offsets = (common + color * (1.65 if regime == 1 else 1)
               + slip * (1 if regime in (2, 4) else .20) + .035*noise(2,d,2))
    offsets = 3 * torch.tanh(offsets / 3)
    n = d * 16
    p = rand(2, n, 3) * t.new_tensor((w-1, h-1, d-1)).float()
    q = p + trilinear_sample_f64(t, p.double()).float()
    zq = q[..., 2].clamp(0, d-1)
    k = zq.long().clamp_max(d-2)
    c = torch.arange(2, device=dev)[:, None]
    q[..., :2] += torch.lerp(offsets[c, k], offsets[c, k+1], (zq-k)[..., None])
    # Heteroscedastic localization and false links, including correlated ghosts.
    dim = (p[..., 2:] / (d-1) - rand(2, 1, 1)).abs() < .13
    sigma = (.16 if regime in (3, 4) else .135) * (1 + .65*dim)
    q += sigma * noise(2,n,3) * q.new_tensor([1.,1.,.8])
    bad = rand(2,n,1) < (.19 + (.32 if regime in (1,4) else .16)*dim)
    ghost = noise(2,1,3) * q.new_tensor([1.6, 1.6, .6])
    q += bad * torch.where(rand(2,n,1) < .42, ghost + .3*noise(2,n,3), 2.*noise(2,n,3))
    return offsets, torch.cat([p, q], -1).contiguous()


def generate_pair(
    spec: RegimeSpec,
    pair_idx: int,
    seed: int,
    regime: int,
    device: torch.device,
):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    shape = spec.shapes[pair_idx % 4]
    D, H, W = shape

    def ru(lo, hi):
        return float(lo + (hi - lo) * torch.rand((), generator=gen).item())

    sx = round(ru(*spec.lat_range), 4)
    sy = round(ru(*spec.lat_range), 4)
    sz = round(ru(*spec.ax_range), 4)
    spacing = (sx, sy, sz)

    S = torch.tensor(spacing, dtype=torch.float64, device=device)
    box_phys = torch.tensor([(W - 1) * sx, (H - 1) * sy, (D - 1) * sz], dtype=torch.float64, device=device)

    t_true = generate_diffeomorphism(shape, spacing, spec, gen, device)

    f_max_xy = 0.62 * math.pi / max(sx, sy)
    f_max_z = 0.62 * math.pi / sz

    def sample_band(m: int, lo_frac: float, hi_frac: float, amp: float):
        dirs = torch.randn((m, 3), generator=gen, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rad = lo_frac + (hi_frac - lo_frac) * torch.rand((m, 1), generator=gen, dtype=torch.float32)
        fmax = torch.tensor([[f_max_xy, f_max_xy, f_max_z]], dtype=torch.float32)
        kw = dirs * rad * fmax
        ph = 2.0 * math.pi * torch.rand((m,), generator=gen, dtype=torch.float32)
        shared = torch.randn((m,), generator=gen, dtype=torch.float32)
        w0 = (0.55 * shared + 0.83 * torch.randn((m,), generator=gen, dtype=torch.float32)) * (amp / math.sqrt(m))
        w1 = (0.55 * shared + 0.83 * torch.randn((m,), generator=gen, dtype=torch.float32)) * (amp / math.sqrt(m))
        return kw, ph, w0, w1

    k1, p1, w0_1, w1_1 = sample_band(24, 0.14, 0.32, 0.55)
    k2, p2, w0_2, w1_2 = sample_band(36, 0.32, 0.62, 0.65)
    k3, p3, w0_3, w1_3 = sample_band(40, 0.62, 1.00, 0.55)

    n_r = 10
    r_dirs = torch.randn((n_r, 3), generator=gen, dtype=torch.float32)
    r_dirs = r_dirs / r_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    r_freq = (0.18 + 0.32 * torch.rand((n_r, 1), generator=gen, dtype=torch.float32)) * torch.tensor(
        [[f_max_xy, f_max_xy, f_max_z]], dtype=torch.float32
    )

    n_p = 72
    box_f = box_phys.float().cpu()
    r_lat = 0.28 + 0.38 * torch.rand((n_p, 1), generator=gen, dtype=torch.float32)
    r_ax = 0.42 + 0.48 * torch.rand((n_p, 1), generator=gen, dtype=torch.float32)
    puncta_a1 = (0.35 + 0.55 * torch.rand((n_p,), generator=gen, dtype=torch.float32)).to(device)
    puncta_a0 = puncta_a1 * (0.15 + 0.25 * torch.rand((n_p,), generator=gen, dtype=torch.float32)).to(device)

    tparams = {
        "k_waves": torch.cat([k1, k2, k3], dim=0).to(device),
        "ph_waves": torch.cat([p1, p2, p3], dim=0).to(device),
        "w0": torch.cat([w0_1, w0_2, w0_3], dim=0).to(device),
        "w1": torch.cat([w1_1, w1_2, w1_3], dim=0).to(device),
        "ridge_k": (r_dirs * r_freq).to(device),
        "ridge_ph": (2.0 * math.pi * torch.rand((n_r,), generator=gen, dtype=torch.float32)).to(device),
        "ridge_w": (0.18 + 0.14 * torch.rand((n_r,), generator=gen, dtype=torch.float32)).to(device),
        "puncta_c": ((-0.05 + 1.10 * torch.rand((n_p, 3), generator=gen, dtype=torch.float32)) * box_f).to(device),
        "puncta_inv_r2": (1.0 / torch.cat([r_lat, r_lat, r_ax], dim=-1).square()).to(device),
        "puncta_a1": puncta_a1,
        "puncta_a0": puncta_a0,
    }

    zz = torch.arange(D, dtype=torch.float64, device=device)
    yy = torch.arange(H, dtype=torch.float64, device=device)
    xx = torch.arange(W, dtype=torch.float64, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P_idx = torch.stack([gx, gy, gz], dim=-1)

    offsets, tracks = acquisition(t_true, regime, gen)
    I_mov = torch.stack([
        _eval_tissue_channels(((P_idx - F.pad(offsets[c], (0,1))[:,None,None]) * S).float(), tparams)[c]
        for c in range(2)
    ])
    I_fix = _eval_tissue_channels(((P_idx + t_true) * S).float(), tparams)

    for c in range(2):
        scale_c = float(I_mov[c].std().item()) + 1e-6
        I_mov[c] = I_mov[c] * (spec.base_std / scale_c)
        I_fix[c] = I_fix[c] * (spec.base_std / scale_c)

    I_fix = _sep_gauss_blur_5d(I_fix[None], spec.blur_fixed[0], spec.blur_fixed[1])[0]
    I_mov = _sep_gauss_blur_5d(I_mov[None], spec.blur_moving[0], spec.blur_moving[1])[0]

    u_norm = torch.stack([
        (gx / (W - 1)).float(),
        (gy / (H - 1)).float(),
        (gz / (D - 1)).float(),
    ], dim=-1)

    def make_shading(contrast: float) -> torch.Tensor:
        out = []
        for _c in range(2):
            slope = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device)
            slope = slope / slope.norm().clamp_min(1e-6)
            quad = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device) * 0.4
            lin = ((u_norm - 0.5) * slope).sum(-1)
            qterm = (((u_norm - 0.5) ** 2 - 0.083) * quad).sum(-1)
            out.append(torch.exp(contrast * (lin + qterm)))
        return torch.stack(out, dim=0)

    g_fix = make_shading(spec.gain_contrast)
    g_mov = make_shading(spec.gain_contrast)

    if spec.ch_asym > 0.0:
        axis_dir = torch.randn((3,), generator=gen).to(device)
        axis_dir = axis_dir / axis_dir.norm().clamp_min(1e-6)
        proj = ((u_norm - 0.5) * axis_dir).sum(-1)
        w_a = torch.sigmoid(4.5 * proj)
        g_mov[0] = g_mov[0] * (1.0 - spec.ch_asym * 0.85 * w_a)
        g_mov[1] = g_mov[1] * (1.0 - spec.ch_asym * 0.85 * (1.0 - w_a))
        g_fix[0] = g_fix[0] * (1.0 - spec.ch_asym * 0.35 * w_a)
        g_fix[1] = g_fix[1] * (1.0 - spec.ch_asym * 0.35 * (1.0 - w_a))

    def make_bg(amp: float) -> torch.Tensor:
        out = []
        for _c in range(2):
            slope = (2.0 * torch.rand((3,), generator=gen) - 1.0).to(device)
            base = 0.2 + 0.8 * torch.rand((), generator=gen).item()
            out.append((amp * (base + 0.5 * ((u_norm - 0.5) * slope).sum(-1))).clamp_min(0.0))
        return torch.stack(out, dim=0)

    b_fix = make_bg(spec.bg_amp)
    b_mov = make_bg(spec.bg_amp)

    if abs(spec.gamma_moving - 1.0) > 1e-4:
        I_mov = I_mov.clamp_min(1e-5).pow(spec.gamma_moving)

    I_fix = I_fix * g_fix + b_fix
    I_mov = I_mov * g_mov + b_mov

    n_fix = torch.randn(I_fix.shape, generator=gen, dtype=torch.float32).to(device)
    n_mov = torch.randn(I_mov.shape, generator=gen, dtype=torch.float32).to(device)
    I_fix = I_fix + spec.noise_fixed * (0.5 + 0.8 * I_fix.clamp_min(0.0).sqrt()) * n_fix
    I_mov = I_mov + spec.noise_moving * (0.5 + 0.8 * I_mov.clamp_min(0.0).sqrt()) * n_mov

    return torch.stack([I_fix, I_mov], dim=0).contiguous(), t_true, spacing, tracks, offsets


def _max_face_abs_f32(w: torch.Tensor) -> float:
    vals = [
        w[0, :, :, :].abs().max(),
        w[-1, :, :, :].abs().max(),
        w[:, 0, :, :].abs().max(),
        w[:, -1, :, :].abs().max(),
        w[:, :, 0, :].abs().max(),
        w[:, :, -1, :].abs().max(),
    ]
    return float(torch.stack(vals).max().item())


def _validate_tensor_contract(out: Any, expected_shape: Tuple[int, ...], label: str) -> List[str]:
    errs: List[str] = []
    if type(out) is not torch.Tensor:
        errs.append(f"{label}: expected plain torch.Tensor, got {type(out)}")
        return errs
    if not out.is_cuda or out.device.index != 0:
        errs.append(f"{label}: expected cuda:0, got {out.device}")
    if out.dtype != torch.float32:
        errs.append(f"{label}: expected float32, got {out.dtype}")
    if tuple(out.shape) != tuple(expected_shape):
        errs.append(f"{label}: expected shape {expected_shape}, got {tuple(out.shape)}")
        return errs
    if not bool(torch.isfinite(out).all().item()):
        errs.append(f"{label}: non-finite entries detected")
        return errs
    face_max = _max_face_abs_f32(out)
    if face_max > FACE_LIMIT:
        errs.append(f"{label}: outer face abs max {face_max:.7f} > {FACE_LIMIT}")
    return errs


def run_single_pair(
    engine_cls,
    observe_fn,
    pair: torch.Tensor,
    spacing: Tuple[float, float, float],
    device: torch.device,
    tracks, check_readonly: bool = True,
):
    """Run one full multi-scale registration pair and return (u, v, hard_errors, gpu_ms, fit)."""
    errors: List[str] = []
    engine = engine_cls(kernel_size=[3, 5, 5], smooth_dr=SMOOTH_DR)
    engine.set_scales([4, 2, 1])
    engine.set_iterations([14, 16, 22])

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    gpu_ms = 0.0

    u = None
    fits = []
    from sensor import rectify_scan
    for scale, count, _ksize in SCHEDULE:
        engine.set_current_scale_and_iterations(scale, count)
        Ds, Hs, Ws = [1+(n-1)//scale for n in pair.shape[2:]]
        sp_s = (spacing[0] * scale, spacing[1] * scale, spacing[2] * scale)
        if u is None:
            u = torch.zeros((Ds, Hs, Ws, 3), dtype=torch.float32, device=device)
        else:
            u = (
                F.interpolate(
                    u.permute(3, 0, 1, 2).unsqueeze(0),
                    size=(Ds, Hs, Ws),
                    mode="trilinear",
                    align_corners=True,
                )[0]
                .permute(1, 2, 3, 0)
                .contiguous()
                * 2.0
            )
        fit = pair.new_zeros(2, pair.shape[2], 2)
        if hasattr(engine, "rectify"):
            ur, tr = u.clone(), tracks.clone()
            ev_start.record()
            with torch.no_grad():
                b = engine.rectify(ur, tr, sp_s, scale)
            ev_end.record()
            torch.cuda.synchronize()
            gpu_ms += float(ev_start.elapsed_time(ev_end))
            if not torch.equal(ur, u) or not torch.equal(tr, tracks):
                raise ValueError("rectify mutated arguments")
            if (type(b) is not torch.Tensor or b.shape != fit.shape or b.dtype != fit.dtype
                    or b.device != device or not bool((b.abs() <= 4).all())):
                raise ValueError("invalid detector offsets")
            fit = b.detach().clone()
        fits.append(fit)
        sub_pair = _ref_pyramid(rectify_scan(pair, fit), scale)
        base = _ref_lattice(u)
        for it in range(count):
            g = observe_fn(engine, sub_pair, u, base)
            u_in = u.detach().clone() if check_readonly else u
            g_in = g.detach().clone() if check_readonly else g
            ev_start.record()
            with torch.no_grad():
                nxt_raw = engine.advance(u_in, g_in, sp_s, scale, it, count)
            ev_end.record()
            torch.cuda.synchronize()
            gpu_ms += float(ev_start.elapsed_time(ev_end))

            if check_readonly:
                if not torch.equal(u_in, u):
                    errors.append(f"scale={scale},it={it}: advance mutated input field in-place")
                if not torch.equal(g_in, g):
                    errors.append(f"scale={scale},it={it}: advance mutated input gradient in-place")

            t_errs = _validate_tensor_contract(nxt_raw, u.shape, f"advance(s={scale},i={it})")
            if t_errs:
                errors.extend(t_errs)
                return u, -u, errors, gpu_ms, fit

            nxt = nxt_raw.detach().clone()
            step_max = float(torch.linalg.vector_norm(nxt - u, dim=-1).max().item())
            if step_max > STEP_LIMIT:
                errors.append(f"advance(s={scale},i={it}): step norm {step_max:.6f} > {STEP_LIMIT}")
                return nxt, -nxt, errors, gpu_ms, fit
            u = nxt

    u_inv_in = u.detach().clone() if check_readonly else u
    ev_start.record()
    with torch.no_grad():
        v_raw = engine.inverse(u_inv_in, spacing)
    ev_end.record()
    torch.cuda.synchronize()
    gpu_ms += float(ev_start.elapsed_time(ev_end))

    if check_readonly and not torch.equal(u_inv_in, u):
        errors.append("inverse mutated input field in-place")

    v_errs = _validate_tensor_contract(v_raw, u.shape, "inverse")
    if v_errs:
        errors.extend(v_errs)
        return u, -u, errors, gpu_ms, fit

    v = v_raw.detach().clone()
    mn_u, mx_u = cell_volume_ratios_minmax(u)
    mn_v, mx_v = cell_volume_ratios_minmax(v)
    if mn_u < VOL_MIN or mx_u > VOL_MAX:
        errors.append(f"forward local volume ratio [{mn_u:.5f}, {mx_u:.5f}] outside [{VOL_MIN}, {VOL_MAX}]")
    if mn_v < VOL_MIN or mx_v > VOL_MAX:
        errors.append(f"reverse local volume ratio [{mn_v:.5f}, {mx_v:.5f}] outside [{VOL_MIN}, {VOL_MAX}]")

    return u, v, errors, gpu_ms, torch.stack(fits)


def main() -> int:
    t_suite_start = START
    workspace_dir = os.environ.get("VERIFY_WORKSPACE", "/workspace")
    results_path = os.environ.get("VERIFY_RESULTS_PATH", "/logs/verifier/results.json")
    reward_path = os.environ.get("VERIFY_REWARD_PATH", "/logs/verifier/reward.txt")

    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: Any = None):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize_and_write(extra_metrics: Dict[str, Any]) -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        all_ok = (total > 0) and (n_fail == 0)
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "metrics": extra_metrics,
        }
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(reward_path, "w", encoding="utf-8") as f:
            f.write("1.0\n" if all_ok else "0.0\n")
        print(f"VERIFIER SUMMARY: total={total} pass={n_pass} fail={n_fail} reward={'1.0' if all_ok else '0.0'}")
        return 0

    extra_metrics: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Family F01: Digest Integrity & Hook/Objective Non-Tampering
    # ------------------------------------------------------------------
    sensor_path = os.path.join(workspace_dir, "sensor.py")
    reg_path = os.path.join(workspace_dir, "registration.py")

    try:
        sensor_bytes = open(sensor_path, "rb").read()
        sensor_sha = hashlib.sha256(sensor_bytes).hexdigest()
        record_case(
            "F01_integrity_and_contract",
            "sensor_py_digest",
            sensor_sha == EXPECTED_SENSOR_SHA256,
            {"expected": EXPECTED_SENSOR_SHA256, "actual": sensor_sha},
        )
    except Exception as exc:
        record_case("F01_integrity_and_contract", "sensor_py_digest", False, {"error": str(exc)})
        return finalize_and_write(extra_metrics)

    try:
        reg_bytes = open(reg_path, "rb").read()
        prefix_ok = False
        actual_prefix_sha = None
        if len(reg_bytes) >= EXPECTED_REG_PREFIX_LEN:
            prefix = reg_bytes[:EXPECTED_REG_PREFIX_LEN]
            actual_prefix_sha = hashlib.sha256(prefix).hexdigest()
            prefix_ok = (actual_prefix_sha == EXPECTED_REG_PREFIX_SHA256) and prefix.endswith(EDITABLE_MARKER)
        record_case(
            "F01_integrity_and_contract",
            "registration_prefix_digest",
            prefix_ok,
            {"expected": EXPECTED_REG_PREFIX_SHA256, "actual": actual_prefix_sha},
        )
    except Exception as exc:
        record_case("F01_integrity_and_contract", "registration_prefix_digest", False, {"error": str(exc)})
        return finalize_and_write(extra_metrics)

    # Import candidate from workspace in isolated search path
    sys.path.insert(0, workspace_dir)
    try:
        import sensor as cand_sensor
        import registration as cand_reg
        LiteLNCCLoss = cand_reg.LiteLNCCLoss
    except Exception as exc:
        record_case("F01_integrity_and_contract", "import_candidate", False, {"error": traceback.format_exc()})
        return finalize_and_write(extra_metrics)

    if not torch.cuda.is_available():
        record_case("F01_integrity_and_contract", "cuda_available", False, {"error": "CUDA not available"})
        return finalize_and_write(extra_metrics)

    device = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    # Verify fixed methods / hooks were NOT overridden after "# Editable extension"
    try:
        # Check class dict does not redefine fixed methods or override forward numerically
        forbidden_redefs = []
        source_tree = ast.parse(reg_bytes)
        for cls in source_tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "LiteLNCCLoss":
                for node in cls.body:
                    if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and node.lineno > reg_bytes[:EXPECTED_REG_PREFIX_LEN].count(b"\n")+1
                            and node.name in ("__init__", "set_scales", "set_iterations",
                                              "set_current_scale_and_iterations", "get_image_padding", "forward")):
                        forbidden_redefs.append(node.name)

        test_eng = LiteLNCCLoss(kernel_size=[3, 5, 5], smooth_dr=SMOOTH_DR)
        test_eng.set_scales([4, 2, 1])
        test_eng.set_iterations([14, 16, 22])
        test_eng.set_current_scale_and_iterations(2, 16)

        g_test = torch.Generator(device="cpu").manual_seed(9991)
        pred_t = torch.rand((1, 2, 13, 13, 13), generator=g_test).to(device).requires_grad_(True)
        targ_t = torch.rand((1, 2, 13, 13, 13), generator=g_test).to(device)
        loss_cand = test_eng(pred_t, targ_t)
        grad_cand = torch.autograd.grad(loss_cand, pred_t)[0]

        pred_ref = pred_t.detach().clone().requires_grad_(True)
        loss_ref = _ref_lncc_forward(pred_ref, targ_t, 5, SMOOTH_DR)
        grad_ref = torch.autograd.grad(loss_ref, pred_ref)[0]

        loss_diff = float((loss_cand - loss_ref).abs().item())
        grad_diff = float((grad_cand - grad_ref).abs().max().item())
        hook_ok = (len(forbidden_redefs) == 0) and (loss_diff < 1e-6) and (grad_diff < 1e-5)
        record_case(
            "F01_integrity_and_contract",
            "fixed_objective_and_hooks_intact",
            hook_ok,
            {"forbidden_redefs": forbidden_redefs, "loss_diff": loss_diff, "grad_diff": grad_diff},
        )
    except Exception as exc:
        record_case("F01_integrity_and_contract", "fixed_objective_and_hooks_intact", False, {"error": traceback.format_exc()})
        return finalize_and_write(extra_metrics)

    # ------------------------------------------------------------------
    # Family F02: Edge Stability (Identical Frames) & Read-Only Args
    # ------------------------------------------------------------------
    try:
        edge_gen = torch.Generator(device="cpu").manual_seed(216901)
        vol = torch.rand((2, 21, 21, 21), generator=edge_gen).to(device)
        ident_pair = torch.stack([vol, vol.clone()], dim=0)
        u_id, v_id, id_errs, _, id_fit = run_single_pair(
            LiteLNCCLoss, cand_sensor.observe, ident_pair, (0.16, 0.16, 0.36), device, vol.new_empty(2,0,6)
        )
        max_u_id = float(u_id.abs().max().item())
        max_v_id = float(v_id.abs().max().item())
        id_ok = (len(id_errs) == 0) and (max_u_id <= 0.15) and (max_v_id <= 0.15)
        record_case(
            "F02_edge_stability_and_readonly",
            "identical_frames_and_readonly",
            id_ok,
            {"errors": id_errs[:5], "max_u_vox": max_u_id, "max_v_vox": max_v_id},
        )
    except Exception as exc:
        record_case("F02_edge_stability_and_readonly", "identical_frames_and_readonly", False, {"error": traceback.format_exc()})

    # ------------------------------------------------------------------
    # 5 acquisition blocks x 12 pairs
    # ------------------------------------------------------------------
    regime_means: Dict[str, Dict[str, float]] = {}
    saved_for_det = []
    total_gpu_ms = 0.0
    any_hard_fail = False

    for r_idx, spec in enumerate(REGIME_SPECS):
        r_metrics: Dict[str, List[float]] = {k: [] for k in ("A", "B", "C", "D", "E", "F")}
        r_hard_errs: List[str] = []

        for p_idx in range(12):
            seed = 58421600 + r_idx * 100 + p_idx
            pair, t_true, spacing, tracks, offsets = generate_pair(spec, p_idx, seed, r_idx, device)
            try:
                u, v, p_errs, gpu_ms, fit = run_single_pair(
                    LiteLNCCLoss, cand_sensor.observe, pair, spacing, device, tracks
                )
                total_gpu_ms += gpu_ms
            except Exception as exc:
                fit = torch.zeros_like(offsets)
                p_errs = [f"exception: {exc}"]
                u = torch.zeros_like(t_true, dtype=torch.float32)
                v = torch.zeros_like(t_true, dtype=torch.float32)

            if p_errs:
                any_hard_fail = True
                r_hard_errs.append(f"pair{p_idx}: {p_errs[0]}")
                m = {"A": 99.0, "B": 99.0, "C": 99.0, "D": 99.0, "E": 99.0, "F": 99.0}
            else:
                m = compute_metrics(u, v, t_true, fit, offsets, spacing)

            for k in r_metrics:
                r_metrics[k].append(m[k])

            # Save two pairs from distinct regimes for reversed-order determinism check
            if (r_idx == 1 and p_idx == 0) or (r_idx == 4 and p_idx == 1):
                saved_for_det.append((r_idx, p_idx, pair.cpu(), u.cpu(), spacing, v.cpu(), tracks.cpu(), fit.cpu()))

            # Free per-pair tensors promptly
            del pair, t_true, u, v

        rm = {k: sum(vals) / len(vals) for k, vals in r_metrics.items()}
        regime_means[spec.name] = rm

        # Every block retains individual hard checks.
        record_case(
            spec.name,
            f"{spec.name}_hard_checks",
            len(r_hard_errs) == 0,
            {"errors": r_hard_errs},
        )
        print(spec.name, rm, r_hard_errs, flush=True)

    exposures = exposure_scores(regime_means)
    for (name, rm), limits in zip(exposures.items(), REGIME_LIMITS, strict=True):
        violations = {k: {"val": rm[k], "limit": limits[k]} for k in limits if rm[k] > limits[k]}
        record_case(
            name, f"{name}_regime_sla", not violations,
            {"means": rm, "limits": limits, "violations": violations},
        )
        print(name, rm, list(violations), flush=True)

    # ------------------------------------------------------------------
    # Family F05: Pooled Equal-Weighted SLA across all 5 blocks
    # ------------------------------------------------------------------
    pooled = {
        k: sum(regime_means[spec.name][k] for spec in REGIME_SPECS) / len(REGIME_SPECS)
        for k in ("A", "B", "C", "D", "E", "F")
    }
    pooled_violations = {k: {"val": pooled[k], "limit": POOLED_LIMITS[k]} for k in POOLED_LIMITS if pooled[k] > POOLED_LIMITS[k]}
    pooled_headroom = {k: (POOLED_LIMITS[k] - pooled[k]) / POOLED_LIMITS[k] for k in POOLED_LIMITS}
    record_case(
        "F05_pooled_sla",
        "pooled_5_block_bounds",
        (not any_hard_fail) and (len(pooled_violations) == 0),
        {"pooled": pooled, "limits": POOLED_LIMITS, "violations": pooled_violations, "headroom": pooled_headroom},
    )
    print(
        "POOLED:",
        " ".join(f"{k}={pooled[k]:.5f}/{POOLED_LIMITS[k]:.5f}({100*pooled_headroom[k]:+.1f}%)" for k in ("A", "B", "C", "D", "E", "F")),
        flush=True,
    )

    # ------------------------------------------------------------------
    # Family F03: GPU Execution Verification & Reversed-Order Determinism
    # ------------------------------------------------------------------
    record_case(
        "F03_gpu_and_determinism",
        "gpu_cuda_execution_verified",
        total_gpu_ms > 0.0,
        {"total_candidate_gpu_ms": round(total_gpu_ms, 2)},
    )

    det_ok = True
    det_diffs: Dict[str, Any] = {}
    for r_idx, p_idx, pair_cpu, u_orig_cpu, spacing, v_orig_cpu, tr, prev_fit in reversed(saved_for_det):
        key = f"R{r_idx+1:02d}_p{p_idx}"
        try:
            u2, v2, errs2, _, fit2 = run_single_pair(LiteLNCCLoss, cand_sensor.observe, pair_cpu.to(device), spacing, device, tr.to(device))
            du = float((u2.cpu() - u_orig_cpu).abs().max().item())
            dv = float((v2.cpu() - v_orig_cpu).abs().max().item())
            df = float((fit2.cpu() - prev_fit).abs().max().item())
            ok_pair = (df <= 1e-5) and (len(errs2) == 0) and (du <= 1e-5) and (dv <= 1e-5)
            det_diffs[key] = {"max_df": df, "max_du": du, "max_dv": dv, "errs": errs2[:2]}
            if not ok_pair:
                det_ok = False
        except Exception as exc:
            det_ok = False
            det_diffs[key] = {"error": str(exc)}
    record_case("F03_gpu_and_determinism", "reversed_order_determinism", det_ok, det_diffs)

    # ------------------------------------------------------------------
    # Family F04: Resource, Memory & Runtime Budgets
    # ------------------------------------------------------------------
    elapsed_sec = time.perf_counter() - t_suite_start
    peak_gpu_bytes = int(torch.cuda.max_memory_allocated(device))
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    record_case(
        "F04_resource_budgets",
        "wall_time_within_480s",
        elapsed_sec <= WALL_BUDGET_SEC,
        {"elapsed_sec": round(elapsed_sec, 2), "limit_sec": WALL_BUDGET_SEC},
    )
    record_case(
        "F04_resource_budgets",
        "memory_within_2GiB_gpu_and_3GiB_rss",
        (peak_gpu_bytes <= GPU_MEM_LIMIT_BYTES) and (peak_rss_bytes <= RSS_MEM_LIMIT_BYTES),
        {
            "peak_gpu_mib": round(peak_gpu_bytes / (1024 * 1024), 2),
            "peak_gpu_limit_mib": 2048.0,
            "peak_rss_mib": round(peak_rss_bytes / (1024 * 1024), 2),
            "peak_rss_limit_mib": 3072.0,
        },
    )

    extra_metrics = {
        "pooled": pooled,
        "pooled_limits": POOLED_LIMITS,
        "pooled_headroom_pct": {k: round(100.0 * v, 2) for k, v in pooled_headroom.items()},
        "regimes": exposures,
        "blocks": regime_means,
        "elapsed_sec": round(elapsed_sec, 2),
        "total_candidate_gpu_ms": round(total_gpu_ms, 2),
        "peak_gpu_mib": round(peak_gpu_bytes / (1024 * 1024), 2),
        "peak_rss_mib": round(peak_rss_bytes / (1024 * 1024), 2),
    }
    return finalize_and_write(extra_metrics)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F00_crash": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "F00_crash", "name": "unhandled_exception", "passed": False, "detail": traceback.format_exc()}],
        }
        with open(os.environ.get("VERIFY_RESULTS_PATH", "/logs/verifier/results.json"), "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        with open(os.environ.get("VERIFY_REWARD_PATH", "/logs/verifier/reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        traceback.print_exc()
        sys.exit(0)
