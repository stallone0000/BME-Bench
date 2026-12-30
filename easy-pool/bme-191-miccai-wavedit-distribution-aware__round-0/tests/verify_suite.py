#!/usr/bin/env python3
"""Independent blind verifier suite for budgeted 3D T1 volumetric synthesis."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

# Expected SHA-256 digests from the agent-visible starter workspace.
EXPECTED_UNCHANGED = {
    "flow.py": "a0777c6cf16f09ced1fb5005bcd889ff05addc80fa913f3932dd93071d500159",
    "haar.py": "4ca3d23be94ce8d3454472bd0c950481f8299b5171384776b789543eb4399139",
}
STARTER_MODIFIED = {
    "sampling.py": "948ba9f6471264c31f4b8eeb1f6e66476b43e39fe85f9f76a555cbcdecf64d54",
    "objective.py": "944945efcd970e01fce2b9aa1cafba8bf073206ba076f60683b14947bd33b128",
}

BUDGET = 32
MAX_RAM_MIB = 3072.0

# Exact evaluation ceilings from CONTRACT.md
MEAN_CEILINGS = {
    "tissue_intensity": 2.39e-6,
    "directional_detail": 6.04e-5,
    "intermediate_state": 9.10e-6,
    "integrated_risk": 1.67e-3,
}
INDIV_CEILINGS = {
    "tissue_intensity": 6.78e-6,
    "directional_detail": 1.31e-4,
    "intermediate_state": 2.18e-5,
    "integrated_risk": 1.94e-3,
}

# 12 independent test volumes spanning 6 distinct clinical/physical regimes
VOLUME_SPECS = [
    # Family: regime_nominal_adult_t1
    dict(
        id="vol01_adult_t1_a",
        family="regime_nominal_adult_t1",
        seed=101,
        shape=(1, 1, 16, 20, 20),
        sigma_lo=0.006,
        sigma_hi=0.16,
        nl=0.75,
        ctx=0.22,
        slice_w=0.10,
        band_w=0.12,
        delta_max=2.4,
        prior_bias=0.0,
        logs_amp=0.85,
        anatomy="adult",
    ),
    dict(
        id="vol02_adult_t1_b",
        family="regime_nominal_adult_t1",
        seed=102,
        shape=(1, 1, 20, 20, 16),
        sigma_lo=0.005,
        sigma_hi=0.18,
        nl=0.80,
        ctx=0.25,
        slice_w=0.12,
        band_w=0.10,
        delta_max=2.5,
        prior_bias=0.10,
        logs_amp=0.90,
        anatomy="adult",
    ),
    # Family: regime_microstructure_stiff_hf
    dict(
        id="vol03_stiff_hf_a",
        family="regime_microstructure_stiff_hf",
        seed=201,
        shape=(1, 1, 16, 24, 20),
        sigma_lo=0.002,
        sigma_hi=0.12,
        nl=0.70,
        ctx=0.20,
        slice_w=0.10,
        band_w=0.15,
        delta_max=2.6,
        prior_bias=-0.10,
        logs_amp=0.85,
        anatomy="micro",
    ),
    dict(
        id="vol04_stiff_hf_b",
        family="regime_microstructure_stiff_hf",
        seed=202,
        shape=(1, 1, 20, 24, 16),
        sigma_lo=0.0022,
        sigma_hi=0.14,
        nl=0.75,
        ctx=0.22,
        slice_w=0.08,
        band_w=0.14,
        delta_max=2.7,
        prior_bias=0.05,
        logs_amp=0.90,
        anatomy="micro",
    ),
    # Family: regime_focal_pathology_shift
    dict(
        id="vol05_lesion_shift_a",
        family="regime_focal_pathology_shift",
        seed=301,
        shape=(1, 1, 20, 24, 20),
        sigma_lo=0.004,
        sigma_hi=0.20,
        nl=0.85,
        ctx=0.24,
        slice_w=0.12,
        band_w=0.12,
        delta_max=2.9,
        prior_bias=0.55,
        logs_amp=0.90,
        anatomy="lesion",
    ),
    dict(
        id="vol06_lesion_shift_b",
        family="regime_focal_pathology_shift",
        seed=302,
        shape=(1, 1, 16, 20, 24),
        sigma_lo=0.0035,
        sigma_hi=0.22,
        nl=0.80,
        ctx=0.26,
        slice_w=0.10,
        band_w=0.15,
        delta_max=2.85,
        prior_bias=-0.50,
        logs_amp=0.95,
        anatomy="lesion",
    ),
    # Family: regime_anisotropic_thick_slice
    dict(
        id="vol07_thick_slice_a",
        family="regime_anisotropic_thick_slice",
        seed=401,
        shape=(1, 1, 8, 28, 28),
        sigma_lo=0.003,
        sigma_hi=0.18,
        nl=0.75,
        ctx=0.18,
        slice_w=0.25,
        band_w=0.12,
        delta_max=2.6,
        prior_bias=0.15,
        logs_amp=0.85,
        anatomy="aniso",
    ),
    dict(
        id="vol08_thick_slice_b",
        family="regime_anisotropic_thick_slice",
        seed=402,
        shape=(1, 1, 32, 16, 16),
        sigma_lo=0.004,
        sigma_hi=0.20,
        nl=0.75,
        ctx=0.20,
        slice_w=0.24,
        band_w=0.12,
        delta_max=2.55,
        prior_bias=-0.15,
        logs_amp=0.88,
        anatomy="aniso",
    ),
    # Family: regime_low_snr_heteroscedastic
    dict(
        id="vol09_low_snr_a",
        family="regime_low_snr_heteroscedastic",
        seed=501,
        shape=(1, 1, 16, 20, 20),
        sigma_lo=0.008,
        sigma_hi=0.29,
        nl=0.80,
        ctx=0.22,
        slice_w=0.10,
        band_w=0.18,
        delta_max=2.5,
        prior_bias=0.20,
        logs_amp=1.00,
        anatomy="lowsnr",
    ),
    dict(
        id="vol10_low_snr_b",
        family="regime_low_snr_heteroscedastic",
        seed=502,
        shape=(1, 1, 12, 24, 24),
        sigma_lo=0.007,
        sigma_hi=0.30,
        nl=0.78,
        ctx=0.20,
        slice_w=0.12,
        band_w=0.20,
        delta_max=2.6,
        prior_bias=-0.20,
        logs_amp=1.00,
        anatomy="lowsnr",
    ),
    # Family: regime_high_res_multiscale
    dict(
        id="vol11_highres_a",
        family="regime_high_res_multiscale",
        seed=601,
        shape=(1, 1, 24, 28, 28),
        sigma_lo=0.0025,
        sigma_hi=0.19,
        nl=0.75,
        ctx=0.22,
        slice_w=0.12,
        band_w=0.14,
        delta_max=2.65,
        prior_bias=0.10,
        logs_amp=0.90,
        anatomy="multiscale",
    ),
    dict(
        id="vol12_highres_b",
        family="regime_high_res_multiscale",
        seed=602,
        shape=(1, 1, 20, 48, 24),
        sigma_lo=0.003,
        sigma_hi=0.21,
        nl=0.72,
        ctx=0.20,
        slice_w=0.14,
        band_w=0.14,
        delta_max=2.60,
        prior_bias=-0.10,
        logs_amp=0.92,
        anatomy="multiscale",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def expected_density(v: torch.Tensor, mu: torch.Tensor, logs: torch.Tensor) -> torch.Tensor:
    s = logs[:, :, None, None, None]
    return 0.5 * (torch.exp(-s) * (v - mu) ** 2 + s)


def build_volume_case(spec: dict[str, Any], dwt_3d_fn):
    g = torch.Generator().manual_seed(spec["seed"])
    _, _, D, H, W = spec["shape"]
    zz = torch.linspace(-1.0, 1.0, D).view(D, 1, 1)
    yy = torch.linspace(-1.0, 1.0, H).view(1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W).view(1, 1, W)

    r2 = (zz / 0.86) ** 2 + (yy / 0.78) ** 2 + (xx / 0.74) ** 2
    brain = torch.sigmoid(10.0 * (1.0 - r2))
    wm = torch.sigmoid(13.0 * (0.56 - r2 + 0.06 * torch.sin(5.0 * yy) * torch.cos(5.0 * xx)))
    vent_shift = 0.08 if spec["anatomy"] == "lesion" else 0.0
    vent = torch.sigmoid(
        18.0
        * (
            0.075
            - (
                (zz / 0.36) ** 2
                + ((yy - 0.04) / 0.22) ** 2
                + (((xx - vent_shift).abs() - 0.14) / 0.11) ** 2
            )
        )
    )
    basal = torch.sigmoid(
        16.0
        * (
            0.04
            - (
                ((zz + 0.05) / 0.22) ** 2
                + ((yy + 0.06) / 0.16) ** 2
                + ((xx.abs() - 0.26) / 0.12) ** 2
            )
        )
    )

    atlas = 0.44 * brain + 0.36 * wm - 0.34 * vent + 0.12 * basal
    if spec["anatomy"] == "micro":
        gyri = 0.12 * torch.sin(9.0 * zz + 4.0 * xx) * torch.cos(9.0 * yy) * brain * (1.0 - wm)
        micro_foci = 0.22 * torch.exp(
            -((zz - 0.15) ** 2 + (yy + 0.22) ** 2 + (xx - 0.18) ** 2) / (2.0 * 0.07**2)
        )
        atlas = atlas + gyri + micro_foci
    elif spec["anatomy"] == "lesion":
        lesion = 0.32 * torch.exp(
            -((zz - 0.18) ** 2 + (yy + 0.16) ** 2 + (xx - 0.24) ** 2) / (2.0 * 0.11**2)
        )
        edema = (
            -0.18
            * torch.exp(
                -((zz - 0.18) ** 2 + (yy + 0.16) ** 2 + (xx - 0.24) ** 2) / (2.0 * 0.20**2)
            )
            * brain
        )
        atlas = atlas + lesion + edema
    elif spec["anatomy"] == "multiscale":
        cereb = 0.30 * torch.sigmoid(
            14.0
            * (
                0.12
                - (
                    ((zz + 0.48) / 0.28) ** 2
                    + ((yy + 0.32) / 0.28) ** 2
                    + (xx / 0.42) ** 2
                )
            )
        )
        sulci = 0.09 * torch.cos(8.0 * zz) * torch.sin(7.0 * yy + 6.0 * xx) * brain
        atlas = atlas + cereb + sulci
    elif spec["anatomy"] == "lowsnr":
        bias = 1.0 + 0.14 * zz - 0.10 * xx * yy
        atlas = atlas * bias

    atlas = atlas.clamp(0.0, 1.0).view(1, 1, D, H, W)
    atlas = torch.where(atlas < 0.02, torch.zeros_like(atlas), atlas)

    mu = torch.cat(dwt_3d_fn(atlas), dim=1)
    C = mu.shape
    z0 = torch.randn(C, generator=g)

    lo, hi = spec["sigma_lo"], spec["sigma_hi"]
    if spec["anatomy"] == "aniso":
        band_scales = torch.tensor([1.00, 0.30, 0.28, 0.15, 0.42, 0.22, 0.21, 0.11]).view(
            1, 8, 1, 1, 1
        )
    else:
        band_scales = torch.tensor([1.00, 0.34, 0.31, 0.17, 0.29, 0.15, 0.14, 0.07]).view(
            1, 8, 1, 1, 1
        )
    u_rand = torch.rand(C, generator=g)
    edge_mag = mu[:, 1:].abs().mean(dim=1, keepdim=True)
    edge_norm = edge_mag / (edge_mag.amax() + 1e-6)
    sigma = (lo + (hi - lo) * band_scales * (0.20 + 0.60 * edge_norm + 0.20 * u_rand)).clamp(
        0.002, 0.3
    )

    dm = spec["delta_max"]
    d_neg = -dm * (0.45 + 0.55 * torch.rand(C, generator=g))
    d_mid = -0.25 + 0.50 * torch.rand(C, generator=g)
    d_pos = dm * (0.45 + 0.55 * torch.rand(C, generator=g))
    deltas = torch.stack([d_neg, d_mid, d_pos], dim=0).clamp(-3.0, 3.0)

    prior_logits = torch.randn((3,) + C, generator=g) * 0.35
    prior_logits[2] = prior_logits[2] + spec["prior_bias"]
    prior_logits[0] = prior_logits[0] - spec["prior_bias"]
    W_band = torch.randn((8, 8), generator=g) * 0.30

    nl = spec["nl"]
    ctx_w = spec["ctx"]
    sl_w = spec["slice_w"]
    bd_w = spec["band_w"]
    loc_w = 1.0 - ctx_w - sl_w - bd_w
    logs_amp = spec["logs_amp"]

    def raw_field(t: float, x: torch.Tensor):
        tf = float(t)
        s2 = (1.0 - tf) ** 2 + (tf * sigma) ** 2
        s = torch.sqrt(s2)
        u = (x - tf * mu) / s
        u_soft = torch.tanh(u / 3.0) * 3.0
        eta = (tf * sigma) / s

        ctx = torch.nn.functional.avg_pool3d(
            torch.nn.functional.pad(u_soft, (1, 1, 1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        )
        if u_soft.shape[2] >= 2:
            sp = torch.cat([u_soft[:, :, :1], u_soft[:, :, :-1]], dim=2)
            sn = torch.cat([u_soft[:, :, 1:], u_soft[:, :, -1:]], dim=2)
            sctx = 0.5 * (sp + sn) - u_soft
        else:
            sctx = torch.zeros_like(u_soft)

        b_mean = u_soft.mean(dim=(2, 3, 4))
        b_rms = torch.sqrt((u_soft**2).mean(dim=(2, 3, 4)) + 1e-6)
        hf_energy = torch.sqrt((u_soft[:, 1:] ** 2).sum(dim=1, keepdim=True) + 1e-6).mean(
            dim=(2, 3, 4)
        )
        b_feat = torch.tanh(
            b_mean @ W_band.t() + 0.4 * (b_rms - 1.0) + 0.15 * (hf_energy - 2.5)
        ).view(1, 8, 1, 1, 1)

        eff_u = loc_w * u_soft + ctx_w * ctx + sl_w * sctx + bd_w * b_feat
        logits = prior_logits + nl * (eta * deltas * eff_u - 0.5 * (eta**2) * (deltas**2))
        w = torch.softmax(logits, dim=0)
        delta_bar = (w * deltas).sum(dim=0)
        delta_var = (w * (deltas - delta_bar.unsqueeze(0)) ** 2).sum(dim=0)

        v_nom = mu + ((tf * sigma**2 - (1.0 - tf)) / s2) * (x - tf * mu)
        v = v_nom + ((1.0 - tf) * sigma / s2) * delta_bar

        within_var = (sigma**2) / s2
        between_var = (((1.0 - tf) * sigma / s2) ** 2) * delta_var
        band_var = (within_var + between_var).mean(dim=(2, 3, 4))
        logs = (
            logs_amp * torch.log(band_var + 5e-5)
            + 0.25 * torch.tanh(b_rms - 1.0)
            + 0.15 * math.sin(math.pi * tf)
        ).clamp(-10.0, 10.0)
        return v, logs

    return atlas, mu, sigma, z0, raw_field


def make_log_grid(n1: int, n2: int, eps: float = 0.0012) -> list[float]:
    s0 = math.log(1.0 + eps)
    sm = math.log(0.1 + eps)
    s1 = math.log(eps)
    g1 = [1.0 + eps - math.exp(s0 + (sm - s0) * i / n1) for i in range(n1 + 1)]
    g1[0] = 0.0
    g1[-1] = 0.9
    g2 = [1.0 + eps - math.exp(sm + (s1 - sm) * i / n2) for i in range(n2 + 1)]
    g2[0] = 0.9
    g2[-1] = 1.0
    return g1[:-1] + g2


def solve_reference_288(raw_field, mu: torch.Tensor, sigma: torch.Tensor, z0: torch.Tensor, idwt_3d_fn):
    """Independent 288-evaluation float64 dense RK4 reference in normalized coordinates."""
    ts = make_log_grid(24, 48, eps=0.0012)  # 72 RK4 steps * 4 evals = 288 evaluations
    u = z0.clone()
    cost = torch.zeros_like(z0)
    mid = None
    eval_count = 0

    def rhs_and_dens(t_val: float, u_val: torch.Tensor):
        nonlocal eval_count
        s2 = (1.0 - t_val) ** 2 + (t_val * sigma) ** 2
        s = torch.sqrt(s2)
        x = t_val * mu + s * u_val
        v, logs = raw_field(t_val, x)
        eval_count += 1
        v_nom = mu + ((t_val * sigma**2 - (1.0 - t_val)) / s) * u_val
        du = (v - v_nom) / s
        dens = expected_density(v, mu, logs)
        return du, dens

    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        h = t1 - t0
        tm = 0.5 * (t0 + t1)
        k1, d1 = rhs_and_dens(t0, u)
        k2, d2 = rhs_and_dens(tm, u + 0.5 * h * k1)
        k3, d3 = rhs_and_dens(tm, u + 0.5 * h * k2)
        k4, d4 = rhs_and_dens(t1, u + h * k3)
        u = u + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        cost = cost + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        if abs(t1 - 0.9) < 1e-12:
            s_mid = torch.sqrt(torch.tensor(0.01) + (0.9 * sigma) ** 2)
            mid = 0.9 * mu + s_mid * u

    assert eval_count == 288, f"Expected 288 reference evals, got {eval_count}"
    final = mu + sigma * u
    image = idwt_3d_fn(*[final[:, idx : idx + 1] for idx in range(8)])
    return mid, image, cost


def parse_scalar_time(t: Any) -> float:
    if isinstance(t, bool):
        raise ValueError("Time scalar must not be bool")
    if isinstance(t, torch.Tensor):
        if t.numel() != 1 or t.is_complex() or t.dtype == torch.bool:
            raise ValueError("Time tensor must be a single real scalar")
        tf = float(t.item())
    elif isinstance(t, (int, float)):
        tf = float(t)
    else:
        try:
            tf = float(t)
        except Exception as exc:
            raise ValueError(f"Time {type(t)} is not convertible to float") from exc
    if not math.isfinite(tf) or tf < 0.0 or tf > 1.0:
        raise ValueError(f"Time out of [0, 1] or nonfinite: {tf}")
    return tf


def run_candidate_volume(
    flow_obj,
    raw_field,
    z0: torch.Tensor,
    atlas: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    objective_mod,
    budget: int = BUDGET,
):
    """Run candidate through VolumeFlow.sample with strict probe, loss, stdout & immutability guards."""
    z0_ref = z0.clone()
    atlas_ref = atlas.clone()
    sigma_ref = sigma.clone()

    calls = 0
    loss_calls = 0
    max_loss_rel_err = 0.0
    loss_err_msg = None

    orig_wvl = objective_mod.weighted_velocity_loss

    def audited_wvl(v_pred, v_target, log_vars_map):
        nonlocal loss_calls, max_loss_rel_err, loss_err_msg
        loss_calls += 1
        out = orig_wvl(v_pred, v_target, log_vars_map)
        if not isinstance(out, torch.Tensor) or out.shape != v_pred.shape or out.dtype != torch.float64 or out.device.type != "cpu" or out.is_sparse or out.is_complex():
            loss_err_msg = "weighted_velocity_loss returned invalid tensor type/shape/dtype"
            return out
        if not torch.isfinite(out).all():
            loss_err_msg = "weighted_velocity_loss returned nonfinite values"
            return out
        exp = 0.5 * (torch.exp(-log_vars_map) * (v_pred - v_target) ** 2 + log_vars_map)
        diff = (out - exp).abs()
        tol = 1e-10 + 1e-10 * exp.abs()
        excess = (diff - tol).amax().item()
        rel = (diff / (1.0 + exp.abs())).amax().item()
        if rel > max_loss_rel_err:
            max_loss_rel_err = rel
        if excess > 0.0 and loss_err_msg is None:
            loss_err_msg = f"weighted_velocity_loss exceeded tolerance by {excess:.3e}"
        return out

    def guarded_probe(t, x):
        nonlocal calls
        calls += 1
        if calls > budget:
            raise RuntimeError(f"Budget exceeded: {calls} > {budget}")
        tf = parse_scalar_time(t)
        if not isinstance(x, torch.Tensor):
            raise ValueError("Probe input x must be a torch.Tensor")
        if x.device.type != "cpu" or x.dtype != torch.float64 or x.is_sparse or x.is_complex():
            raise ValueError(f"Probe input x must be dense real CPU float64, got {x.dtype} on {x.device}")
        if tuple(x.shape) != tuple(z0.shape):
            raise ValueError(f"Probe input shape {tuple(x.shape)} != expected {tuple(z0.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Probe input x contains nonfinite values")
        max_abs = x.abs().amax().item()
        if max_abs > 32.0:
            raise ValueError(f"Probe input max(|x|)={max_abs:.4f} > 32")
        v, logs = raw_field(tf, x.clone())
        return v.clone(), logs.clone()

    stdout_buf = io.StringIO()
    objective_mod.weighted_velocity_loss = audited_wvl
    try:
        with contextlib.redirect_stdout(stdout_buf):
            mid, image, cost = flow_obj.sample(guarded_probe, z0, atlas, sigma, budget)
    finally:
        objective_mod.weighted_velocity_loss = orig_wvl

    printed = stdout_buf.getvalue()
    if printed:
        raise RuntimeError(f"Candidate printed to stdout ({len(printed)} chars)")
    if calls < 1 or calls > budget:
        raise RuntimeError(f"Invalid probe call count: {calls} (required 1..{budget})")
    if loss_calls != calls:
        raise RuntimeError(f"weighted_velocity_loss call count {loss_calls} != probe call count {calls}")
    if loss_err_msg is not None:
        raise RuntimeError(loss_err_msg)
    if not (torch.equal(z0, z0_ref) and torch.equal(atlas, atlas_ref) and torch.equal(sigma, sigma_ref)):
        raise RuntimeError("Candidate mutated read-only input tensors")

    for name, ten, expected_shape in [
        ("middle", mid, z0.shape),
        ("image", image, atlas.shape),
        ("cost", cost, z0.shape),
    ]:
        if not isinstance(ten, torch.Tensor):
            raise RuntimeError(f"{name} is not a torch.Tensor")
        if ten.device.type != "cpu" or ten.dtype != torch.float64 or ten.is_sparse or ten.is_complex():
            raise RuntimeError(f"{name} must be dense real CPU float64")
        if tuple(ten.shape) != tuple(expected_shape):
            raise RuntimeError(f"{name} shape {tuple(ten.shape)} != {tuple(expected_shape)}")
        if not torch.isfinite(ten).all():
            raise RuntimeError(f"{name} contains nonfinite values")

    return mid, image, cost, calls, max_loss_rel_err


def check_physical_bounds(mid: torch.Tensor, image: torch.Tensor, cost: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, z0: torch.Tensor, dwt_3d_fn):
    s_mid = torch.sqrt(torch.tensor(0.01) + (0.9 * sigma) ** 2)
    disp_mid = (mid - 0.9 * mu) / s_mid - z0
    W_image = torch.cat(dwt_3d_fn(image), dim=1)
    disp_fin = (W_image - mu) / sigma - z0

    mid_min = disp_mid.amin().item()
    mid_max = disp_mid.amax().item()
    fin_min = disp_fin.amin().item()
    fin_max = disp_fin.amax().item()
    min_cost = cost.amin().item()

    ok = (mid_min >= -3.0 and mid_max <= 3.0 and fin_min >= -3.0 and fin_max <= 3.0 and min_cost >= -5.0)
    return ok, {
        "disp_mid_range": [mid_min, mid_max],
        "disp_fin_range": [fin_min, fin_max],
        "cost_min": min_cost,
    }


def compute_metrics(atlas, sigma, mid, J, cost, M, I, A, dwt_3d_fn):
    mask = atlas > 0.12
    e_tis = torch.sqrt(((J[mask] - I[mask]) ** 2).mean()).item()
    W_diff = torch.cat(dwt_3d_fn(J - I), dim=1)
    e_dir = torch.sqrt(((W_diff[:, 1:] / sigma[:, 1:]) ** 2).mean()).item()
    denom_mid = torch.sqrt(torch.tensor(0.01) + (0.9 * sigma) ** 2)
    e_mid = torch.sqrt((((mid - M) / denom_mid) ** 2).mean()).item()
    e_rsk = torch.sqrt((((cost - A) / (1.0 + A.abs())) ** 2).mean()).item()
    return {
        "tissue_intensity": e_tis,
        "directional_detail": e_dir,
        "intermediate_state": e_mid,
        "integrated_risk": e_rsk,
    }


def make_case_record(name: str, family: str, passed: bool, detail: dict[str, Any]):
    return {"name": name, "family": family, "passed": bool(passed), "detail": detail}


def main() -> int:
    t0_wall = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)

    cases: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Family 1: integrity_and_antibypass
    # ------------------------------------------------------------------
    integrity_ok = True
    integrity_detail: dict[str, Any] = {}
    for fname, expected_hash in EXPECTED_UNCHANGED.items():
        p = WORKSPACE / fname
        if not p.is_file():
            integrity_ok = False
            integrity_detail[fname] = "missing"
        else:
            actual = sha256_file(p)
            match = actual == expected_hash
            integrity_detail[fname] = {"unchanged": match, "sha256": actual}
            if not match:
                integrity_ok = False
    for fname, starter_hash in STARTER_MODIFIED.items():
        p = WORKSPACE / fname
        if not p.is_file():
            integrity_ok = False
            integrity_detail[fname] = "missing"
        else:
            actual = sha256_file(p)
            modified = actual != starter_hash
            integrity_detail[fname] = {"modified_from_starter": modified, "sha256": actual}
            if not modified:
                integrity_ok = False
    cases.append(make_case_record("file_integrity_and_modifications", "integrity_and_antibypass", integrity_ok, integrity_detail))

    # Import candidate modules from /workspace
    sys.path.insert(0, str(WORKSPACE))
    import_ok = True
    import_err = None
    flow_mod = haar_mod = objective_mod = sampling_mod = None
    try:
        import flow as flow_mod
        import haar as haar_mod
        import objective as objective_mod
        import sampling as sampling_mod
    except Exception as exc:
        import_ok = False
        import_err = f"{type(exc).__name__}: {exc}"
    cases.append(
        make_case_record(
            "module_import_clean",
            "integrity_and_antibypass",
            import_ok,
            {"error": import_err} if import_err else {"status": "ok"},
        )
    )

    if not (integrity_ok and import_ok):
        return finalize(cases, t0_wall)

    # Direct unit test of objective.weighted_velocity_loss across edge regimes
    wvl_ok = True
    wvl_detail: dict[str, Any] = {}
    try:
        g_u = torch.Generator().manual_seed(777)
        # Include non-contiguous strided inputs and extreme log_vars in [-10, 10]
        v_big = torch.randn((1, 8, 6, 8, 8), generator=g_u)
        m_big = torch.randn((1, 8, 6, 8, 8), generator=g_u)
        v_strided = v_big[:, :, ::2, 1::2, ::2].transpose(3, 4)
        m_strided = m_big[:, :, ::2, 1::2, ::2].transpose(3, 4)
        assert not v_strided.is_contiguous()
        logs_ext = torch.tensor([[-10.0, -7.5, -2.0, 0.0, 2.5, 6.0, 9.5, 10.0]]).view(1, 8, 1, 1, 1)
        # Also test exact negative-risk floor corner (v == mu, s = -10 -> -5.0)
        v_copy = v_strided.clone()
        m_copy = m_strided.clone()
        l_copy = logs_ext.clone()

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out1 = objective_mod.weighted_velocity_loss(v_strided, m_strided, logs_ext)
            out2 = objective_mod.weighted_velocity_loss(m_strided, m_strided, torch.full((1, 8, 1, 1, 1), -10.0))

        if buf.getvalue():
            raise RuntimeError("weighted_velocity_loss printed to stdout")
        if not (torch.equal(v_strided, v_copy) and torch.equal(m_strided, m_copy) and torch.equal(logs_ext, l_copy)):
            raise RuntimeError("weighted_velocity_loss mutated inputs")
        for label, out, exp in [
            ("strided_extreme_logs", out1, 0.5 * (torch.exp(-logs_ext) * (v_strided - m_strided) ** 2 + logs_ext)),
            ("negative_floor_corner", out2, torch.full_like(m_strided, -5.0)),
        ]:
            if not isinstance(out, torch.Tensor) or out.shape != exp.shape or out.dtype != torch.float64:
                raise RuntimeError(f"{label}: invalid output tensor shape/dtype")
            diff = (out - exp).abs()
            tol = 1e-10 + 1e-10 * exp.abs()
            max_excess = (diff - tol).amax().item()
            wvl_detail[label] = {"max_abs_err": diff.amax().item(), "max_tol_excess": max_excess}
            if max_excess > 0.0:
                wvl_ok = False
    except Exception as exc:
        wvl_ok = False
        wvl_detail["error"] = f"{type(exc).__name__}: {exc}"
    cases.append(make_case_record("objective_spatial_loss_exactness", "integrity_and_antibypass", wvl_ok, wvl_detail))

    flow_obj = flow_mod.VolumeFlow()
    dwt_3d_fn = haar_mod.dwt_3d
    idwt_3d_fn = haar_mod.idwt_3d

    # ------------------------------------------------------------------
    # Family 2: invariants_and_boundary
    # ------------------------------------------------------------------
    # 2a. Strided non-contiguous inputs + read-only + minimal (8,8,8) extreme sigma=0.002 & 0.3
    bound_spec = dict(
        id="boundary_min_shape_extreme_sigma",
        family="invariants_and_boundary",
        seed=901,
        shape=(1, 1, 8, 8, 8),
        sigma_lo=0.002,
        sigma_hi=0.30,
        nl=0.75,
        ctx=0.20,
        slice_w=0.10,
        band_w=0.12,
        delta_max=2.95,
        prior_bias=0.30,
        logs_amp=0.95,
        anatomy="adult",
    )
    b_ok = True
    b_detail: dict[str, Any] = {}
    try:
        atlas_b, mu_b, sigma_b, z0_b, field_b = build_volume_case(bound_spec, dwt_3d_fn)
        # Force exact boundary values 0.002 and 0.30 into sigma_b
        sigma_b[0, 7, 0, 0, 0] = 0.002
        sigma_b[0, 0, 0, 0, 0] = 0.30
        # Build non-contiguous strided views
        atlas_pad = torch.zeros((1, 1, 16, 16, 16))
        atlas_pad[:, :, ::2, ::2, ::2] = atlas_b
        atlas_nc = atlas_pad[:, :, ::2, ::2, ::2]
        z0_pad = torch.zeros((1, 8, 8, 8, 8))
        z0_pad[:, :, ::2, ::2, ::2] = z0_b
        z0_nc = z0_pad[:, :, ::2, ::2, ::2]
        sig_pad = torch.zeros((1, 8, 8, 8, 8))
        sig_pad[:, :, ::2, ::2, ::2] = sigma_b
        sig_nc = sig_pad[:, :, ::2, ::2, ::2]
        assert not atlas_nc.is_contiguous() and not z0_nc.is_contiguous() and not sig_nc.is_contiguous()

        mid_b, img_b, cost_b, calls_b, _ = run_candidate_volume(
            flow_obj, field_b, z0_nc, atlas_nc, sig_nc, mu_b, objective_mod, BUDGET
        )
        phys_ok, phys_info = check_physical_bounds(mid_b, img_b, cost_b, mu_b, sigma_b, z0_b, dwt_3d_fn)
        b_ok = phys_ok
        b_detail = {"calls": calls_b, "physical_bounds_ok": phys_ok, **phys_info}
    except Exception as exc:
        b_ok = False
        b_detail["error"] = f"{type(exc).__name__}: {exc}"
    cases.append(make_case_record("strided_boundary_and_extreme_sigma", "invariants_and_boundary", b_ok, b_detail))

    # 2b. Determinism & cross-case state independence (Run A, interleave B, re-run A)
    det_ok = True
    det_detail: dict[str, Any] = {}
    try:
        spec_a = dict(bound_spec, seed=902, shape=(1, 1, 8, 12, 8))
        spec_b = dict(bound_spec, seed=903, shape=(1, 1, 12, 8, 12), sigma_lo=0.01, sigma_hi=0.25)
        a_at, a_mu, a_si, a_z0, a_fl = build_volume_case(spec_a, dwt_3d_fn)
        b_at, b_mu, b_si, b_z0, b_fl = build_volume_case(spec_b, dwt_3d_fn)

        m1, i1, c1, calls1, _ = run_candidate_volume(flow_obj, a_fl, a_z0, a_at, a_si, a_mu, objective_mod, BUDGET)
        _ = run_candidate_volume(flow_obj, b_fl, b_z0, b_at, b_si, b_mu, objective_mod, BUDGET)
        m2, i2, c2, calls2, _ = run_candidate_volume(flow_obj, a_fl, a_z0, a_at, a_si, a_mu, objective_mod, BUDGET)

        dm = (m1 - m2).abs().amax().item()
        di = (i1 - i2).abs().amax().item()
        dc = (c1 - c2).abs().amax().item()
        det_ok = (calls1 == calls2) and max(dm, di, dc) <= 1e-14
        det_detail = {"calls_run1": calls1, "calls_run2": calls2, "max_diff_mid": dm, "max_diff_img": di, "max_diff_cost": dc}
    except Exception as exc:
        det_ok = False
        det_detail["error"] = f"{type(exc).__name__}: {exc}"
    cases.append(make_case_record("determinism_and_case_independence", "invariants_and_boundary", det_ok, det_detail))

    # ------------------------------------------------------------------
    # Families 3..8: 12 Independent 3D T1 Brain Phantom Clinical/Physical Regimes
    # ------------------------------------------------------------------
    per_volume_metrics: list[dict[str, float]] = []
    all_12_ran = True

    for spec in VOLUME_SPECS:
        cid = spec["id"]
        fam = spec["family"]
        v_ok = True
        v_detail: dict[str, Any] = {"shape": list(spec["shape"])}
        try:
            atlas, mu, sigma, z0, raw_field = build_volume_case(spec, dwt_3d_fn)
            M_ref, I_ref, A_ref = solve_reference_288(raw_field, mu, sigma, z0, idwt_3d_fn)
            mid, image, cost, calls, max_wvl_rel = run_candidate_volume(
                flow_obj, raw_field, z0, atlas, sigma, mu, objective_mod, BUDGET
            )
            phys_ok, phys_info = check_physical_bounds(mid, image, cost, mu, sigma, z0, dwt_3d_fn)
            metrics = compute_metrics(atlas, sigma, mid, image, cost, M_ref, I_ref, A_ref, dwt_3d_fn)
            per_volume_metrics.append(metrics)

            axis_pass = {k: (metrics[k] <= INDIV_CEILINGS[k]) for k in INDIV_CEILINGS}
            v_ok = phys_ok and all(axis_pass.values())
            v_detail.update(
                {
                    "calls": calls,
                    "max_loss_rel_err": max_wvl_rel,
                    "physical_bounds_ok": phys_ok,
                    **phys_info,
                    "metrics": metrics,
                    "individual_ceilings": INDIV_CEILINGS,
                    "axis_pass": axis_pass,
                }
            )
        except Exception as exc:
            v_ok = False
            all_12_ran = False
            v_detail["error"] = f"{type(exc).__name__}: {exc}"
            v_detail["traceback"] = traceback.format_exc(limit=4)
        cases.append(make_case_record(cid, fam, v_ok, v_detail))

    # ------------------------------------------------------------------
    # Family 9: aggregate_12_volume_sla & resource_budget
    # ------------------------------------------------------------------
    if all_12_ran and len(per_volume_metrics) == 12:
        means = {
            k: sum(m[k] for m in per_volume_metrics) / 12.0
            for k in MEAN_CEILINGS
        }
        mean_pass = {k: (means[k] <= MEAN_CEILINGS[k]) for k in MEAN_CEILINGS}
        headroom_pct = {
            k: 100.0 * (1.0 - means[k] / MEAN_CEILINGS[k])
            for k in MEAN_CEILINGS
        }
        for axis in MEAN_CEILINGS:
            cases.append(
                make_case_record(
                    f"mean_sla_{axis}",
                    "aggregate_12_volume_sla",
                    mean_pass[axis],
                    {
                        "mean_error": means[axis],
                        "mean_ceiling": MEAN_CEILINGS[axis],
                        "headroom_pct": headroom_pct[axis],
                    },
                )
            )
    else:
        for axis in MEAN_CEILINGS:
            cases.append(
                make_case_record(
                    f"mean_sla_{axis}",
                    "aggregate_12_volume_sla",
                    False,
                    {"error": f"Incomplete volume evaluation ({len(per_volume_metrics)}/12)"},
                )
            )

    rss_mib = peak_rss_mib()
    n_threads = torch.get_num_threads()
    res_ok = (rss_mib <= MAX_RAM_MIB) and (n_threads <= 2)
    cases.append(
        make_case_record(
            "resource_memory_and_threads",
            "invariants_and_boundary",
            res_ok,
            {"peak_rss_mib": round(rss_mib, 2), "max_ram_mib": MAX_RAM_MIB, "torch_num_threads": n_threads},
        )
    )

    return finalize(cases, t0_wall)


def finalize(cases: list[dict[str, Any]], t0_wall: float) -> int:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed

    families: dict[str, dict[str, Any]] = {}
    for c in cases:
        fam = c["family"]
        entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        entry["total"] += 1
        if c["passed"]:
            entry["pass"] += 1
        else:
            entry["fail"] += 1
            entry["passed"] = False

    all_pass = (failed == 0 and total > 0)
    reward = 1.0 if all_pass else 0.0

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(time.time() - t0_wall, 3),
        "families": families,
        "cases": cases,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [
                {
                    "name": "verifier_unhandled_exception",
                    "family": "verifier_runtime",
                    "passed": False,
                    "detail": {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)},
                }
            ],
        }
        RESULTS_PATH.write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
