"""Independent deterministic synthetic 3D T1 brain studies and private velocity service."""
from __future__ import annotations

import math
from typing import Any

import torch

from math_ops import ConditionalOperator, from_blocks, spatial_neighbors, to_blocks

REGIMES = ("Standard", "Cortical", "Focal", "Thick", "Noisy", "Multiscale")

_TAU_MAX = math.log(1.004 / 0.004)

_REGIME_CONFIGS: dict[str, dict[str, Any]] = {
    "Standard": dict(
        shapes=[(16, 16, 16), (16, 20, 16)],
        sig_lll=(0.020, 0.038),
        sig_hf=(0.020, 0.048),
        coil_amp=0.30,
        amp_t=0.58,
        amp_h=0.11,
        log_t=0.068,
        log_base=-0.5,
        log_h=0.08,
        amp_state=0.18,
    ),
    "Cortical": dict(
        shapes=[(16, 20, 20), (20, 20, 16)],
        sig_lll=(0.008, 0.014),
        sig_hf=(0.008, 0.022),
        coil_amp=0.34,
        amp_t=0.46,
        amp_h=0.11,
        log_t=0.18,
        log_base=-0.8,
        log_h=0.11,
        amp_state=0.16,
    ),
    "Focal": dict(
        shapes=[(16, 16, 20), (20, 16, 16)],
        sig_lll=(0.026, 0.048),
        sig_hf=(0.024, 0.058),
        coil_amp=0.40,
        amp_t=0.58,
        amp_h=0.12,
        log_t=0.11,
        log_base=-0.4,
        log_h=0.09,
        amp_state=0.20,
    ),
    "Thick": dict(
        shapes=[(12, 24, 24), (12, 20, 24)],
        sig_lll=(0.018, 0.032),
        sig_hf=(0.018, 0.042),
        coil_amp=0.32,
        amp_t=0.48,
        amp_h=0.10,
        log_t=0.08,
        log_base=-0.6,
        log_h=0.08,
        amp_state=0.17,
    ),
    "Noisy": dict(
        shapes=[(16, 16, 16), (16, 16, 20)],
        sig_lll=(0.060, 0.115),
        sig_hf=(0.062, 0.155),
        coil_amp=0.35,
        amp_t=0.62,
        amp_h=0.10,
        log_t=0.08,
        log_base=0.15,
        log_h=0.07,
        amp_state=0.16,
    ),
    "Multiscale": dict(
        shapes=[(20, 20, 20), (16, 24, 20)],
        sig_lll=(0.012, 0.085),
        sig_hf=(0.008, 0.165),
        coil_amp=0.48,
        amp_t=0.66,
        amp_h=0.11,
        log_t=0.12,
        log_base=-0.4,
        log_h=0.09,
        amp_state=0.18,
    ),
}


def _build_study_from_cfg(
    regime: str,
    study_idx: int,
    shape: tuple[int, int, int],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    D, H, W = shape
    d, h, w = D // 2, H // 2, W // 2
    zz = torch.linspace(-1.0, 1.0, D).view(1, 1, D, 1, 1)
    yy = torch.linspace(-1.0, 1.0, H).view(1, 1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W).view(1, 1, 1, 1, W)

    r2 = (zz / 0.85) ** 2 + (yy / 0.78) ** 2 + (xx / 0.72) ** 2
    brain = torch.sigmoid(10.0 * (1.0 - r2))
    wm = torch.sigmoid(12.0 * (0.58 - r2))
    vent = torch.exp(
        -((zz - 0.05) ** 2 / 0.06 + (yy + 0.05) ** 2 / 0.04 + (xx.abs() - 0.14) ** 2 / 0.015)
    )
    folds = (
        0.08
        * torch.sin(5.0 * yy + 3.0 * xx)
        * torch.cos(4.0 * zz - 2.0 * yy)
        * (brain - wm).clamp_min(0.0)
    )
    V = 0.04 + 0.42 * brain + 0.30 * wm - 0.32 * vent + folds
    if regime == "Cortical":
        V = V + 0.11 * torch.sin(9.0 * yy + 7.0 * xx) * torch.cos(6.0 * zz) * (brain - wm).clamp_min(0.0)
    elif regime == "Focal":
        lesion = torch.exp(-((zz - 0.15) ** 2 + (yy - 0.22) ** 2 + (xx + 0.18) ** 2) / 0.035)
        V = V + 0.28 * lesion
    elif regime == "Multiscale":
        V = (
            V
            + 0.09 * torch.sin(8.0 * xx - 5.0 * yy) * brain
            + 0.15 * torch.exp(-((zz + 0.2) ** 2 + (yy - 0.1) ** 2 + xx ** 2) / 0.05)
        )
    V = V.clamp(0.0, 1.0)

    shift = 0.06 * torch.sin(3.5 * zz + 2.5 * yy) * brain + 0.05 * torch.randn(V.shape, generator=g) * brain
    if regime == "Focal":
        shift = shift + 0.18 * torch.exp(-((zz - 0.15) ** 2 + (yy - 0.22) ** 2 + (xx + 0.18) ** 2) / 0.03)
    Y = V + shift

    z0 = torch.randn((1, 8, d, h, w), generator=g)
    u_lll = torch.rand((1, 1, d, h, w), generator=g)
    u_hf = torch.rand((1, 7, d, h, w), generator=g)
    if regime == "Multiscale":
        sig_lll = torch.exp(
            math.log(cfg["sig_lll"][0]) + u_lll * (math.log(cfg["sig_lll"][1]) - math.log(cfg["sig_lll"][0]))
        )
        sig_hf = torch.exp(
            math.log(cfg["sig_hf"][0]) + u_hf * (math.log(cfg["sig_hf"][1]) - math.log(cfg["sig_hf"][0]))
        )
    else:
        sig_lll = cfg["sig_lll"][0] + u_lll * (cfg["sig_lll"][1] - cfg["sig_lll"][0])
        sig_hf = cfg["sig_hf"][0] + u_hf * (cfg["sig_hf"][1] - cfg["sig_hf"][0])
    sigma = torch.cat([sig_lll, sig_hf], dim=1).clamp(0.002, 0.20)

    perm = torch.randperm(3, generator=g).tolist()
    shot_rows = [[0], [0, 1 + perm[0]], [0, 1 + perm[0], 1 + perm[1]]]

    d2, h2 = d // 2, h // 2
    zc = torch.linspace(-1.0, 1.0, d2).view(1, 1, d2, 1, 1, 1)
    yc = torch.linspace(-1.0, 1.0, h2).view(1, 1, 1, h2, 1, 1)
    xc = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, 1, w, 1)
    enc_full = torch.zeros(1, 1, d2, h2, w, 4, 4)
    for q in range(4):
        a, b = q // 2, q % 2
        ph = torch.randn((4,), generator=g) * 0.4
        base = 1.0 + cfg["coil_amp"] * (
            0.45 * torch.sin(1.4 * zc + 0.8 * q)
            + 0.35 * torch.cos(1.6 * yc - 0.7 * q)
            + 0.20 * torch.sin(1.3 * xc + 0.5 * q)
        )
        uv_mod = torch.tensor(
            [1.0 + 0.14 * math.sin(q + 1.1 * m + float(ph[m])) for m in range(4)],
            dtype=torch.float64,
        ).view(1, 1, 1, 1, 1, 4)
        gq = (base * uv_mod).clamp(0.42, 1.58)
        for u_i in range(2):
            for v_i in range(2):
                enc_full[..., q, 2 * u_i + v_i] = 0.5 * ((-1.0) ** (a * u_i + b * v_i)) * gq[..., 2 * u_i + v_i]

    prior_a = torch.randn((1, 8, d, h, w), generator=g) * 0.35
    prior_b = torch.randn((1, 8, d, h, w), generator=g) * 0.35
    prior_logit = torch.randn((1, 8, d, h, w), generator=g) * 0.30
    band_cal = (
        torch.tensor([1.0, -0.2, -0.2, -0.3, -0.3, -0.4, -0.4, -0.5], dtype=torch.float64).view(1, 8)
        + torch.randn((1, 8), generator=g) * 0.15
    )
    freqs = [2.1, 3.6, 4.7, 5.2]
    phases = [float(torch.rand((), generator=g)) * 2.0 * math.pi for _ in range(4)]
    depth = torch.linspace(-1.0, 1.0, d, dtype=torch.float64).view(1, 1, d, 1, 1)

    return {
        "regime": regime,
        "study_idx": study_idx,
        "shape": shape,
        "V": V,
        "Y": Y,
        "z0": z0,
        "sigma": sigma,
        "shot_rows": shot_rows,
        "enc_full": enc_full,
        "prior_a": prior_a,
        "prior_b": prior_b,
        "prior_logit": prior_logit,
        "band_cal": band_cal,
        "freqs": freqs,
        "phases": phases,
        "depth": depth,
        "cfg": cfg,
    }


def build_scored_study(regime: str, study_idx: int) -> dict[str, Any]:
    cfg = _REGIME_CONFIGS[regime]
    seed = 71001 + REGIMES.index(regime) * 137 + study_idx * 29
    return _build_study_from_cfg(regime, study_idx, cfg["shapes"][study_idx], cfg, seed)


def build_edge_study(name: str, shape: tuple[int, int, int], seed: int) -> dict[str, Any]:
    cfg = dict(_REGIME_CONFIGS["Standard"])
    return _build_study_from_cfg(name, 0, shape, cfg, seed)


def make_shot_tensors(study: dict[str, Any], shot_idx: int, dwt_fn: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (encoding, acquired, observed) for shot_idx in {0, 1, 2}."""
    z0 = study["z0"]
    d, h, _ = z0.shape[2:]
    d2, h2 = d // 2, h // 2
    enc = torch.zeros_like(study["enc_full"])
    acq = torch.zeros_like(z0, dtype=torch.bool)
    for q in study["shot_rows"][shot_idx]:
        enc[..., q, :] = study["enc_full"][..., q, :]
        u_i, v_i = q // 2, q % 2
        acq[:, :, u_i * d2 : (u_i + 1) * d2, v_i * h2 : (v_i + 1) * h2, :] = True
    ty_b = to_blocks(torch.cat(dwt_fn(study["Y"]), dim=1))
    obs = from_blocks(torch.matmul(enc, ty_b.unsqueeze(-1)).squeeze(-1))
    return enc, acq, obs


def make_velocity_service(study: dict[str, Any], op: ConditionalOperator):
    """Build deterministic private smooth two-mode velocity & log-variance service."""
    cfg = study["cfg"]
    pa = study["prior_a"]
    pb = study["prior_b"]
    pl = study["prior_logit"]
    bcal = study["band_cal"]
    freqs = study["freqs"]
    phases = study["phases"]
    depth = study["depth"]
    amp_t = cfg["amp_t"]
    amp_h = cfg["amp_h"]
    amp_s = cfg["amp_state"]
    log_t = cfg["log_t"]
    log_base = cfg["log_base"]
    log_h = cfg["log_h"]

    def service(t: float, x: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tau = math.log(1.004 / (1.004 - t))
        u = op.u_from_x(t, x)
        u_full = from_blocks(torch.matmul(op.V, u.unsqueeze(-1)).squeeze(-1))
        u_s = torch.tanh(u_full / 2.5)
        nbr = torch.tanh(spatial_neighbors(x))
        hf_e = torch.sqrt(torch.sum(x[:, 1:] ** 2, dim=1, keepdim=True) + 1e-4)
        hf_s = torch.tanh(hf_e)

        m1 = x.mean(dim=(2, 3, 4), keepdim=True)
        xc = x - m1
        m2 = (xc ** 2).mean(dim=(2, 3, 4), keepdim=True) + 0.08
        xn = xc / torch.sqrt(m2)
        m3 = torch.tanh((xn ** 3).mean(dim=(2, 3, 4), keepdim=True) * 0.25)
        m4 = torch.tanh(((xn ** 4).mean(dim=(2, 3, 4), keepdim=True) - 3.0) * 0.12)
        h_s = torch.tanh(history)

        f0 = math.sin(freqs[0] * tau + phases[0])
        f1 = math.cos(freqs[1] * tau + phases[1])
        f2 = math.sin(freqs[2] * tau + phases[2])
        f3 = math.cos(freqs[3] * tau + phases[3])
        f3s = math.sin(freqs[3] * tau + phases[3] + 0.7)
        env = 0.22 + 0.78 * (tau / _TAU_MAX)

        logit = pl + amp_s * u_s + 0.24 * h_s - 0.16 * hf_s + 0.20 * depth + 0.12 * m3 + 0.10 * f0
        pm = torch.sigmoid(logit)
        dA = pa + 0.18 * nbr + amp_h * h_s + 0.08 * m4 + (amp_t * env) * (0.20 * f0 + 0.30 * f1 + 0.50 * f2 + 0.85 * f3)
        dB = pb - 0.16 * u_s - 0.85 * amp_h * h_s - 0.08 * m1 + (amp_t * env) * (-0.20 * f0 + 0.35 * f2 - 0.85 * f3s)
        delta = 1.24 * torch.tanh((pm * dA + (1.0 - pm) * dB) / 1.24)
        v = op.velocity(t, x, delta)

        l_raw = (
            log_base
            + bcal
            + 0.10 * torch.tanh(m1.view(1, 8))
            + 0.06 * torch.log(m2.view(1, 8))
            + 0.05 * m3.view(1, 8)
            + 0.03 * m4.view(1, 8)
            + log_h * h_s.mean(dim=(2, 3, 4))
            + log_t * (0.25 * f1 + 0.45 * f2 + 0.85 * f3)
        )
        logs = 9.5 * torch.tanh(l_raw / 9.5)
        return v, logs

    return service
