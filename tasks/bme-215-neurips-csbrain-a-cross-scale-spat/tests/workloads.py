"""Deterministic adversarial hidden workloads strictly obeying CONTRACT.md."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from ref_firmware import LABEL_TO_IDX, ReferenceFirmware

# 10-20 approximate 2D scalp coordinates in LABELS acquisition order
SCALP_COORDS = torch.tensor(
    [
        [-0.31,  0.95], [ 0.31,  0.95],  # Fp1, Fp2
        [-0.45,  0.55], [ 0.45,  0.55],  # F3, F4
        [-0.55,  0.00], [ 0.55,  0.00],  # C3, C4
        [-0.45, -0.55], [ 0.45, -0.55],  # P3, P4
        [-0.31, -0.95], [ 0.31, -0.95],  # O1, O2
        [-0.81,  0.59], [ 0.81,  0.59],  # F7, F8
        [-1.00,  0.00], [ 1.00,  0.00],  # T3, T4
        [-0.81, -0.59], [ 0.81, -0.59],  # T5, T6
        [ 0.00,  0.55], [ 0.00,  0.00], [ 0.00, -0.55],  # Fz, Cz, Pz
    ],
    dtype=torch.float32,
)

REGION_GROUPS = {
    "L_hemi": [LABEL_TO_IDX[c] for c in ["Fp1", "F7", "F3", "C3", "T3", "T5", "P3", "O1"]],
    "R_hemi": [LABEL_TO_IDX[c] for c in ["Fp2", "F8", "F4", "C4", "T4", "T6", "P4", "O2"]],
    "post":   [LABEL_TO_IDX[c] for c in ["P3", "Pz", "P4", "O1", "O2", "T5", "T6"]],
    "ant":    [LABEL_TO_IDX[c] for c in ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"]],
}

# Ten hidden clinical/physical regimes (0..9):
#   Moderate 5: {0, 2, 3, 6, 8} -> W<=0.119, D<=0.760, S<=0.113, B<=0.131, Z<=0.063
#   Stress   5: {1, 4, 5, 7, 9} -> W<=0.190, D<=0.760, S<=0.113, B<=0.209, Z<=0.063
#   Global Mean                 -> W<=0.130, D<=0.666, S<=0.0845, B<=0.144, Z<=0.0500
# Fields: (rid, name, seed, N, K, width, floor_val, sigma, out_rate, out_amp, env_mode, freq_mode, drop_mode)
REGIME_SPECS: List[Tuple] = [
    (0, "posterior_alpha_asymmetric",   8200,  6, 12, 0.36, 0.029, 0.050, 0.025, 6.0, "smooth",  "alpha",     "mod_post_front"),
    (1, "hemispheric_outage_impulses",  8201,  6, 16, 0.33, 0.031, 0.055, 0.045, 9.0, "burst",   "broad",     "hard_hemi"),
    (2, "short_frontal_mu_burst",       8202,  4, 12, 0.34, 0.029, 0.050, 0.030, 6.5, "burst",   "theta_mu",  "mod_alt_fc"),
    (3, "mod5_tail_sleep_spindles",     8203,  8, 15, 0.36, 0.028, 0.050, 0.025, 6.5, "spindle", "spindle",   "mod_stagger"),
    (4, "long_overcomplete_blackout",   8204, 12, 18, 0.36, 0.030, 0.055, 0.040, 8.5, "surge",   "broad",     "hard_multi_reg"),
    (5, "ultrashort_halfcap_gap",       8205,  3, 10, 0.34, 0.030, 0.045, 0.025, 7.5, "burst",   "beta",      "hard_half_cap"),
    (6, "ten_sec_multiband_drift",      8206, 10, 16, 0.36, 0.029, 0.050, 0.025, 6.5, "smooth",  "multiband", "mod_drift"),
    (7, "max_horizon_ictal_surge",      8207, 15, 20, 0.39, 0.030, 0.055, 0.040, 9.0, "ictal",   "broad",     "hard_long"),
    (8, "beta_gamma_regional_clusters", 8208,  7, 14, 0.34, 0.029, 0.050, 0.025, 7.0, "spindle", "beta",      "mod_clusters"),
    (9, "bipolar_chain_knockout_noise", 8209,  9, 18, 0.34, 0.032, 0.055, 0.045, 9.5, "surge",   "multiband", "hard_chains"),
]


def generate_conformance_probes() -> List[Dict]:
    """Build firmware conformance probes covering N=1..15, mod-5 tails, masks, and zero patches."""
    probes = []
    # (name, seed, N, mask_kind)
    specs = [
        ("n1_unmasked",         4101,  1, "none"),
        ("n2_all_false_mask",   4102,  2, "all_false"),
        ("n4_sub5_masked",      4103,  4, "random_30"),
        ("n5_exact_mod5",       4104,  5, "random_25"),
        ("n6_short_tail_1",     4105,  6, "none"),
        ("n7_short_tail_2",     4106,  7, "random_35"),
        ("n10_two_windows",     4107, 10, "non_identity_chans"),
        ("n12_short_tail_zero", 4108, 12, "zero_patch_and_mask"),
        ("n15_max_length",      4109, 15, "random_20"),
    ]
    for name, seed, n_sec, kind in specs:
        g = torch.Generator().manual_seed(seed)
        x = 0.25 * torch.randn(1, 19, n_sec, 200, generator=g, dtype=torch.float32)
        x = x - x.mean(dim=1, keepdim=True)
        probe = torch.randn(1, 19, n_sec, 200, generator=g, dtype=torch.float32)
        if kind == "none":
            mask = None
        elif kind == "all_false":
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
        elif kind == "random_30":
            mask = torch.rand(1, 19, n_sec, generator=g) < 0.30
        elif kind == "random_25":
            mask = torch.rand(1, 19, n_sec, generator=g) < 0.25
        elif kind == "random_35":
            mask = torch.rand(1, 19, n_sec, generator=g) < 0.35
        elif kind == "random_20":
            mask = torch.rand(1, 19, n_sec, generator=g) < 0.20
        elif kind == "non_identity_chans":
            # Mask specifically channels where ORDER[i] != i across all regions
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            for ch in [1, 4, 5, 8, 9, 10, 12, 16, 17, 18]:
                mask[0, ch, ch % n_sec] = True
                mask[0, ch, (ch + 3) % n_sec] = True
        elif kind == "zero_patch_and_mask":
            # Include both an explicit all-zero unmasked patch (tests abs(rfft(0)) grad==0) and masked patches
            x[0, 3, 2, :] = 0.0
            x[0, 14, 7, :] = 0.0
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            mask[0, :, 5] = True  # entire patch 5 masked across all 19 channels
            mask[0, 5, 0] = True
            mask[0, 11, 11] = True
        else:
            raise ValueError(kind)
        probes.append({"name": name, "N": n_sec, "x": x, "mask": mask, "probe": probe})
    return probes


def _build_dropout_mask(N: int, drop_mode: str) -> torch.Tensor:
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    if drop_mode == "mod_post_front":
        for ch in [LABEL_TO_IDX[c] for c in ["P3", "O1", "T5", "Pz", "O2"]]:
            lost[0, ch, 0:4] = True
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F3", "F7", "Fz", "C3"]]:
            lost[0, ch, 3:6] = True
    elif drop_mode == "hard_hemi":
        for ch in REGION_GROUPS["L_hemi"][:7]:
            lost[0, ch, 0:4] = True
        for ch in REGION_GROUPS["R_hemi"][:7]:
            lost[0, ch, 2:6] = True
    elif drop_mode == "mod_alt_fc":
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F3", "F7", "C3", "T3", "Fz"]]:
            lost[0, ch, 0:2] = True
        for ch in [LABEL_TO_IDX[c] for c in ["Fp2", "F4", "F8", "C4", "T4", "Cz"]]:
            lost[0, ch, 2:4] = True
    elif drop_mode == "mod_stagger":
        for ch in [LABEL_TO_IDX[c] for c in ["C3", "P3", "Pz", "Cz", "O1"]]:
            lost[0, ch, 0:4] = True
        for ch in [LABEL_TO_IDX[c] for c in ["F3", "F7", "T3", "T5", "Fp1"]]:
            lost[0, ch, 3:7] = True
        for ch in [LABEL_TO_IDX[c] for c in ["C4", "P4", "O2", "T6", "T4"]]:
            lost[0, ch, 5:8] = True
    elif drop_mode == "hard_multi_reg":
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F7", "F3", "T3", "C3", "Fz"]]:
            lost[0, ch, 0:5] = True
        for ch in [LABEL_TO_IDX[c] for c in ["P3", "Pz", "P4", "O1", "O2", "T5", "T6"]]:
            lost[0, ch, 4:9] = True
        for ch in [LABEL_TO_IDX[c] for c in ["Fp2", "F8", "F4", "T4", "C4", "T6"]]:
            lost[0, ch, 7:12] = True
    elif drop_mode == "hard_half_cap":
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F7", "T3", "T5", "O1", "F3", "C3", "P3"]]:
            lost[0, ch, 0:2] = True
        for ch in [LABEL_TO_IDX[c] for c in ["Fp2", "F8", "T4", "T6", "O2", "F4", "C4", "P4"]]:
            lost[0, ch, 1:3] = True
    elif drop_mode == "mod_drift":
        groups = [
            ["F7", "T3", "T5", "C3", "P3"],
            ["F8", "T4", "T6", "C4", "P4"],
            ["Fp1", "Fp2", "F3", "F4", "Fz"],
            ["P3", "Pz", "P4", "O1", "O2"],
        ]
        for p in range(N):
            for c in groups[(p // 2) % 4]:
                lost[0, LABEL_TO_IDX[c], p] = True
            if p % 3 == 1:
                lost[0, LABEL_TO_IDX["Cz"], p] = True
    elif drop_mode == "hard_long":
        for ch in REGION_GROUPS["ant"][:6]:
            lost[0, ch, 0:6] = True
        for ch in REGION_GROUPS["post"][:6]:
            lost[0, ch, 4:10] = True
        for ch in REGION_GROUPS["L_hemi"][:6]:
            lost[0, ch, 8:13] = True
        for ch in REGION_GROUPS["R_hemi"][:6]:
            lost[0, ch, 11:15] = True
    elif drop_mode == "mod_clusters":
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F3", "C3", "Fz", "F7"]]:
            lost[0, ch, 0:4] = True
        for ch in [LABEL_TO_IDX[c] for c in ["P4", "O2", "T6", "C4", "Pz"]]:
            lost[0, ch, 3:7] = True
    elif drop_mode == "hard_chains":
        for ch in [LABEL_TO_IDX[c] for c in ["Fp1", "F7", "T3", "T5", "O1", "C3", "P3"]]:
            lost[0, ch, 0:5] = True
        for ch in [LABEL_TO_IDX[c] for c in ["Fp2", "F4", "C4", "P4", "O2", "F8", "T4"]]:
            lost[0, ch, 4:9] = True
    elif drop_mode == "boundary_extreme":
        # Patch 0: 18 lost (only 1 visible); Patch 1: 1 lost (18 visible)
        lost[0, 1:, 0] = True
        lost[0, 7, 1] = True
    elif drop_mode == "boundary_k40":
        for ch in [0, 2, 4, 6, 8, 10]:
            lost[0, ch, 0] = True
        for ch in [1, 3, 5, 7, 9, 11]:
            lost[0, ch, 1] = True
    else:
        raise ValueError(f"Unknown drop_mode: {drop_mode}")

    for p in range(N):
        n_lost = int(lost[0, :, p].sum().item())
        assert 1 <= n_lost <= 18, f"drop_mode={drop_mode} patch {p}: n_lost={n_lost}"
    return lost


def build_recording(spec: Tuple, fw: ReferenceFirmware) -> Dict:
    rid, name, seed, N, K, width, floor_val, sigma, out_rate, out_amp, env_mode, freq_mode, drop_mode = spec
    g = torch.Generator().manual_seed(seed)
    T = 200 * N
    F_bins = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_bins, dtype=torch.float32)

    base_idx = torch.randperm(19, generator=g)
    centers = torch.zeros(K, 2, dtype=torch.float32)
    for k in range(K):
        if k < 19:
            centers[k] = SCALP_COORDS[base_idx[k]] + 0.14 * torch.randn(2, generator=g)
        else:
            ang = 2.0 * math.pi * torch.rand(1, generator=g).item()
            rad = 0.2 + 0.75 * math.sqrt(torch.rand(1, generator=g).item())
            centers[k] = torch.tensor([rad * math.cos(ang), rad * math.sin(ang)], dtype=torch.float32)

    w_k = width * (0.85 + 0.30 * torch.rand(K, generator=g))
    d2 = ((SCALP_COORDS[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    signs = torch.where(torch.rand(K, generator=g) > 0.5, 1.0, -1.0)
    field = torch.exp(-d2 / (2.0 * w_k[None, :] ** 2)) * signs[None, :]
    for k in range(K):
        if k % 3 == 0:
            theta = 2.0 * math.pi * torch.rand(1, generator=g).item()
            proj = (SCALP_COORDS[:, 0] - centers[k, 0]) * math.cos(theta) + (
                SCALP_COORDS[:, 1] - centers[k, 1]
            ) * math.sin(theta)
            field[:, k] = proj * torch.exp(-d2[:, k] / (2.0 * (w_k[k] * 1.15) ** 2))
    field = field - field.mean(dim=0, keepdim=True)
    field = field / (field.norm(dim=0, keepdim=True) + 1e-8) * 1.35

    spectrum = torch.zeros(K, F_bins, dtype=torch.float32)
    for k in range(K):
        if freq_mode == "alpha":
            f0 = 8.5 + (k % 5) * 1.3 + (11.0 if k % 4 == 0 else 0.0)
            bw = 1.6 + (k % 3) * 0.8
            s = 0.85 / (1.0 + (freqs / 4.8) ** 1.45) + 2.7 * torch.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        elif freq_mode == "theta_mu":
            f0 = 6.0 + (k % 4) * 2.5 + (9.5 if k % 3 == 0 else 0.0)
            bw = 1.8 + (k % 3) * 0.9
            s = 0.80 / (1.0 + (freqs / 5.2) ** 1.35) + 2.5 * torch.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        elif freq_mode == "spindle":
            f0 = 12.0 + (k % 4) * 1.5 if k % 2 == 0 else 5.0 + (k % 3) * 3.0
            bw = 1.6 + (k % 3) * 0.7
            s = 0.78 / (1.0 + (freqs / 4.8) ** 1.45) + 2.9 * torch.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        elif freq_mode == "beta":
            f0 = 14.0 + (k % 6) * 2.4
            bw = 2.2 + (k % 3) * 1.0
            s = 0.65 / (1.0 + (freqs / 6.0) ** 1.30) + 2.5 * torch.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        else:
            f0 = 7.5 + (k * 2.7) % 20.5
            bw = 1.9 + (k % 3) * 1.0
            s = 0.75 / (1.0 + (freqs / 5.5) ** 1.40) + 2.4 * torch.exp(-0.5 * ((freqs - f0) / bw) ** 2)
        s = s + 0.30 * torch.exp(-0.5 * ((freqs - 25.0) / 7.5) ** 2)
        s[0] = 0.0
        w_var = (s[0] ** 2 + s[-1] ** 2 + 2.0 * (s[1:-1] ** 2).sum()) / T
        spectrum[k] = s / math.sqrt(w_var.item())

    t_grid = torch.linspace(0.0, float(N), T, dtype=torch.float32)
    envelope = torch.zeros(K, T, dtype=torch.float32)
    scale_base = 0.145 / math.sqrt(K / 12.0)
    for k in range(K):
        ph = 2.0 * math.pi * torch.rand(1, generator=g).item()
        if env_mode == "smooth":
            rate = 0.20 + 0.12 * (k % 4)
            e = scale_base * (0.40 + 0.60 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * rate * t_grid + ph)))
        elif env_mode == "burst":
            t0 = (0.15 + 0.70 * torch.rand(1, generator=g).item()) * N
            dur = 0.45 + 0.40 * torch.rand(1, generator=g).item()
            e = scale_base * (0.28 + 1.18 * torch.exp(-0.5 * ((t_grid - t0) / dur) ** 2))
        elif env_mode == "spindle":
            t0 = (0.15 + 0.70 * torch.rand(1, generator=g).item()) * N
            t1 = (0.15 + 0.70 * torch.rand(1, generator=g).item()) * N
            e = scale_base * (
                0.32
                + 0.92 * torch.exp(-0.5 * ((t_grid - t0) / 0.55) ** 2)
                + 0.78 * torch.exp(-0.5 * ((t_grid - t1) / 0.65) ** 2)
            )
        elif env_mode == "surge":
            t0 = (0.20 + 0.60 * torch.rand(1, generator=g).item()) * N
            e = scale_base * (
                0.32 + 1.12 * torch.sigmoid(4.0 * (t_grid - t0)) * torch.sigmoid(4.0 * (t0 + 2.2 - t_grid))
            )
        else:
            t0 = (0.15 + 0.65 * torch.rand(1, generator=g).item()) * N
            e = scale_base * (
                0.28
                + 1.08
                * torch.exp(-0.5 * ((t_grid - t0) / 1.4) ** 2)
                * (0.65 + 0.35 * torch.sin(2.0 * math.pi * 0.8 * t_grid + ph))
            )
        envelope[k] = e

    floor = torch.full((F_bins,), floor_val, dtype=torch.float32)

    for _ in range(40):
        u = torch.randn(K, T, generator=g)
        z = torch.fft.irfft(torch.fft.rfft(u, dim=-1) * spectrum, n=T, dim=-1)
        src = envelope * z
        w = torch.randn(19, T, generator=g)
        eta = torch.fft.irfft(torch.fft.rfft(w, dim=-1) * floor, n=T, dim=-1)
        x = field @ src + eta
        x = x - x.mean(dim=0, keepdim=True)
        if x.abs().max().item() <= 0.88:
            break
    else:
        raise RuntimeError(f"Failed to sample bounded recording for regime {rid}")

    complete = x.reshape(1, 19, N, 200).contiguous()
    lost = _build_dropout_mask(N, drop_mode)
    raw = complete.clone()
    raw[lost] = 0.0

    with torch.no_grad():
        intact_backup = fw.forward(complete)[..., :16].contiguous()

    packet = intact_backup + sigma * torch.randn(intact_backup.shape, generator=g, dtype=torch.float32)
    out_mask = torch.rand(packet.shape, generator=g) < out_rate
    signs_o = torch.where(torch.rand(packet.shape, generator=g) > 0.5, 1.0, -1.0)
    mags_o = out_amp * (0.6 + 0.8 * torch.rand(packet.shape, generator=g))
    packet = (packet + out_mask.float() * signs_o * mags_o).contiguous()

    return {
        "rid": rid,
        "name": name,
        "N": N,
        "K": K,
        "complete": complete,
        "raw": raw,
        "lost": lost,
        "field": field.contiguous(),
        "spectrum": spectrum.contiguous(),
        "envelope": envelope.contiguous(),
        "floor": floor.contiguous(),
        "packet": packet,
        "sigma": float(sigma),
        "intact_backup": intact_backup,
    }


def generate_boundary_cases(fw: ReferenceFirmware) -> List[Dict]:
    specs = [
        (100, "boundary_min_n2_k4_extreme_mask", 9100, 2,  4, 0.36, 0.025, 0.050, 0.020, 6.0, "smooth", "alpha", "boundary_extreme"),
        (101, "boundary_min_n2_max_k40",         9101, 2, 40, 0.35, 0.025, 0.050, 0.025, 6.0, "burst",  "broad", "boundary_k40"),
    ]
    return [build_recording(s, fw) for s in specs]
