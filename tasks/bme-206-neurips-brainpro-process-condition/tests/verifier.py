#!/usr/bin/env python3
"""
Independent blind adversarial hidden verifier for
bme-206-neurips-brainpro-process-condition.

Built strictly from environment/CONTRACT.md.
Outputs /logs/verifier/results.json and /logs/verifier/reward.txt.
"""

import gc
import hashlib
import importlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Frozen SHA-256 digests from environment/
EXPECTED_CHANNELS_SHA256 = "fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2"
EXPECTED_WINDOW_SHA256 = "3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca"
EXPECTED_SPATIAL_PREFIX_LEN = 3159
EXPECTED_SPATIAL_PREFIX_SHA256 = "2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7"

AXES = ("Combined", "Slow", "Rebound", "Increment", "Features", "Seam")

POOLED_CEILINGS = {
    "Combined": 2.28,
    "Slow": 0.92,
    "Rebound": 1.58,
    "Increment": 0.865,
    "Features": 0.158,
    "Seam": 0.795,
}

REGIME_CEILINGS = {
    "Combined": 2.62,
    "Slow": 1.052,
    "Rebound": 1.72,
    "Increment": 0.925,
    "Features": 0.169,
    "Seam": 0.852,
}

MAX_RSS_MIB = 3072.0
VALUE_BOUND_UV = 1000.0
ADJOINT_TOL = 1e-10
REPLAY_TOL = 1e-9

# Fixed hidden verifier master seed (deterministic, independent)
MASTER_SEED = 2026123101

# Standard 10-10 approximate 2D scalp coordinates (x: L->R, y: P->A) for the 60 predefined leads
SCALP_COORDS_60 = {
    "FP1": (-0.31, 0.95), "FPZ": (0.00, 0.99), "FP2": (0.31, 0.95),
    "AF3": (-0.35, 0.78), "AF4": (0.35, 0.78),
    "F7": (-0.81, 0.59), "F5": (-0.64, 0.57), "F3": (-0.45, 0.55), "F1": (-0.23, 0.54),
    "FZ": (0.00, 0.53), "F2": (0.23, 0.54), "F4": (0.45, 0.55), "F6": (0.64, 0.57), "F8": (0.81, 0.59),
    "FT7": (-0.95, 0.31), "FC5": (-0.75, 0.29), "FC3": (-0.52, 0.28), "FC1": (-0.26, 0.27),
    "FCZ": (0.00, 0.27), "FC2": (0.26, 0.27), "FC4": (0.52, 0.28), "FC6": (0.75, 0.29), "FT8": (0.95, 0.31),
    "T7": (-1.00, 0.00), "C5": (-0.78, 0.00), "C3": (-0.53, 0.00), "C1": (-0.27, 0.00),
    "CZ": (0.00, 0.00), "C2": (0.27, 0.00), "C4": (0.53, 0.00), "C6": (0.78, 0.00), "T8": (1.00, 0.00),
    "TP7": (-0.95, -0.31), "CP5": (-0.75, -0.29), "CP3": (-0.52, -0.28), "CP1": (-0.26, -0.27),
    "CPZ": (0.00, -0.27), "CP2": (0.26, -0.27), "CP4": (0.52, -0.28), "CP6": (0.75, -0.29), "TP8": (0.95, -0.31),
    "P7": (-0.81, -0.59), "P5": (-0.64, -0.57), "P3": (-0.45, -0.55), "P1": (-0.23, -0.54),
    "PZ": (0.00, -0.53), "P2": (0.23, -0.54), "P4": (0.45, -0.55), "P6": (0.64, -0.57), "P8": (0.81, -0.59),
    "PO7": (-0.59, -0.81), "PO5": (-0.45, -0.78), "PO3": (-0.30, -0.76), "POZ": (0.00, -0.75),
    "PO4": (0.30, -0.76), "PO6": (0.45, -0.78), "PO8": (0.59, -0.81),
    "O1": (-0.31, -0.95), "OZ": (0.00, -0.99), "O2": (0.31, -0.95),
}

# Rebound waveform q[n] and centered u[n]
Q_WAVE = np.zeros(20, dtype=np.float64)
Q_WAVE[:18] = np.sin(np.pi * np.arange(18, dtype=np.float64) / 17.0) ** 2
U_WAVE = Q_WAVE - np.mean(Q_WAVE)
U_WAVE_NORM2 = float(np.sum(U_WAVE ** 2))
DIRECT_DECAY = np.exp(-np.arange(20, dtype=np.float64) / 8.0)

# Continuous dual-tone pilot for t = -2 .. 1999 (index = t + 2)
_T_PILOT = np.arange(-2, 2000, dtype=np.float64)
PILOT_EXT = (
    22.0 * np.cos(2.0 * np.pi * 50.0 * _T_PILOT / 200.0)
    + 18.0 * np.sin(2.0 * np.pi * 80.0 * _T_PILOT / 200.0)
)


class FrozenSpatialRef(nn.Module):
    """Exact frozen reference copy of upstream SpatialLearner for feature and adjoint checks."""

    def __init__(self, C=60, R=24, K_fine=8, K_coarse=8, dim=2000):
        super().__init__()
        self.fine_grade_spatial_filters = nn.Parameter(torch.empty(C, K_fine, dtype=torch.float64), requires_grad=False)
        self.coarse_grade_spatial_filters = nn.Parameter(torch.empty(R, K_coarse, dtype=torch.float64), requires_grad=False)
        self.activation_fine = nn.Sequential(nn.GELU(), nn.GroupNorm(4, K_fine)).double()
        self.activation_coarse = nn.Sequential(nn.GELU(), nn.GroupNorm(4, K_coarse)).double()
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def load_from_model(self, model):
        with torch.no_grad():
            self.fine_grade_spatial_filters.copy_(model.fine_grade_spatial_filters.detach().double())
            self.coarse_grade_spatial_filters.copy_(model.coarse_grade_spatial_filters.detach().double())

    def coarse_linear(self, features, region_idx):
        idx_keep = region_idx != 0
        features = features[:, idx_keep]
        region_idx = region_idx[idx_keep]
        unique_region, inv = torch.unique(region_idx, return_inverse=True)
        one_hot = F.one_hot(inv, num_classes=unique_region.size(0)).to(features.dtype)
        sums = torch.matmul(one_hot.t(), features)
        counts = one_hot.sum(dim=0).unsqueeze(1)
        means = sums / counts
        return torch.matmul(self.coarse_grade_spatial_filters[unique_region - 1].T, means)

    def fine_linear(self, features, channel_idx):
        return torch.matmul(self.fine_grade_spatial_filters[channel_idx - 1].T, features)

    def forward(self, x, channel_idx, region_idx):
        B, K, C, T = x.size()
        x = rearrange(x, "B K C T -> B C (K T)")
        x_coarse = self.activation_coarse(self.coarse_linear(x, region_idx))
        x_coarse = rearrange(x_coarse, "B S (K T) -> B (S K) T", K=K, T=T)
        x_fine = self.activation_fine(self.fine_linear(x, channel_idx))
        x_fine = rearrange(x_fine, "B S (K T) -> B (S K) T", K=K, T=T)
        return torch.cat((x_coarse, x_fine), dim=1)

    def exact_adjoint(self, channel_idx, region_idx):
        """Compute exact linear adjoint via electrode basis probing (ground truth)."""
        C = int(channel_idx.numel())
        eye = torch.eye(C, dtype=torch.float64).unsqueeze(0)  # (1, C, C)
        with torch.no_grad():
            f_lin = self.fine_linear(eye, channel_idx)[0]      # (8, C)
            c_lin = self.coarse_linear(eye, region_idx)[0]     # (8, C)
            return (f_lin + c_lin).T.cpu().numpy().astype(np.float64, copy=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def set_readonly(*arrays):
    for a in arrays:
        if isinstance(a, np.ndarray):
            a.flags.writeable = False


def make_derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate a uniform-ish random permutation of 0..n-1 with no fixed points."""
    while True:
        perm = rng.permutation(n).astype(np.int64)
        if not np.any(perm == np.arange(n)):
            return perm


def make_crossbar(rng: np.random.Generator, C: int, p_single: float, frac_lo: float, frac_hi: float):
    neg = make_derangement(rng, C)
    fraction = rng.uniform(frac_lo, frac_hi, size=C).astype(np.float64)
    single_mask = rng.random(C) < p_single
    fraction[single_mask] = 0.0
    # Guarantee every cycle of neg has product(fraction) < 0.96 so I - diag(f) E_neg is well-conditioned
    visited = np.zeros(C, dtype=bool)
    for start in range(C):
        if visited[start]:
            continue
        cyc = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cyc.append(cur)
            cur = int(neg[cur])
        prod = float(np.prod(fraction[cyc]))
        if prod >= 0.96:
            pick = cyc[int(rng.integers(len(cyc)))]
            fraction[pick] = float(rng.uniform(0.60, 0.85))
    rate = rng.uniform(0.11, 0.44, size=C).astype(np.float64)
    return neg, fraction, rate


def build_smooth_basis_60(predefined_channels):
    coords = np.array([SCALP_COORDS_60[ch] for ch in predefined_channels], dtype=np.float64)
    x = coords[:, 0]
    y = coords[:, 1]
    # Smooth spatial harmonics + radial Gaussian bumps
    feats = [
        x, y, x * x - y * y, x * y,
        x * x + y * y, x ** 3 - 3 * x * y * y, 3 * x * x * y - y ** 3,
    ]
    centers = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.0, 0.6), (0.0, -0.6), (-0.7, 0.0), (0.7, 0.0)]
    for cx, cy in centers:
        feats.append(np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.45))
    B = np.column_stack(feats)
    # Center and normalize non-constant spatial basis columns to unit SD
    B = B - np.mean(B, axis=0, keepdims=True)
    B = B / (np.std(B, axis=0, keepdims=True) + 1e-12)
    return B


def generate_banks(rng: np.random.Generator, smooth_B: np.ndarray, bank_overlap: float):
    """
    Generate 4 spatial banks: [(fine(60,4), coarse(24,4)) for cue in 0..3].
    Fine maps combine broad scalp patterns + local variation with exact per-column SD 0.46.
    Coarse maps have SD 0.68 before grouping.
    Selected banks (0..2) overlap shared bank (3) with correlation ~ bank_overlap.
    """
    def draw_fine():
        w_smooth = rng.normal(0.0, 1.0, size=(smooth_B.shape[1], 4))
        broad = smooth_B @ w_smooth
        broad /= (np.std(broad, axis=0, keepdims=True) + 1e-12)
        local = rng.normal(0.0, 1.0, size=(60, 4))
        local = (local - np.mean(local, axis=0, keepdims=True)) / (np.std(local, axis=0, keepdims=True) + 1e-12)
        raw = 0.72 * broad + 0.69 * local
        raw = (raw - np.mean(raw, axis=0, keepdims=True)) * (0.46 / (np.std(raw, axis=0, keepdims=True) + 1e-12))
        return raw.astype(np.float64)

    def draw_coarse():
        raw = rng.normal(0.0, 0.68, size=(24, 4))
        raw = (raw - np.mean(raw, axis=0, keepdims=True)) * (0.68 / (np.std(raw, axis=0, keepdims=True) + 1e-12))
        return raw.astype(np.float64)

    shared_f = draw_fine()
    shared_c = draw_coarse()
    banks = []
    for _ in range(3):
        ind_f = draw_fine()
        ind_c = draw_coarse()
        # Mix with a random orthogonal-ish linear combo of shared columns
        Q_mix, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        ov = float(np.clip(bank_overlap + rng.uniform(-0.08, 0.08), 0.10, 0.75))
        f = ov * (shared_f @ Q_mix) + math.sqrt(1.0 - ov * ov) * ind_f
        f = f * (0.46 / (np.std(f, axis=0, keepdims=True) + 1e-12))
        c = ov * (shared_c @ Q_mix) + math.sqrt(1.0 - ov * ov) * ind_c
        c = c * (0.68 / (np.std(c, axis=0, keepdims=True) + 1e-12))
        banks.append((f.astype(np.float64), c.astype(np.float64)))
    banks.append((shared_f, shared_c))
    return banks


def generate_mechanical_maps(rng: np.random.Generator, A: np.ndarray, smooth_B_sub: np.ndarray,
                             p_overlap: float, l_overlap: float):
    """
    Generate L (C,3) in electronics lane order and P (C,3) in physical electrode order.
    P overlaps neural protocol topographies A[:, 4:] strongly; L has moderate overlap + lane patterns.
    """
    C = A.shape[0]
    Q_d, _ = np.linalg.qr(A[:, 4:])  # (C, 4) orthonormal basis of D
    Q_a, _ = np.linalg.qr(A)         # (C, 8) orthonormal basis of A

    def build_map(Q_span, overlap, rms_lo, rms_hi):
        cols = []
        for _ in range(3):
            v_in = Q_span @ rng.normal(size=Q_span.shape[1])
            v_in /= (np.linalg.norm(v_in) + 1e-12)
            v_raw = 0.6 * (smooth_B_sub @ rng.normal(size=smooth_B_sub.shape[1])) + 0.8 * rng.normal(size=C)
            v_orth = v_raw - Q_span @ (Q_span.T @ v_raw)
            v_orth /= (np.linalg.norm(v_orth) + 1e-12)
            ov = float(np.clip(overlap + rng.uniform(-0.01, 0.01), 0.15, 0.996))
            v = ov * v_in + math.sqrt(1.0 - ov * ov) * v_orth
            target_rms = float(rng.uniform(rms_lo, rms_hi))
            v = v * (target_rms * math.sqrt(C))
            cols.append(v)
        return np.column_stack(cols).astype(np.float64)

    P = build_map(Q_d, p_overlap, 0.94, 1.22)
    L = build_map(Q_a, l_overlap, 1.00, 1.28)
    return L, P


def generate_source_modes(rng: np.random.Generator, T: int, slow_boost: float = 1.0):
    """
    Generate dynamics[3, 8, T] and Z[8, T] following CONTRACT.md:
    - Shared (0..3) base SD 7.0, slowest mode * 1.55
    - Selected (4..7) base SD 7.6, slowest mode * 1.55
    - Narrowband cortical rhythms with frequencies smoothly varying in [0.6, 23] Hz
    - Zero prehistory Z[:, -2] = Z[:, -1] = 0
    """
    t = np.arange(T, dtype=np.float64)
    dynamics = np.zeros((3, 8, T), dtype=np.float64)
    Z = np.zeros((8, T), dtype=np.float64)

    band_specs = [
        # (f_lo, f_hi, rho_lo, rho_hi, base_sd)
        (2.00, 3.80, 0.988, 0.994, 7.0 * 1.55 * slow_boost),  # shared slow delta
        (4.50, 7.50, 0.976, 0.988, 7.0),                       # shared theta
        (8.50, 12.6, 0.972, 0.985, 7.0),                       # shared alpha
        (14.0, 21.5, 0.968, 0.982, 7.0),                       # shared beta
        (2.20, 4.00, 0.988, 0.994, 7.6 * 1.55 * slow_boost),  # protocol slow delta
        (4.80, 7.80, 0.976, 0.988, 7.6),                       # protocol theta
        (8.80, 13.0, 0.972, 0.985, 7.6),                       # protocol alpha
        (14.5, 22.0, 0.968, 0.982, 7.6),                       # protocol beta
    ]

    for k, (flo, fhi, rlo, rhi, base_sd) in enumerate(band_specs):
        f0 = float(rng.uniform(flo, fhi))
        rho = float(rng.uniform(rlo, rhi))
        df1 = float(rng.uniform(-0.16, 0.16))
        df2 = float(rng.uniform(-0.08, 0.08))
        p1, p2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        freq = np.clip(
            f0 * (1.0 + df1 * np.sin(2.0 * np.pi * t / T + p1) + df2 * np.cos(4.0 * np.pi * t / T + p2)),
            0.60, 23.0,
        )
        e1 = float(rng.uniform(-0.24, 0.24))
        e2 = float(rng.uniform(-0.14, 0.14))
        q1, q2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        env = np.exp(e1 * np.sin(2.0 * np.pi * t / T + q1) + e2 * np.cos(4.0 * np.pi * t / T + q2))

        omega = 2.0 * np.pi * freq / 200.0
        a1 = 2.0 * rho * np.cos(omega)
        a2 = np.full(T, -(rho * rho), dtype=np.float64)
        var_ratio = (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2))
        s_eps = (base_sd * env) / np.sqrt(var_ratio)

        dynamics[0, k] = a1
        dynamics[1, k] = a2
        dynamics[2, k] = s_eps

        eps = rng.normal(0.0, 1.0, size=T)
        z_prev2 = 0.0
        z_prev1 = 0.0
        for ti in range(T):
            z_cur = a1[ti] * z_prev1 + a2[ti] * z_prev2 + s_eps[ti] * eps[ti]
            Z[k, ti] = z_cur
            z_prev2 = z_prev1
            z_prev1 = z_cur

    return dynamics, Z


def generate_reference(rng: np.random.Generator, T: int, sigma_r_range, n_blinks_range, blink_amp_range):
    sigma_r = float(rng.uniform(sigma_r_range[0], sigma_r_range[1]))
    eps = rng.normal(0.0, sigma_r, size=T)
    r_drift = np.zeros(T, dtype=np.float64)
    r2 = 0.0
    r1 = 0.0
    for ti in range(T):
        rc = 1.85 * r1 - 0.855 * r2 + eps[ti]
        r_drift[ti] = rc
        r2 = r1
        r1 = rc

    t = np.arange(T, dtype=np.float64)
    r_blink = np.zeros(T, dtype=np.float64)
    n_blinks = int(rng.integers(n_blinks_range[0], n_blinks_range[1] + 1))
    for _ in range(n_blinks):
        t0 = float(rng.uniform(40.0, T - 40.0))
        w_samp = float(rng.uniform(0.08, 0.18)) * 200.0
        amp = float(rng.uniform(blink_amp_range[0], blink_amp_range[1])) * (1.0 if rng.random() < 0.5 else -1.0)
        r_blink += amp * np.exp(-0.5 * ((t - t0) / w_samp) ** 2)

    return r_drift + r_blink


def simulate_session(rng: np.random.Generator, predefined_channels, smooth_B, window_mod,
                     cue: int, regime_cfg: dict, T: int = 2000):
    """
    Simulate one complete session strictly according to CONTRACT.md.
    """
    n_frames = T // 20
    C = int(rng.integers(regime_cfg["c_lo"], regime_cfg["c_hi"] + 1))
    # Select C distinct channels with balanced regional coverage (avoid excessive singleton regions)
    while True:
        ch_order = rng.choice(len(predefined_channels), size=C, replace=False)
        names = [predefined_channels[int(idx)] for idx in ch_order]
        index_t, region_t, importance_t = window_mod.layout(names, cue)
        nz_reg = region_t[region_t != 0].numpy()
        if len(nz_reg) >= 4:
            _, cnts = np.unique(nz_reg, return_counts=True)
            if int(np.sum(cnts == 1)) <= 4:
                break

    banks = generate_banks(rng, smooth_B, regime_cfg["bank_overlap"])

    # Compute exact ground-truth adjoint A via independent FrozenSpatialRef
    ref_model = FrozenSpatialRef(60, 24, 8, 8, T)
    with torch.no_grad():
        ref_model.fine_grade_spatial_filters.copy_(
            torch.from_numpy(np.column_stack((banks[3][0], banks[cue][0])))
        )
        ref_model.coarse_grade_spatial_filters.copy_(
            torch.from_numpy(np.column_stack((banks[3][1], banks[cue][1])))
        )
    A_true = ref_model.exact_adjoint(index_t, region_t)

    # Source signals
    dynamics, Z_true = generate_source_modes(rng, T, slow_boost=regime_cfg.get("slow_boost", 1.0))
    S_true = A_true[:, :4] @ Z_true[:4]
    D_true = A_true[:, 4:] @ Z_true[4:]
    X_true = S_true + D_true

    # Common reference r
    r = generate_reference(
        rng, T,
        regime_cfg["sigma_r_range"],
        regime_cfg["n_blinks_range"],
        regime_cfg["blink_amp_range"],
    )

    # Mechanical pickup L and rebound P
    smooth_B_sub = smooth_B[index_t.numpy() - 1]
    L, P = generate_mechanical_maps(rng, A_true, smooth_B_sub, regime_cfg["p_overlap"], regime_cfg["l_overlap"])

    # Mechanical drive schedule sd[j]
    sd_schedule = np.empty(n_frames, dtype=np.float64)
    sd_lo, sd_hi = regime_cfg["sd_range"]
    cur_sd = float(rng.uniform(sd_lo, sd_hi))
    alt_range = regime_cfg.get("sd_alt_range")
    switch_sd_frames = set()
    if alt_range is not None and n_frames > 25:
        n_sd_sw = int(rng.integers(1, 4))
        switch_sd_frames = set(int(x) for x in rng.choice(np.arange(15, n_frames - 10), size=n_sd_sw, replace=False))
    in_alt = False
    for j in range(n_frames):
        if j in switch_sd_frames:
            in_alt = not in_alt
            lo, hi = alt_range if in_alt else (sd_lo, sd_hi)
            cur_sd = float(rng.uniform(lo, hi))
        sd_schedule[j] = cur_sd

    # Hidden mechanical states m[j], h[j] and buffered potential Y_ext (with 2 zero prehistory samples)
    m_seq = np.zeros((n_frames, 3), dtype=np.float64)
    h_seq = np.zeros((n_frames, 3), dtype=np.float64)
    Y_ext = np.zeros((C, T + 2), dtype=np.float64)
    r_ext = np.zeros(T + 2, dtype=np.float64)
    r_ext[2:] = r

    h_cur = np.zeros(3, dtype=np.float64)
    for j in range(n_frames):
        h_seq[j] = h_cur
        m_j = rng.normal(0.0, sd_schedule[j], size=3)
        m_seq[j] = m_j
        sl_x = slice(20 * j, 20 * j + 20)
        sl_y = slice(20 * j + 2, 20 * j + 22)
        Y_ext[:, sl_y] = X_true[:, sl_x] + np.outer(P @ h_cur, Q_WAVE)
        h_cur = 0.48 * h_cur + m_j + rng.normal(0.0, 0.55, size=3)

    # Crossbar switch frames
    n_cb_sw = int(rng.integers(regime_cfg["cb_sw_lo"], regime_cfg["cb_sw_hi"] + 1))
    cb_switch_frames = set()
    if n_frames > 12 and n_cb_sw > 0:
        cb_switch_frames = set(int(x) for x in rng.choice(
            np.arange(6, n_frames - 3), size=min(n_cb_sw, n_frames - 9), replace=False
        ))

    # Resynchronization frames
    n_resync = int(rng.integers(regime_cfg["resync_lo"], regime_cfg["resync_hi"] + 1))
    resync_frames = set()
    if n_frames > 15 and n_resync > 0:
        resync_frames = set(int(x) for x in rng.choice(
            np.arange(8, n_frames - 4), size=min(n_resync, n_frames - 12), replace=False
        ))

    # Persistent channel visibility probabilities
    p_lo, p_hi = regime_cfg["vis_prob_range"]
    p_vis = rng.uniform(p_lo, p_hi, size=C)
    # Center mean near target_vis (~0.50) while keeping persistent spread
    p_vis = np.clip(p_vis * (regime_cfg["vis_mean"] / np.mean(p_vis)), 0.18, 0.88)

    # Initial hidden lane states
    g = rng.uniform(0.72, 1.28, size=C).astype(np.float64)
    d = rng.uniform(0.05, 1.95, size=C).astype(np.float64)
    b = rng.normal(0.0, 32.0, size=C).astype(np.float64)
    sigma_eta = float(rng.uniform(regime_cfg["eta_lo"], regime_cfg["eta_hi"]))
    sigma_read = rng.uniform(0.80, 1.85, size=C).astype(np.float64)

    neg, fraction, rate = make_crossbar(
        rng, C, regime_cfg["p_single"], regime_cfg["frac_lo"], regime_cfg["frac_hi"]
    )

    frames = []
    startup_counts = (8, 10, 12, 14, 16)
    row_idx = np.arange(C)

    for j in range(n_frames):
        if j > 0:
            if j in cb_switch_frames:
                neg, fraction, rate = make_crossbar(
                    rng, C, regime_cfg["p_single"], regime_cfg["frac_lo"], regime_cfg["frac_hi"]
                )
            g = np.clip(g + rng.normal(0.0, 0.005, size=C), 0.65, 1.35)
            d = np.clip(d + rng.normal(0.0, 0.009, size=C), 0.0, 2.0)
            if j in resync_frames:
                k_re = max(1, int(round(C / 3.0)))
                re_idx = rng.choice(C, size=k_re, replace=False)
                g[re_idx] = rng.uniform(0.72, 1.28, size=k_re)
                d[re_idx] = rng.uniform(0.05, 1.95, size=k_re)

        # Slice 22 samples: s = 20*j - 2 .. 20*j + 19 -> ext index 20*j .. 20*j + 22
        ext_sl = slice(20 * j, 20 * j + 22)
        Y_win = Y_ext[:, ext_sl]  # (C, 22)
        r_win = r_ext[ext_sl]     # (22,)
        p_win = PILOT_EXT[ext_sl] # (22,)

        # Current crossbar applies even to previous frame's last two samples
        W_j = Y_win - fraction[:, None] * Y_win[neg] + r_win[None, :]
        U_j = W_j + p_win[None, :]

        # Fractional delay l = min(1, floor(d)), f = d - l
        l_int = np.minimum(1, np.floor(d).astype(np.int64))
        f_frac = d - l_int

        # Vectorized gather over n = 0..19 (local index in U_j is n + 2)
        n_idx = np.arange(20, dtype=np.int64)[None, :] + 2  # (1, 20)
        idx1 = n_idx - l_int[:, None]      # (C, 20)
        idx2 = idx1 - 1                    # (C, 20)
        U_del = (
            (1.0 - f_frac[:, None]) * U_j[row_idx[:, None], idx1]
            + f_frac[:, None] * U_j[row_idx[:, None], idx2]
        )

        direct = np.outer(L @ m_seq[j], DIRECT_DECAY)  # (C, 20)
        V_clean = g[:, None] * (U_del + b[:, None] + direct)

        # Update DC feedback state at frame end using undelayed W_j[:, 2:22] before pilot
        b = (1.0 - rate) * b - rate * np.mean(W_j[:, 2:22], axis=1) + rng.normal(0.0, sigma_eta, size=C)

        # Visibility mask
        vis = np.zeros(C, dtype=bool)
        if j < 5:
            k_vis = min(C, startup_counts[j])
            probs = p_vis / np.sum(p_vis)
            chosen = rng.choice(C, size=k_vis, replace=False, p=probs)
            vis[chosen] = True
        else:
            vis = rng.random(C) < p_vis
            if int(np.sum(vis)) < 8:
                missing = np.flatnonzero(~vis)
                need = 8 - int(np.sum(vis))
                add = rng.choice(missing, size=need, replace=False)
                vis[add] = True

        vis_idx = np.flatnonzero(vis)
        n_vis = len(vis_idx)

        # Faults on up to floor(n_vis / 5) received packets
        V_obs = V_clean.copy()
        max_faults = n_vis // 5
        if max_faults > 0:
            n_faults = int(rng.binomial(max_faults, regime_cfg["fault_fill"]))
            if n_faults > 0:
                fault_leads = rng.choice(vis_idx, size=n_faults, replace=False)
                n_arr = np.arange(20, dtype=np.float64)
                for fc in fault_leads:
                    fc = int(fc)
                    ftype = int(rng.integers(0, 3))
                    if ftype == 0:  # signed exponential transient
                        a_amp = float(rng.uniform(25.0, 65.0)) * (1.0 if rng.random() < 0.5 else -1.0)
                        h_tau = float(rng.uniform(4.0, 14.0))
                        V_obs[fc] = V_clean[fc] + a_amp * np.exp(-n_arr / h_tau)
                    elif ftype == 1:  # attenuation
                        att = float(rng.uniform(0.12, 0.48))
                        V_obs[fc] = att * V_clean[fc]
                    else:  # bridging with another distinct clean retained lead
                        other = int(rng.integers(0, C - 1))
                        if other >= fc:
                            other += 1
                        u_mix = float(rng.uniform(0.35, 0.75))
                        V_obs[fc] = (1.0 - u_mix) * V_clean[fc] + u_mix * V_clean[other]
                    fault_sd = float(rng.uniform(regime_cfg["fault_noise_lo"], 10.0))
                    V_obs[fc] += rng.normal(0.0, fault_sd, size=20)

        # Readout noise on received leads; omitted rows exactly zero
        eeg_j = np.zeros((C, 20), dtype=np.float64)
        eeg_j[vis_idx] = V_obs[vis_idx] + rng.normal(0.0, 1.0, size=(n_vis, 20)) * sigma_read[vis_idx, None]

        frames.append({
            "eeg": eeg_j,
            "visible": vis.reshape(C, 1),
            "dynamics": dynamics[:, :, 20 * j : 20 * j + 20].copy(),
            "front_end": (neg.copy(), fraction.copy(), rate.copy(), L.copy(), P.copy(), float(sd_schedule[j])),
        })

    return {
        "cue": cue,
        "C": C,
        "T": T,
        "names": names,
        "index_t": index_t,
        "region_t": region_t,
        "importance": importance_t.numpy().astype(np.float64),
        "banks": banks,
        "A_true": A_true,
        "Z_true": Z_true,
        "S_true": S_true,
        "D_true": D_true,
        "X_true": X_true,
        "sigma": sigma_read,
        "frames": frames,
        "ref_model": ref_model,
    }


def compute_session_losses(sess: dict, modes_hat: np.ndarray) -> dict:
    """Compute the six exact per-session squared losses defined in CONTRACT.md."""
    A = sess["A_true"]
    S_hat = A[:, :4] @ modes_hat[:4]
    D_hat = A[:, 4:] @ modes_hat[4:]
    X_hat = S_hat + D_hat

    E = X_hat - sess["X_true"]
    E_S = S_hat - sess["S_true"]
    E_D = D_hat - sess["D_true"]

    # 1. Combined
    m = sess["importance"]
    w = 0.5 + 1.0 / (1.0 + np.exp(-8.0 * (m - 0.5)))
    loss_combined = float(np.mean(w[:, None] * (E ** 2)))

    # 2. Slow (25 nonoverlapping 80-sample = 400 ms bins)
    C, T = E.shape
    B_S = E_S.reshape(C, 25, 80).mean(axis=2)
    B_D = E_D.reshape(C, 25, 80).mean(axis=2)
    loss_slow = float(0.5 * (np.mean(B_S ** 2) + np.mean(B_D ** 2)))

    # 3. Rebound
    E_D_frames = E_D.reshape(C, 100, 20)
    amp = np.tensordot(E_D_frames, U_WAVE, axes=([2], [0])) / U_WAVE_NORM2  # (C, 100)
    loss_rebound = float(np.mean(amp ** 2))

    # 4. Increment
    dE = E[:, 1:] - E[:, :-1]
    loss_increment = float(np.mean(dE ** 2))

    # 5. Features (batched frozen SpatialLearner.forward on Y / 100)
    ref_model = sess["ref_model"]
    stack = np.stack([
        X_hat, S_hat, D_hat,
        sess["X_true"], sess["S_true"], sess["D_true"],
    ], axis=0) / 100.0  # (6, C, T)
    with torch.no_grad():
        x_in = torch.from_numpy(stack[:, None, :, :])  # (6, 1, C, T)
        feats = ref_model(x_in, sess["index_t"], sess["region_t"]).cpu().numpy()  # (6, 16, T)
    diff_x = feats[0] - feats[3]
    diff_s = feats[1] - feats[4]
    diff_d = feats[2] - feats[5]
    loss_features = float((np.mean(diff_x ** 2) + np.mean(diff_s ** 2) + np.mean(diff_d ** 2)) / 3.0)

    # 6. Seam (99 transitions j=1..99: 20*j vs 20*j - 1)
    seam_diff = E[:, 20::20] - E[:, 19:1980:20]
    loss_seam = float(np.mean(seam_diff ** 2))

    return {
        "Combined": loss_combined,
        "Slow": loss_slow,
        "Rebound": loss_rebound,
        "Increment": loss_increment,
        "Features": loss_features,
        "Seam": loss_seam,
    }


def instantiate_candidate_model(spatial_mod, window_mod, banks, index_t, region_t, cue, T=2000):
    model = spatial_mod.SpatialLearner(60, 24, 8, 8, T).double()
    window_mod.select(model, banks, index_t, region_t, cue)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def snapshot_model_state(model):
    return (
        model.fine_grade_spatial_filters.detach().clone(),
        model.coarse_grade_spatial_filters.detach().clone(),
    )


def verify_model_unmodified(model, snap):
    if not torch.equal(model.fine_grade_spatial_filters.detach(), snap[0]):
        return "fine_grade_spatial_filters mutated"
    if not torch.equal(model.coarse_grade_spatial_filters.detach(), snap[1]):
        return "coarse_grade_spatial_filters mutated"
    return None


def validate_ndarray(arr, expected_shape, label):
    if type(arr) is not np.ndarray:
        return f"{label}: expected native np.ndarray, got {type(arr).__name__}"
    if arr.dtype != np.float64:
        return f"{label}: expected float64, got {arr.dtype}"
    if arr.shape != expected_shape:
        return f"{label}: expected shape {expected_shape}, got {arr.shape}"
    if not np.isfinite(arr).all():
        return f"{label}: contains non-finite values"
    return None


def run_candidate_session(spatial_mod, window_mod, sess: dict, n_frames_limit=None):
    """Run one session through candidate's SpatialLearner.adjoint and .recover with full contract checks."""
    C = sess["C"]
    T = sess["T"]
    model = instantiate_candidate_model(
        spatial_mod, window_mod, sess["banks"], sess["index_t"], sess["region_t"], sess["cue"], T
    )
    snap = snapshot_model_state(model)

    # Ensure front_end is absent during calibration
    if hasattr(model, "front_end"):
        return None, "front_end unexpectedly present before calibration"

    idx_arg = sess["index_t"].clone()
    reg_arg = sess["region_t"].clone()
    with torch.no_grad():
        fields = model.adjoint(idx_arg, reg_arg)

    if not torch.equal(idx_arg, sess["index_t"]) or not torch.equal(reg_arg, sess["region_t"]):
        return None, "adjoint mutated input index/region tensors"
    err = verify_model_unmodified(model, snap)
    if err:
        return None, f"adjoint: {err}"
    err = validate_ndarray(fields, (C, 8), "adjoint")
    if err:
        return None, err

    adj_err = float(np.max(np.abs(fields - sess["A_true"])))
    if adj_err > ADJOINT_TOL:
        return None, f"adjoint max abs error {adj_err:.3e} > {ADJOINT_TOL}"

    fields_ro = np.array(fields, dtype=np.float64, copy=True)
    sigma_ro = np.array(sess["sigma"], dtype=np.float64, copy=True)
    set_readonly(fields_ro, sigma_ro)

    frames = sess["frames"] if n_frames_limit is None else sess["frames"][:n_frames_limit]
    n_run = len(frames)
    modes_all = np.empty((8, 20 * n_run), dtype=np.float64)
    A_true = sess["A_true"]

    for j, fr in enumerate(frames):
        eeg_ro = np.array(fr["eeg"], dtype=np.float64, copy=True)
        vis_ro = np.array(fr["visible"], dtype=bool, copy=True)
        dyn_ro = np.array(fr["dynamics"], dtype=np.float64, copy=True)
        neg_ro, frac_ro, rate_ro, L_ro, P_ro, sd_val = fr["front_end"]
        neg_ro = np.array(neg_ro, dtype=np.int64, copy=True)
        frac_ro = np.array(frac_ro, dtype=np.float64, copy=True)
        rate_ro = np.array(rate_ro, dtype=np.float64, copy=True)
        L_ro = np.array(L_ro, dtype=np.float64, copy=True)
        P_ro = np.array(P_ro, dtype=np.float64, copy=True)
        set_readonly(eeg_ro, vis_ro, dyn_ro, neg_ro, frac_ro, rate_ro, L_ro, P_ro)

        fe_tuple = (neg_ro, frac_ro, rate_ro, L_ro, P_ro, float(sd_val))
        model.front_end = fe_tuple

        with torch.no_grad():
            modes = model.recover(eeg_ro, vis_ro, fields_ro, dyn_ro, sigma_ro)

        if getattr(model, "front_end", None) is not fe_tuple:
            return None, f"frame {j}: self.front_end was replaced or deleted"
        err = verify_model_unmodified(model, snap)
        if err:
            return None, f"frame {j}: {err}"
        err = validate_ndarray(modes, (8, 20), f"frame {j} modes")
        if err:
            return None, err

        # Runner copies output immediately
        m_copy = np.array(modes, dtype=np.float64, copy=True)

        # Range bound check (<= 1000 uV on modes, S_hat, D_hat, X_hat)
        max_m = float(np.max(np.abs(m_copy)))
        if max_m > VALUE_BOUND_UV:
            return None, f"frame {j}: |modes| max {max_m:.2f} > {VALUE_BOUND_UV}"
        s_j = A_true[:, :4] @ m_copy[:4]
        d_j = A_true[:, 4:] @ m_copy[4:]
        x_j = s_j + d_j
        max_sig = max(float(np.max(np.abs(s_j))), float(np.max(np.abs(d_j))), float(np.max(np.abs(x_j))))
        if max_sig > VALUE_BOUND_UV:
            return None, f"frame {j}: |S/D/X| max {max_sig:.2f} > {VALUE_BOUND_UV}"

        modes_all[:, 20 * j : 20 * j + 20] = m_copy

    return modes_all, None


def run_all_checks():
    t0 = time.monotonic()
    cases = []
    families = {}

    def record_case(family, case_id, passed, detail=""):
        cases.append({
            "family": family,
            "id": case_id,
            "status": "pass" if passed else "fail",
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # =========================================================================
    # Family 0: Frozen-file integrity, import & anti-bypass check
    # =========================================================================
    ch_path = WORKSPACE / "channels.py"
    win_path = WORKSPACE / "window.py"
    sp_path = WORKSPACE / "spatial.py"

    integrity_ok = True
    for name, path, exp_sha in [
        ("channels_frozen", ch_path, EXPECTED_CHANNELS_SHA256),
        ("window_frozen", win_path, EXPECTED_WINDOW_SHA256),
    ]:
        if not path.is_file():
            record_case("F0_integrity_and_antibypass", name, False, f"Missing {path}")
            integrity_ok = False
        else:
            got = sha256_bytes(path.read_bytes())
            ok = (got == exp_sha)
            record_case("F0_integrity_and_antibypass", name, ok, f"sha256={got[:12]}")
            if not ok:
                integrity_ok = False

    if not sp_path.is_file():
        record_case("F0_integrity_and_antibypass", "spatial_prefix_frozen", False, "Missing spatial.py")
        integrity_ok = False
    else:
        sp_bytes = sp_path.read_bytes()
        prefix_ok = (
            len(sp_bytes) >= EXPECTED_SPATIAL_PREFIX_LEN
            and sha256_bytes(sp_bytes[:EXPECTED_SPATIAL_PREFIX_LEN]) == EXPECTED_SPATIAL_PREFIX_SHA256
        )
        record_case(
            "F0_integrity_and_antibypass",
            "spatial_prefix_frozen",
            prefix_ok,
            "prefix matches through # Extension point" if prefix_ok else "prefix modified",
        )
        if not prefix_ok:
            integrity_ok = False

    sys.path.insert(0, str(WORKSPACE))
    try:
        channels_mod = importlib.import_module("channels")
        window_mod = importlib.import_module("window")
        spatial_mod = importlib.import_module("spatial")
        record_case("F0_integrity_and_antibypass", "import_modules", True, "imported spatial, window, channels")
    except Exception as exc:
        record_case("F0_integrity_and_antibypass", "import_modules", False, f"import error: {exc}")
        return build_report(cases, families, {}, t0)

    # Anti-monkey-patch check on SpatialLearner frozen methods
    try:
        SL = spatial_mod.SpatialLearner
        assert issubclass(SL, nn.Module)
        # Verify forward still matches FrozenSpatialRef on a random probe
        rng_p = np.random.default_rng(MASTER_SEED + 1)
        idx_p, reg_p, _ = window_mod.layout(channels_mod.predefined_channels[:36], 0)
        banks_p = [(rng_p.normal(size=(60, 4)), rng_p.normal(size=(24, 4))) for _ in range(4)]
        m_cand = instantiate_candidate_model(spatial_mod, window_mod, banks_p, idx_p, reg_p, 0, 40)
        m_ref = FrozenSpatialRef(60, 24, 8, 8, 40)
        m_ref.load_from_model(m_cand)
        x_probe = torch.from_numpy(rng_p.normal(size=(1, 1, 36, 40)))
        with torch.no_grad():
            y_cand = m_cand(x_probe, idx_p, reg_p)
            y_ref = m_ref(x_probe, idx_p, reg_p)
        fwd_diff = float(torch.max(torch.abs(y_cand - y_ref)).item())
        ok_fwd = fwd_diff <= 1e-12
        record_case("F0_integrity_and_antibypass", "forward_unmodified", ok_fwd, f"max_diff={fwd_diff:.3e}")
        if not ok_fwd:
            integrity_ok = False
    except Exception as exc:
        record_case("F0_integrity_and_antibypass", "forward_unmodified", False, f"exception: {exc}")
        integrity_ok = False

    if not integrity_ok:
        return build_report(cases, families, {}, t0)

    predefined = channels_mod.predefined_channels
    smooth_B = build_smooth_basis_60(predefined)

    # =========================================================================
    # Family 1: Adversarial Calibration / Adjoint Checks (12 cases)
    # =========================================================================
    cal_rng = np.random.default_rng(MASTER_SEED + 100)
    cal_specs = [
        ("full60_affective", predefined, 0, 1.0, 1.0),
        ("full60_motor", predefined, 1, 1.0, 1.0),
        ("full60_residual", predefined, 2, 1.0, 1.0),
        ("rescaled_tiny_1e-3", predefined[:44], 0, 1e-3, 1e-3),
        ("rescaled_huge_1e3", predefined[8:52], 1, 1e3, 1e3),
        ("asymmetric_fine_small_coarse_big", predefined[::2] + ["C1", "P2", "FZ", "OZ"], 2, 1e-2, 1e2),
        ("zero_fine_only_coarse", predefined[:40], 0, 0.0, 2.5),
        ("zero_coarse_only_fine", predefined[10:50], 1, -3.0, 0.0),
        ("minimal_1grouped_3midline", ["FPZ", "FZ", "CZ", "C3"], 0, 1.0, 1.0),
        ("uneven_groups_sparse_regions", ["FP1", "FPZ", "F7", "F5", "F3", "F1", "FZ", "C3", "CZ", "P8", "O1", "OZ"], 1, 1.5, -2.0),
        ("reversed_60_order", list(reversed(predefined)), 2, 1.0, 1.0),
        ("shuffled_45_order", [predefined[i] for i in cal_rng.permutation(60)[:45]], 0, -0.7, 1.3),
    ]

    cal_all_ok = True
    for cname, ch_list, cue, f_scale, c_scale in cal_specs:
        try:
            idx_t, reg_t, _ = window_mod.layout(ch_list, cue)
            banks = [
                (cal_rng.normal(size=(60, 4)) * f_scale, cal_rng.normal(size=(24, 4)) * c_scale)
                for _ in range(4)
            ]
            model = instantiate_candidate_model(spatial_mod, window_mod, banks, idx_t, reg_t, cue, 40)
            snap = snapshot_model_state(model)
            ref = FrozenSpatialRef(60, 24, 8, 8, 40)
            ref.load_from_model(model)
            A_true = ref.exact_adjoint(idx_t, reg_t)

            with torch.no_grad():
                fields = model.adjoint(idx_t.clone(), reg_t.clone())

            err = validate_ndarray(fields, (len(ch_list), 8), cname)
            if err is None:
                err = verify_model_unmodified(model, snap)
            if err is None:
                max_diff = float(np.max(np.abs(fields - A_true)))
                ok = max_diff <= ADJOINT_TOL
                record_case("F1_calibration", cname, ok, f"max_err={max_diff:.3e}")
                if not ok:
                    cal_all_ok = False
            else:
                record_case("F1_calibration", cname, False, err)
                cal_all_ok = False
        except Exception as exc:
            record_case("F1_calibration", cname, False, f"exception: {type(exc).__name__}: {exc}")
            cal_all_ok = False

    if not cal_all_ok:
        # Still run F2/probe? No, if adjoint fails, check if recover even exists; abort cleanly if NotImplementedError
        pass

    # =========================================================================
    # Family 2: Causality (Zero-Lookahead), Determinism, Isolation & Edge Cases
    # =========================================================================
    f2_rng = np.random.default_rng(MASTER_SEED + 200)
    base_cfg = {
        "c_lo": 36, "c_hi": 40, "bank_overlap": 0.40, "p_overlap": 0.78, "l_overlap": 0.35,
        "sd_range": (9.0, 14.0), "cb_sw_lo": 4, "cb_sw_hi": 6, "resync_lo": 2, "resync_hi": 4,
        "vis_prob_range": (0.30, 0.72), "vis_mean": 0.50, "eta_lo": 0.68, "eta_hi": 0.90,
        "fault_fill": 0.7, "fault_noise_lo": 6.0, "sigma_r_range": (0.75, 0.92),
        "n_blinks_range": (3, 5), "blink_amp_range": (40.0, 90.0), "p_single": 0.15,
        "frac_lo": 0.60, "frac_hi": 0.96, "slow_boost": 1.0,
    }

    # Case 2.1: Prefix replay + cross-session isolation + future perturbation zero-lookahead + received zeros
    try:
        sess_a = simulate_session(f2_rng, predefined, smooth_B, window_mod, cue=0, regime_cfg=base_cfg, T=600)
        # Inject exact received zeros on two visible channels in frame 5 and frame 10
        for jf in (5, 10):
            vis_rows = np.flatnonzero(sess_a["frames"][jf]["visible"][:, 0])
            sess_a["frames"][jf]["eeg"][vis_rows[:2], :] = 0.0

        sess_distractor = simulate_session(f2_rng, predefined, smooth_B, window_mod, cue=2, regime_cfg=base_cfg, T=400)

        # Run 1: 15-frame prefix of sess_a
        out_1, err_1 = run_candidate_session(spatial_mod, window_mod, sess_a, n_frames_limit=15)
        # Run distractor session in between
        _, err_d = run_candidate_session(spatial_mod, window_mod, sess_distractor, n_frames_limit=20)
        # Mutate frames 15..29 of sess_a drastically (future voltages, crossbar, sd, dynamics)
        sess_a_mod = dict(sess_a)
        sess_a_mod["frames"] = [dict(fr) for fr in sess_a["frames"]]
        for jf in range(15, 30):
            fr = dict(sess_a["frames"][jf])
            fr["eeg"] = fr["eeg"] * -2.5 + 37.0 * fr["visible"]
            neg_m, frac_m, rate_m, L_m, P_m, _ = fr["front_end"]
            fr["front_end"] = (np.roll(neg_m, 1), np.zeros_like(frac_m), np.full_like(rate_m, 0.44), L_m, P_m, 16.0)
            sess_a_mod["frames"][jf] = fr

        out_2, err_2 = run_candidate_session(spatial_mod, window_mod, sess_a_mod, n_frames_limit=30)

        if err_1 or err_d or err_2:
            record_case("F2_causality_determinism_contract", "prefix_replay_isolation_causal", False,
                        f"err1={err_1}; err_d={err_d}; err2={err_2}")
        else:
            diff = float(np.max(np.abs(out_1 - out_2[:, :300])))
            ok = diff <= REPLAY_TOL
            record_case("F2_causality_determinism_contract", "prefix_replay_isolation_causal", ok,
                        f"max_prefix_diff={diff:.3e}")
    except Exception as exc:
        record_case("F2_causality_determinism_contract", "prefix_replay_isolation_causal", False,
                    f"exception: {type(exc).__name__}: {exc}")

    # Case 2.2: Single-frame prefix (J=1)
    try:
        sess_s1 = simulate_session(f2_rng, predefined, smooth_B, window_mod, cue=1, regime_cfg=base_cfg, T=200)
        out_s1, err_s1 = run_candidate_session(spatial_mod, window_mod, sess_s1, n_frames_limit=1)
        record_case("F2_causality_determinism_contract", "single_frame_prefix", err_s1 is None,
                    "ok" if err_s1 is None else err_s1)
    except Exception as exc:
        record_case("F2_causality_determinism_contract", "single_frame_prefix", False,
                    f"exception: {type(exc).__name__}: {exc}")

    # Case 2.3: Extreme boundary parameters (fraction=0 & 1.0 on single cycle, rate=0.11 & 0.44, sd=3.0 & 16.0)
    try:
        sess_b = simulate_session(f2_rng, predefined, smooth_B, window_mod, cue=2, regime_cfg=base_cfg, T=200)
        C_b = sess_b["C"]
        cyc_neg = ((np.arange(C_b, dtype=np.int64) + 1) % C_b)
        for jf in range(10):
            _, _, _, L_b, P_b, _ = sess_b["frames"][jf]["front_end"]
            frac_b = np.where(np.arange(C_b) % 2 == 0, 0.0, 1.0).astype(np.float64)
            rate_b = np.where(np.arange(C_b) % 2 == 0, 0.11, 0.44).astype(np.float64)
            sd_b = 3.0 if jf % 2 == 0 else 16.0
            sess_b["frames"][jf]["front_end"] = (cyc_neg.copy(), frac_b, rate_b, L_b, P_b, sd_b)
        out_b1, err_b1 = run_candidate_session(spatial_mod, window_mod, sess_b, n_frames_limit=10)
        out_b2, err_b2 = run_candidate_session(spatial_mod, window_mod, sess_b, n_frames_limit=10)
        if err_b1 or err_b2:
            record_case("F2_causality_determinism_contract", "boundary_extremes_replay", False,
                        f"err1={err_b1}; err2={err_b2}")
        else:
            diff_b = float(np.max(np.abs(out_b1 - out_b2)))
            ok_b = diff_b <= REPLAY_TOL
            record_case("F2_causality_determinism_contract", "boundary_extremes_replay", ok_b,
                        f"max_diff={diff_b:.3e}")
    except Exception as exc:
        record_case("F2_causality_determinism_contract", "boundary_extremes_replay", False,
                    f"exception: {type(exc).__name__}: {exc}")

    # =========================================================================
    # Families 3..6: 12 Regimes x 20 Sessions = 240 Scored Sessions
    # 4 stress regimes x 3 protocols (affective=0, motor=1, residual=2)
    # =========================================================================
    regime_templates = [
        (
            "F3_regime_nominal_crossbar",
            "nominal_switch",
            {
                "c_lo": 38, "c_hi": 46,
                "bank_overlap": 0.13, "p_overlap": 0.988, "l_overlap": 0.28,
                "sd_range": (5.0, 7.0), "sd_alt_range": (9.2, 12.0),
                "cb_sw_lo": 3, "cb_sw_hi": 5,
                "resync_lo": 2, "resync_hi": 3,
                "vis_prob_range": (0.36, 0.72), "vis_mean": 0.54,
                "eta_lo": 0.64, "eta_hi": 0.82,
                "fault_fill": 0.40, "fault_noise_lo": 5.0,
                "sigma_r_range": (0.72, 0.86),
                "n_blinks_range": (2, 4), "blink_amp_range": (29.0, 72.0),
                "p_single": 0.16, "frac_lo": 0.60, "frac_hi": 0.94,
                "slow_boost": 1.0,
            },
        ),
        (
            "F4_regime_high_rebound_overlap",
            "high_rebound_overlap",
            {
                "c_lo": 36, "c_hi": 44,
                "bank_overlap": 0.18, "p_overlap": 0.994, "l_overlap": 0.36,
                "sd_range": (11.0, 15.8), "sd_alt_range": (9.8, 15.5),
                "cb_sw_lo": 3, "cb_sw_hi": 6,
                "resync_lo": 2, "resync_hi": 3,
                "vis_prob_range": (0.34, 0.72), "vis_mean": 0.52,
                "eta_lo": 0.66, "eta_hi": 0.86,
                "fault_fill": 0.46, "fault_noise_lo": 5.5,
                "sigma_r_range": (0.74, 0.90),
                "n_blinks_range": (2, 5), "blink_amp_range": (35.0, 88.0),
                "p_single": 0.14, "frac_lo": 0.62, "frac_hi": 0.96,
                "slow_boost": 1.0,
            },
        ),
        (
            "F5_regime_resync_fault_sparse",
            "resync_fault_sparse",
            {
                "c_lo": 34, "c_hi": 44,
                "bank_overlap": 0.15, "p_overlap": 0.990, "l_overlap": 0.32,
                "sd_range": (10.0, 14.5), "sd_alt_range": (5.0, 7.0),
                "cb_sw_lo": 4, "cb_sw_hi": 6,
                "resync_lo": 3, "resync_hi": 5,
                "vis_prob_range": (0.28, 0.76), "vis_mean": 0.50,
                "eta_lo": 0.68, "eta_hi": 0.90,
                "fault_fill": 0.58, "fault_noise_lo": 6.0,
                "sigma_r_range": (0.76, 0.92),
                "n_blinks_range": (3, 5), "blink_amp_range": (38.0, 95.0),
                "p_single": 0.14, "frac_lo": 0.62, "frac_hi": 0.96,
                "slow_boost": 1.0,
            },
        ),
        (
            "F6_regime_dc_crossbar_slow_stress",
            "dc_crossbar_slow_stress",
            {
                "c_lo": 36, "c_hi": 44,
                "bank_overlap": 0.20, "p_overlap": 0.992, "l_overlap": 0.36,
                "sd_range": (10.5, 15.5), "sd_alt_range": (5.5, 7.0),
                "cb_sw_lo": 5, "cb_sw_hi": 8,
                "resync_lo": 3, "resync_hi": 4,
                "vis_prob_range": (0.30, 0.74), "vis_mean": 0.51,
                "eta_lo": 0.72, "eta_hi": 0.95,
                "fault_fill": 0.50, "fault_noise_lo": 5.8,
                "sigma_r_range": (0.78, 0.95),
                "n_blinks_range": (4, 7), "blink_amp_range": (45.0, 105.0),
                "p_single": 0.18, "frac_lo": 0.64, "frac_hi": 0.97,
                "slow_boost": 1.0,
            },
        ),
    ]

    protocol_names = {0: "affective", 1: "motor", 2: "residual"}
    sessions_per_regime = 20

    pooled_sum_sq = {ax: 0.0 for ax in AXES}
    regime_scores = {}
    any_session_error = False
    early_stopped_regimes = []
    total_sessions_run = 0

    for r_idx, (fam_name, reg_tag, reg_cfg) in enumerate(regime_templates):
        for cue in (0, 1, 2):
            regime_id = f"{protocol_names[cue]}_{reg_tag}"
            reg_sum_sq = {ax: 0.0 for ax in AXES}
            reg_failed_msg = None
            reg_early_stopped = False
            n_done = 0

            for s_idx in range(sessions_per_regime):
                # Deterministic per-session seed independent of early stops in other regimes
                sess_seed = MASTER_SEED + 10000 + r_idx * 1000 + cue * 100 + s_idx
                s_rng = np.random.default_rng(sess_seed)
                sess = simulate_session(s_rng, predefined, smooth_B, window_mod, cue, reg_cfg, T=2000)

                try:
                    modes_hat, err = run_candidate_session(spatial_mod, window_mod, sess)
                except Exception as exc:
                    modes_hat, err = None, f"exception: {type(exc).__name__}: {exc}"

                if err is not None:
                    reg_failed_msg = f"session {s_idx}: {err}"
                    any_session_error = True
                    break

                losses = compute_session_losses(sess, modes_hat)
                for ax in AXES:
                    reg_sum_sq[ax] += losses[ax]
                    pooled_sum_sq[ax] += losses[ax]
                n_done += 1
                total_sessions_run += 1

                # Per CONTRACT.md: regime may stop early if ALL six ceilings would still be
                # exceeded even with zero loss on all remaining sessions.
                if n_done < sessions_per_regime:
                    if all(math.sqrt(reg_sum_sq[ax] / sessions_per_regime) > REGIME_CEILINGS[ax] for ax in AXES):
                        reg_early_stopped = True
                        early_stopped_regimes.append(regime_id)
                        break

                # Guard against 580s overall verifier limit
                if time.monotonic() - t0 > 565.0:
                    reg_failed_msg = f"timeout guard reached after {time.monotonic() - t0:.1f}s"
                    any_session_error = True
                    break

            if reg_failed_msg is not None:
                regime_scores[regime_id] = {"error": reg_failed_msg, "sessions_run": n_done}
                record_case(fam_name, regime_id, False, reg_failed_msg)
            else:
                # Divide by 20 (gives exact score if n_done==20, or lower bound if early-stopped)
                r_rmse = {ax: math.sqrt(reg_sum_sq[ax] / sessions_per_regime) for ax in AXES}
                regime_scores[regime_id] = {
                    **r_rmse,
                    "sessions_run": n_done,
                    "early_stopped": reg_early_stopped,
                }
                failed_axes = [
                    f"{ax}={r_rmse[ax]:.4f}>{REGIME_CEILINGS[ax]}"
                    for ax in AXES
                    if r_rmse[ax] > REGIME_CEILINGS[ax]
                ]
                ok = (len(failed_axes) == 0) and (not reg_early_stopped)
                detail = (
                    f"n={n_done} " + " ".join(f"{ax}={r_rmse[ax]:.4f}" for ax in AXES)
                    if ok
                    else f"n={n_done} early={reg_early_stopped} failed=[{', '.join(failed_axes)}]"
                )
                record_case(fam_name, regime_id, ok, detail)

            # Free per-regime memory promptly
            gc.collect()
            if time.monotonic() - t0 > 565.0:
                break
        if time.monotonic() - t0 > 565.0:
            break

    # =========================================================================
    # Family 7: Pooled SLAs, Worst-Regime SLAs & Resource Budget
    # =========================================================================
    total_expected = 12 * sessions_per_regime
    pooled_rmse = {ax: math.sqrt(pooled_sum_sq[ax] / total_expected) for ax in AXES}
    worst_regime = {}
    for ax in AXES:
        vals = [v[ax] for v in regime_scores.values() if isinstance(v, dict) and ax in v]
        worst_regime[ax] = max(vals) if vals else float("inf")

    for ax in AXES:
        p_ok = (not any_session_error) and (len(early_stopped_regimes) == 0) and (pooled_rmse[ax] <= POOLED_CEILINGS[ax])
        headroom = (POOLED_CEILINGS[ax] - pooled_rmse[ax]) / POOLED_CEILINGS[ax] if not any_session_error else -1.0
        record_case(
            "F7_pooled_sla_and_resources",
            f"pooled_{ax}",
            p_ok,
            f"pooled={pooled_rmse[ax]:.5f} ceiling={POOLED_CEILINGS[ax]} headroom={headroom*100:.1f}%",
        )

    rss_mib = current_rss_mib()
    elapsed_sec = time.monotonic() - t0
    record_case(
        "F7_pooled_sla_and_resources",
        "peak_rss_budget",
        rss_mib <= MAX_RSS_MIB,
        f"peak_rss_mib={rss_mib:.1f} limit={MAX_RSS_MIB}",
    )
    record_case(
        "F7_pooled_sla_and_resources",
        "runtime_guard",
        elapsed_sec <= 580.0,
        f"elapsed_sec={elapsed_sec:.2f} limit=580.0",
    )

    metrics = {
        "pooled_rmse": pooled_rmse,
        "pooled_ceilings": POOLED_CEILINGS,
        "worst_regime_rmse": worst_regime,
        "regime_ceilings": REGIME_CEILINGS,
        "regimes": regime_scores,
        "total_sessions_run": total_sessions_run,
        "early_stopped_regimes": early_stopped_regimes,
        "peak_rss_mib": round(rss_mib, 2),
        "elapsed_sec": round(elapsed_sec, 2),
    }
    return build_report(cases, families, metrics, t0)


def build_report(cases, families, metrics, t0):
    total = len(cases)
    passed = sum(1 for c in cases if c["status"] == "pass")
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    return {
        "reward": reward,
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics,
        "cases": cases,
        "wall_sec": round(time.monotonic() - t0, 2),
    }


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        report = run_all_checks()
    except Exception as exc:
        tb = traceback.format_exc()
        report = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F0_verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
            "metrics": {},
            "cases": [{"family": "F0_verifier_runtime", "id": "unexpected_error", "status": "fail", "detail": f"{exc}\n{tb}"}],
        }

    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{report['reward']:.1f}\n", encoding="utf-8")

    # Concise stdout summary for Harbor logs
    c = report["counts"]
    print(f"VERIFIER SUMMARY: pass={c['pass']}/{c['total']} fail={c['fail']} reward={report['reward']:.1f}")
    m = report.get("metrics", {})
    if "pooled_rmse" in m:
        for ax in AXES:
            pv = m["pooled_rmse"].get(ax, float("nan"))
            wv = m["worst_regime_rmse"].get(ax, float("nan"))
            print(f"  {ax:10s}: pooled={pv:.5f} (<= {POOLED_CEILINGS[ax]}), worst_regime={wv:.5f} (<= {REGIME_CEILINGS[ax]})")
        print(f"  sessions={m.get('total_sessions_run', 0)} rss={m.get('peak_rss_mib', 0):.1f}MiB elapsed={m.get('elapsed_sec', 0):.2f}s")


if __name__ == "__main__":
    main()
