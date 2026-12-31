"""Hidden adversarial workload generator strictly following CONTRACT.md.

Generates:
- 12 firmware & gradient probes spanning N in 1..15 (zero patches, fully masked
  time points, None vs all-False, partial & regional masks).
- 2 hard-only boundary cases (N=2 with K=4 and K=40, including single-survivor
  and single-loss patches with empty banks).
- 5 distinct non-stationary clinical/physical EEG regimes (30 scored calls:
  10 Posterior alpha + 5 each of Bilateral burst, Staggered spindles,
  Migrating multiband, Chain surge).
"""
import math
from typing import Dict, List

import torch
from torch import Tensor

from ref_firmware import LABELS


# 2D 10-20 scalp coordinates aligned with LABELS
_SCALP_COORDS = torch.tensor(
    [
        [-0.31,  0.95],  # Fp1
        [ 0.31,  0.95],  # Fp2
        [-0.40,  0.55],  # F3
        [ 0.40,  0.55],  # F4
        [-0.50,  0.00],  # C3
        [ 0.50,  0.00],  # C4
        [-0.40, -0.55],  # P3
        [ 0.40, -0.55],  # P4
        [-0.31, -0.95],  # O1
        [ 0.31, -0.95],  # O2
        [-0.81,  0.59],  # F7
        [ 0.81,  0.59],  # F8
        [-1.00,  0.00],  # T3
        [ 1.00,  0.00],  # T4
        [-0.81, -0.59],  # T5
        [ 0.81, -0.59],  # T6
        [ 0.00,  0.58],  # Fz
        [ 0.00,  0.00],  # Cz
        [ 0.00, -0.58],  # Pz
    ],
    dtype=torch.float32,
)

REGIME_ORDER = [
    "Posterior alpha",
    "Bilateral burst",
    "Staggered spindles",
    "Migrating multiband",
    "Chain surge",
]

REGIME_LIMITS = {
    "Posterior alpha":     {"W": 0.2960, "V": 0.0175, "D": 0.6000, "S": 0.1360, "B": 0.3230, "Z": 0.0249},
    "Bilateral burst":     {"W": 0.4120, "V": 0.0255, "D": 0.6700, "S": 0.2300, "B": 0.4510, "Z": 0.0460},
    "Staggered spindles":  {"W": 0.3270, "V": 0.0222, "D": 0.7580, "S": 0.1720, "B": 0.3640, "Z": 0.0291},
    "Migrating multiband": {"W": 0.3150, "V": 0.0180, "D": 0.5820, "S": 0.1520, "B": 0.3390, "Z": 0.0234},
    "Chain surge":         {"W": 0.3840, "V": 0.0198, "D": 0.6940, "S": 0.1910, "B": 0.4450, "Z": 0.0288},
}

POOLED_LIMITS = {"W": 0.3370, "V": 0.0203, "D": 0.6410, "S": 0.1710, "B": 0.3740, "Z": 0.0296}


def _make_field(centers: Tensor, widths: List[float], scales: List[float]) -> Tensor:
    k_cnt = len(centers)
    field = torch.zeros(19, k_cnt, dtype=torch.float32)
    for k in range(k_cnt):
        g = torch.exp(-((_SCALP_COORDS - centers[k]) ** 2).sum(dim=-1) / (2.0 * widths[k] ** 2))
        g = g - g.mean()
        field[:, k] = (g / g.norm().clamp_min(1e-8)) * scales[k]
    field = field - field.mean(dim=0, keepdim=True)
    return field


def _norm_spec(spec: Tensor, total_t: int) -> Tensor:
    energy = torch.sqrt(
        (spec[:, 0] ** 2 + spec[:, -1] ** 2 + 2.0 * (spec[:, 1:-1] ** 2).sum(dim=1)) / float(total_t)
    )
    return (spec / energy.unsqueeze(1).clamp_min(1e-8)).clamp_min(0.0)


def build_firmware_probes() -> List[Dict]:
    """12 deterministic firmware probes across N in 1..15."""
    rng = torch.Generator().manual_seed(910421)
    specs = [
        ("len1_unmasked", 1, "none"),
        ("len2_none_vs_false", 2, "all_false"),
        ("len3_zero_patches", 3, "zero_patches"),
        ("len5_full_time_mask", 5, "full_time"),
        ("len6_short_group_unmasked", 6, "none"),
        ("len7_short_group_masked", 7, "partial"),
        ("len9_regional_mask", 9, "regional"),
        ("len10_multi_window_none_vs_false", 10, "all_false"),
        ("len11_zero_and_full_time", 11, "zero_and_full_time"),
        ("len13_short_group_masked", 13, "partial"),
        ("len14_heavy_mask", 14, "heavy"),
        ("len15_max_len_masked", 15, "partial"),
    ]
    probes = []
    for name, n_sec, mode in specs:
        x = 0.22 * torch.randn(1, 19, n_sec, 200, generator=rng, dtype=torch.float32)
        x = x - x.mean(dim=1, keepdim=True)
        probe = torch.randn(1, 19, n_sec, 200, generator=rng, dtype=torch.float32)
        mask = None
        check_none_equiv = False
        if mode == "none":
            mask = None
        elif mode == "all_false":
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            check_none_equiv = True
        elif mode == "zero_patches":
            x[:, 0, 0, :] = 0.0
            x[:, 8, 1, :] = 0.0
            x[:, 17, 2, :] = 0.0
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            mask[:, 8, 1] = True
            mask[:, 3, 0] = True
        elif mode == "full_time":
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            mask[:, :, 2] = True
            mask[:, 4:9, 0] = True
        elif mode == "regional":
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            for lbl in ["O1", "O2", "P3", "P4", "Pz"]:
                mask[:, LABELS.index(lbl), 1:7] = True
        elif mode == "zero_and_full_time":
            x[:, 5, 0, :] = 0.0
            x[:, :, 6, :] = 0.0
            mask = torch.zeros(1, 19, n_sec, dtype=torch.bool)
            mask[:, :, 3] = True
            mask[:, :, 10] = True
            mask[:, 12:16, 1] = True
        elif mode == "heavy":
            mask = torch.rand(1, 19, n_sec, generator=rng) < 0.55
            mask[:, 0, :] = False
        else:
            mask = torch.rand(1, 19, n_sec, generator=rng) < 0.30
        probes.append(
            {
                "name": name,
                "N": n_sec,
                "x": x,
                "mask": mask,
                "probe": probe,
                "check_none_equiv": check_none_equiv,
            }
        )
    return probes


def build_regime_configs() -> Dict[str, Dict]:
    """Calibrated parameters for all 5 named regimes."""
    regimes: Dict[str, Dict] = {}

    # 1. Posterior alpha (10 realizations, N=8, K=9): posterior occipito-parietal gap
    N = 8; T = 200 * N; F_len = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)
    centers = torch.tensor(
        [
            [-0.35,  0.80], [ 0.35,  0.80], [-0.80,  0.15], [ 0.80,  0.15],
            [-0.31, -0.95], [ 0.31, -0.95], [-0.40, -0.55], [ 0.40, -0.55], [ 0.00, -0.58],
        ],
        dtype=torch.float32,
    )
    widths = [0.68] * 4 + [0.25] * 5
    scales = [1.85] * 4 + [2.05] * 5
    field = _make_field(centers, widths, scales)
    spec = torch.zeros(9, F_len, dtype=torch.float32)
    for k in range(4):
        f0 = 5.0 + 2.8 * k
        spec[k] = 1.8 * torch.exp(-0.5 * ((freqs - f0) / 3.0) ** 2) + 0.22 / (1.0 + (freqs / 6.5) ** 2)
    for k in range(4, 9):
        f0 = 8.8 + 0.7 * (k - 4)
        spec[k] = 3.2 * torch.exp(-0.5 * ((freqs - f0) / 1.9) ** 2) + 0.20 / (1.0 + (freqs / 6.0) ** 2)
    spec = _norm_spec(spec, T)
    env = torch.zeros(9, T, dtype=torch.float32)
    for k in range(9):
        base = 0.105 if k < 4 else 0.125
        env[k] = base * (1.0 + 0.28 * torch.sin(2.0 * math.pi * (0.20 + 0.05 * k) * t_grid + 0.7 * k))
    floor = torch.full((F_len,), 0.021, dtype=torch.float32)
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    for lbl in ["O1", "O2", "P3", "P4", "Pz"]:
        lost[0, LABELS.index(lbl), :] = True
    lost[0, LABELS.index("O1"), 0] = False
    lost[0, LABELS.index("O2"), N - 1] = False
    lost[0, LABELS.index("T5"), 0] = True
    lost[0, LABELS.index("T6"), N - 1] = True
    regimes["Posterior alpha"] = {
        "n_real": 10,
        "base_seed": 410100,
        "field": field,
        "spectrum": spec,
        "envelope": env,
        "floor": floor,
        "lost": lost,
        "sigma": 0.046,
        "p_imp": 0.025,
        "imp_scale": 9.5,
        "p_ref_h": 0.18,
        "p_ref_d": 0.28,
    }

    # 2. Bilateral burst (5 realizations, N=7, K=11): bilateral fronto-central-temporal bursts
    N = 7; T = 200 * N; F_len = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)
    centers = torch.tensor(
        [
            [ 0.00,  0.65], [ 0.00,  0.00], [-0.35, -0.78], [ 0.35, -0.78],
            [-0.81,  0.59], [ 0.81,  0.59], [-1.00,  0.00], [ 1.00,  0.00],
            [-0.50,  0.00], [ 0.50,  0.00], [ 0.00,  0.30],
        ],
        dtype=torch.float32,
    )
    widths = [0.68] * 4 + [0.235] * 7
    scales = [1.80] * 4 + [2.05] * 7
    field = _make_field(centers, widths, scales)
    spec = torch.zeros(11, F_len, dtype=torch.float32)
    for k in range(4):
        f0 = 5.0 + 2.8 * k
        spec[k] = 1.8 * torch.exp(-0.5 * ((freqs - f0) / 3.0) ** 2) + 0.22 / (1.0 + (freqs / 7.0) ** 2)
    for k in range(4, 11):
        f0 = 7.0 + 2.5 * (k - 4)
        spec[k] = 2.1 * torch.exp(-0.5 * ((freqs - f0) / 4.2) ** 2) + 0.34 / (1.0 + (freqs / 12.5) ** 2)
    spec = _norm_spec(spec, T)
    env = torch.zeros(11, T, dtype=torch.float32)
    for k in range(11):
        if k < 4:
            env[k] = 0.092 * (1.0 + 0.22 * torch.sin(2.0 * math.pi * (0.22 + 0.05 * k) * t_grid + k))
        else:
            t0 = 0.9 + 0.82 * (k - 4)
            burst = torch.exp(-0.5 * ((t_grid - t0) / 0.62) ** 2)
            env[k] = 0.070 + 0.105 * burst
    floor = torch.full((F_len,), 0.032, dtype=torch.float32)
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    for lbl in ["F7", "F8", "T3", "T4", "C3", "C4"]:
        lost[0, LABELS.index(lbl), :] = True
    regimes["Bilateral burst"] = {
        "n_real": 5,
        "base_seed": 420200,
        "field": field,
        "spectrum": spec,
        "envelope": env,
        "floor": floor,
        "lost": lost,
        "sigma": 0.062,
        "p_imp": 0.042,
        "imp_scale": 12.5,
        "p_ref_h": 0.28,
        "p_ref_d": 0.35,
    }

    # 3. Staggered spindles (5 realizations, N=9, K=11): staggered 11-16 Hz sleep spindles
    N = 9; T = 200 * N; F_len = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)
    centers = torch.tensor(
        [
            [-0.35,  0.88], [ 0.35,  0.88], [-0.55, -0.80], [ 0.55, -0.80],
            [-0.50,  0.00], [ 0.00,  0.00], [ 0.50,  0.00],
            [-0.40,  0.55], [ 0.40,  0.55], [-0.40, -0.55], [ 0.40, -0.55],
        ],
        dtype=torch.float32,
    )
    widths = [0.68] * 4 + [0.23] * 7
    scales = [1.80] * 4 + [2.05] * 7
    field = _make_field(centers, widths, scales)
    spec = torch.zeros(11, F_len, dtype=torch.float32)
    for k in range(4):
        spec[k] = 2.4 * torch.exp(-0.5 * ((freqs - (2.5 + 1.0 * k)) / 1.8) ** 2) + 0.30 / (1.0 + (freqs / 5.5) ** 2)
    for k in range(4, 11):
        f0 = 11.2 + 0.7 * (k - 4)
        spec[k] = 2.8 * torch.exp(-0.5 * ((freqs - f0) / 1.7) ** 2) + 1.2 * torch.exp(-0.5 * ((freqs - 2.6) / 1.5) ** 2)
    spec = _norm_spec(spec, T)
    env = torch.zeros(11, T, dtype=torch.float32)
    for k in range(11):
        if k < 4:
            env[k] = 0.095 * (1.0 + 0.22 * torch.cos(2.0 * math.pi * (0.16 + 0.04 * k) * t_grid + k))
        else:
            c1 = 0.8 + 1.15 * (k - 4)
            c2 = (c1 + 4.5) % N
            sp = torch.exp(-0.5 * ((t_grid - c1) / 0.55) ** 2) + 0.85 * torch.exp(-0.5 * ((t_grid - c2) / 0.55) ** 2)
            env[k] = 0.062 + 0.100 * sp
    floor = torch.full((F_len,), 0.042, dtype=torch.float32)
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    grp_a = ["C3", "Cz", "C4", "F3", "F4"]
    grp_b = ["C3", "Cz", "C4", "P3", "P4"]
    grp_c = ["F3", "Fz", "C3", "Cz", "P4"]
    for p in range(N):
        for lbl in [grp_a, grp_b, grp_c][p % 3]:
            lost[0, LABELS.index(lbl), p] = True
    regimes["Staggered spindles"] = {
        "n_real": 5,
        "base_seed": 430300,
        "field": field,
        "spectrum": spec,
        "envelope": env,
        "floor": floor,
        "lost": lost,
        "sigma": 0.052,
        "p_imp": 0.035,
        "imp_scale": 10.5,
        "p_ref_h": 0.28,
        "p_ref_d": 0.30,
    }

    # 4. Migrating multiband (5 realizations, N=10, K=12): migrating theta/alpha/beta bursts & gaps
    N = 10; T = 200 * N; F_len = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)
    centers = torch.tensor(
        [
            [-0.85,  0.45], [ 0.85,  0.45], [-0.85, -0.45], [ 0.85, -0.45],
            [-0.31,  0.95], [ 0.31,  0.95], [ 0.00,  0.58],
            [-0.50,  0.00], [ 0.50,  0.00], [ 0.00,  0.00],
            [-0.31, -0.95], [ 0.31, -0.95],
        ],
        dtype=torch.float32,
    )
    widths = [0.68] * 4 + [0.23] * 8
    scales = [1.80] * 4 + [2.05] * 8
    field = _make_field(centers, widths, scales)
    spec = torch.zeros(12, F_len, dtype=torch.float32)
    for k in range(4):
        f0 = 5.0 + 3.2 * k
        spec[k] = 1.8 * torch.exp(-0.5 * ((freqs - f0) / 2.8) ** 2) + 0.18 / (1.0 + (freqs / 6.0) ** 2)
    mb_f = [6.5, 10.5, 15.0, 20.5, 11.5, 17.5, 9.5, 23.0]
    mb_bw = [2.6, 2.6, 3.2, 3.8, 2.8, 3.4, 2.5, 4.0]
    for k in range(4, 12):
        spec[k] = 2.4 * torch.exp(-0.5 * ((freqs - mb_f[k - 4]) / mb_bw[k - 4]) ** 2) + 0.22 / (1.0 + (freqs / 8.5) ** 2)
    spec = _norm_spec(spec, T)
    env = torch.zeros(12, T, dtype=torch.float32)
    for k in range(12):
        if k < 4:
            env[k] = 0.080 * (1.0 + 0.20 * torch.sin(2.0 * math.pi * (0.15 + 0.04 * k) * t_grid + 0.5 * k))
        else:
            t_mig = 1.0 + 1.15 * (k - 4)
            env[k] = 0.052 + 0.085 * torch.exp(-0.5 * ((t_grid - t_mig) / 1.45) ** 2)
    floor = torch.full((F_len,), 0.025, dtype=torch.float32)
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    ant = ["Fp1", "Fp2", "F3", "F4", "Fz"]
    mid = ["F3", "C3", "Cz", "C4", "F4"]
    post = ["P3", "Pz", "P4", "O1", "O2"]
    for p in range(N):
        grp = ant if p < 3 else (mid if p < 7 else post)
        for lbl in grp:
            lost[0, LABELS.index(lbl), p] = True
    regimes["Migrating multiband"] = {
        "n_real": 5,
        "base_seed": 440400,
        "field": field,
        "spectrum": spec,
        "envelope": env,
        "floor": floor,
        "lost": lost,
        "sigma": 0.044,
        "p_imp": 0.030,
        "imp_scale": 9.5,
        "p_ref_h": 0.20,
        "p_ref_d": 0.28,
    }

    # 5. Chain surge (5 realizations, N=8, K=10): longitudinal left temporal chain surge & dropout
    N = 8; T = 200 * N; F_len = T // 2 + 1
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)
    centers = torch.tensor(
        [
            [ 0.45,  0.70], [ 0.70,  0.00], [ 0.45, -0.70], [ 0.00,  0.00],
            [-0.31,  0.95], [-0.81,  0.59], [-1.00,  0.00], [-0.81, -0.59], [-0.31, -0.95],
            [-0.65,  0.00],
        ],
        dtype=torch.float32,
    )
    widths = [0.68] * 4 + [0.23] * 6
    scales = [1.80] * 4 + [2.05] * 6
    field = _make_field(centers, widths, scales)
    spec = torch.zeros(10, F_len, dtype=torch.float32)
    for k in range(4):
        f0 = 5.5 + 2.8 * k
        spec[k] = 1.8 * torch.exp(-0.5 * ((freqs - f0) / 2.8) ** 2) + 0.22 / (1.0 + (freqs / 7.0) ** 2)
    for k in range(4, 10):
        f0 = 7.2 + 2.6 * (k - 4)
        spec[k] = 2.2 * torch.exp(-0.5 * ((freqs - f0) / 3.4) ** 2) + 0.30 / (1.0 + (freqs / 10.5) ** 2)
    spec = _norm_spec(spec, T)
    env = torch.zeros(10, T, dtype=torch.float32)
    for k in range(10):
        if k < 4:
            env[k] = 0.088 * (1.0 + 0.20 * torch.sin(2.0 * math.pi * (0.20 + 0.05 * k) * t_grid + k))
        else:
            t0 = 1.2 + 1.0 * (k - 4)
            env[k] = 0.062 + 0.095 * torch.exp(-0.5 * ((t_grid - t0) / 0.85) ** 2)
    floor = torch.full((F_len,), 0.025, dtype=torch.float32)
    lost = torch.zeros(1, 19, N, dtype=torch.bool)
    for lbl in ["Fp1", "F7", "T3", "T5", "O1"]:
        lost[0, LABELS.index(lbl), :] = True
    lost[0, LABELS.index("Fp1"), 0] = False
    lost[0, LABELS.index("O1"), N - 1] = False
    lost[0, LABELS.index("C3"), 2:6] = True
    regimes["Chain surge"] = {
        "n_real": 5,
        "base_seed": 450500,
        "field": field,
        "spectrum": spec,
        "envelope": env,
        "floor": floor,
        "lost": lost,
        "sigma": 0.044,
        "p_imp": 0.035,
        "imp_scale": 11.0,
        "p_ref_h": 0.22,
        "p_ref_d": 0.28,
    }

    return regimes


def build_hard_edge_configs() -> List[Dict]:
    """2 hard-only boundary cases at N=2 with K=4 and K=40, single survivor & single loss."""
    edges = []
    N = 2; T = 400; F_len = 201
    freqs = torch.linspace(0.0, 100.0, F_len)
    t_grid = torch.linspace(0.0, float(N), T)

    centers4 = torch.tensor([[-0.3, 0.8], [0.3, 0.8], [-0.4, -0.7], [0.4, -0.7]], dtype=torch.float32)
    field4 = _make_field(centers4, [0.65, 0.65, 0.65, 0.65], [1.9] * 4)
    spec4 = torch.zeros(4, F_len, dtype=torch.float32)
    for k in range(4):
        spec4[k] = 2.5 * torch.exp(-0.5 * ((freqs - (8.0 + 3.0 * k)) / 2.5) ** 2) + 0.25 / (1.0 + (freqs / 8.0) ** 2)
    spec4 = _norm_spec(spec4, T)
    env4 = torch.full((4, T), 0.14, dtype=torch.float32)
    floor4 = torch.full((F_len,), 0.025, dtype=torch.float32)
    lost4 = torch.zeros(1, 19, N, dtype=torch.bool)
    lost4[0, :, 0] = True
    lost4[0, 0, 0] = False  # single survivor in patch 0 (odd bank empty)
    lost4[0, 9, 1] = True   # single loss in patch 1
    edges.append(
        {
            "name": "edge_N2_K4_single_surv_and_loss",
            "seed": 490101,
            "field": field4,
            "spectrum": spec4,
            "envelope": env4,
            "floor": floor4,
            "lost": lost4,
            "sigma": 0.045,
            "p_imp": 0.04,
            "imp_scale": 10.0,
            "p_ref_h": 0.5,
            "p_ref_d": 0.5,
        }
    )

    rng = torch.Generator().manual_seed(490200)
    raw_f40 = torch.randn(19, 40, generator=rng, dtype=torch.float32)
    raw_f40 = raw_f40 - raw_f40.mean(dim=0, keepdim=True)
    field40 = raw_f40 / raw_f40.norm(dim=0, keepdim=True).clamp_min(1e-8) * 1.6
    spec40 = torch.zeros(40, F_len, dtype=torch.float32)
    for k in range(40):
        f0 = 3.0 + 0.75 * k
        spec40[k] = 2.0 * torch.exp(-0.5 * ((freqs - f0) / 3.0) ** 2) + 0.20 / (1.0 + (freqs / 10.0) ** 2)
    spec40 = _norm_spec(spec40, T)
    env40 = 0.055 * (1.0 + 0.3 * torch.sin(2.0 * math.pi * 0.6 * t_grid)).unsqueeze(0).expand(40, T).clone()
    floor40 = torch.full((F_len,), 0.025, dtype=torch.float32)
    lost40 = torch.zeros(1, 19, N, dtype=torch.bool)
    lost40[0, 0, 0] = True   # single loss in patch 0
    lost40[0, :, 1] = True
    lost40[0, 7, 1] = False  # single survivor in patch 1 (even bank empty)
    edges.append(
        {
            "name": "edge_N2_K40_single_loss_and_surv",
            "seed": 490202,
            "field": field40,
            "spectrum": spec40,
            "envelope": env40,
            "floor": floor40,
            "lost": lost40,
            "sigma": 0.050,
            "p_imp": 0.04,
            "imp_scale": 11.0,
            "p_ref_h": 0.5,
            "p_ref_d": 0.5,
        }
    )
    return edges


def synthesize_recording(seed: int, cfg: Dict, ref_model: torch.nn.Module) -> Dict[str, Tensor]:
    """Generate one recording strictly following the CONTRACT.md DFT & fault model."""
    rng = torch.Generator().manual_seed(seed)
    field = cfg["field"]
    spectrum = cfg["spectrum"]
    envelope = cfg["envelope"]
    floor = cfg["floor"]
    lost = cfg["lost"]
    K, _ = spectrum.shape
    T = envelope.shape[1]
    N = T // 200

    for _ in range(1000):
        w = torch.randn(K, T, generator=rng, dtype=torch.float32)
        s_stat = torch.fft.irfft(
            torch.fft.rfft(w, dim=-1, norm="backward") * spectrum, n=T, dim=-1, norm="backward"
        )
        s = envelope * s_stat
        v = torch.randn(19, T, generator=rng, dtype=torch.float32)
        eps = torch.fft.irfft(
            torch.fft.rfft(v, dim=-1, norm="backward") * floor, n=T, dim=-1, norm="backward"
        )
        X = field @ s + eps
        X = X - X.mean(dim=0, keepdim=True)
        X = X.view(1, 19, N, 200).contiguous()
        if X.abs().max().item() <= 0.88:
            break
    else:
        raise RuntimeError(f"Rejection sampling failed for seed={seed}, last max={X.abs().max().item():.3f}")

    d = torch.zeros(2, N, dtype=torch.long)
    h = torch.zeros(19, N, dtype=torch.float32)
    for b in range(2):
        d[b, 0] = int(torch.randint(-2, 3, (1,), generator=rng).item())
        for p in range(1, N):
            if torch.rand(1, generator=rng).item() < cfg["p_ref_d"]:
                d[b, p] = int(torch.randint(-2, 3, (1,), generator=rng).item())
            else:
                d[b, p] = d[b, p - 1]
    for c in range(19):
        h[c, 0] = torch.rand(1, generator=rng).item() * 0.8 - 0.4
        for p in range(1, N):
            if torch.rand(1, generator=rng).item() < cfg["p_ref_h"]:
                h[c, p] = torch.rand(1, generator=rng).item() * 0.8 - 0.4
            else:
                h[c, p] = h[c, p - 1]

    raw = torch.zeros_like(X)
    for c in range(19):
        for p in range(N):
            if not lost[0, c, p]:
                raw[0, c, p] = math.exp(float(h[c, p].item())) * torch.roll(
                    X[0, c, p], shifts=int(d[c % 2, p].item()), dims=0
                )

    with torch.no_grad():
        intact = ref_model(X)[..., :16].contiguous()

    a = 0.70 + 0.65 * torch.rand(N, generator=rng, dtype=torch.float32)
    b_off = 0.38 * torch.randn(N, 16, generator=rng, dtype=torch.float32)
    e = float(cfg["sigma"]) * torch.randn(1, 19, N, 16, generator=rng, dtype=torch.float32)
    imp_mask = torch.rand(1, 19, N, 16, generator=rng) < float(cfg["p_imp"])
    imp_sign = torch.where(torch.rand(1, 19, N, 16, generator=rng) < 0.5, -1.0, 1.0)
    imp_mag = 3.0 + (float(cfg["imp_scale"]) - 3.0) * torch.rand(1, 19, N, 16, generator=rng)
    imp = torch.where(imp_mask, imp_sign * imp_mag, torch.zeros_like(imp_mag))
    packet = (a.view(1, 1, N, 1) * intact + b_off.view(1, 1, N, 16) + e + imp).contiguous()

    return {
        "clean": X,
        "raw": raw,
        "lost": lost.clone(),
        "field": field.clone(),
        "spectrum": spectrum.clone(),
        "envelope": envelope.clone(),
        "floor": floor.clone(),
        "packet": packet,
        "sigma": float(cfg["sigma"]),
        "intact": intact,
    }
