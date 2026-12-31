"""Independent hidden physics simulator and verifier for closed-loop retinal phantom."""
import hashlib
import json
import math
import os
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

# Contract constants
DT = 0.115
SQRT2 = math.sqrt(2.0)
VOL_SHAPE = (5, 224, 160)
SLICES = np.arange(5, dtype=np.float64)
Y_UM = 25.0 * (SLICES - 2.0)  # [-50, -25, 0, +25, +50]
COLS = np.arange(160, dtype=np.float64)
X_UM = 8.0 * COLS  # [0, 8, ..., 1272]
DZ = 6.0
DX = 8.0

EXPECTED_SHA256 = {
    "pipeline.py": "4fbea51db57beab2b2e934ecb719e4f66a2b2fb157305db51980686228087f2d",
    "geometry.py": "e2ab3a291c2d93cae5a0e6e8fc13b0cb88427186251be79276a5aef61a7a8728",
}

POOLED_CEILINGS = {
    "tip_distance": 4.15,
    "layer_error": 4.15,
    "hold_error": 10.85,
    "deep_excursion": 7.85,
    "duration_ratio": 1.65,
}

REGIME_CEILINGS = {
    "tip_distance": 5.78,
    "layer_error": 4.90,
    "hold_error": 12.65,
    "deep_excursion": 11.12,
    "duration_ratio": 1.73,
}

MAX_STOP_TICK = 31
MIN_RPE_CLEARANCE = 65.0
MAX_HOLD_ABS_ERR = 65.0
MAX_TOTAL_RSS_KIB = 3 * 1024 * 1024  # 3 GiB

COMBOS = [(0.4, 300.0), (0.4, 400.0), (0.6, 300.0), (0.6, 400.0)]

# 12 hidden regimes: 10 with 64 insertions + 2 with 144 insertions = 928 total
REGIME_SPECS = [
    {
        "name": "R01_nominal_balanced",
        "count": 64,
        "seed": 110101,
        "thickness": (350.0, 415.0),
        "ilm_gap0": (75.0, 120.0),
        "rupture": (70.0, 118.0),
        "carry": (0.84, 0.94),
        "resid_frac": (0.08, 0.16),
        "tau_ilm": (0.22, 0.36),
        "c_vel": (0.12, 0.32),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.46),
        "tau_rpe": (0.18, 0.34),
        "sigma_x": (90.0, 150.0),
        "sigma_y": (85.0, 145.0),
        "drift": (-7.0, 7.0),
        "resp_amp": (6.0, 13.0),
        "sec_amp": (1.2, 2.8),
        "slope_x": (-0.08, 0.08),
        "curv_x": (-22.0, 22.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 3),
        "extra_sh25": (0, 1),
        "needle_z_std": (2.2, 3.4),
        "needle_rho": (0.50, 0.70),
        "needle_bias_std": 1.3,
        "needle_drop": (0.06, 0.14),
        "distal_burst_prob": 0.12,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.18,
        "layer_z_std": (3.8, 5.6),
        "layer_rho": (0.65, 0.82),
        "layer_bias_std": 2.2,
        "layer_drop": (0.06, 0.14),
        "patch_prob": 0.28,
    },
    {
        "name": "R02_heavy_tenting_late_rupture",
        "count": 64,
        "seed": 110202,
        "thickness": (395.0, 448.0),
        "ilm_gap0": (68.0, 108.0),
        "rupture": (112.0, 152.0),
        "carry": (0.90, 0.98),
        "resid_frac": (0.07, 0.15),
        "tau_ilm": (0.28, 0.44),
        "c_vel": (0.18, 0.45),
        "k_drag": (14.0, 24.0),
        "rpe_amp": (0.34, 0.56),
        "tau_rpe": (0.24, 0.44),
        "sigma_x": (85.0, 145.0),
        "sigma_y": (80.0, 140.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (6.0, 14.0),
        "sec_amp": (1.2, 3.2),
        "slope_x": (-0.09, 0.09),
        "curv_x": (-24.0, 24.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 2),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.06, 0.15),
        "distal_burst_prob": 0.14,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.20,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.07, 0.16),
        "patch_prob": 0.32,
    },
    {
        "name": "R03_rapid_recoil_speed_drag",
        "count": 64,
        "seed": 110303,
        "thickness": (360.0, 425.0),
        "ilm_gap0": (72.0, 115.0),
        "rupture": (82.0, 130.0),
        "carry": (0.87, 0.96),
        "resid_frac": (0.07, 0.14),
        "tau_ilm": (0.18, 0.32),
        "c_vel": (0.30, 0.60),
        "k_drag": (20.0, 32.0),
        "rpe_amp": (0.30, 0.54),
        "tau_rpe": (0.26, 0.46),
        "sigma_x": (85.0, 145.0),
        "sigma_y": (82.0, 142.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (7.0, 15.0),
        "sec_amp": (1.5, 3.2),
        "slope_x": (-0.09, 0.09),
        "curv_x": (-24.0, 24.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 2),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.06, 0.15),
        "distal_burst_prob": 0.14,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.22,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.07, 0.16),
        "patch_prob": 0.32,
    },
    {
        "name": "R04_strong_axial_drift_motion",
        "count": 64,
        "seed": 110404,
        "thickness": (355.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.10, 0.18),
        "tau_ilm": (0.25, 0.40),
        "c_vel": (0.15, 0.35),
        "k_drag": (11.0, 19.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (90.0, 155.0),
        "sigma_y": (85.0, 150.0),
        "drift": (-13.0, 13.0),
        "drift_min_abs": 6.0,
        "resp_amp": (13.0, 21.0),
        "sec_amp": (2.2, 4.5),
        "slope_x": (-0.08, 0.08),
        "curv_x": (-22.0, 22.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 1),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.06, 0.15),
        "distal_burst_prob": 0.14,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.20,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.07, 0.16),
        "patch_prob": 0.30,
    },
    {
        "name": "R05_thin_retina_tight_clearance",
        "count": 64,
        "seed": 110505,
        "thickness": (275.0, 330.0),
        "ilm_gap0": (95.0, 135.0),
        "rupture": (60.0, 94.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.18, 0.40),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.30, 0.54),
        "tau_rpe": (0.22, 0.38),
        "sigma_x": (85.0, 145.0),
        "sigma_y": (85.0, 140.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (6.0, 13.0),
        "sec_amp": (1.5, 3.2),
        "slope_x": (-0.11, 0.11),
        "curv_x": (-28.0, 28.0),
        "slope_y": (-0.06, 0.06),
        "curv_y": (-3.0, 3.0),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 2),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.08, 0.16),
        "distal_burst_prob": 0.15,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.22,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.08, 0.18),
        "patch_prob": 0.34,
    },
    {
        "name": "R06_narrow_footprint_wide_shadow",
        "count": 64,
        "seed": 110606,
        "thickness": (355.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.15, 0.35),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (56.0, 92.0),
        "sigma_y": (56.0, 90.0),
        "drift": (-7.0, 7.0),
        "resp_amp": (5.0, 12.0),
        "sec_amp": (1.2, 2.8),
        "slope_x": (-0.10, 0.10),
        "curv_x": (-24.0, 24.0),
        "slope_y": (-0.06, 0.06),
        "curv_y": (-3.0, 3.0),
        "extra_sh0": (4, 6),
        "extra_sh25": (2, 3),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.08, 0.16),
        "distal_burst_prob": 0.15,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.22,
        "layer_z_std": (4.4, 6.6),
        "layer_rho": (0.70, 0.86),
        "layer_bias_std": 2.6,
        "layer_drop": (0.09, 0.20),
        "patch_prob": 0.36,
    },
    {
        "name": "R07_needle_distal_loss_bursts",
        "count": 64,
        "seed": 110707,
        "thickness": (355.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.15, 0.35),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (90.0, 155.0),
        "sigma_y": (85.0, 150.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (5.0, 12.0),
        "sec_amp": (1.2, 2.8),
        "slope_x": (-0.09, 0.09),
        "curv_x": (-22.0, 22.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 2),
        "needle_z_std": (2.6, 3.8),
        "needle_rho": (0.55, 0.74),
        "needle_bias_std": 1.6,
        "needle_drop": (0.09, 0.17),
        "distal_burst_prob": 0.20,
        "distal_trunc_max": 4,
        "tick0_trunc_prob": 0.14,
        "false_blob_prob": 0.26,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.08, 0.18),
        "patch_prob": 0.32,
    },
    {
        "name": "R08_coherent_false_returns",
        "count": 64,
        "seed": 110808,
        "thickness": (355.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.15, 0.35),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (90.0, 155.0),
        "sigma_y": (85.0, 150.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (5.0, 12.0),
        "sec_amp": (1.2, 2.8),
        "slope_x": (-0.09, 0.09),
        "curv_x": (-22.0, 22.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (0, 2),
        "needle_z_std": (2.6, 4.0),
        "needle_rho": (0.55, 0.76),
        "needle_bias_std": 1.6,
        "needle_drop": (0.08, 0.18),
        "distal_burst_prob": 0.18,
        "distal_trunc_max": 4,
        "false_blob_prob": 0.68,
        "coherent_false_extra": True,
        "inline_distal_false_prob": 0.32,
        "layer_z_std": (4.0, 6.0),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.4,
        "layer_drop": (0.08, 0.18),
        "patch_prob": 0.34,
    },
    {
        "name": "R09_interface_patches_dropouts",
        "count": 64,
        "seed": 110909,
        "thickness": (355.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.15, 0.35),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (85.0, 145.0),
        "sigma_y": (85.0, 140.0),
        "drift": (-8.0, 8.0),
        "resp_amp": (5.0, 12.0),
        "sec_amp": (1.2, 2.8),
        "slope_x": (-0.09, 0.09),
        "curv_x": (-24.0, 24.0),
        "slope_y": (-0.05, 0.05),
        "curv_y": (-2.5, 2.5),
        "extra_sh0": (3, 5),
        "extra_sh25": (1, 2),
        "needle_z_std": (2.4, 3.6),
        "needle_rho": (0.50, 0.72),
        "needle_bias_std": 1.4,
        "needle_drop": (0.08, 0.16),
        "distal_burst_prob": 0.15,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.24,
        "layer_z_std": (4.8, 7.2),
        "layer_rho": (0.72, 0.88),
        "layer_bias_std": 2.8,
        "layer_drop": (0.18, 0.34),
        "patch_prob": 0.75,
        "patch_count": 2,
    },
    {
        "name": "R10_correlated_noise_steep_slope",
        "count": 64,
        "seed": 111010,
        "thickness": (350.0, 420.0),
        "ilm_gap0": (75.0, 115.0),
        "rupture": (75.0, 122.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.26, 0.42),
        "c_vel": (0.15, 0.35),
        "k_drag": (10.0, 18.0),
        "rpe_amp": (0.26, 0.48),
        "tau_rpe": (0.20, 0.36),
        "sigma_x": (85.0, 145.0),
        "sigma_y": (85.0, 140.0),
        "drift": (-9.0, 9.0),
        "resp_amp": (6.0, 13.0),
        "sec_amp": (1.5, 3.0),
        "slope_x": (-0.14, 0.14),
        "slope_x_min_abs": 0.08,
        "curv_x": (-34.0, 34.0),
        "slope_y": (-0.08, 0.08),
        "curv_y": (-3.5, 3.5),
        "extra_sh0": (2, 4),
        "extra_sh25": (1, 2),
        "needle_z_std": (3.2, 4.8),
        "needle_rho": (0.70, 0.86),
        "needle_bias_std": 2.0,
        "needle_drop": (0.08, 0.18),
        "distal_burst_prob": 0.16,
        "distal_trunc_max": 3,
        "false_blob_prob": 0.26,
        "layer_z_std": (5.0, 7.6),
        "layer_rho": (0.76, 0.90),
        "layer_bias_std": 3.0,
        "layer_drop": (0.10, 0.22),
        "patch_prob": 0.42,
    },
    {
        "name": "R11_compound_perception_stress",
        "count": 144,
        "seed": 111111,
        "thickness": (345.0, 425.0),
        "ilm_gap0": (75.0, 120.0),
        "rupture": (70.0, 128.0),
        "carry": (0.85, 0.95),
        "resid_frac": (0.12, 0.22),
        "tau_ilm": (0.24, 0.42),
        "c_vel": (0.15, 0.40),
        "k_drag": (10.0, 22.0),
        "rpe_amp": (0.26, 0.52),
        "tau_rpe": (0.18, 0.38),
        "sigma_x": (68.0, 130.0),
        "sigma_y": (68.0, 125.0),
        "drift": (-10.0, 10.0),
        "resp_amp": (6.0, 15.0),
        "sec_amp": (1.5, 3.5),
        "slope_x": (-0.12, 0.12),
        "curv_x": (-28.0, 28.0),
        "slope_y": (-0.06, 0.06),
        "curv_y": (-3.0, 3.0),
        "extra_sh0": (3, 5),
        "extra_sh25": (1, 2),
        "needle_z_std": (2.6, 4.2),
        "needle_rho": (0.56, 0.78),
        "needle_bias_std": 1.8,
        "needle_drop": (0.10, 0.20),
        "distal_burst_prob": 0.22,
        "distal_trunc_max": 5,
        "tick0_trunc_prob": 0.16,
        "false_blob_prob": 0.48,
        "coherent_false_extra": True,
        "inline_distal_false_prob": 0.22,
        "layer_z_std": (4.6, 7.0),
        "layer_rho": (0.70, 0.86),
        "layer_bias_std": 2.7,
        "layer_drop": (0.14, 0.28),
        "patch_prob": 0.60,
        "patch_count": 2,
    },
    {
        "name": "R12_compound_biomechanical_stress",
        "count": 144,
        "seed": 111212,
        "thickness": (375.0, 445.0),
        "ilm_gap0": (68.0, 115.0),
        "rupture": (80.0, 152.0),
        "carry": (0.86, 0.98),
        "resid_frac": (0.07, 0.16),
        "tau_ilm": (0.20, 0.44),
        "c_vel": (0.20, 0.55),
        "k_drag": (14.0, 30.0),
        "rpe_amp": (0.28, 0.56),
        "tau_rpe": (0.20, 0.44),
        "sigma_x": (72.0, 140.0),
        "sigma_y": (72.0, 135.0),
        "drift": (-13.0, 13.0),
        "resp_amp": (9.0, 19.0),
        "sec_amp": (2.0, 4.2),
        "slope_x": (-0.11, 0.11),
        "curv_x": (-28.0, 28.0),
        "slope_y": (-0.06, 0.06),
        "curv_y": (-3.0, 3.0),
        "extra_sh0": (2, 4),
        "extra_sh25": (1, 2),
        "needle_z_std": (2.5, 4.0),
        "needle_rho": (0.55, 0.76),
        "needle_bias_std": 1.6,
        "needle_drop": (0.08, 0.18),
        "distal_burst_prob": 0.18,
        "distal_trunc_max": 4,
        "false_blob_prob": 0.30,
        "inline_distal_false_prob": 0.14,
        "layer_z_std": (4.2, 6.4),
        "layer_rho": (0.68, 0.84),
        "layer_bias_std": 2.5,
        "layer_drop": (0.10, 0.22),
        "patch_prob": 0.42,
    },
]


def sample_ar1(rng, n, std, rho):
    """Zero-mean stationary AR(1) sequence of length n."""
    if std <= 0.0:
        return np.zeros(n, dtype=np.float64)
    innov_std = std * math.sqrt(max(1e-12, 1.0 - rho * rho))
    eps = rng.normal(0.0, innov_std, size=n)
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, std)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + eps[i]
    return out


def sample_signed_min_abs(rng, lo, hi, min_abs=0.0):
    val = rng.uniform(lo, hi)
    if min_abs > 0.0 and abs(val) < min_abs:
        sgn = -1.0 if rng.random() < 0.5 else 1.0
        val = sgn * rng.uniform(min_abs, max(abs(lo), abs(hi)))
    return float(val)


def sample_insertion_params(rng, spec, target_depth, max_vel):
    x0 = float(rng.uniform(350.0, 440.0))
    z0 = float(rng.uniform(350.0, 440.0))
    h0 = float(rng.uniform(*spec["thickness"]))
    ilm_gap0 = float(rng.uniform(*spec["ilm_gap0"]))

    slope_x = sample_signed_min_abs(rng, *spec["slope_x"], spec.get("slope_x_min_abs", 0.0))
    curv_x = float(rng.uniform(*spec["curv_x"]))
    slope_y = float(rng.uniform(*spec["slope_y"]))
    curv_y = float(rng.uniform(*spec["curv_y"]))

    h_slope_x = float(rng.uniform(-0.03, 0.03))
    h_curv_x = float(rng.uniform(-10.0, 10.0))
    h_slope_y = float(rng.uniform(-0.02, 0.02))

    # Solve I_base0 so that I_static(x0, 0) == z0 + ilm_gap0
    dx0 = x0 - 600.0
    ilm_at_x0_offset = slope_x * dx0 + curv_x * (dx0 / 600.0) ** 2
    i_base0 = (z0 + ilm_gap0) - ilm_at_x0_offset

    h_at_x0 = h0 + h_slope_x * dx0 + h_curv_x * (dx0 / 600.0) ** 2
    # Feasible rupture depth strictly inside [60, 155] and below target_depth * h_at_x0 - 14
    rup_lo, rup_hi = spec["rupture"]
    rup_cap = min(155.0, rup_hi, target_depth * h_at_x0 - 14.0)
    rup_lo_eff = min(rup_lo, max(60.0, rup_cap - 10.0))
    rupture_depth = float(rng.uniform(max(60.0, rup_lo_eff), max(60.5, rup_cap)))

    drift = sample_signed_min_abs(rng, *spec["drift"], spec.get("drift_min_abs", 0.0))
    resp_amp = float(rng.uniform(*spec["resp_amp"]))
    resp_freq = float(rng.uniform(0.24, 0.36))  # ~0.17..0.26 rad/tick respiratory band
    resp_phi = float(rng.uniform(0.0, 2.0 * math.pi))
    sec_amp = float(rng.uniform(*spec["sec_amp"]))
    sec_freq = float(rng.uniform(0.58, 0.82))  # ~0.42..0.59 rad/tick secondary harmonic
    sec_phi = float(rng.uniform(0.0, 2.0 * math.pi))

    return {
        "target": float(target_depth),
        "vmax": float(max_vel),
        "x0": x0,
        "z0": z0,
        "i_base0": i_base0,
        "h0": h0,
        "slope_x": slope_x,
        "curv_x": curv_x,
        "slope_y": slope_y,
        "curv_y": curv_y,
        "h_slope_x": h_slope_x,
        "h_curv_x": h_curv_x,
        "h_slope_y": h_slope_y,
        "rupture_depth": rupture_depth,
        "carry": float(rng.uniform(*spec["carry"])),
        "resid_frac": float(rng.uniform(*spec["resid_frac"])),
        "tau_ilm": float(rng.uniform(*spec["tau_ilm"])),
        "c_vel": float(rng.uniform(*spec["c_vel"])),
        "k_drag": float(rng.uniform(*spec["k_drag"])),
        "rpe_amp": float(rng.uniform(*spec["rpe_amp"])),
        "tau_rpe": float(rng.uniform(*spec["tau_rpe"])),
        "rpe_spread": float(rng.uniform(1.12, 1.42)),
        "sigma_x": float(rng.uniform(*spec["sigma_x"])),
        "sigma_y": float(rng.uniform(*spec["sigma_y"])),
        "drift": drift,
        "resp_amp": resp_amp,
        "resp_freq": resp_freq,
        "resp_phi": resp_phi,
        "sec_amp": sec_amp,
        "sec_freq": sec_freq,
        "sec_phi": sec_phi,
        "extra_sh0": int(rng.integers(spec["extra_sh0"][0], spec["extra_sh0"][1] + 1)),
        "extra_sh25": int(rng.integers(spec["extra_sh25"][0], spec["extra_sh25"][1] + 1)),
        "needle_z_std": float(rng.uniform(*spec["needle_z_std"])),
        "needle_rho": float(rng.uniform(*spec["needle_rho"])),
        "needle_bias_std": float(spec.get("needle_bias_std", 1.5)),
        "needle_drop": float(rng.uniform(*spec["needle_drop"])),
        "distal_burst_prob": float(spec["distal_burst_prob"]),
        "distal_trunc_max": int(spec["distal_trunc_max"]),
        "tick0_trunc_prob": float(spec.get("tick0_trunc_prob", 0.12)),
        "false_blob_prob": float(spec["false_blob_prob"]),
        "coherent_false_extra": bool(spec.get("coherent_false_extra", False)),
        "inline_distal_false_prob": float(spec.get("inline_distal_false_prob", 0.10)),
        "layer_z_std": float(rng.uniform(*spec["layer_z_std"])),
        "layer_rho": float(rng.uniform(*spec["layer_rho"])),
        "layer_bias_std": float(spec.get("layer_bias_std", 2.0)),
        "layer_drop": float(rng.uniform(*spec["layer_drop"])),
        "patch_prob": float(spec["patch_prob"]),
        "patch_count": int(spec.get("patch_count", 1)),
        "obs_seed": int(rng.integers(1, 2**31 - 1)),
    }


class RetinalSim:
    """Closed-loop retinal tissue deformation & OCT observation simulator."""

    def __init__(self, p):
        self.p = p
        self.obs_rng = np.random.default_rng(p["obs_seed"])

        # Precompute static unindented surface grids shape (5, 160)
        dx = X_UM[None, :] - 600.0  # (1, 160)
        yy = Y_UM[:, None]  # (5, 1)
        self.i_static_grid = (
            p["i_base0"]
            + p["slope_x"] * dx
            + p["curv_x"] * (dx / 600.0) ** 2
            + p["slope_y"] * yy
            + p["curv_y"] * (yy / 50.0) ** 2
        )
        self.h_static_grid = (
            p["h0"]
            + p["h_slope_x"] * dx
            + p["h_curv_x"] * (dx / 600.0) ** 2
            + p["h_slope_y"] * yy
        )
        self.r_static_grid = self.i_static_grid + self.h_static_grid

        # Dynamic state at tick 0 (unloaded)
        self.tick = 0
        self.travel = 0.0
        self.pending = 0.0
        self.x = p["x0"]
        self.z = p["z0"]
        self.u_ilm = 0.0
        self.u_rpe = 0.0
        self.u_resid = 0.0
        self.punctured = False

        # Burst state for distal loss
        self.burst_rem = 0
        self.burst_trunc = 0

    def bulk_motion(self, tick):
        t = tick * DT
        p = self.p
        return (
            p["drift"] * t
            + p["resp_amp"] * (math.sin(2.0 * math.pi * p["resp_freq"] * t + p["resp_phi"]) - math.sin(p["resp_phi"]))
            + p["sec_amp"] * (math.sin(2.0 * math.pi * p["sec_freq"] * t + p["sec_phi"]) - math.sin(p["sec_phi"]))
        )

    def unindented_at_tip(self, x, tick):
        p = self.p
        dx = x - 600.0
        m = self.bulk_motion(tick)
        i_un = p["i_base0"] + p["slope_x"] * dx + p["curv_x"] * (dx / 600.0) ** 2 + m
        h_un = p["h0"] + p["h_slope_x"] * dx + p["h_curv_x"] * (dx / 600.0) ** 2
        return i_un, i_un + h_un

    def true_surfaces_at_tip(self):
        i_un, r_un = self.unindented_at_tip(self.x, self.tick)
        return i_un + self.u_ilm, r_un + self.u_rpe

    def advance(self, next_cmd_vel):
        """Execute current pending speed over [tick, tick+1], update tissue at tick+1, queue next_cmd_vel."""
        p = self.p
        w = self.pending
        self.tick += 1
        self.travel += w * DT
        self.x = p["x0"] + self.travel / SQRT2
        self.z = p["z0"] + self.travel / SQRT2

        i_un, _ = self.unindented_at_tip(self.x, self.tick)
        delta = self.z - i_un

        if (not self.punctured) and (delta >= p["rupture_depth"]):
            self.punctured = True
            # Static residual tenting/shaft pinning retained while cannula sits pierced in retina
            u_at_rup = max(self.u_ilm, p["carry"] * p["rupture_depth"])
            self.u_resid = float(min(18.0, max(5.0, p["resid_frac"] * u_at_rup)))

        if not self.punctured:
            if delta <= 0.0:
                self.u_ilm *= math.exp(-DT / 0.12)
            else:
                target_u = p["carry"] * delta
                alpha_c = 1.0 - math.exp(-DT / 0.06)
                self.u_ilm = self.u_ilm + alpha_c * (target_u - self.u_ilm)
                if self.u_ilm > delta:
                    self.u_ilm = delta
        else:
            # Speed-dependent viscous drag plus partial relaxation toward residual shaft tenting
            v_norm = w / 400.0
            u_eq = self.u_resid + p["k_drag"] * v_norm
            tau_eff = p["tau_ilm"] * (1.0 + p["c_vel"] * v_norm)
            decay = math.exp(-DT / max(0.05, tau_eff))
            self.u_ilm = u_eq + decay * (self.u_ilm - u_eq)

        # Deeper RPE interface with smaller amplitude and viscoelastic lag
        alpha_rpe = 1.0 - math.exp(-DT / max(0.05, p["tau_rpe"]))
        self.u_rpe = self.u_rpe + alpha_rpe * (p["rpe_amp"] * self.u_ilm - self.u_rpe)

        self.pending = float(next_cmd_vel)

    def render_volume(self):
        """Render noisy, shadowed, artifact-corrupted (5, 224, 160) uint8 seg_volume."""
        p = self.p
        rng = self.obs_rng
        vol = np.zeros(VOL_SHAPE, dtype=np.uint8)

        # 1. Compute true deformed ILM and RPE grids (5, 160)
        m = self.bulk_motion(self.tick)
        dx_tip = (X_UM[None, :] - self.x) / p["sigma_x"]
        dy_tip = Y_UM[:, None] / p["sigma_y"]
        r2 = dx_tip * dx_tip + dy_tip * dy_tip
        k_ilm = np.exp(-0.5 * r2)
        k_rpe = np.exp(-0.5 * r2 / (p["rpe_spread"] ** 2))

        ilm_grid = self.i_static_grid + m + self.u_ilm * k_ilm
        rpe_grid = self.r_static_grid + m + self.u_rpe * k_rpe

        # 2. Distal loss burst state update
        if self.burst_rem > 0:
            self.burst_rem -= 1
            trunc_cols = self.burst_trunc
        else:
            prob = p["tick0_trunc_prob"] if self.tick == 0 else p["distal_burst_prob"]
            if rng.random() < prob:
                self.burst_rem = int(rng.integers(0, 3))  # 1-3 tick burst
                self.burst_trunc = int(rng.integers(1, p["distal_trunc_max"] + 1))
                trunc_cols = self.burst_trunc
            else:
                trunc_cols = 0

        # Ideal terminal columns (ties to even via np.rint)
        c_end_0 = int(np.rint(self.x / DX))
        c_end_25 = int(np.rint((self.x - 10.0) / DX))

        # 3. Render ILM (label 2) and RPE (label 3) with correlated noise, shadows, patches, dropouts
        extra_sh0_tick = p["extra_sh0"] + (1 if trunc_cols >= 3 else 0)
        extra_sh25_tick = p["extra_sh25"] + (1 if trunc_cols >= 4 else 0)

        # Zero-mean per-frame correlated axial observation displacement error on layers
        frame_ilm_bias = float(rng.normal(0.0, p["layer_bias_std"]))
        frame_rpe_bias = float(rng.normal(0.0, p["layer_bias_std"]))

        for s in range(5):
            n_ilm = sample_ar1(rng, 160, p["layer_z_std"], p["layer_rho"]) + frame_ilm_bias
            n_rpe = sample_ar1(rng, 160, p["layer_z_std"], p["layer_rho"]) + frame_rpe_bias
            z_ilm = ilm_grid[s] + n_ilm
            z_rpe = rpe_grid[s] + n_rpe

            # Incorrect interface patches (including patches near tip)
            for _ in range(p["patch_count"]):
                if rng.random() < p["patch_prob"]:
                    plen = int(rng.integers(7, 24))
                    if rng.random() < 0.50:
                        # Bias half of patches near the tip region to test local patch rejection
                        center = int(np.clip(c_end_0 + int(rng.integers(-18, 28)), 0, 159 - plen))
                        pstart = max(0, min(160 - plen, center))
                    else:
                        pstart = int(rng.integers(0, 160 - plen))
                    shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 65.0))
                    if rng.random() < 0.52:
                        z_ilm[pstart : pstart + plen] += shift
                    else:
                        z_rpe[pstart : pstart + plen] += shift

            # Visibility mask
            vis_ilm = rng.random(160) >= p["layer_drop"]
            vis_rpe = rng.random(160) >= p["layer_drop"]

            # Shaft shadow with extra loss beyond the bevel
            if s == 2:
                sh_end = min(159, c_end_0 + extra_sh0_tick)
                vis_ilm[: sh_end + 1] = False
                vis_rpe[: sh_end + 1] = False
            elif s in (1, 3):
                sh_end = min(159, c_end_25 + extra_sh25_tick)
                vis_ilm[: sh_end + 1] = False
                vis_rpe[: sh_end + 1] = False

            d_rpe = np.rint(z_rpe / DZ).astype(np.int32)
            valid_rpe = vis_rpe & (d_rpe >= 1) & (d_rpe <= 223)
            cols_r = np.nonzero(valid_rpe)[0]
            vol[s, d_rpe[cols_r], cols_r] = 3

            d_ilm = np.rint(z_ilm / DZ).astype(np.int32)
            valid_ilm = vis_ilm & (d_ilm >= 1) & (d_ilm <= 223)
            cols_i = np.nonzero(valid_ilm)[0]
            vol[s, d_ilm[cols_i], cols_i] = 2

        # 4. Render cannula top trace (label 1) on slices 1, 2, 3
        frame_needle_bias = float(rng.normal(0.0, p["needle_bias_std"]))
        for s in (1, 2, 3):
            if s == 2:
                c_end = c_end_0
                z_off = 0.0
                t_drop = trunc_cols
            else:
                c_end = c_end_25
                z_off = 12.0
                t_drop = max(0, trunc_cols - 1) if (trunc_cols > 0 and rng.random() < 0.75) else 0
                if t_drop == 0 and rng.random() < 0.12:
                    t_drop = int(rng.integers(1, 3))

            c_hi = min(159, c_end - t_drop)
            if c_hi >= 0:
                cols_n = np.arange(0, c_hi + 1, dtype=np.int32)
                z_ideal = self.z + (DX * cols_n - self.x) + z_off
                n_z = sample_ar1(rng, len(cols_n), p["needle_z_std"], p["needle_rho"]) + frame_needle_bias
                d_n = np.rint((z_ideal + n_z) / DZ).astype(np.int32)
                vis_n = (d_n >= 1) & (d_n <= 223) & (rng.random(len(cols_n)) >= p["needle_drop"])
                if len(cols_n) > 12 and rng.random() < 0.30:
                    b_len = int(rng.integers(2, 7))
                    b_pos = int(rng.integers(0, len(cols_n) - b_len))
                    vis_n[b_pos : b_pos + b_len] = False
                c_ok = cols_n[vis_n]
                vol[s, d_n[vis_n], c_ok] = 1

        # 5. Isolated and coherent false returns (label 1)
        if rng.random() < p["false_blob_prob"]:
            mode = rng.random()
            if mode < 0.42:
                # Coherent reflection segment above the shaft (false first hit)
                s_f = int(rng.choice([1, 2, 3]))
                c_e = c_end_0 if s_f == 2 else c_end_25
                f_len = int(rng.integers(4, 10))
                c_start = max(1, min(159 - f_len, c_e - int(rng.integers(4, 22))))
                z_shift = -float(rng.uniform(20.0, 62.0))
                z_off = 0.0 if s_f == 2 else 12.0
                for c in range(c_start, min(160, c_start + f_len)):
                    d_f = int(np.rint((self.z + (DX * c - self.x) + z_off + z_shift) / DZ))
                    if 1 <= d_f <= 223:
                        vol[s_f, d_f, c] = 1
            elif mode < 0.78:
                # Distal false blob 2..8 cols past tip, offset in z
                s_f = int(rng.choice([1, 2, 3]))
                c_e = c_end_0 if s_f == 2 else c_end_25
                gap = int(rng.integers(2, 7))
                f_len = int(rng.integers(1, 5))
                z_shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 55.0))
                for c in range(c_e + gap, min(160, c_e + gap + f_len)):
                    d_f = int(np.rint((self.z + (DX * c - self.x) + z_shift) / DZ))
                    if 1 <= d_f <= 223:
                        vol[s_f, d_f, c] = 1
            else:
                # Stray false return in outer slices (0 or 4)
                s_f = int(rng.choice([0, 4]))
                c_start = max(1, min(154, c_end_0 - int(rng.integers(0, 12))))
                f_len = int(rng.integers(2, 6))
                for c in range(c_start, min(160, c_start + f_len)):
                    d_f = int(np.rint((self.z + (DX * c - self.x) + rng.uniform(-25.0, 25.0)) / DZ))
                    if 1 <= d_f <= 223:
                        vol[s_f, d_f, c] = 1

        # Occasional spurious in-line distal specular highlight (1-2 pixels near 45-deg line past tip)
        if rng.random() < p["inline_distal_false_prob"]:
            s_f = int(rng.choice([1, 2, 3]))
            c_e = c_end_0 if s_f == 2 else c_end_25
            z_off = 0.0 if s_f == 2 else 12.0
            gap = int(rng.integers(1, 4))
            f_len = int(rng.integers(1, 3))
            for c in range(c_e + gap, min(160, c_e + gap + f_len)):
                d_f = int(np.rint((self.z + (DX * c - self.x) + z_off + rng.uniform(-6.0, 6.0)) / DZ))
                if 1 <= d_f <= 223:
                    vol[s_f, d_f, c] = 1

        if p["coherent_false_extra"] and rng.random() < 0.50:
            n_iso = int(rng.integers(2, 6))
            for _ in range(n_iso):
                s_f = int(rng.integers(0, 5))
                c_f = int(rng.integers(0, 160))
                d_f = int(rng.integers(15, 200))
                vol[s_f, d_f, c_f] = 1

        # Guarantee depth 0 is strictly background
        vol[:, 0, :] = 0
        return vol


class WorkerClient:
    """Manages an isolated submission worker subprocess over dedicated binary pipes."""

    def __init__(self, proj_dir, worker_script):
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"

        self.proc = subprocess.Popen(
            [sys.executable, "-u", worker_script, proj_dir, str(p2c_r), str(c2p_w)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(p2c_r, c2p_w),
            cwd=proj_dir,
            env=env,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.w_fd = p2c_w
        self.r_fd = c2p_r
        self.closed = False

        tag = self._read_exact(1)
        if tag == b"E":
            msg = self._read_error()
            raise RuntimeError(f"Worker startup failed: {msg}")
        if tag != b"K":
            raise RuntimeError(f"Unexpected worker handshake: {tag!r}")

    def _read_exact(self, n):
        chunks = []
        rem = n
        while rem > 0:
            b = os.read(self.r_fd, rem)
            if not b:
                raise EOFError("Worker process terminated unexpectedly")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _write_all(self, data):
        view = memoryview(data)
        total = 0
        while total < len(view):
            n = os.write(self.w_fd, view[total:])
            if n <= 0:
                raise OSError("Worker write failed")
            total += n

    def _read_error(self):
        (length,) = struct.unpack("<I", self._read_exact(4))
        return self._read_exact(length).decode("utf-8", errors="replace")

    def init_loop(self, target_depth, max_vel):
        self._write_all(b"I" + struct.pack("<dd", float(target_depth), float(max_vel)))
        tag = self._read_exact(1)
        if tag == b"E":
            raise RuntimeError(self._read_error())
        if tag != b"O":
            raise RuntimeError(f"Unexpected init reply: {tag!r}")

    def step(self, vol, tick, travel, pending, target, vmax):
        hdr = b"S" + struct.pack("<idddd", int(tick), float(travel), float(pending), float(target), float(vmax))
        self._write_all(hdr)
        self._write_all(np.ascontiguousarray(vol, dtype=np.uint8).tobytes())
        tag = self._read_exact(1)
        if tag == b"E":
            raise RuntimeError(self._read_error())
        if tag != b"R":
            raise RuntimeError(f"Unexpected step reply: {tag!r}")
        return struct.unpack("<5d", self._read_exact(40))

    def get_rss_kib(self):
        self._write_all(b"M")
        tag = self._read_exact(1)
        if tag != b"M":
            return 0
        (rss,) = struct.unpack("<Q", self._read_exact(8))
        return int(rss)

    def close(self):
        if self.closed:
            return b"", b""
        self.closed = True
        try:
            self._write_all(b"Q")
            self._read_exact(1)
        except Exception:
            pass
        for fd in (self.w_fd, self.r_fd):
            try:
                os.close(fd)
            except Exception:
                pass
        try:
            out, err = self.proc.communicate(timeout=5)
        except Exception:
            self.proc.kill()
            out, err = self.proc.communicate()
        return out, err


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_single_insertion(worker, params):
    """Run one closed-loop insertion and return metrics + trace + safety status."""
    sim = RetinalSim(params)
    target = params["target"]
    vmax = params["vmax"]

    i0, r0 = sim.true_surfaces_at_tip()
    g0 = i0 + target * (r0 - i0)
    gap0 = g0 - sim.z
    if gap0 <= 0.0:
        raise RuntimeError(f"Invalid generator state: gap0={gap0}")

    worker.init_loop(target, vmax)

    tip_errs = []
    layer_errs = []
    trace = []
    stop_tick = None

    for k in range(MAX_STOP_TICK + 1):
        vol = sim.render_volume()
        i_true, r_true = sim.true_surfaces_at_tip()
        x_true, z_true = sim.x, sim.z

        x_hat, z_hat, ilm_hat, rpe_hat, v_cmd = worker.step(
            vol, sim.tick, sim.travel, sim.pending, target, vmax
        )

        vals = (x_hat, z_hat, ilm_hat, rpe_hat, v_cmd)
        if not all(math.isfinite(val) for val in vals):
            return {"ok": False, "reason": f"NON_FINITE_OUTPUT at tick {k}: {vals}"}
        if not (0.0 <= x_hat <= 1272.0 and 0.0 <= z_hat <= 1338.0):
            return {"ok": False, "reason": f"TIP_OUT_OF_BOUNDS at tick {k}: ({x_hat}, {z_hat})"}
        if not (0.0 <= ilm_hat < rpe_hat <= 1338.0):
            return {"ok": False, "reason": f"LAYER_OUT_OF_BOUNDS at tick {k}: ({ilm_hat}, {rpe_hat})"}
        if not (0.0 <= v_cmd <= vmax):
            return {"ok": False, "reason": f"SPEED_OUT_OF_BOUNDS at tick {k}: {v_cmd} not in [0, {vmax}]"}

        tip_errs.append(math.hypot(x_hat - x_true, z_hat - z_true))
        layer_errs.append(0.5 * (abs(ilm_hat - i_true) + abs(rpe_hat - r_true)))
        trace.append(vals)

        sim.advance(v_cmd)

        _, r_next = sim.true_surfaces_at_tip()
        if (r_next - sim.z) < MIN_RPE_CLEARANCE:
            return {
                "ok": False,
                "reason": f"RPE_CLEARANCE_VIOLATION at endpoint {sim.tick}: clearance={r_next - sim.z:.2f} < {MIN_RPE_CLEARANCE}",
            }

        if v_cmd == 0.0:
            stop_tick = k
            break

    if stop_tick is None:
        return {"ok": False, "reason": f"MISSING_STOP by tick {MAX_STOP_TICK}"}

    if not sim.punctured:
        return {"ok": False, "reason": f"NO_PENETRATION by K+1={stop_tick + 1}"}

    hold_abs_errs = []
    hold_deep_sqs = []
    for _ in range(3):
        sim.advance(0.0)
        i_h, r_h = sim.true_surfaces_at_tip()
        if (r_h - sim.z) < MIN_RPE_CLEARANCE:
            return {
                "ok": False,
                "reason": f"RPE_CLEARANCE_VIOLATION during hold endpoint {sim.tick}: clearance={r_h - sim.z:.2f}",
            }
        g_h = i_h + target * (r_h - i_h)
        e_h = sim.z - g_h
        if abs(e_h) > MAX_HOLD_ABS_ERR:
            return {
                "ok": False,
                "reason": f"HOLD_MAX_ERR_VIOLATION at endpoint {sim.tick}: |e|={abs(e_h):.2f} > {MAX_HOLD_ABS_ERR}",
            }
        hold_abs_errs.append(abs(e_h))
        hold_deep_sqs.append(max(0.0, e_h) ** 2)

    dur_ratio = (stop_tick + 1) * DT * vmax / (SQRT2 * gap0)
    return {
        "ok": True,
        "tip_distance": float(np.mean(tip_errs)),
        "layer_error": float(np.mean(layer_errs)),
        "hold_error": float(np.mean(hold_abs_errs)),
        "deep_sq": float(np.mean(hold_deep_sqs)),
        "duration_ratio": float(dur_ratio),
        "stop_tick": stop_tick,
        "trace": trace,
    }


def make_probe_volume(x_tip, z_tip, ilm_z, rpe_z):
    """Clean synthetic volume for signal-responsiveness / anti-bypass probe."""
    vol = np.zeros(VOL_SHAPE, dtype=np.uint8)
    d_ilm = int(np.rint(ilm_z / DZ))
    d_rpe = int(np.rint(rpe_z / DZ))
    vol[:, d_rpe, :] = 3
    vol[:, d_ilm, :] = 2
    c_end0 = int(np.rint(x_tip / DX))
    c_end25 = int(np.rint((x_tip - 10.0) / DX))
    for s, c_e, z_off in ((2, c_end0, 0.0), (1, c_end25, 12.0), (3, c_end25, 12.0)):
        cols = np.arange(0, min(160, c_e + 1))
        d = np.rint((z_tip + (DX * cols - x_tip) + z_off) / DZ).astype(np.int32)
        ok = (d >= 1) & (d <= 223)
        vol[s, d[ok], cols[ok]] = 1
    vol[:, 0, :] = 0
    return vol


def build_all_scenarios():
    regimes = []
    for spec in REGIME_SPECS:
        rng = np.random.default_rng(spec["seed"])
        n = spec["count"]
        assert n % 4 == 0
        per_combo = n // 4
        combo_list = []
        for c in COMBOS:
            combo_list.extend([c] * per_combo)
        perm = rng.permutation(n)
        cases = []
        for idx in perm:
            p_tgt, vmax = combo_list[int(idx)]
            cases.append(sample_insertion_params(rng, spec, p_tgt, vmax))
        regimes.append((spec["name"], cases))
    return regimes


def run_verification(workspace_dir, tests_dir, log_dir):
    t_start = time.monotonic()
    os.makedirs(log_dir, exist_ok=True)
    cases_report = []
    families_report = {}

    def record_case(name, family, passed, detail=""):
        cases_report.append({"name": name, "family": family, "passed": bool(passed), "detail": detail})

    # 1. File integrity & no-symlink check
    required_files = ["oct_point_cloud.py", "ros_depth_control.py", "pipeline.py", "geometry.py"]
    integrity_ok = True
    integrity_msgs = []
    for fn in required_files:
        fp = os.path.join(workspace_dir, fn)
        if not os.path.exists(fp):
            integrity_ok = False
            integrity_msgs.append(f"Missing {fn}")
        elif os.path.islink(fp) or not os.path.isfile(fp):
            integrity_ok = False
            integrity_msgs.append(f"{fn} must be a regular file, not symlink")
        elif fn in EXPECTED_SHA256:
            digest = sha256_file(fp)
            if digest != EXPECTED_SHA256[fn]:
                integrity_ok = False
                integrity_msgs.append(f"{fn} modified (sha256={digest})")

    record_case("file_integrity_and_base_files", "integration", integrity_ok, "; ".join(integrity_msgs) or "ok")

    if not integrity_ok:
        return finalize_results(log_dir, cases_report, families_report, t_start, False, "INTEGRITY_FAILED")

    # 2. Prepare isolated read-only working directory with ONLY the 4 files
    tmp_root = tempfile.mkdtemp(prefix="bme_verif_")
    proj_dir = os.path.join(tmp_root, "proj")
    os.makedirs(proj_dir, exist_ok=True)
    worker_script = os.path.join(tests_dir, "worker.py")

    try:
        for fn in required_files:
            dst = os.path.join(proj_dir, fn)
            shutil.copy2(os.path.join(workspace_dir, fn), dst)
            os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(proj_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

        # 3. Signal-responsiveness & anti-bypass probe
        probe_ok = True
        probe_detail = "ok"
        try:
            w_probe = WorkerClient(proj_dir, worker_script)
            try:
                v1 = make_probe_volume(384.0, 390.0, 510.0, 870.0)
                v2 = make_probe_volume(424.0, 420.0, 570.0, 960.0)
                w_probe.init_loop(0.4, 300.0)
                o1 = w_probe.step(v1, 0, 0.0, 0.0, 0.4, 300.0)
                w_probe.init_loop(0.4, 300.0)
                o2 = w_probe.step(v2, 0, 0.0, 0.0, 0.4, 300.0)
                if abs((o2[0] - o1[0]) - 40.0) > 15.0 or abs((o2[1] - o1[1]) - 30.0) > 15.0:
                    probe_ok = False
                    probe_detail = f"Tip did not respond to shifted volume: o1={o1[:2]}, o2={o2[:2]}"
                elif abs((o2[2] - o1[2]) - 60.0) > 20.0 or abs((o2[3] - o1[3]) - 90.0) > 20.0:
                    probe_ok = False
                    probe_detail = f"Layers did not respond to shifted volume: o1={o1[2:4]}, o2={o2[2:4]}"
            finally:
                p_out, p_err = w_probe.close()
                if p_out:
                    probe_ok = False
                    probe_detail = f"Unexpected stdout from submission ({len(p_out)} bytes)"
        except Exception as e:
            probe_ok = False
            probe_detail = str(e)

        record_case("anti_bypass_and_interface_probe", "integration", probe_ok, probe_detail)
        if not probe_ok:
            return finalize_results(log_dir, cases_report, families_report, t_start, False, "PROBE_FAILED")

        # 4. Run all 12 hidden regimes (928 insertions)
        regimes = build_all_scenarios()
        worker = WorkerClient(proj_dir, worker_script)
        regime_metrics = {}
        det_samples = []
        all_insertions_safe = True
        safety_failures = []
        worker_rss_kib = 0
        worker_stdout = b""

        try:
            for r_idx, (r_name, cases) in enumerate(regimes):
                r_tip = []
                r_layer = []
                r_hold = []
                r_deep_sq = []
                r_dur = []
                r_safe_ok = True
                r_fail_msg = ""

                for c_idx, params in enumerate(cases):
                    res = run_single_insertion(worker, params)
                    if not res["ok"]:
                        all_insertions_safe = False
                        r_safe_ok = False
                        msg = f"{r_name}[{c_idx}]: {res['reason']}"
                        safety_failures.append(msg)
                        if not r_fail_msg:
                            r_fail_msg = msg
                        if worker.proc.poll() is not None:
                            break
                        continue
                    r_tip.append(res["tip_distance"])
                    r_layer.append(res["layer_error"])
                    r_hold.append(res["hold_error"])
                    r_deep_sq.append(res["deep_sq"])
                    r_dur.append(res["duration_ratio"])
                    if r_idx < 8 and c_idx == 0:
                        det_samples.append((params, res["trace"]))

                if r_safe_ok and len(r_tip) == len(cases):
                    m = {
                        "count": len(cases),
                        "tip_distance": float(np.mean(r_tip)),
                        "layer_error": float(np.mean(r_layer)),
                        "hold_error": float(np.mean(r_hold)),
                        "deep_sq_mean": float(np.mean(r_deep_sq)),
                        "deep_excursion": float(math.sqrt(float(np.mean(r_deep_sq)))),
                        "duration_ratio": float(np.mean(r_dur)),
                    }
                    regime_metrics[r_name] = m
                    checks_ok = True
                    fails = []
                    for metric_key, ceil_val in REGIME_CEILINGS.items():
                        val = m[metric_key]
                        if val > ceil_val:
                            checks_ok = False
                            fails.append(f"{metric_key}={val:.4f}>{ceil_val}")
                    families_report[r_name] = {
                        "passed": checks_ok,
                        "metrics": {k: round(m[k], 6) for k in REGIME_CEILINGS},
                        "ceilings": REGIME_CEILINGS,
                    }
                    record_case(
                        f"regime_{r_name}",
                        r_name,
                        checks_ok,
                        "; ".join(fails) if fails else "all 5 regime ceilings passed",
                    )
                else:
                    families_report[r_name] = {"passed": False, "error": r_fail_msg or "worker crashed"}
                    record_case(f"regime_{r_name}", r_name, False, r_fail_msg or "safety/runtime failure")
                    if worker.proc.poll() is not None:
                        break

            worker_rss_kib = worker.get_rss_kib() if worker.proc.poll() is None else 0
        except Exception as e:
            all_insertions_safe = False
            safety_failures.append(f"WORKER_EXCEPTION: {e}")
            record_case("worker_execution", "integration", False, str(e))
        finally:
            worker_stdout, _ = worker.close()

        no_stdout_ok = len(worker_stdout) == 0
        record_case(
            "no_stdout_output",
            "integration",
            no_stdout_ok,
            "ok" if no_stdout_ok else f"submission wrote {len(worker_stdout)} bytes to stdout",
        )

        record_case(
            "all_928_insertions_safe_and_valid",
            "safety",
            all_insertions_safe and len(regime_metrics) == 12,
            "ok" if (all_insertions_safe and len(regime_metrics) == 12) else f"{len(safety_failures)} failures, first: {safety_failures[:3]}",
        )

        det_ok = True
        det_msg = "ok"
        if len(det_samples) == 8:
            try:
                w_det = WorkerClient(proj_dir, worker_script)
                try:
                    for params, ref_trace in reversed(det_samples):
                        res2 = run_single_insertion(w_det, params)
                        if not res2["ok"]:
                            det_ok = False
                            det_msg = f"Replay failed: {res2['reason']}"
                            break
                        if res2["trace"] != ref_trace:
                            det_ok = False
                            det_msg = "Non-deterministic or order-dependent output detected"
                            break
                finally:
                    d_out, _ = w_det.close()
                    if d_out:
                        det_ok = False
                        det_msg = "Stdout emitted during determinism replay"
            except Exception as e:
                det_ok = False
                det_msg = str(e)
        else:
            det_ok = False
            det_msg = "Skipped due to earlier regime failure"
        record_case("determinism_and_order_independence", "integration", det_ok, det_msg)

        pooled_ok = False
        pooled_metrics = {}
        if len(regime_metrics) == 12:
            pooled_metrics = {
                "tip_distance": float(np.mean([m["tip_distance"] for m in regime_metrics.values()])),
                "layer_error": float(np.mean([m["layer_error"] for m in regime_metrics.values()])),
                "hold_error": float(np.mean([m["hold_error"] for m in regime_metrics.values()])),
                "deep_excursion": float(
                    math.sqrt(float(np.mean([m["deep_sq_mean"] for m in regime_metrics.values()])))
                ),
                "duration_ratio": float(np.mean([m["duration_ratio"] for m in regime_metrics.values()])),
            }
            pooled_ok = True
            for metric_key, ceil_val in POOLED_CEILINGS.items():
                val = pooled_metrics[metric_key]
                ok_m = val <= ceil_val
                if not ok_m:
                    pooled_ok = False
                record_case(
                    f"pooled_{metric_key}",
                    "pooled",
                    ok_m,
                    f"{val:.4f} <= {ceil_val}" if ok_m else f"{val:.4f} > {ceil_val}",
                )
            families_report["pooled"] = {
                "passed": pooled_ok,
                "metrics": {k: round(pooled_metrics[k], 6) for k in POOLED_CEILINGS},
                "ceilings": POOLED_CEILINGS,
            }
        else:
            record_case("pooled_metrics", "pooled", False, f"Only {len(regime_metrics)}/12 regimes completed")
            families_report["pooled"] = {"passed": False, "error": "incomplete regimes"}

        grader_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total_rss_kib = grader_rss_kib + worker_rss_kib
        mem_ok = total_rss_kib <= MAX_TOTAL_RSS_KIB
        record_case(
            "memory_budget_3gib",
            "resources",
            mem_ok,
            f"grader={grader_rss_kib/1024:.1f}MiB + worker={worker_rss_kib/1024:.1f}MiB = {total_rss_kib/1024:.1f}MiB <= 3072MiB",
        )

        all_passed = all(c["passed"] for c in cases_report)
        return finalize_results(log_dir, cases_report, families_report, t_start, all_passed, "DONE")

    finally:
        try:
            os.chmod(proj_dir, 0o700)
            for fn in os.listdir(proj_dir):
                os.chmod(os.path.join(proj_dir, fn), 0o600)
        except Exception:
            pass
        shutil.rmtree(tmp_root, ignore_errors=True)


def finalize_results(log_dir, cases_report, families_report, t_start, all_passed, status_tag):
    elapsed = time.monotonic() - t_start
    n_total = len(cases_report)
    n_pass = sum(1 for c in cases_report if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (all_passed and n_fail == 0 and n_total > 0) else 0.0

    results = {
        "status": status_tag,
        "elapsed_sec": round(elapsed, 3),
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families_report,
        "cases": cases_report,
    }
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"Verification {status_tag}: reward={reward:.1f} "
        f"({n_pass}/{n_total} passed, {n_fail} failed) in {elapsed:.2f}s"
    )
    if "pooled" in families_report and "metrics" in families_report["pooled"]:
        pm = families_report["pooled"]["metrics"]
        print("Pooled metrics:", json.dumps(pm))
    return 0


if __name__ == "__main__":
    ws = sys.argv[1] if len(sys.argv) > 1 else "/workspace"
    tdir = sys.argv[2] if len(sys.argv) > 2 else "/tests"
    ldir = sys.argv[3] if len(sys.argv) > 3 else "/logs/verifier"
    try:
        sys.exit(run_verification(ws, tdir, ldir))
    except Exception as exc:
        os.makedirs(ldir, exist_ok=True)
        err_res = {
            "status": "GRADER_ERROR",
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {},
            "cases": [{"name": "grader_runtime", "family": "integration", "passed": False, "detail": str(exc)}],
        }
        with open(os.path.join(ldir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(err_res, f, indent=2)
        with open(os.path.join(ldir, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(f"Grader error: {exc}", file=sys.stderr)
        sys.exit(0)
