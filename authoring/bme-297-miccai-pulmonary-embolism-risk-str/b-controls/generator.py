"""Independent synthetic paired pulmonary arterial angiography phantom generator.

Strictly follows CONTRACT.md observation envelope, graph topology, 6-block rigid
motion model, tapered lumen geometry, blood enhancement with regional error and
longitudinal drift, pass-specific transient contrast mixing, axial Gaussian PSF
blur (truncate=4 half-round-up, nearest-end continuation), delayed clamping
shift, additive Gaussian noise, signed streaks, and sporadic missing stations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


CLOT_FLOOR_HU = 45.0

# Exact acceptance ceilings from CONTRACT.md
LIMITS = {
    1:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.023,  "B": 0.00334},
    2:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.031,  "B": 0.00577},
    3:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.028,  "B": 0.00455},
    4:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.025,  "B": 0.00412},
    5:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.031,  "B": 0.00742},
    6:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.028,  "B": 0.0038},
    7:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.0318, "B": 0.00726},
    8:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.028,  "B": 0.00526},
    9:  {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.029,  "B": 0.00581},
    10: {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.0345, "B": 0.0076},
    11: {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.027,  "B": 0.00471},
    12: {"D": 0.284, "U": 0.00553, "S": 0.000706, "V": 0.18,   "I": 0.035,  "B": 0.00572},
}
POOLED_LIMITS = {"D": 0.112, "U": 0.00354, "S": 0.000462, "V": 0.0945, "I": 0.0254, "B": 0.00539}

CASES_PER_REGIME = 448


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: int
    name: str
    # Bolus & noise
    pool0_range: tuple[float, float] = (275.0, 355.0)
    pool1_range: tuple[float, float] = (210.0, 290.0)
    noise0_range: tuple[float, float] = (9.0, 14.0)
    noise1_range: tuple[float, float] = (9.0, 14.0)
    # Axial PSF (stations, within [0.68, 1.80])
    psf0_range: tuple[float, float] = (0.78, 1.02)
    psf1_range: tuple[float, float] = (0.82, 1.08)
    # Rigid block motion (integer shifts in [-3, +3])
    max_shift: int = 2
    large_shift_prob: float = 0.0
    # Delayed radius boundary quality
    rad_cal_max: float = 0.025
    rad_smooth_err: float = 0.015
    rad_white_err: float = 0.012
    # Tissue involvement (clot probability per level 1..4)
    p_clot_prox: float = 0.16   # levels 1-2
    p_clot_lobar: float = 0.22  # level 3
    p_clot_seg: float = 0.20    # level 4
    # Lesion shape
    len_range: tuple[int, int] = (4, 14)
    short_prob: float = 0.08
    flat_core_prob: float = 0.50
    complete_occ_prob: float = 0.18
    # Regional blood error & longitudinal drift
    reg_err_std: float = 0.018
    drift_amp: float = 0.020
    # Transient contrast mixing
    p_mix_one: float = 0.16
    p_mix_both: float = 0.015
    mix_peak_range: tuple[float, float] = (0.20, 0.72)
    # Streaks & missingness
    p_streak: float = 0.005
    streak_sigma_range: tuple[float, float] = (4.5, 7.5)
    p_nan: float = 0.012


REGIME_SPECS: dict[int, RegimeSpec] = {
    # Group 1: Nominal clean baseline (I<=0.023, B<=0.00334)
    1: RegimeSpec(
        regime_id=1, name="nominal_baseline",
        pool0_range=(285.0, 355.0), pool1_range=(230.0, 295.0),
        noise0_range=(8.5, 12.5), noise1_range=(8.5, 12.5),
        psf0_range=(0.74, 0.96), psf1_range=(0.76, 1.00),
        max_shift=2,
        rad_cal_max=0.02, rad_smooth_err=0.012, rad_white_err=0.010,
        p_clot_prox=0.14, p_clot_lobar=0.19, p_clot_seg=0.18,
        len_range=(4, 14), short_prob=0.05,
        reg_err_std=0.015, drift_amp=0.016,
        p_mix_one=0.12, p_mix_both=0.01,
        p_streak=0.004, p_nan=0.010,
    ),
    # Group 2: Low bolus strength / elevated noise (I<=0.031, B<=0.00577)
    2: RegimeSpec(
        regime_id=2, name="low_bolus_low_snr",
        pool0_range=(185.0, 250.0), pool1_range=(155.0, 220.0),
        noise0_range=(12.5, 17.5), noise1_range=(11.5, 16.5),
        psf0_range=(0.82, 1.15), psf1_range=(0.85, 1.20),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.15, p_clot_lobar=0.23, p_clot_seg=0.22,
        len_range=(4, 14), short_prob=0.10,
        reg_err_std=0.022, drift_amp=0.024,
        p_mix_one=0.18, p_mix_both=0.015,
        p_streak=0.007, p_nan=0.018,
    ),
    # Group 3: Strong regional blood error & longitudinal drift (I<=0.028, B<=0.00455)
    3: RegimeSpec(
        regime_id=3, name="blood_error_and_drift",
        pool0_range=(250.0, 340.0), pool1_range=(195.0, 275.0),
        noise0_range=(10.0, 14.5), noise1_range=(10.0, 14.5),
        psf0_range=(0.80, 1.12), psf1_range=(0.84, 1.16),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.15, p_clot_lobar=0.22, p_clot_seg=0.20,
        len_range=(4, 14), short_prob=0.08,
        reg_err_std=0.055, drift_amp=0.060,
        p_mix_one=0.16, p_mix_both=0.015,
        p_streak=0.006, p_nan=0.015,
    ),
    # Group 4: Poor delayed boundary quality (I<=0.025, B<=0.00412)
    4: RegimeSpec(
        regime_id=4, name="poor_boundary_quality",
        pool0_range=(265.0, 345.0), pool1_range=(210.0, 285.0),
        noise0_range=(9.5, 13.5), noise1_range=(9.5, 13.5),
        psf0_range=(0.78, 1.05), psf1_range=(0.82, 1.10),
        max_shift=3, large_shift_prob=0.40,
        rad_cal_max=0.05, rad_smooth_err=0.036, rad_white_err=0.034,
        p_clot_prox=0.15, p_clot_lobar=0.23, p_clot_seg=0.21,
        len_range=(4, 14), short_prob=0.08,
        reg_err_std=0.020, drift_amp=0.022,
        p_mix_one=0.15, p_mix_both=0.015,
        p_streak=0.005, p_nan=0.015,
    ),
    # Group 5: High tissue involvement / heavy clot burden (I<=0.031, B<=0.00742)
    5: RegimeSpec(
        regime_id=5, name="high_tissue_involvement",
        pool0_range=(255.0, 335.0), pool1_range=(200.0, 275.0),
        noise0_range=(10.0, 14.5), noise1_range=(10.0, 14.5),
        psf0_range=(0.85, 1.20), psf1_range=(0.90, 1.25),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.24, p_clot_lobar=0.36, p_clot_seg=0.36,
        len_range=(4, 15), short_prob=0.08,
        flat_core_prob=0.58, complete_occ_prob=0.22,
        reg_err_std=0.022, drift_amp=0.025,
        p_mix_one=0.18, p_mix_both=0.015,
        p_streak=0.006, p_nan=0.016,
    ),
    # Group 6: Large respiratory motion & differential block shifts (I<=0.028, B<=0.00380)
    6: RegimeSpec(
        regime_id=6, name="large_differential_motion",
        pool0_range=(265.0, 345.0), pool1_range=(215.0, 290.0),
        noise0_range=(9.5, 13.5), noise1_range=(9.5, 13.5),
        psf0_range=(0.76, 1.04), psf1_range=(0.80, 1.08),
        max_shift=3, large_shift_prob=0.80,
        rad_cal_max=0.04, rad_smooth_err=0.022, rad_white_err=0.020,
        p_clot_prox=0.16, p_clot_lobar=0.23, p_clot_seg=0.21,
        len_range=(3, 14), short_prob=0.10,
        reg_err_std=0.022, drift_amp=0.024,
        p_mix_one=0.22, p_mix_both=0.015,
        p_streak=0.006, p_nan=0.015,
    ),
    # Group 7: Severe axial PSF blur / low resolution (I<=0.0318, B<=0.00726)
    7: RegimeSpec(
        regime_id=7, name="severe_psf_blur",
        pool0_range=(250.0, 335.0), pool1_range=(200.0, 280.0),
        noise0_range=(10.0, 14.5), noise1_range=(10.0, 14.5),
        psf0_range=(1.32, 1.76), psf1_range=(1.36, 1.80),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.16, p_clot_lobar=0.25, p_clot_seg=0.24,
        len_range=(3, 14), short_prob=0.15,
        reg_err_std=0.022, drift_amp=0.025,
        p_mix_one=0.18, p_mix_both=0.015,
        p_streak=0.006, p_nan=0.016,
    ),
    # Group 8: Short steep lesion shapes & near-threshold peaks (I<=0.028, B<=0.00526)
    8: RegimeSpec(
        regime_id=8, name="compact_steep_lesions",
        pool0_range=(260.0, 340.0), pool1_range=(205.0, 285.0),
        noise0_range=(10.0, 14.5), noise1_range=(10.0, 14.5),
        psf0_range=(0.86, 1.22), psf1_range=(0.90, 1.26),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.16, p_clot_lobar=0.24, p_clot_seg=0.24,
        len_range=(2, 7), short_prob=0.55,
        flat_core_prob=0.35, complete_occ_prob=0.22,
        reg_err_std=0.020, drift_amp=0.022,
        p_mix_one=0.18, p_mix_both=0.015,
        p_streak=0.006, p_nan=0.015,
    ),
    # Group 9: Asymmetric resolution & unequal dual-pass SNR (I<=0.029, B<=0.00581)
    9: RegimeSpec(
        regime_id=9, name="asymmetric_resolution_snr",
        pool0_range=(255.0, 340.0), pool1_range=(175.0, 250.0),
        noise0_range=(9.5, 13.5), noise1_range=(12.5, 17.5),
        psf0_range=(0.70, 0.98), psf1_range=(1.40, 1.80),
        max_shift=3, large_shift_prob=0.40,
        rad_cal_max=0.035, rad_smooth_err=0.020, rad_white_err=0.018,
        p_clot_prox=0.16, p_clot_lobar=0.24, p_clot_seg=0.23,
        len_range=(3, 14), short_prob=0.14,
        reg_err_std=0.028, drift_amp=0.030,
        p_mix_one=0.20, p_mix_both=0.015,
        p_streak=0.008, p_nan=0.020,
    ),
    # Group 10: Combined severe resolution + burden + drift + missingness (I<=0.0345, B<=0.00760)
    10: RegimeSpec(
        regime_id=10, name="combined_blur_burden_drift",
        pool0_range=(225.0, 305.0), pool1_range=(185.0, 260.0),
        noise0_range=(10.5, 15.0), noise1_range=(10.5, 15.0),
        psf0_range=(1.10, 1.52), psf1_range=(1.15, 1.60),
        max_shift=3, large_shift_prob=0.40,
        rad_cal_max=0.04, rad_smooth_err=0.024, rad_white_err=0.020,
        p_clot_prox=0.20, p_clot_lobar=0.30, p_clot_seg=0.28,
        len_range=(3, 14), short_prob=0.16,
        reg_err_std=0.036, drift_amp=0.040,
        p_mix_one=0.22, p_mix_both=0.018,
        p_streak=0.010, p_nan=0.030,
    ),
    # Group 11: Missing stations & signed streaks stress (I<=0.027, B<=0.00471)
    11: RegimeSpec(
        regime_id=11, name="missingness_and_streaks",
        pool0_range=(255.0, 340.0), pool1_range=(205.0, 285.0),
        noise0_range=(10.0, 14.5), noise1_range=(10.0, 14.5),
        psf0_range=(0.82, 1.15), psf1_range=(0.85, 1.18),
        max_shift=2,
        rad_cal_max=0.03, rad_smooth_err=0.018, rad_white_err=0.016,
        p_clot_prox=0.16, p_clot_lobar=0.23, p_clot_seg=0.21,
        len_range=(4, 14), short_prob=0.10,
        reg_err_std=0.022, drift_amp=0.025,
        p_mix_one=0.18, p_mix_both=0.015,
        p_streak=0.026, streak_sigma_range=(5.0, 9.0), p_nan=0.090,
    ),
    # Group 12: Heavy transient contrast mixing + motion + bolus variation (I<=0.035, B<=0.00572)
    12: RegimeSpec(
        regime_id=12, name="heavy_transient_mixing",
        pool0_range=(225.0, 315.0), pool1_range=(180.0, 265.0),
        noise0_range=(10.5, 15.0), noise1_range=(10.5, 15.0),
        psf0_range=(0.85, 1.25), psf1_range=(0.90, 1.28),
        max_shift=3, large_shift_prob=0.45,
        rad_cal_max=0.04, rad_smooth_err=0.024, rad_white_err=0.020,
        p_clot_prox=0.18, p_clot_lobar=0.26, p_clot_seg=0.24,
        len_range=(3, 14), short_prob=0.14,
        reg_err_std=0.032, drift_amp=0.035,
        p_mix_one=0.45, p_mix_both=0.035,
        mix_peak_range=(0.25, 0.80),
        p_streak=0.010, p_nan=0.024,
    ),
}


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Normalized discrete Gaussian truncated at floor(4*sigma + 0.5)."""
    rad = int(math.floor(4.0 * float(sigma) + 0.5))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= k.sum()
    return k


def blur_rows_nearest(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Convolve each row of (E, W) with discrete Gaussian, nearest-end padding."""
    k = gaussian_kernel_1d(sigma)
    rad = len(k) // 2
    if rad == 0:
        return arr.copy()
    padded = np.pad(arr, ((0, 0), (rad, rad)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, len(k), axis=1)
    return np.einsum("ewk,k->ew", win, k)


def _sample_trapezoid(rng: np.random.Generator, length: int, peak: float,
                      flat_core_prob: float) -> np.ndarray:
    """Sample a single contiguous defect with roughly linear shoulders and optional flat core."""
    if length == 2:
        if rng.random() < 0.45:
            return np.array([peak, peak], dtype=np.float64)
        u = rng.uniform(0.55, 0.95)
        arr = np.array([peak * u, peak], dtype=np.float64)
        if rng.random() < 0.5:
            arr = arr[::-1].copy()
        return arr

    # Decide flat core length c in [0, length - 2]
    if peak >= 0.999:
        c_max = max(1, length - 2)
        c = int(rng.integers(1, c_max + 1)) if rng.random() < 0.75 else 0
    elif rng.random() < flat_core_prob:
        c = int(rng.integers(1, max(2, length - 1)))
    else:
        c = 0

    if c == 0:
        # Tent / triangle with peak at interior or endpoint index p in [0, length-1]
        p = int(rng.integers(0, length))
        left_steps = p + 1
        right_steps = length - p
        prof = np.empty(length, dtype=np.float64)
        for idx in range(length):
            if idx <= p:
                prof[idx] = peak * (idx + 1) / left_steps
            else:
                prof[idx] = peak * (length - idx) / right_steps
    else:
        rem = length - c
        if rem == 1:
            r_l = 1 if rng.random() < 0.5 else 0
            r_r = 1 - r_l
        else:
            r_l = int(rng.integers(1, rem))
            r_r = rem - r_l
        prof = np.empty(length, dtype=np.float64)
        for idx in range(r_l):
            prof[idx] = peak * (idx + 1) / (r_l + 1)
        prof[r_l:r_l + c] = peak
        for idx in range(r_r):
            prof[r_l + c + idx] = peak * (r_r - idx) / (r_r + 1)

    # Small shoulder perturbation while preserving exact peak and strict positivity
    is_peak = prof >= peak - 1e-12
    jitter = rng.uniform(-0.04, 0.04, size=length)
    prof = np.where(is_peak, peak, np.clip(prof * (1.0 + jitter), 0.02 * peak, peak * 0.995))
    return prof


def _sample_clot_peak(rng: np.random.Generator, complete_occ_prob: float) -> float:
    """Sample peak occupancy in [0.14, 1.0] spanning clinical decision intervals."""
    u = rng.random()
    if u < complete_occ_prob:
        return 1.0
    # Stratified across [0.14, 0.25), [0.25, 0.50), [0.50, 0.75), [0.75, 0.99]
    b = rng.random()
    if b < 0.22:
        return float(rng.uniform(0.14, 0.245))
    if b < 0.48:
        return float(rng.uniform(0.255, 0.495))
    if b < 0.74:
        return float(rng.uniform(0.505, 0.745))
    return float(rng.uniform(0.755, 0.985))


def _build_topology(rng: np.random.Generator, target_e: int | None = None):
    """Build valid 4-level arterial tree (23 <= E <= 33) with arbitrary row permutation.

    Returns:
        parent: (E,) int64
        level: (E,) int64
        block_id: (E,) int64 in 0..5 (0 = levels 1-2, 1..5 = each lobar + segmental children)
    """
    if target_e is None:
        target_e = int(rng.integers(23, 34))
    n_seg_total = target_e - 8  # 1 trunk + 2 mediastinal + 5 lobar + n_seg_total
    # Partition n_seg_total into 5 lobar counts each in [1, 6]
    counts = np.ones(5, dtype=np.int64)
    rem = n_seg_total - 5
    while rem > 0:
        cand = np.flatnonzero(counts < 6)
        chosen = int(rng.choice(cand))
        counts[chosen] += 1
        rem -= 1

    # Assign 5 lobar arteries to the 2 mediastinal branches (3+2 or 2+3)
    split = 3 if rng.random() < 0.5 else 2
    lobar_parents_canon = [1] * split + [2] * (5 - split)

    parent_canon = [-1, 0, 0] + lobar_parents_canon
    level_canon = [1, 2, 2] + [3] * 5
    block_canon = [0, 0, 0] + [1, 2, 3, 4, 5]

    for lob_idx, c in enumerate(counts):
        lob_node = 3 + lob_idx
        for _ in range(int(c)):
            parent_canon.append(lob_node)
            level_canon.append(4)
            block_canon.append(1 + lob_idx)

    e = len(parent_canon)
    perm = rng.permutation(e)
    inv_perm = np.empty(e, dtype=np.int64)
    inv_perm[perm] = np.arange(e, dtype=np.int64)

    parent = np.empty(e, dtype=np.int64)
    level = np.empty(e, dtype=np.int64)
    block_id = np.empty(e, dtype=np.int64)
    for new_i, old_i in enumerate(perm):
        old_p = parent_canon[old_i]
        parent[new_i] = -1 if old_p == -1 else int(inv_perm[old_p])
        level[new_i] = level_canon[old_i]
        block_id[new_i] = block_canon[old_i]

    return parent, level, block_id


def get_block_ids(parent: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Compute canonical 6 rigid block memberships from (parent, level)."""
    e = len(level)
    block = np.full(e, -1, dtype=np.int64)
    block[level <= 2] = 0
    lobars = np.flatnonzero(level == 3)
    lob_to_b = {int(node): idx + 1 for idx, node in enumerate(lobars)}
    for i in range(e):
        if level[i] == 3:
            block[i] = lob_to_b[i]
        elif level[i] == 4:
            block[i] = lob_to_b[int(parent[i])]
    return block


def generate_case(spec: RegimeSpec, rng: np.random.Generator,
                  target_e: int | None = None,
                  all_clear: bool = False) -> tuple[dict, dict]:
    """Generate one synthetic case (raw_input, ground_truth)."""
    parent, level, block_id = _build_topology(rng, target_e=target_e)
    e = len(level)
    w = 40

    spacing = rng.uniform(0.6, 1.2, size=e).astype(np.float64)

    # 1. Rigid shifts in [-3, +3] per block
    block_shifts = np.empty(6, dtype=np.int64)
    for b in range(6):
        if spec.large_shift_prob > 0.0 and rng.random() < spec.large_shift_prob:
            choices = [-3, -2, 2, 3] if spec.max_shift >= 3 else [-2, 2]
            block_shifts[b] = int(rng.choice(choices))
        else:
            block_shifts[b] = int(rng.integers(-spec.max_shift, spec.max_shift + 1))
    d_true = block_shifts[block_id].astype(np.int64)

    # 2. Tapered lumen radii with correlated fluctuations + delayed boundary errors
    # Base proximal radii per level (physiological CTPA lumen radii in mm)
    r_prox = np.empty(e, dtype=np.float64)
    for i in range(e):
        lv = int(level[i])
        if lv == 1:
            r_prox[i] = rng.uniform(8.2, 10.2)
        elif lv == 2:
            r_prox[i] = rng.uniform(5.6, 7.2)
        elif lv == 3:
            r_prox[i] = rng.uniform(3.3, 4.5)
        else:
            r_prox[i] = rng.uniform(1.7, 2.6)

    t_axis = (np.arange(w, dtype=np.float64) - 4.0) / 31.0  # 0..1 across target 4..35
    taper = rng.uniform(0.10, 0.22, size=(e, 1))
    base_r = r_prox[:, None] * (1.0 - taper * t_axis[None, :])
    # Smooth correlated lumen fluctuations (~3.5-5.2% std, correlation sigma ~1.45 stations)
    fluct_raw = rng.normal(0.0, 1.0, size=(e, w))
    fluct_smooth = blur_rows_nearest(fluct_raw, 1.45)
    fluct_smooth /= (np.std(fluct_smooth, axis=1, keepdims=True) + 1e-8)
    fluct_amp = rng.uniform(0.035, 0.052, size=(e, 1))
    r0 = np.clip(base_r * (1.0 + fluct_amp * fluct_smooth), 0.5, None)

    # Delayed pass radius in reference frame: multiplicative calibration (<=5%) + smooth + white error
    cal_tree = rng.uniform(-spec.rad_cal_max, spec.rad_cal_max)
    cal_edge = np.clip(cal_tree + rng.normal(0.0, 0.25 * spec.rad_cal_max, size=(e, 1)),
                       -0.05, 0.05)
    smooth_err_raw = blur_rows_nearest(rng.normal(0.0, 1.0, size=(e, w)), 3.0)
    smooth_err_raw /= (np.std(smooth_err_raw, axis=1, keepdims=True) + 1e-8)
    r1_ref = r0 * (1.0 + cal_edge + spec.rad_smooth_err * smooth_err_raw)
    r1_ref = r1_ref + rng.normal(0.0, spec.rad_white_err * r0)
    r1_ref = np.clip(r1_ref, 0.4, None)

    # Shift delayed pass by k -> clip(k - d[i], 0, 39)
    k_idx = np.arange(w, dtype=np.int64)[None, :]
    src_idx = np.clip(k_idx - d_true[:, None], 0, w - 1)
    r1_shifted = np.take_along_axis(r1_ref, src_idx, axis=1)
    radius = np.stack([r0, r1_shifted], axis=1).astype(np.float64)

    # 3. Clot occupancy field F (E, 32), zero on guard stations
    F = np.zeros((e, 32), dtype=np.float64)
    if not all_clear:
        for i in range(e):
            lv = int(level[i])
            p_clot = spec.p_clot_prox if lv <= 2 else (spec.p_clot_lobar if lv == 3 else spec.p_clot_seg)
            if rng.random() < p_clot:
                if rng.random() < spec.short_prob:
                    length = int(rng.integers(2, 5))
                else:
                    length = int(rng.integers(spec.len_range[0], spec.len_range[1] + 1))
                start = int(rng.integers(0, 32 - length + 1))
                peak = _sample_clot_peak(rng, spec.complete_occ_prob)
                F[i, start:start + length] = _sample_trapezoid(rng, length, peak, spec.flat_core_prob)

    F_full = np.zeros((e, w), dtype=np.float64)
    F_full[:, 4:36] = F

    # 4. Blood enhancement (pool + zero-sum transit so vn_g.Fusion gives exact blood = pool + transit)
    pool = np.array([
        rng.uniform(*spec.pool0_range),
        rng.uniform(*spec.pool1_range),
    ], dtype=np.float64)
    # Level-dependent contrast transit + per-vessel variation, zero-sum across E
    transit = np.empty((e, 2), dtype=np.float64)
    for p in range(2):
        lvl_bias = (2.5 - level) * rng.uniform(3.0, 8.0)
        raw_t = lvl_bias + rng.normal(0.0, 10.0, size=e)
        raw_t -= raw_t.mean()
        # Keep blood strictly positive (> 60 HU)
        max_neg = -(pool[p] - 75.0)
        raw_t = np.clip(raw_t, max_neg, None)
        raw_t -= raw_t.mean()
        transit[:, p] = raw_t
    blood_est = pool[None, :] + transit  # exact output of vn_g.Fusion

    # Regional blood error (block-correlated + vessel-specific) & smooth longitudinal drift
    B_true = np.empty((e, 2, w), dtype=np.float64)
    u_lin = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    u_quad = 0.5 * (3.0 * u_lin ** 2 - 1.0)
    for p in range(2):
        blk_err = rng.normal(0.0, 0.65 * spec.reg_err_std, size=6)
        edge_err = rng.normal(0.0, 0.75 * spec.reg_err_std, size=e)
        reg_err = np.clip(blk_err[block_id] + edge_err, -0.09, 0.09)
        slope = rng.uniform(-spec.drift_amp, spec.drift_amp, size=(e, 1))
        curv = rng.uniform(-0.4 * spec.drift_amp, 0.4 * spec.drift_amp, size=(e, 1))
        drift = slope * u_lin[None, :] + curv * u_quad[None, :]
        # Center drift on target [4:36]
        drift -= drift[:, 4:36].mean(axis=1, keepdims=True)
        mult = np.clip(1.0 + reg_err[:, None] + drift, 0.35, 1.50)
        B_true[:, p, :] = blood_est[:, p:p + 1] * mult

    # 5. Transient contrast mixing (pass-specific, clot-like, up to 80%, occasional overlap)
    mix = np.zeros((e, 2, w), dtype=np.float64)
    for i in range(e):
        u_m = rng.random()
        if u_m < spec.p_mix_both:
            # Both passes get mixing; mostly disjoint, occasional partial overlap
            for p in range(2):
                mlen = int(rng.integers(3, 13))
                if p == 0:
                    mstart = int(rng.integers(2, w - mlen - 1))
                    m0_center = mstart + 0.5 * mlen
                else:
                    # Try to pick a mostly disjoint location, allow occasional partial overlap (~20%)
                    if rng.random() < 0.80:
                        cands = [s for s in range(2, w - mlen - 1)
                                 if abs((s + 0.5 * mlen) - m0_center) >= 0.5 * mlen + 4.0]
                        mstart = int(rng.choice(cands)) if cands else int(rng.integers(2, w - mlen - 1))
                    else:
                        mstart = int(rng.integers(2, w - mlen - 1))
                mpeak = float(rng.uniform(*spec.mix_peak_range))
                mix[i, p, mstart:mstart + mlen] = _sample_trapezoid(rng, mlen, mpeak, 0.45)
        elif u_m < spec.p_mix_both + spec.p_mix_one:
            p = int(rng.integers(0, 2))
            mlen = int(rng.integers(3, 14))
            mstart = int(rng.integers(2, w - mlen - 1))
            mpeak = float(rng.uniform(*spec.mix_peak_range))
            mix[i, p, mstart:mstart + mlen] = _sample_trapezoid(rng, mlen, mpeak, 0.45)

    # 6. Pre-blur attenuation -> axial Gaussian blur -> delayed shift -> noise + streaks + NaNs
    psf = np.array([
        rng.uniform(*spec.psf0_range),
        rng.uniform(*spec.psf1_range),
    ], dtype=np.float64)
    noise = np.array([
        rng.uniform(*spec.noise0_range),
        rng.uniform(*spec.noise1_range),
    ], dtype=np.float64)

    A_pre = CLOT_FLOOR_HU + B_true * (1.0 - mix) * (1.0 - F_full[:, None, :])
    A_blur0 = blur_rows_nearest(A_pre[:, 0, :], float(psf[0]))
    A_blur1 = blur_rows_nearest(A_pre[:, 1, :], float(psf[1]))
    A_shift1 = np.take_along_axis(A_blur1, src_idx, axis=1)

    hu = np.stack([A_blur0, A_shift1], axis=1)
    # Additive white Gaussian noise (unclipped)
    hu[:, 0, :] += rng.normal(0.0, noise[0], size=(e, w))
    hu[:, 1, :] += rng.normal(0.0, noise[1], size=(e, w))

    # Occasional larger signed streaks
    if spec.p_streak > 0.0:
        for p in range(2):
            smask = rng.random((e, w)) < spec.p_streak
            n_st = int(smask.sum())
            if n_st > 0:
                signs = rng.choice([-1.0, 1.0], size=n_st)
                mags = rng.uniform(*spec.streak_sigma_range, size=n_st) * noise[p]
                hu[:, p, :][smask] += signs * mags

    # Sporadic missing stations (NaN)
    if spec.p_nan > 0.0:
        nan_mask = rng.random((e, 2, w)) < spec.p_nan
        # Guarantee each (edge, pass) retains at least 16 valid stations in target+guard
        for i in range(e):
            for p in range(2):
                if nan_mask[i, p].sum() > w - 16:
                    idx_true = np.flatnonzero(nan_mask[i, p])
                    keep = rng.choice(idx_true, size=w - 16, replace=False)
                    nan_mask[i, p, keep] = False
        hu[nan_mask] = np.nan

    raw = {
        "parent": parent,
        "level": level,
        "transit": transit.astype(np.float64),
        "pool": pool.astype(np.float64),
        "hu": hu.astype(np.float64),
        "radius": radius.astype(np.float64),
        "spacing": spacing.astype(np.float64),
        "psf": psf.astype(np.float64),
        "noise": noise.astype(np.float64),
    }
    truth = {
        "shifts": d_true,
        "field": F,
        "block_id": block_id,
    }
    return raw, truth


def regime_rng(regime_id: int, base_seed: int = 20260297) -> np.random.Generator:
    """Deterministic per-regime independent PCG64 stream."""
    ss = np.random.SeedSequence([base_seed, regime_id])
    return np.random.default_rng(ss)
