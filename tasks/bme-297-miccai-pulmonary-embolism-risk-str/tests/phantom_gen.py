"""Independent blind synthetic pulmonary arterial tree generator strictly from CONTRACT.md."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

W_FULL = 40
W_TARGET = 32
GUARD = 4


def _psf_matrix(sigma: float, width: int = W_FULL) -> np.ndarray:
    """Exact nearest-end Gaussian axial PSF matrix matching CONTRACT.md."""
    half = int(math.floor(4.0 * sigma + 0.5))
    t = np.arange(-half, half + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= np.sum(w)

    mat = np.zeros((width, width), dtype=np.float64)
    rows = np.arange(width, dtype=np.int64)
    for lag, weight in zip(range(-half, half + 1), w):
        cols = np.clip(rows - lag, 0, width - 1)
        mat[rows, cols] += weight
    return mat


def _smooth_curve(rng: np.random.Generator, n_rows: int, width: int, corr_len: float, std: float) -> np.ndarray:
    """Zero-mean smooth Gaussian-filtered random curves along axis=1."""
    raw = rng.standard_normal((n_rows, width))
    mat = _psf_matrix(corr_len, width=width)
    sm = raw @ mat.T
    sm -= np.mean(sm, axis=1, keepdims=True)
    cur_std = np.std(sm, axis=1, keepdims=True)
    cur_std = np.where(cur_std > 1e-8, cur_std, 1.0)
    return sm * (std / cur_std)


def _build_tree_topology(
    rng: np.random.Generator,
    n_edges: int | None = None,
    permute: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 4-level pulmonary tree with E in [23, 33] and 6 motion blocks."""
    if n_edges is None:
        n_edges = int(rng.integers(23, 34))
    n_seg = n_edges - 8
    assert 15 <= n_seg <= 25

    # Distribute n_seg across 5 lobar arteries with 1..6 segmental children each
    counts = np.ones(5, dtype=np.int64)
    rem = n_seg - 5
    while rem > 0:
        avail = np.where(counts < 6)[0]
        pick = int(rng.choice(avail))
        counts[pick] += 1
        rem -= 1

    # Split 5 lobars across 2 mediastinal vessels as (2, 3) or (3, 2)
    left_lobars = 2 if rng.random() < 0.5 else 3
    parent = [-1, 0, 0]
    level = [1, 2, 2]
    blocks = [0, 0, 0]

    lobar_indices = []
    for k in range(5):
        p_med = 1 if k < left_lobars else 2
        idx = len(parent)
        parent.append(p_med)
        level.append(3)
        blocks.append(k + 1)
        lobar_indices.append(idx)

    for k, lob_idx in enumerate(lobar_indices):
        for _ in range(int(counts[k])):
            parent.append(lob_idx)
            level.append(4)
            blocks.append(k + 1)

    parent_arr = np.array(parent, dtype=np.int64)
    level_arr = np.array(level, dtype=np.int64)
    blocks_arr = np.array(blocks, dtype=np.int64)

    if permute:
        perm = rng.permutation(n_edges)
        inv = np.empty(n_edges, dtype=np.int64)
        inv[perm] = np.arange(n_edges, dtype=np.int64)
        new_parent = np.where(parent_arr[perm] == -1, -1, inv[np.maximum(parent_arr[perm], 0)])
        return new_parent, level_arr[perm], blocks_arr[perm]

    return parent_arr, level_arr, blocks_arr


def _sample_cast(rng: np.random.Generator, length: int, peak: float) -> np.ndarray:
    """Build a compact cast of given positive support with linear shoulders and optional flat core."""
    if length == 2:
        if rng.random() < 0.30:
            return np.array([peak, peak], dtype=np.float64)
        sec = peak * rng.uniform(0.55, 0.95)
        return np.array([peak, sec] if rng.random() < 0.5 else [sec, peak], dtype=np.float64)

    # Continuous asymmetric linear shoulders tapering smoothly to 0 just outside [0, length-1]
    t = np.arange(length, dtype=np.float64)
    total_w = float(length) + float(rng.uniform(0.10, 0.70))
    asym = float(rng.uniform(0.60, 1.65)) if length >= 4 else float(rng.uniform(0.85, 1.18))
    r_l = max(1.25, total_w * asym / (1.0 + asym))
    r_r = max(1.25, total_w - r_l)
    # Place center so both endpoints are strictly positive and taper linearly to 0 outside support
    c = (length - 1.0) * (r_l / (r_l + r_r))
    # Ensure endpoints remain strictly positive
    r_l = max(r_l, c + 0.35)
    r_r = max(r_r, (length - 1.0 - c) + 0.35)

    # Plateau sharpness parameter: smaller => wider flat core, 1.0 => pointed tent
    if peak >= 0.999:
        s_sh = float(rng.uniform(0.30, 0.75)) if rng.random() < 0.70 else float(rng.uniform(0.75, 1.0))
    elif rng.random() < 0.48:
        s_sh = float(rng.uniform(0.32, 0.78))
    else:
        s_sh = float(rng.uniform(0.82, 1.0))

    dist = np.where(t <= c, (c - t) / r_l, (t - c) / r_r)
    prof = np.clip((1.0 - dist) / s_sh, 0.0, 1.0)
    m = float(np.max(prof))
    if m <= 0.0:
        prof[:] = peak
    else:
        prof = (prof / m) * peak
    return prof


def _sample_occupancy(
    rng: np.random.Generator,
    n_edges: int,
    level: np.ndarray,
    blocks: np.ndarray,
    regime: int,
) -> np.ndarray:
    """Generate true pre-blur occupancy F of shape (E, 40), zero on guards 0..3 and 36..39."""
    f_full = np.zeros((n_edges, W_FULL), dtype=np.float64)

    # Regime-specific burden & fragmentation parameters
    if regime == 1:
        p_base, p_pair = 0.278, 0.42
        len_range = (2, 15)
    elif regime == 2:
        p_base, p_pair = 0.32, 0.46
        len_range = (2, 15)
    elif regime == 3:
        # Fragmentation with asymmetric resolution: frequent 2-cast deposits
        p_base, p_pair = 0.445, 0.71
        len_range = (2, 11)
    else:
        # Regime 4: motion uncertainty & dropout
        p_base, p_pair = 0.345, 0.50
        len_range = (2, 15)

    # Block-level clustering multiplier
    blk_mult = rng.uniform(0.55, 1.45, size=6)

    for i in range(n_edges):
        prox_factor = 0.75 if int(level[i]) < 3 else 1.0
        prob = p_base * float(blk_mult[int(blocks[i])]) * prox_factor
        if rng.random() >= prob:
            continue

        # Sample peak in [0.14, 1.0], ensuring exact 1.0 and clinical threshold diversity
        def pick_peak() -> float:
            u = rng.random()
            if u < 0.16:
                return 1.0
            if u < 0.28:
                anchor = float(rng.choice([0.25, 0.50, 0.75]))
                return float(np.clip(anchor + rng.uniform(-0.10, 0.14), 0.14, 0.99))
            return float(rng.uniform(0.14, 0.98))

        is_pair = rng.random() < p_pair
        if not is_pair:
            L = int(rng.integers(len_range[0], min(len_range[1], 16) + 1))
            start = int(rng.integers(GUARD, GUARD + W_TARGET - L + 1))
            f_full[i, start : start + L] = _sample_cast(rng, L, pick_peak())
        else:
            # Two compact casts in separate sub-intervals with >= 1 patent station gap
            split = int(rng.integers(10, 21))
            min_gap = int(rng.integers(2, 6)) if regime == 3 else int(rng.integers(1, 5))
            r_start = min(split + min_gap, W_TARGET - 2)
            l1_max = min(len_range[1], 11, split)
            l2_max = min(len_range[1], 11, W_TARGET - r_start)
            l1 = int(rng.integers(2, max(3, l1_max + 1)))
            l2 = int(rng.integers(2, max(3, l2_max + 1)))
            s1 = GUARD + int(rng.integers(0, max(1, split - l1 + 1)))
            s2 = GUARD + int(rng.integers(r_start, max(r_start + 1, W_TARGET - l2 + 1)))
            f_full[i, s1 : s1 + l1] = _sample_cast(rng, l1, pick_peak())
            f_full[i, s2 : s2 + l2] = _sample_cast(rng, l2, pick_peak())

    return f_full


def _eval_scanner_profile(
    ray: np.ndarray,
    centers: np.ndarray,
    widths: np.ndarray,
    depths: np.ndarray,
    lobes: np.ndarray,
) -> np.ndarray:
    """Evaluate smooth 2-band scanner artifact A(ray) with dark Gaussian cores and bright side lobes."""
    out = np.zeros_like(ray, dtype=np.float64)
    for b in range(2):
        c = centers[b]
        w = widths[b]
        d = depths[b]
        lobe = lobes[b]
        z = (ray - c) / w
        core = -d * np.exp(-0.5 * z * z)
        zl = (ray - (c - 2.35 * w)) / (1.15 * w)
        zr = (ray - (c + 2.35 * w)) / (1.15 * w)
        wings = lobe * d * (np.exp(-0.5 * zl * zl) + np.exp(-0.5 * zr * zr))
        out += core + wings
    return out


def generate_case(
    seed: int,
    regime: int,
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate one synthetic pulmonary angiography tree and its ground truth."""
    rng = np.random.default_rng(seed)
    ov = overrides or {}

    n_edges_req = ov.get("n_edges", None)
    permute = ov.get("permute", True)
    parent, level, blocks = _build_tree_topology(rng, n_edges=n_edges_req, permute=permute)
    n_edges = len(level)

    # Spacing in [0.6, 1.2] mm
    if "spacing" in ov:
        spacing = np.full(n_edges, float(ov["spacing"]), dtype=np.float64)
    else:
        spacing = rng.uniform(0.62, 1.18, size=n_edges).astype(np.float64)

    # Rigid motion shifts per 6 blocks in [-3, +3]
    if "block_shifts" in ov:
        blk_shifts = np.asarray(ov["block_shifts"], dtype=np.int64)
    else:
        if regime == 4:
            # Broader / more challenging shifts
            choices = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int64)
            probs = np.array([0.18, 0.17, 0.12, 0.06, 0.12, 0.17, 0.18])
            blk_shifts = rng.choice(choices, size=6, p=probs).astype(np.int64)
        else:
            blk_shifts = rng.integers(-3, 4, size=6, dtype=np.int64)
    d_true = blk_shifts[blocks].astype(np.int64)

    # Reference lumen radius (tapered with small correlated fluctuations)
    u_lin = np.linspace(0.0, 1.0, W_FULL, dtype=np.float64)
    r_base = np.empty(n_edges, dtype=np.float64)
    for i in range(n_edges):
        lv = int(level[i])
        if lv == 1:
            r_base[i] = rng.uniform(6.6, 8.4)
        elif lv == 2:
            r_base[i] = rng.uniform(4.8, 6.4)
        elif lv == 3:
            r_base[i] = rng.uniform(3.2, 4.45)
        else:
            r_base[i] = rng.uniform(1.70, 2.60)
    taper_drop = rng.uniform(0.05, 0.13, size=(n_edges, 1))
    # Small correlated fluctuations along vessel
    r_fluct_std = {1: 0.0414, 2: 0.0416, 3: 0.0352, 4: 0.0414}[regime]
    r_fluct = _smooth_curve(rng, n_edges, W_FULL, corr_len=2.5, std=r_fluct_std)
    r0 = r_base[:, None] * (1.0 - taper_drop * u_lin[None, :]) * np.exp(r_fluct)
    r0 = np.maximum(r0, 0.35)

    # Delayed wall estimate: <=5% calibration, ~4% smooth distortion (moves with vessel), 4-7% readout noise after sampling
    cal_r = rng.uniform(0.95, 1.05, size=(n_edges, 1))
    r_smooth_dist = _smooth_curve(rng, n_edges, W_FULL, corr_len=6.0, std=0.041)
    r1_anat = r0 * cal_r * (1.0 + r_smooth_dist)

    k_idx = np.arange(W_FULL, dtype=np.int64)[None, :]
    src_idx = np.clip(k_idx - d_true[:, None], 0, W_FULL - 1)
    r1_sampled = np.take_along_axis(r1_anat, src_idx, axis=1)
    r_noise_sigma = {1: 0.044, 2: 0.048, 3: 0.054, 4: 0.062}[regime]
    r1 = r1_sampled * (1.0 + rng.normal(0.0, r_noise_sigma, size=(n_edges, W_FULL)))
    r1 = np.maximum(r1, 0.15)
    radius = np.stack([r0, r1], axis=1).astype(np.float64)

    # True clot occupancy F (E, 40)
    if "f_full" in ov:
        f_full = np.asarray(ov["f_full"], dtype=np.float64).copy()
    elif ov.get("all_patent", False):
        f_full = np.zeros((n_edges, W_FULL), dtype=np.float64)
    else:
        f_full = _sample_occupancy(rng, n_edges, level, blocks, regime)
    f_true = f_full[:, GUARD : GUARD + W_TARGET].copy()

    # Blood enhancement via transit + pool fusion
    if regime == 1:
        base_p0 = rng.uniform(275.0, 350.0)
        base_p1 = rng.uniform(210.0, 275.0)
    elif regime == 2:
        base_p0 = rng.uniform(165.0, 235.0)
        base_p1 = rng.uniform(145.0, 205.0)
    elif regime == 3:
        base_p0 = rng.uniform(245.0, 320.0)
        base_p1 = rng.uniform(190.0, 255.0)
    else:
        base_p0 = rng.uniform(220.0, 300.0)
        base_p1 = rng.uniform(175.0, 255.0)

    transit = rng.normal(0.0, 14.0, size=(n_edges, 2)).astype(np.float64)
    transit = np.clip(transit, -35.0, 35.0)
    if ov.get("negative_transit", False):
        transit[:, 0] -= 25.0
        transit[:, 1] -= 15.0
    # Ensure blood[i, p] = transit[i, p] + max(0, pool[p] + sum(transit[:, p])) matches desired positive level
    pool = np.array(
        [base_p0 - float(np.sum(transit[:, 0])), base_p1 - float(np.sum(transit[:, 1]))],
        dtype=np.float64,
    )
    # Guarantee pool + sum(transit) > 0 and blood > 60 everywhere
    g_sum = np.maximum(0.0, pool + np.sum(transit, axis=0))
    blood = transit + g_sum[None, :]
    if np.min(blood) < 55.0:
        lift = 65.0 - float(np.min(blood))
        pool += lift
        g_sum = np.maximum(0.0, pool + np.sum(transit, axis=0))
        blood = transit + g_sum[None, :]

    # Local blood factor B(k): block+edge offset combined in [-0.09, +0.09], plus linear/quadratic drift
    u_sym = np.linspace(-1.0, 1.0, W_FULL, dtype=np.float64)
    drift_amp = {1: 0.038, 2: 0.065, 3: 0.048, 4: 0.055}[regime]
    b_full = np.empty((n_edges, 2, W_FULL), dtype=np.float64)
    for p in range(2):
        blk_off = rng.uniform(-0.045, 0.045, size=6)
        edge_off = rng.uniform(-0.045, 0.045, size=n_edges)
        comb_off = np.clip(blk_off[blocks] + edge_off, -0.09, 0.09)
        c1 = rng.uniform(-drift_amp, drift_amp, size=(n_edges, 1))
        c2 = rng.uniform(-0.55 * drift_amp, 0.55 * drift_amp, size=(n_edges, 1))
        factor = 1.0 + comb_off[:, None] + c1 * u_sym[None, :] + c2 * (u_sym[None, :] ** 2 - 1.0 / 3.0)
        factor = np.maximum(factor, 0.72)
        b_full[:, p, :] = blood[:, p : p + 1] * factor

    # Transient dilution M(k) in [0, 0.8]: mostly unilateral transient mixing + rare bilateral
    m_full = np.zeros((n_edges, 2, W_FULL), dtype=np.float64)
    p_mix_one = {1: 0.26, 2: 0.43, 3: 0.30, 4: 0.33}[regime]
    p_mix_both = {1: 0.017, 2: 0.012, 3: 0.002, 4: 0.016}[regime]
    for i in range(n_edges):
        u_m = rng.random()
        if u_m < p_mix_both:
            passes = (0, 1)
        elif u_m < p_mix_both + p_mix_one:
            passes = (int(rng.integers(0, 2)),)
        else:
            passes = ()
        for p in passes:
            m_len = int(rng.integers(4, 15))
            m_start = int(rng.integers(0, W_FULL - m_len + 1))
            m_peak = float(rng.uniform(0.22, 0.78))
            t_loc = np.linspace(0.0, math.pi, m_len, dtype=np.float64)
            shape = np.sin(t_loc) ** rng.uniform(0.65, 1.75)
            m_full[i, p, m_start : m_start + m_len] = m_peak * shape

    # Pre-blur mean HU: 45 + B(k) * (1 - M(k)) * (1 - F(k))
    mu_pre = 45.0 + b_full * (1.0 - m_full) * (1.0 - f_full[:, None, :])

    # Axial PSF standard deviations in [0.68, 1.80]
    if "psf" in ov:
        psf = np.asarray(ov["psf"], dtype=np.float64)
    elif regime == 1:
        psf = np.array([rng.uniform(0.72, 1.13), rng.uniform(0.80, 1.26)], dtype=np.float64)
    elif regime == 2:
        psf = np.array([rng.uniform(0.85, 1.25), rng.uniform(1.00, 1.45)], dtype=np.float64)
    elif regime == 3:
        sharp = rng.uniform(0.68, 0.98)
        blurry = rng.uniform(1.40, 1.80)
        psf = np.array([sharp, blurry] if rng.random() < 0.5 else [blurry, sharp], dtype=np.float64)
    else:
        psf = np.array([rng.uniform(1.12, 1.62), rng.uniform(1.18, 1.76)], dtype=np.float64)

    # Apply axial blur on full 40 stations with nearest-end continuation
    mu_blur = np.empty_like(mu_pre)
    for p in range(2):
        kmat = _psf_matrix(float(psf[p]), width=W_FULL)
        mu_blur[:, p, :] = mu_pre[:, p, :] @ kmat.T

    # Apply respiratory displacement to pass 1
    mu_disp = np.empty_like(mu_blur)
    mu_disp[:, 0, :] = mu_blur[:, 0, :]
    mu_disp[:, 1, :] = np.take_along_axis(mu_blur[:, 1, :], src_idx, axis=1)

    # Scanner ray coordinates: approximately linear along each row in either direction
    k_centered = np.arange(W_FULL, dtype=np.float64) - 19.5
    ray = np.empty((n_edges, 2, W_FULL), dtype=np.float64)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n_edges)
    slopes0 = spacing * rng.uniform(0.52, 0.96, size=n_edges)
    mids0 = rng.uniform(-7.0, 7.0, size=n_edges)
    curve0 = rng.uniform(-0.0018, 0.0018, size=(n_edges, 1)) * (k_centered[None, :] ** 2)
    ray[:, 0, :] = mids0[:, None] + (signs * slopes0)[:, None] * k_centered[None, :] + curve0

    # Pass 1 ray: related scanner region with mm-scale independent offset/slope drift
    ray_shift1 = rng.normal(0.0, 1.05, size=(n_edges, 1))
    slope_delta1 = rng.uniform(-0.03, 0.03, size=(n_edges, 1))
    curve1 = rng.uniform(-0.0018, 0.0018, size=(n_edges, 1)) * (k_centered[None, :] ** 2)
    ray[:, 1, :] = (
        mids0[:, None]
        + ray_shift1
        + (signs * (slopes0 + slope_delta1[:, 0]))[:, None] * k_centered[None, :]
        + curve1
    )

    # Shared scanner artifact A_p(ray) with 2 dark Gaussian bands + weak bright side lobes
    c_main = float(rng.uniform(-5.5, 5.5))
    c_other = c_main - (1.0 if c_main >= 0.0 else -1.0) * float(rng.uniform(6.0, 10.5))
    c0 = np.array([c_main, c_other], dtype=np.float64)
    c1 = c0 + rng.normal(0.0, 0.95, size=2)
    w0 = rng.uniform(1.02, 1.98, size=2)
    w1 = np.clip(w0 + rng.uniform(-0.20, 0.20, size=2), 1.0, 2.0)

    band_str = {1: 145.0, 2: 88.0, 3: 112.0, 4: 120.0}[regime]
    sec_scale0 = rng.uniform(0.30, 0.95)
    sec_scale1 = rng.uniform(0.30, 0.95)
    d0 = np.clip(band_str * np.array([1.0, sec_scale0]) * rng.uniform(0.65, 1.12, size=2), 25.0, 165.0)
    d1 = np.clip(band_str * np.array([1.0, sec_scale1]) * rng.uniform(0.65, 1.12, size=2), 25.0, 165.0)

    lobes0 = rng.uniform(0.10, 0.28, size=2)
    lobes1 = rng.uniform(0.10, 0.28, size=2)

    g_gain = np.clip(rng.normal(1.0, 0.09, size=(n_edges, 2)), 0.75, 1.25)
    art0 = g_gain[:, 0:1] * _eval_scanner_profile(ray[:, 0, :], c0, w0, d0, lobes0)
    art1 = g_gain[:, 1:2] * _eval_scanner_profile(ray[:, 1, :], c1, w1, d1, lobes1)

    hu = mu_disp.copy()
    hu[:, 0, :] += art0
    hu[:, 1, :] += art1

    # Independent Gaussian noise in [11, 17] HU
    noise = np.array([rng.uniform(11.0, 16.0), rng.uniform(12.0, 17.0)], dtype=np.float64)
    hu[:, 0, :] += rng.normal(0.0, float(noise[0]), size=(n_edges, W_FULL))
    hu[:, 1, :] += rng.normal(0.0, float(noise[1]), size=(n_edges, W_FULL))

    # Occasional signed streaks of 4-8 noise standard deviations
    p_streak = {1: 0.008, 2: 0.011, 3: 0.012, 4: 0.019}[regime]
    for p in range(2):
        s_mask = rng.random((n_edges, W_FULL)) < p_streak
        n_s = int(np.sum(s_mask))
        if n_s > 0:
            signs_s = rng.choice(np.array([-1.0, 1.0]), size=n_s)
            mags_s = rng.uniform(4.0, 8.0, size=n_s) * float(noise[p])
            hu[:, p, :][s_mask] += signs_s * mags_s

    # Sporadic NaNs + occasional severe one-pass vessel dropout
    p_nan = {1: 0.024, 2: 0.042, 3: 0.055, 4: 0.082}[regime]
    nan_mask = rng.random((n_edges, 2, W_FULL)) < p_nan
    if regime == 4:
        de = int(rng.integers(0, n_edges))
        dp = int(rng.integers(0, 2))
        drop_frac = rng.uniform(0.45, 0.85)
        nan_mask[de, dp, :] |= rng.random(W_FULL) < drop_frac
    elif rng.random() < 0.18:
        de = int(rng.integers(0, n_edges))
        dp = int(rng.integers(0, 2))
        nan_mask[de, dp, :] |= rng.random(W_FULL) < rng.uniform(0.35, 0.65)

    if "dropout_spec" in ov:
        for edge_idx, pass_idx, frac in ov["dropout_spec"]:
            if frac >= 1.0:
                nan_mask[edge_idx, pass_idx, :] = True
            else:
                nan_mask[edge_idx, pass_idx, :] |= rng.random(W_FULL) < frac

    hu[nan_mask] = np.nan

    raw = {
        "parent": parent.astype(np.int64),
        "level": level.astype(np.int64),
        "transit": transit.astype(np.float64),
        "pool": pool.astype(np.float64),
        "ray": ray.astype(np.float64),
        "hu": hu.astype(np.float64),
        "radius": radius.astype(np.float64),
        "spacing": spacing.astype(np.float64),
        "psf": psf.astype(np.float64),
        "noise": noise.astype(np.float64),
    }
    truth = {
        "d": d_true,
        "f": f_true,
        "blocks": blocks,
        "r0_target": r0[:, GUARD : GUARD + W_TARGET].copy(),
    }
    return raw, truth


def build_boundary_cases() -> list[tuple[str, dict[str, np.ndarray], dict[str, Any]]]:
    """Build explicit boundary & validity test cases required by CONTRACT.md."""
    cases: list[tuple[str, dict[str, np.ndarray], dict[str, Any]]] = []

    # 1. Minimum tree E=23, minimum spacing 0.6, minimum PSF 0.68
    raw, truth = generate_case(
        910001, 1, {"n_edges": 23, "spacing": 0.6, "psf": [0.68, 0.68]}
    )
    cases.append(("min_tree_spacing_psf", raw, truth))

    # 2. Maximum tree E=33, maximum spacing 1.2, maximum PSF 1.80
    raw, truth = generate_case(
        910002, 1, {"n_edges": 33, "spacing": 1.2, "psf": [1.80, 1.80]}
    )
    cases.append(("max_tree_spacing_psf", raw, truth))

    # 3. Extreme asymmetric PSF [0.68, 1.80]
    raw, truth = generate_case(910003, 3, {"psf": [0.68, 1.80]})
    cases.append(("asymmetric_psf_low_high", raw, truth))

    # 4. Extreme asymmetric PSF [1.80, 0.68]
    raw, truth = generate_case(910004, 3, {"psf": [1.80, 0.68]})
    cases.append(("asymmetric_psf_high_low", raw, truth))

    # 5. All-patent tree with strong paired shadows and nonzero shifts
    raw, truth = generate_case(
        910005, 1, {"all_patent": True, "block_shifts": [-3, 2, -1, 3, -2, 1]}
    )
    cases.append(("all_patent_heavy_shadows", raw, truth))

    # 6. Complete occlusions (F=1.0 casts across trunk, lobar, and segmental levels)
    rng_occ = np.random.default_rng(910006)
    f_occ = np.zeros((28, W_FULL), dtype=np.float64)
    for row in (0, 3, 4, 10, 15, 22):
        f_occ[row, 10:22] = 1.0
    raw, truth = generate_case(910006, 1, {"n_edges": 28, "f_full": f_occ, "permute": False})
    cases.append(("complete_occlusions", raw, truth))

    # 7. Severe one-vessel dropout: 100% NaN in pass 1 on one vessel, 95% NaN on another
    raw, truth = generate_case(
        910007, 4, {"n_edges": 26, "dropout_spec": [(0, 1, 1.0), (5, 1, 0.95)]}
    )
    cases.append(("severe_dropout_pass1_all_nan", raw, truth))

    # 8. Severe one-vessel dropout: 100% NaN in pass 0 on one vessel
    raw, truth = generate_case(
        910008, 4, {"n_edges": 27, "dropout_spec": [(2, 0, 1.0), (9, 0, 0.95)]}
    )
    cases.append(("severe_dropout_pass0_all_nan", raw, truth))

    # 9. Extreme opposite motion shifts (-3 and +3)
    raw, truth = generate_case(
        910009, 4, {"block_shifts": [-3, 3, -3, 3, -3, 3]}
    )
    cases.append(("extreme_shifts_pm3", raw, truth))

    # 10. Negative transit components (blood remains positive via pool fusion)
    raw, truth = generate_case(910010, 2, {"negative_transit": True})
    cases.append(("negative_transit_positive_blood", raw, truth))

    return cases
