from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

FS = 2000.0
SAMPLES_PER_TICK = 72
N_EMG_CH = 32
N_TOTAL_CH = 38
MV_PER_COUNT = 0.000286


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    mains_options: tuple[int, ...] = (50, 60)
    cal_ticks: int = 480
    live_ticks: int = 520
    static_shift_rows: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    dynamic_shift: bool = False
    fast_ramps: bool = False
    fine_heavy: bool = False
    motion_transients: bool = False
    poor_contact: bool = False
    line_stress: bool = False
    fatigue: bool = False
    gain_drift: bool = False
    elevated_noise: bool = False
    involuntary: bool = False
    compound: bool = False


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="r01_baseline_simultaneous",
        description="Simultaneous 1-3 digit grasps with overlapping multi-polarity territories (2-4 pools/digit) and steady mains.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=460,
        live_ticks=500,
    ),
    RegimeSpec(
        name="r02_fast_transitions_fine",
        description="Rapid closing/release ramps (up to 0.105/tick) interleaved with sustained fine-control holds (0.10-0.25) and rests.",
        mains_options=(60, 50, 60, 50),
        cal_ticks=420,
        live_ticks=540,
        fast_ramps=True,
        fine_heavy=True,
    ),
    RegimeSpec(
        name="r03_shift_static",
        description="Static circumferential bracelet displacement up to +-2 rows (integer and fractional) in both directions.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=510,
        live_ticks=480,
        static_shift_rows=(2.0, -2.0, 1.4, -1.65),
    ),
    RegimeSpec(
        name="r04_shift_dynamic",
        description="Smooth dynamic mid-movement circumferential bracelet slip within [-2, +2] rows (<= 0.35 row/tick).",
        mains_options=(60, 50, 60, 50),
        cal_ticks=480,
        live_ticks=560,
        dynamic_shift=True,
    ),
    RegimeSpec(
        name="r05_motion_transients",
        description="Severe <15 Hz motion artifacts and skin-stretch transients during rest, holds, and ramps.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=380,
        live_ticks=460,
        motion_transients=True,
    ),
    RegimeSpec(
        name="r06_poor_contact",
        description="Intermittent and persistent poor contact on up to 3 electrodes (attenuation + broadband noise + mains hum).",
        mains_options=(60, 50, 60, 50),
        cal_ticks=520,
        live_ticks=520,
        poor_contact=True,
    ),
    RegimeSpec(
        name="r07_line_pickup",
        description="Strong time-varying 50/60 Hz mains pickup, harmonics, amplitude steps, and frequency offsets up to 0.095 Hz.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=440,
        live_ticks=500,
        line_stress=True,
    ),
    RegimeSpec(
        name="r08_fatigue_spectral",
        description="Neuromuscular fatigue with downward spectral compression and non-prescribed bidirectional recruitment drift over long trials.",
        mains_options=(60, 50, 60, 50),
        cal_ticks=500,
        live_ticks=720,
        fatigue=True,
    ),
    RegimeSpec(
        name="r09_electrode_gain_drift",
        description="Individual per-electrode gain drift within [0.55, 1.55] with near-unity geometric mean.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=490,
        live_ticks=520,
        gain_drift=True,
    ),
    RegimeSpec(
        name="r10_elevated_noise",
        description="Elevated live broadband/pink background noise (2.0-2.6x) plus common pickup with fine-control and rest segments.",
        mains_options=(60, 50, 60, 50),
        cal_ticks=460,
        live_ticks=520,
        elevated_noise=True,
        fine_heavy=True,
    ),
    RegimeSpec(
        name="r11_involuntary_activity",
        description="Spatially coherent non-target forearm muscle bursts and brief localized twitches excluded from voluntary reference.",
        mains_options=(50, 60, 50, 60),
        cal_ticks=470,
        live_ticks=520,
        involuntary=True,
    ),
    RegimeSpec(
        name="r12_compound_clinical",
        description="Compound mid-grasp disturbances: shift, poor contact, motion transients, fatigue, gain drift, noise, mains, and involuntary bursts.",
        mains_options=(60, 50, 60, 50),
        cal_ticks=560,
        live_ticks=600,
        compound=True,
    ),
)

MAX_POOLS = 4


def _circ_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Signed shortest circular difference on a 16-row ring in [-8, 8)."""
    return ((a - b + 8.0) % 16.0) - 8.0


@dataclass
class WearerAnatomy:
    digit_centers: np.ndarray          # (4,)
    digit_primary_col: np.ndarray      # (4,) in {0, 1}
    digit_n_pools: np.ndarray          # (4,) in {2, 3, 4}
    pool_row_offsets: np.ndarray       # (4, 4)
    pool_sigmas: np.ndarray            # (4, 4)
    pool_col_weights: np.ndarray       # (4, 4, 2) signed
    pool_dipole_mode: np.ndarray       # (4, 4) 0=monopolar, 1=circumferential dipole
    pool_amps: np.ndarray              # (4, 4) mV scale
    invol_centers: np.ndarray          # (3,)
    invol_sigmas: np.ndarray           # (3,)
    invol_col_weights: np.ndarray      # (3, 2)
    invol_dipole_mode: np.ndarray      # (3,)
    invol_amps: np.ndarray             # (3,)
    base_noise_mv: np.ndarray          # (32,)
    mains_spatial: np.ndarray          # (32,)


def eval_spatial_map(
    center: float,
    sigma: float,
    col_weights: np.ndarray,
    dipole_mode: int,
    shift_rows: float,
) -> np.ndarray:
    """Evaluate a (32,) spatial leadfield map at circumferential displacement shift_rows."""
    rows = np.arange(16, dtype=np.float64)
    d_r = _circ_diff(rows, center + shift_rows)
    env = np.exp(-0.5 * (d_r / sigma) ** 2)
    if dipole_mode == 1:
        pattern = np.sin(2.0 * np.pi * d_r / 8.0) * env
        peak = np.max(np.abs(pattern))
        if peak > 1e-12:
            pattern = pattern / peak
    else:
        pattern = env
    col0 = col_weights[0] * pattern
    col1 = col_weights[1] * pattern
    return np.concatenate([col0, col1])


def sample_anatomy(rng: np.random.Generator, wearer_idx: int) -> WearerAnatomy:
    base_rot = rng.uniform(0.0, 16.0)
    gaps = rng.uniform(2.35, 3.45, size=3)
    offsets = np.concatenate(([0.0], np.cumsum(gaps)))
    perm = rng.permutation(4)
    digit_centers = (base_rot + offsets[perm]) % 16.0
    digit_primary_col = rng.integers(0, 2, size=4)

    if wearer_idx == 0:
        digit_n_pools = np.array([3, 3, 3, 3], dtype=np.int32)
    elif wearer_idx == 1:
        digit_n_pools = np.array([2, 2, 2, 2], dtype=np.int32)
    elif wearer_idx == 2:
        digit_n_pools = np.array([4, 4, 4, 4], dtype=np.int32)
    else:
        digit_n_pools = rng.choice([2, 3, 4], size=4).astype(np.int32)

    pool_row_offsets = np.zeros((4, MAX_POOLS), dtype=np.float64)
    pool_sigmas = np.ones((4, MAX_POOLS), dtype=np.float64) * 2.0
    pool_col_weights = np.zeros((4, MAX_POOLS, 2), dtype=np.float64)
    pool_dipole_mode = np.zeros((4, MAX_POOLS), dtype=np.int32)
    pool_amps = np.zeros((4, MAX_POOLS), dtype=np.float64)

    for d in range(4):
        n_p = int(digit_n_pools[d])
        c0 = int(digit_primary_col[d])
        c1 = 1 - c0

        pool_row_offsets[d, 0] = 0.0
        pool_sigmas[d, 0] = rng.uniform(1.75, 2.50)
        pool_col_weights[d, 0, c0] = 1.0
        pool_col_weights[d, 0, c1] = rng.uniform(0.50, 0.85)
        pool_dipole_mode[d, 0] = 0

        pool_row_offsets[d, 1] = rng.uniform(-0.75, 0.75)
        pool_sigmas[d, 1] = rng.uniform(1.65, 2.35)
        s1 = float(rng.choice([-1.0, 1.0]))
        pool_col_weights[d, 1, c0] = s1 * 1.0
        pool_col_weights[d, 1, c1] = -s1 * rng.uniform(0.70, 1.05)
        pool_dipole_mode[d, 1] = 0

        if n_p >= 3:
            pool_row_offsets[d, 2] = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.7, 1.5)
            pool_sigmas[d, 2] = rng.uniform(1.70, 2.40)
            s2 = float(rng.choice([-1.0, 1.0]))
            pool_col_weights[d, 2, c0] = s2 * rng.uniform(0.65, 1.0)
            pool_col_weights[d, 2, c1] = s2 * rng.uniform(0.40, 0.85)
            pool_dipole_mode[d, 2] = 1

        if n_p >= 4:
            pool_row_offsets[d, 3] = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.5, 1.2)
            pool_sigmas[d, 3] = rng.uniform(1.50, 2.20)
            s3 = float(rng.choice([-1.0, 1.0]))
            pool_col_weights[d, 3, c0] = s3 * rng.uniform(0.45, 0.80)
            pool_col_weights[d, 3, c1] = -s3 * rng.uniform(0.55, 0.95)
            pool_dipole_mode[d, 3] = 1

        if n_p == 2:
            rel_w = np.array([0.82, 0.57, 0.0, 0.0], dtype=np.float64)
        elif n_p == 3:
            rel_w = np.array([0.75, 0.50, 0.42, 0.0], dtype=np.float64)
        else:
            rel_w = np.array([0.70, 0.48, 0.38, 0.34], dtype=np.float64)
        rel_w[:n_p] *= rng.uniform(0.90, 1.10, size=n_p)

        raw_var = np.zeros(N_EMG_CH, dtype=np.float64)
        for m in range(n_p):
            c = (digit_centers[d] + pool_row_offsets[d, m]) % 16.0
            pat = eval_spatial_map(c, pool_sigmas[d, m], pool_col_weights[d, m], int(pool_dipole_mode[d, m]), 0.0)
            raw_var += (rel_w[m] * pat) ** 2
        raw_peak_rms = float(np.sqrt(np.max(raw_var)))
        target_peak_rms = float(rng.uniform(0.26, 0.46))
        scale = target_peak_rms / max(raw_peak_rms, 1e-9)
        pool_amps[d, :n_p] = rel_w[:n_p] * scale

    flex_mid = (base_rot + 0.5 * offsets[-1]) % 16.0
    invol_centers = (flex_mid + np.array([6.4, 8.1, 9.8]) + rng.uniform(-0.5, 0.5, size=3)) % 16.0
    invol_sigmas = rng.uniform(1.6, 2.25, size=3)
    invol_col_weights = np.zeros((3, 2), dtype=np.float64)
    invol_dipole_mode = np.array([0, 0, 1], dtype=np.int32)
    for k in range(3):
        s = float(rng.choice([-1.0, 1.0]))
        if k == 1:
            invol_col_weights[k] = [s * 0.9, -s * 0.9]
        else:
            invol_col_weights[k] = [s * rng.uniform(0.7, 1.0), s * rng.uniform(0.6, 1.0)]
    invol_amps = rng.uniform(0.24, 0.38, size=3)

    base_noise_mv = rng.uniform(0.009, 0.016, size=N_EMG_CH)

    rows = np.arange(16, dtype=np.float64)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    ring_mod = 1.0 + 0.18 * np.cos(2.0 * np.pi * rows / 16.0 + phi)
    mains_spatial = np.concatenate([ring_mod * rng.uniform(0.95, 1.05), ring_mod * rng.uniform(0.95, 1.05)])

    return WearerAnatomy(
        digit_centers=digit_centers,
        digit_primary_col=digit_primary_col,
        digit_n_pools=digit_n_pools,
        pool_row_offsets=pool_row_offsets,
        pool_sigmas=pool_sigmas,
        pool_col_weights=pool_col_weights,
        pool_dipole_mode=pool_dipole_mode,
        pool_amps=pool_amps,
        invol_centers=invol_centers,
        invol_sigmas=invol_sigmas,
        invol_col_weights=invol_col_weights,
        invol_dipole_mode=invol_dipole_mode,
        invol_amps=invol_amps,
        base_noise_mv=base_noise_mv,
        mains_spatial=mains_spatial,
    )


def build_digit_leadfields(anatomy: WearerAnatomy, shift_rows: float) -> np.ndarray:
    """Return (4, MAX_POOLS, 32) spatial leadfields for the 4 digits at given shift."""
    out = np.zeros((4, MAX_POOLS, N_EMG_CH), dtype=np.float64)
    for d in range(4):
        n_p = int(anatomy.digit_n_pools[d])
        for m in range(n_p):
            c = (anatomy.digit_centers[d] + anatomy.pool_row_offsets[d, m]) % 16.0
            out[d, m] = anatomy.pool_amps[d, m] * eval_spatial_map(
                c,
                anatomy.pool_sigmas[d, m],
                anatomy.pool_col_weights[d, m],
                int(anatomy.pool_dipole_mode[d, m]),
                shift_rows,
            )
    return out


def build_invol_leadfields(anatomy: WearerAnatomy, shift_rows: float) -> np.ndarray:
    """Return (3, 32) spatial leadfields for involuntary non-target muscles."""
    out = np.zeros((3, N_EMG_CH), dtype=np.float64)
    for k in range(3):
        out[k] = anatomy.invol_amps[k] * eval_spatial_map(
            anatomy.invol_centers[k],
            anatomy.invol_sigmas[k],
            anatomy.invol_col_weights[k],
            int(anatomy.invol_dipole_mode[k]),
            shift_rows,
        )
    return out


def _bandpass_unit_noise(
    rng: np.random.Generator,
    n_channels: int,
    n_samples: int,
    f_lo: float,
    f_hi: float,
) -> np.ndarray:
    """Generate (n_channels, n_samples) independent unit-variance bandpass EMG sources."""
    warmup = 400
    raw = rng.standard_normal((n_channels, n_samples + warmup))
    sos = butter(2, [f_lo / (FS / 2.0), f_hi / (FS / 2.0)], btype="bandpass", output="sos")
    y = sosfilt(sos, raw, axis=1)[:, warmup:]
    std = np.std(y, axis=1, keepdims=True)
    return y / np.maximum(std, 1e-9)


def _pinkish_noise(rng: np.random.Generator, n_channels: int, n_samples: int) -> np.ndarray:
    """Generate unit-variance broadband + mild 1/f noise across channels."""
    w = rng.standard_normal((n_channels, n_samples))
    sos_low = butter(1, 90.0 / (FS / 2.0), btype="lowpass", output="sos")
    low = sosfilt(sos_low, rng.standard_normal((n_channels, n_samples + 200)), axis=1)[:, 200:]
    low = low / np.maximum(np.std(low, axis=1, keepdims=True), 1e-9)
    mix = 0.80 * w + 0.60 * low
    return mix / np.maximum(np.std(mix, axis=1, keepdims=True), 1e-9)


def generate_calibration_targets(rng: np.random.Generator, n_ticks: int) -> np.ndarray:
    """Guided single-digit calibration: neutral (>=12), isolated ramps, full (>=12/digit) & partial holds, returns."""
    y = np.zeros((n_ticks, 4), dtype=np.float64)
    t = int(rng.integers(16, 22))
    order = rng.permutation(4)
    budget = (n_ticks - t - 16) // 4
    for d in order:
        seg_start = t
        cur = seg_start
        if budget >= 100:
            specs = [
                (1.0, int(rng.integers(10, 14)), int(rng.integers(16, 21)), int(rng.integers(10, 14)), 8),
                (float(rng.uniform(0.45, 0.60)), int(rng.integers(7, 10)), int(rng.integers(11, 15)), int(rng.integers(7, 10)), 7),
                (float(rng.uniform(0.16, 0.24)), int(rng.integers(5, 7)), int(rng.integers(9, 13)), int(rng.integers(5, 7)), 6),
            ]
        else:
            specs = [
                (1.0, 9, 15, 9, 7),
                (float(rng.uniform(0.40, 0.55)), 7, 11, 7, 6),
            ]
        for lvl, r_up, hold, r_dn, rest in specs:
            if cur + r_up + hold + r_dn + 2 > seg_start + budget:
                break
            for k in range(1, r_up + 1):
                y[cur + k - 1, d] = lvl * (k / r_up)
            cur += r_up
            y[cur : cur + hold, d] = lvl
            cur += hold
            for k in range(1, r_dn + 1):
                val = lvl * (1.0 - k / r_dn)
                y[cur + k - 1, d] = 0.0 if k == r_dn else val
            cur += r_dn
            cur += rest
        t = seg_start + budget

    assert np.all(y[0] == 0.0), "calibration must start at rest"
    assert int(np.sum(np.all(y == 0.0, axis=1))) >= 12, "need >= 12 neutral ticks"
    for d in range(4):
        iso_full = (y[:, d] == 1.0) & (np.sum(y, axis=1) == 1.0)
        assert int(np.sum(iso_full)) >= 12, f"digit {d} needs >= 12 isolated full-hold ticks"
    return y


def _append_ramp_hold(
    y: np.ndarray,
    t: int,
    target_vec: np.ndarray,
    speed: float,
    hold_len: int,
) -> int:
    """Linearly ramp each digit from y[t-1] to target_vec at <= speed/tick, then hold."""
    n_ticks = y.shape[0]
    if t >= n_ticks:
        return n_ticks
    start_vec = y[t - 1].copy() if t > 0 else np.zeros(4, dtype=np.float64)
    delta = target_vec - start_vec
    max_d = float(np.max(np.abs(delta)))
    n_ramp = 0 if max_d < 1e-12 else max(1, int(np.ceil(max_d / speed)))
    for k in range(1, n_ramp + 1):
        if t >= n_ticks:
            return n_ticks
        alpha = k / n_ramp
        vec = start_vec + alpha * delta
        vec = np.where(np.abs(vec) < 1e-12, 0.0, vec)
        y[t] = vec
        t += 1
    end_t = min(n_ticks, t + hold_len)
    if end_t > t:
        y[t:end_t] = target_vec
    return end_t


def generate_live_targets(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    """Generate realistic multi-digit live targets with holds, fine grips (down to 0.10), and overlapping ramps."""
    n_ticks = spec.live_ticks
    y = np.zeros((n_ticks, 4), dtype=np.float64)
    t = int(rng.integers(18, 26))

    motifs: list[str] = [
        "isolated_full",
        "fine_hold",
        "two_digit_sync",
        "three_digit_stagger",
        "fine_two_digit",
        "isolated_partial",
        "three_digit_high_sum",
        "two_digit_overlap_swap",
        "fine_hold",
        "two_digit_sync",
        "three_digit_stagger",
        "isolated_full",
    ]
    if spec.fine_heavy:
        motifs = [
            "fine_hold",
            "two_digit_sync",
            "fine_two_digit",
            "isolated_full",
            "fine_hold",
            "three_digit_stagger",
            "fine_two_digit",
            "two_digit_overlap_swap",
            "fine_hold",
            "three_digit_high_sum",
            "fine_hold",
            "isolated_partial",
        ]

    base_close_spd = 0.095 if spec.fast_ramps else 0.075
    base_rel_spd = 0.088 if spec.fast_ramps else 0.070

    m_idx = 0
    while t < n_ticks - 36:
        motif = motifs[m_idx % len(motifs)]
        m_idx += 1
        close_spd = min(float(rng.uniform(0.85, 1.10) * base_close_spd), 0.105)
        rel_spd = min(float(rng.uniform(0.85, 1.10) * base_rel_spd), 0.098)

        if motif == "isolated_full":
            d = int(rng.integers(0, 4))
            tgt = np.zeros(4)
            tgt[d] = float(rng.uniform(0.78, 1.0))
            t = _append_ramp_hold(y, t, tgt, close_spd, int(rng.integers(14, 22)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd, int(rng.integers(12, 18)))

        elif motif == "isolated_partial":
            d = int(rng.integers(0, 4))
            tgt = np.zeros(4)
            tgt[d] = float(rng.uniform(0.40, 0.68))
            t = _append_ramp_hold(y, t, tgt, close_spd * 0.9, int(rng.integers(14, 20)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd * 0.9, int(rng.integers(10, 16)))

        elif motif == "fine_hold":
            d = int(rng.integers(0, 4))
            tgt = np.zeros(4)
            tgt[d] = float(rng.uniform(0.11, 0.24))
            t = _append_ramp_hold(y, t, tgt, min(close_spd, 0.055), int(rng.integers(16, 24)))
            t = _append_ramp_hold(y, t, np.zeros(4), min(rel_spd, 0.055), int(rng.integers(12, 18)))

        elif motif == "fine_two_digit":
            ds = rng.choice(4, size=2, replace=False)
            tgt1 = np.zeros(4)
            tgt1[ds[0]] = float(rng.uniform(0.12, 0.23))
            tgt1[ds[1]] = float(rng.uniform(0.12, 0.23))
            t = _append_ramp_hold(y, t, tgt1, min(close_spd, 0.055), int(rng.integers(15, 22)))
            t = _append_ramp_hold(y, t, np.zeros(4), min(rel_spd, 0.055), int(rng.integers(10, 16)))

        elif motif == "two_digit_sync":
            ds = rng.choice(4, size=2, replace=False)
            tgt = np.zeros(4)
            tgt[ds[0]] = float(rng.uniform(0.55, 0.95))
            tgt[ds[1]] = float(rng.uniform(0.50, 0.90))
            t = _append_ramp_hold(y, t, tgt, close_spd, int(rng.integers(15, 22)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd, int(rng.integers(12, 18)))

        elif motif == "two_digit_overlap_swap":
            ds = rng.choice(4, size=2, replace=False)
            tgt1 = np.zeros(4)
            tgt1[ds[0]] = float(rng.uniform(0.62, 0.90))
            t = _append_ramp_hold(y, t, tgt1, close_spd, int(rng.integers(10, 15)))
            tgt2 = tgt1.copy()
            tgt2[ds[1]] = float(rng.uniform(0.52, 0.85))
            t = _append_ramp_hold(y, t, tgt2, close_spd, int(rng.integers(12, 18)))
            tgt3 = np.zeros(4)
            tgt3[ds[1]] = tgt2[ds[1]]
            t = _append_ramp_hold(y, t, tgt3, rel_spd, int(rng.integers(10, 15)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd, int(rng.integers(10, 15)))

        elif motif == "three_digit_stagger":
            ds = rng.choice(4, size=3, replace=False)
            tgt1 = np.zeros(4)
            tgt1[ds[0]] = float(rng.uniform(0.58, 0.85))
            tgt1[ds[1]] = float(rng.uniform(0.52, 0.80))
            t = _append_ramp_hold(y, t, tgt1, close_spd, int(rng.integers(10, 15)))
            tgt2 = tgt1.copy()
            tgt2[ds[2]] = float(rng.uniform(0.45, 0.75))
            if tgt2.sum() > 2.50:
                tgt2 *= 2.50 / tgt2.sum()
            t = _append_ramp_hold(y, t, tgt2, close_spd, int(rng.integers(14, 20)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd, int(rng.integers(12, 18)))

        elif motif == "three_digit_high_sum":
            ds = rng.choice(4, size=3, replace=False)
            tgt = np.zeros(4)
            tgt[ds[0]] = 0.90
            tgt[ds[1]] = 0.85
            tgt[ds[2]] = 0.78
            t = _append_ramp_hold(y, t, tgt, close_spd, int(rng.integers(15, 22)))
            t = _append_ramp_hold(y, t, np.zeros(4), rel_spd, int(rng.integers(12, 18)))

    if t < n_ticks and np.any(y[t - 1] > 0):
        _append_ramp_hold(y, t, np.zeros(4), rel_spd, max(0, n_ticks - t))

    assert np.all(y[0] == 0.0), "live must start at rest"
    assert float(np.max(y)) <= 1.0 + 1e-12 and float(np.min(y)) >= -1e-12
    assert float(np.max(np.sum(y, axis=1))) <= 2.6 + 1e-12
    dy = np.diff(np.vstack([np.zeros((1, 4)), y]), axis=0)
    assert float(np.max(np.abs(dy))) <= 0.11 + 1e-9
    return y


def _expand_tick_envelope(y_ticks: np.ndarray) -> np.ndarray:
    """Expand (T, D) tick activation to (T*72, D) with 6-sample raised-cosine edge smoothing."""
    n_ticks, n_dim = y_ticks.shape
    out = np.repeat(y_ticks, SAMPLES_PER_TICK, axis=0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, 7) / 6.0))
    prev = np.zeros(n_dim, dtype=np.float64)
    for t in range(n_ticks):
        cur = y_ticks[t]
        if np.any(cur != prev):
            s0 = t * SAMPLES_PER_TICK
            out[s0 : s0 + 6] = prev[None, :] + ramp[:, None] * (cur - prev)[None, :]
        prev = cur
    return out


def _pack_frames(emg_mv: np.ndarray, rng: np.random.Generator) -> list[bytes]:
    """Encode (N_samples, 32) mV array into list of 72-sample 38-ch >i2 frames."""
    n_samples = emg_mv.shape[0]
    assert n_samples % SAMPLES_PER_TICK == 0
    n_ticks = n_samples // SAMPLES_PER_TICK
    counts_emg = np.clip(np.round(emg_mv / MV_PER_COUNT), -32768.0, 32767.0).astype(np.int16)
    aux = rng.integers(-12000, 12000, size=(n_samples, N_TOTAL_CH - N_EMG_CH), dtype=np.int16)
    full = np.concatenate([counts_emg, aux], axis=1).astype(">i2")
    frames: list[bytes] = []
    for t in range(n_ticks):
        s0 = t * SAMPLES_PER_TICK
        frames.append(full[s0 : s0 + SAMPLES_PER_TICK].tobytes())
    return frames


def simulate_stream(
    rng: np.random.Generator,
    anatomy: WearerAnatomy,
    y_ticks: np.ndarray,
    mains_hz: int,
    spec: RegimeSpec | None,
    wearer_idx: int,
) -> list[bytes]:
    """Simulate raw int16 bracelet frames for either calibration (spec=None) or live (spec!=None)."""
    n_ticks = y_ticks.shape[0]
    n_samples = n_ticks * SAMPLES_PER_TICK
    time_s = np.arange(n_samples, dtype=np.float64) / FS
    env_samples = _expand_tick_envelope(y_ticks)

    shift_ticks = np.zeros(n_ticks, dtype=np.float64)
    if spec is not None:
        base_shift = spec.static_shift_rows[wearer_idx % len(spec.static_shift_rows)]
        shift_ticks[:] = base_shift
        if spec.dynamic_shift:
            s_dir = 1.0 if (wearer_idx % 2 == 0) else -1.0
            init_shift = 0.0 if wearer_idx < 3 else (0.75 * s_dir)
            t_slip1 = int(n_ticks * rng.uniform(0.22, 0.34))
            dur1 = int(rng.integers(10, 20))
            target1 = s_dir * float(rng.uniform(1.3, 1.9))
            ramp1 = np.clip((np.arange(n_ticks) - t_slip1) / max(dur1, 1), 0.0, 1.0)
            shift_ticks = init_shift + (target1 - init_shift) * ramp1
            if wearer_idx >= 2:
                t_slip2 = int(n_ticks * rng.uniform(0.60, 0.72))
                dur2 = int(rng.integers(12, 20))
                target2 = (
                    s_dir * float(rng.uniform(0.3, 0.9))
                    if wearer_idx == 2
                    else -s_dir * float(rng.uniform(1.1, 1.7))
                )
                ramp2 = np.clip((np.arange(n_ticks) - t_slip2) / max(dur2, 1), 0.0, 1.0)
                shift_ticks = shift_ticks * (1.0 - ramp2) + target2 * ramp2
        elif spec.compound:
            s_dir = 1.0 if (wearer_idx % 2 == 0) else -1.0
            if wearer_idx < 2:
                shift_ticks[:] = s_dir * float(rng.uniform(1.0, 1.5))
            else:
                t_slip = int(n_ticks * rng.uniform(0.28, 0.44))
                ramp = np.clip((np.arange(n_ticks) - t_slip) / 14.0, 0.0, 1.0)
                shift_ticks = s_dir * float(rng.uniform(1.0, 1.5)) * ramp
        assert float(np.max(np.abs(shift_ticks))) <= 2.0 + 1e-12
        if n_ticks > 1:
            assert float(np.max(np.abs(np.diff(shift_ticks)))) <= 0.5 + 1e-12

    fresh_src = _bandpass_unit_noise(rng, 4 * MAX_POOLS, n_samples, 30.0, 390.0).reshape(4, MAX_POOLS, n_samples)
    has_fatigue = spec is not None and (spec.fatigue or spec.compound)
    if has_fatigue:
        low_src = _bandpass_unit_noise(rng, 4 * MAX_POOLS, n_samples, 18.0, 180.0).reshape(4, MAX_POOLS, n_samples)
        prog = np.linspace(0.0, 1.0, n_samples)
        beta = (0.72 if spec.fatigue else 0.52) * (prog ** 1.1)
        src = np.sqrt(1.0 - beta)[None, None, :] * fresh_src + np.sqrt(beta)[None, None, :] * low_src
        if spec.fatigue:
            if wearer_idx == 0:
                fatigue_gain = 1.0 - 0.07 * (prog ** 1.2)
            elif wearer_idx == 1:
                fatigue_gain = 1.0 + 0.07 * prog
            elif wearer_idx == 2:
                step_p = np.clip((prog - 0.30) / 0.12, 0.0, 1.0)
                fatigue_gain = 1.0 - 0.06 * step_p
            else:
                fatigue_gain = 1.0 + 0.06 * np.sin(np.pi * 1.4 * prog)
        else:
            sign_f = 1.0 if (wearer_idx % 2 == 0) else -1.0
            fatigue_gain = 1.0 + sign_f * 0.05 * prog
        pool_drift = np.array([1.0, 0.90, 1.12, 0.92])[:, None]
        pool_mod = 1.0 + (pool_drift - 1.0) * prog[None, :]
        src = src * fatigue_gain[None, None, :] * pool_mod[None, :, :]
    else:
        src = fresh_src

    emg = np.zeros((n_samples, N_EMG_CH), dtype=np.float64)
    if np.allclose(shift_ticks, shift_ticks[0]):
        lf = build_digit_leadfields(anatomy, float(shift_ticks[0]))
        for d in range(4):
            n_p = int(anatomy.digit_n_pools[d])
            w_src = src[d, :n_p] * env_samples[:, d][None, :]
            emg += w_src.T @ lf[d, :n_p]
    else:
        for t in range(n_ticks):
            s0 = t * SAMPLES_PER_TICK
            s1 = s0 + SAMPLES_PER_TICK
            lf = build_digit_leadfields(anatomy, float(shift_ticks[t]))
            for d in range(4):
                n_p = int(anatomy.digit_n_pools[d])
                w_src = src[d, :n_p, s0:s1] * env_samples[s0:s1, d][None, :]
                emg[s0:s1] += w_src.T @ lf[d, :n_p]

    if spec is not None and (spec.involuntary or spec.compound):
        invol_src = _bandpass_unit_noise(rng, 3, n_samples, 30.0, 360.0)
        invol_env = np.zeros((n_samples, 3), dtype=np.float64)
        n_bursts = 7 if spec.involuntary else 4
        burst_starts = np.linspace(int(n_ticks * 0.08), int(n_ticks * 0.88), n_bursts, dtype=int)
        for b_i, bt in enumerate(burst_starts):
            bt_jit = int(np.clip(bt + rng.integers(-12, 13), 10, n_ticks - 35))
            bdur_ticks = int(rng.integers(10, 22))
            s0 = bt_jit * SAMPLES_PER_TICK
            s1 = min(n_samples, (bt_jit + bdur_ticks) * SAMPLES_PER_TICK)
            win = np.hanning(s1 - s0) ** 0.7
            k_mus = b_i % 3
            amp = float(rng.uniform(0.65, 1.05) if spec.involuntary else rng.uniform(0.50, 0.80))
            invol_env[s0:s1, k_mus] = np.maximum(invol_env[s0:s1, k_mus], amp * win)

        if np.allclose(shift_ticks, shift_ticks[0]):
            ilf = build_invol_leadfields(anatomy, float(shift_ticks[0]))
            for k in range(3):
                emg += np.outer(invol_src[k] * invol_env[:, k], ilf[k])
        else:
            for t in range(n_ticks):
                s0 = t * SAMPLES_PER_TICK
                s1 = s0 + SAMPLES_PER_TICK
                ilf = build_invol_leadfields(anatomy, float(shift_ticks[t]))
                for k in range(3):
                    emg[s0:s1] += np.outer(invol_src[k, s0:s1] * invol_env[s0:s1, k], ilf[k])

        n_fasc = 8 if spec.involuntary else 4
        for _ in range(n_fasc):
            s0 = int(rng.integers(SAMPLES_PER_TICK * 5, n_samples - 100))
            dur = int(rng.integers(30, 65))
            ch = int(rng.integers(0, N_EMG_CH))
            t_loc = np.linspace(-1.0, 1.0, dur)
            pulse = np.sin(2.0 * np.pi * 2.5 * t_loc) * np.exp(-3.0 * t_loc ** 2)
            amp = float(rng.uniform(0.25, 0.48))
            emg[s0 : s0 + dur, ch] += amp * pulse

    if spec is not None and (spec.gain_drift or spec.compound):
        sigma_g = 0.17 if spec.gain_drift else 0.11
        col_log = rng.normal(0.0, sigma_g, size=N_EMG_CH)
        col_log = col_log - np.mean(col_log) + rng.uniform(-0.02, 0.02)
        target_gain = np.clip(np.exp(col_log), 0.55, 1.55)
        target_gain = np.clip(target_gain / np.exp(np.mean(np.log(target_gain))), 0.55, 1.55)
        prog = np.linspace(0.0, 1.0, n_samples)[:, None]
        start_frac = 0.35 if spec.gain_drift else 0.25
        alpha = start_frac + (1.0 - start_frac) * np.minimum(1.0, 1.4 * prog)
        gain_field = 1.0 + alpha * (target_gain[None, :] - 1.0)
        emg = emg * gain_field

    bad_ch_noise = np.zeros((n_samples, N_EMG_CH), dtype=np.float64)
    if spec is not None and (spec.poor_contact or spec.compound):
        n_bad = 3 if spec.poor_contact else 2
        candidates = rng.permutation(N_EMG_CH)
        bad_chs: list[int] = []
        for ch in candidates:
            if all(abs((int(ch) % 16) - (b % 16)) not in (0, 1, 15) for b in bad_chs):
                bad_chs.append(int(ch))
            if len(bad_chs) == n_bad:
                break
        for i_b, ch in enumerate(bad_chs):
            if i_b == 0:
                emg[:, ch] *= float(rng.uniform(0.02, 0.12))
                bad_ch_noise[:, ch] += float(rng.uniform(0.14, 0.28)) * rng.standard_normal(n_samples)
            elif i_b == 1:
                s_drop = int(n_samples * rng.uniform(0.24, 0.38))
                emg[s_drop:, ch] *= float(rng.uniform(0.0, 0.08))
                bad_ch_noise[s_drop:, ch] += float(rng.uniform(0.18, 0.32)) * rng.standard_normal(n_samples - s_drop)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                bad_ch_noise[s_drop:, ch] += float(rng.uniform(0.60, 1.25)) * np.sin(
                    2.0 * np.pi * mains_hz * time_s[s_drop:] + phase
                )
            else:
                s_a = int(n_samples * 0.18)
                s_b = int(n_samples * 0.54)
                s_c = int(n_samples * 0.72)
                emg[s_a:s_b, ch] *= 0.05
                emg[s_c:, ch] *= 0.05
                bad_ch_noise[s_a:s_b, ch] += 0.17 * rng.standard_normal(s_b - s_a)
                bad_ch_noise[s_c:, ch] += 0.21 * rng.standard_normal(n_samples - s_c)

    noise_mult = 1.0
    if spec is not None:
        if spec.elevated_noise:
            noise_mult = float(rng.uniform(2.0, 2.6))
        elif spec.compound:
            noise_mult = float(rng.uniform(1.4, 1.8))
        else:
            noise_mult = float(rng.uniform(1.0, 1.15))
    bg = _pinkish_noise(rng, N_EMG_CH, n_samples).T * (anatomy.base_noise_mv[None, :] * noise_mult)
    if spec is not None and spec.elevated_noise:
        common_bg = _bandpass_unit_noise(rng, 1, n_samples, 25.0, 400.0)[0]
        bg += np.outer(common_bg * 0.014, anatomy.mains_spatial)

    emg = emg + bg + bad_ch_noise

    if spec is not None and (spec.motion_transients or spec.compound):
        n_events = 9 if spec.motion_transients else 5
        rows = np.arange(16, dtype=np.float64)
        wander_f = rng.uniform(0.5, 1.4)
        wander_amp = 0.45 if spec.motion_transients else 0.28
        wander_sig = wander_amp * np.sin(2.0 * np.pi * wander_f * time_s + rng.uniform(0, 6.28))
        emg += np.outer(wander_sig, anatomy.mains_spatial)

        for _ in range(n_events):
            s0 = int(rng.uniform(0.05, 0.90) * n_samples)
            dur = int(rng.uniform(0.20, 0.65) * FS)
            s1 = min(n_samples, s0 + dur)
            tau = np.arange(s1 - s0, dtype=np.float64) / FS
            f_m = rng.uniform(1.8, 9.5)
            decay = rng.uniform(3.5, 9.0)
            attack = 1.0 - np.exp(-tau / 0.035)
            wave = attack * np.exp(-decay * tau) * np.sin(2.0 * np.pi * f_m * tau + rng.uniform(0, 6.28))
            wave = wave / max(np.max(np.abs(wave)), 1e-9)
            amp = float(rng.uniform(1.2, 2.6) if spec.motion_transients else rng.uniform(0.8, 1.6))
            c_ev = rng.uniform(0.0, 16.0)
            w_row = 0.45 + 0.55 * np.exp(-0.5 * (_circ_diff(rows, c_ev) / 3.5) ** 2)
            spatial_ev = np.concatenate([w_row, w_row * rng.uniform(0.7, 1.1)])
            emg[s0:s1] += np.outer(amp * wave, spatial_ev)

    mains_amp = float(rng.uniform(0.18, 0.35))
    mains_df = 0.0
    if spec is not None and (spec.line_stress or spec.compound):
        mains_amp = float(rng.uniform(0.45, 0.85) if spec.line_stress else rng.uniform(0.35, 0.65))
        mains_df = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.095))
    f_eff = float(mains_hz) + mains_df
    mains_wave = np.zeros(n_samples, dtype=np.float64)
    harm_weights = [(1, 1.0), (2, 0.28), (3, 0.20), (4, 0.10), (5, 0.07)]
    if spec is not None and (spec.line_stress or spec.compound):
        harm_weights.append((6, 0.04))
    for h, hw in harm_weights:
        if h * f_eff < 0.48 * FS:
            ph = rng.uniform(0.0, 2.0 * np.pi)
            mains_wave += (mains_amp * hw) * np.sin(2.0 * np.pi * h * f_eff * time_s + ph)
    if spec is not None and (spec.line_stress or spec.compound):
        mod = 0.80 + 0.25 * np.sin(2.0 * np.pi * 0.18 * time_s + rng.uniform(0, 6.28))
        j1 = int(n_samples * 0.32)
        j2 = int(n_samples * 0.68)
        mod[j1:j2] *= 1.35
        mains_wave *= mod
    emg += np.outer(mains_wave, anatomy.mains_spatial)

    return _pack_frames(emg, rng)


def generate_wearer_episode(regime_idx: int, wearer_idx: int, master_seed: int = 20270311) -> dict[str, Any]:
    """Deterministically generate calibration & live streams for one (regime, wearer)."""
    spec = REGIMES[regime_idx]
    ss = np.random.SeedSequence([master_seed, regime_idx, wearer_idx])
    rng_anat, rng_cal, rng_live = [np.random.default_rng(s) for s in ss.spawn(3)]

    mains_hz = int(spec.mains_options[wearer_idx % len(spec.mains_options)])
    anatomy = sample_anatomy(rng_anat, wearer_idx)

    cal_targets = generate_calibration_targets(rng_cal, spec.cal_ticks)
    cal_frames = simulate_stream(rng_cal, anatomy, cal_targets, mains_hz, spec=None, wearer_idx=wearer_idx)

    live_targets = generate_live_targets(rng_live, spec)
    live_frames = simulate_stream(rng_live, anatomy, live_targets, mains_hz, spec=spec, wearer_idx=wearer_idx)

    return {
        "regime": spec.name,
        "regime_idx": regime_idx,
        "wearer_idx": wearer_idx,
        "mains_hz": mains_hz,
        "cal_frames": cal_frames,
        "cal_targets": cal_targets,
        "live_frames": live_frames,
        "live_targets": live_targets,
    }
