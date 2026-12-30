"""Independent physical phantom generator for the 12 hidden acquisition & motion regimes.

Strictly derived from CONTRACT.md specifications.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    duration_min_pair: tuple[float, float]
    nom_rate_hz_pair: tuple[float, float]
    clock_jitter_frac: float
    clock_drift_frac: float
    gap_count_per_min: float
    gap_len_range: tuple[int, int]
    impulse_rate_per_min: float
    impulse_amp_range: tuple[float, float]
    noise_std_g: float
    calib_epochs_pair: tuple[int, int]
    calib_eig_range: tuple[float, float]
    calib_bias_max: float
    calib_temp_slope_max: float
    calib_lowvar_outlier_frac: float
    calib_highvar_outlier_frac: float
    temp_span_c: float
    bed_rms_g: float
    bed_broadband_weight: float
    bed_n_drifting_lines: int
    bed_line_drift_hz: float
    bed_max_lag: int
    bed_long_tail: bool
    bed_anisotropic_grav: bool
    bed_contact_swing: float
    n_posture_rolls: int
    coincident_roll_bouts: int
    resp_amp_g: float
    tremor_amp_g: float
    bout_freq_max_hz: float
    bout_amp_scale: float
    include_close_twitches: bool


REGIME_SPECS: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="01_nominal_balanced",
        duration_min_pair=(10.0, 10.0),
        nom_rate_hz_pair=(98.0, 102.0),
        clock_jitter_frac=0.06,
        clock_drift_frac=0.004,
        gap_count_per_min=0.4,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.6,
        impulse_amp_range=(2.0, 5.5),
        noise_std_g=0.0056,
        calib_epochs_pair=(420, 520),
        calib_eig_range=(0.91, 1.09),
        calib_bias_max=0.065,
        calib_temp_slope_max=0.0055,
        calib_lowvar_outlier_frac=0.06,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=8.0,
        bed_rms_g=0.18,
        bed_broadband_weight=0.70,
        bed_n_drifting_lines=1,
        bed_line_drift_hz=1.2,
        bed_max_lag=10,
        bed_long_tail=False,
        bed_anisotropic_grav=False,
        bed_contact_swing=0.25,
        n_posture_rolls=3,
        coincident_roll_bouts=1,
        resp_amp_g=0.012,
        tremor_amp_g=0.008,
        bout_freq_max_hz=11.0,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="02_low_rate_offgrid_80hz",
        duration_min_pair=(12.0, 12.0),
        nom_rate_hz_pair=(80.0, 83.5),
        clock_jitter_frac=0.11,
        clock_drift_frac=0.008,
        gap_count_per_min=0.5,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.5,
        impulse_amp_range=(2.2, 6.0),
        noise_std_g=0.0052,
        calib_epochs_pair=(360, 460),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.075,
        calib_temp_slope_max=0.0065,
        calib_lowvar_outlier_frac=0.07,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=10.0,
        bed_rms_g=0.20,
        bed_broadband_weight=0.65,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.5,
        bed_max_lag=12,
        bed_long_tail=False,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.30,
        n_posture_rolls=3,
        coincident_roll_bouts=1,
        resp_amp_g=0.010,
        tremor_amp_g=0.009,
        bout_freq_max_hz=14.5,
        bout_amp_scale=0.90,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="03_high_rate_jitter_120hz",
        duration_min_pair=(12.0, 12.0),
        nom_rate_hz_pair=(116.5, 120.0),
        clock_jitter_frac=0.14,
        clock_drift_frac=0.014,
        gap_count_per_min=0.5,
        gap_len_range=(2, 5),
        impulse_rate_per_min=0.6,
        impulse_amp_range=(2.0, 6.5),
        noise_std_g=0.0060,
        calib_epochs_pair=(380, 500),
        calib_eig_range=(0.88, 1.12),
        calib_bias_max=0.070,
        calib_temp_slope_max=0.0060,
        calib_lowvar_outlier_frac=0.07,
        calib_highvar_outlier_frac=0.11,
        temp_span_c=9.0,
        bed_rms_g=0.21,
        bed_broadband_weight=0.60,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.8,
        bed_max_lag=11,
        bed_long_tail=False,
        bed_anisotropic_grav=False,
        bed_contact_swing=0.30,
        n_posture_rolls=4,
        coincident_roll_bouts=1,
        resp_amp_g=0.013,
        tremor_amp_g=0.009,
        bout_freq_max_hz=13.0,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="04_severe_packet_gaps",
        duration_min_pair=(12.0, 12.0),
        nom_rate_hz_pair=(92.0, 108.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.006,
        gap_count_per_min=2.2,
        gap_len_range=(3, 6),
        impulse_rate_per_min=0.5,
        impulse_amp_range=(2.5, 6.0),
        noise_std_g=0.0054,
        calib_epochs_pair=(340, 480),
        calib_eig_range=(0.90, 1.10),
        calib_bias_max=0.070,
        calib_temp_slope_max=0.0060,
        calib_lowvar_outlier_frac=0.08,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=9.0,
        bed_rms_g=0.22,
        bed_broadband_weight=0.65,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.5,
        bed_max_lag=13,
        bed_long_tail=False,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.30,
        n_posture_rolls=3,
        coincident_roll_bouts=1,
        resp_amp_g=0.012,
        tremor_amp_g=0.008,
        bout_freq_max_hz=10.5,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="05_heavy_impulsive_faults",
        duration_min_pair=(12.0, 12.0),
        nom_rate_hz_pair=(94.0, 106.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.006,
        gap_count_per_min=0.5,
        gap_len_range=(2, 4),
        impulse_rate_per_min=4.5,
        impulse_amp_range=(1.8, 7.6),
        noise_std_g=0.0056,
        calib_epochs_pair=(360, 440),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.075,
        calib_temp_slope_max=0.0065,
        calib_lowvar_outlier_frac=0.08,
        calib_highvar_outlier_frac=0.12,
        temp_span_c=10.0,
        bed_rms_g=0.20,
        bed_broadband_weight=0.70,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.4,
        bed_max_lag=11,
        bed_long_tail=False,
        bed_anisotropic_grav=False,
        bed_contact_swing=0.28,
        n_posture_rolls=3,
        coincident_roll_bouts=1,
        resp_amp_g=0.012,
        tremor_amp_g=0.008,
        bout_freq_max_hz=11.5,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="06_extreme_calib_thermal",
        duration_min_pair=(14.0, 14.0),
        nom_rate_hz_pair=(90.0, 110.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.006,
        gap_count_per_min=0.6,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.8,
        impulse_amp_range=(2.0, 6.0),
        noise_std_g=0.0054,
        calib_epochs_pair=(200, 260),
        calib_eig_range=(0.858, 1.142),
        calib_bias_max=0.096,
        calib_temp_slope_max=0.0094,
        calib_lowvar_outlier_frac=0.14,
        calib_highvar_outlier_frac=0.14,
        temp_span_c=19.0,
        bed_rms_g=0.20,
        bed_broadband_weight=0.65,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.5,
        bed_max_lag=12,
        bed_long_tail=False,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.28,
        n_posture_rolls=4,
        coincident_roll_bouts=1,
        resp_amp_g=0.014,
        tremor_amp_g=0.008,
        bout_freq_max_hz=11.5,
        bout_amp_scale=0.90,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="07_drifting_narrowband_bed",
        duration_min_pair=(15.0, 15.0),
        nom_rate_hz_pair=(92.0, 108.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.007,
        gap_count_per_min=0.6,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.7,
        impulse_amp_range=(2.0, 6.0),
        noise_std_g=0.0056,
        calib_epochs_pair=(400, 560),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.075,
        calib_temp_slope_max=0.0065,
        calib_lowvar_outlier_frac=0.08,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=10.0,
        bed_rms_g=0.25,
        bed_broadband_weight=0.35,
        bed_n_drifting_lines=4,
        bed_line_drift_hz=2.8,
        bed_max_lag=13,
        bed_long_tail=False,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.32,
        n_posture_rolls=4,
        coincident_roll_bouts=1,
        resp_amp_g=0.012,
        tremor_amp_g=0.009,
        bout_freq_max_hz=12.0,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="08_long_causal_memory_bed",
        duration_min_pair=(15.0, 15.0),
        nom_rate_hz_pair=(90.0, 110.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.006,
        gap_count_per_min=0.6,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.7,
        impulse_amp_range=(2.0, 6.0),
        noise_std_g=0.0054,
        calib_epochs_pair=(420, 580),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.075,
        calib_temp_slope_max=0.0065,
        calib_lowvar_outlier_frac=0.08,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=10.0,
        bed_rms_g=0.24,
        bed_broadband_weight=0.70,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.8,
        bed_max_lag=15,
        bed_long_tail=True,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.30,
        n_posture_rolls=4,
        coincident_roll_bouts=1,
        resp_amp_g=0.012,
        tremor_amp_g=0.008,
        bout_freq_max_hz=11.5,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="09_rapid_posture_rolls",
        duration_min_pair=(15.0, 15.0),
        nom_rate_hz_pair=(90.0, 112.0),
        clock_jitter_frac=0.09,
        clock_drift_frac=0.007,
        gap_count_per_min=0.6,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.7,
        impulse_amp_range=(2.0, 6.5),
        noise_std_g=0.0054,
        calib_epochs_pair=(380, 520),
        calib_eig_range=(0.88, 1.12),
        calib_bias_max=0.080,
        calib_temp_slope_max=0.0070,
        calib_lowvar_outlier_frac=0.09,
        calib_highvar_outlier_frac=0.11,
        temp_span_c=11.0,
        bed_rms_g=0.24,
        bed_broadband_weight=0.65,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.6,
        bed_max_lag=14,
        bed_long_tail=False,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.32,
        n_posture_rolls=7,
        coincident_roll_bouts=3,
        resp_amp_g=0.012,
        tremor_amp_g=0.009,
        bout_freq_max_hz=12.0,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="10_strong_contact_drift",
        duration_min_pair=(18.0, 18.0),
        nom_rate_hz_pair=(88.0, 112.0),
        clock_jitter_frac=0.09,
        clock_drift_frac=0.007,
        gap_count_per_min=0.6,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.8,
        impulse_amp_range=(2.0, 6.5),
        noise_std_g=0.0054,
        calib_epochs_pair=(450, 640),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.080,
        calib_temp_slope_max=0.0070,
        calib_lowvar_outlier_frac=0.09,
        calib_highvar_outlier_frac=0.11,
        temp_span_c=12.0,
        bed_rms_g=0.24,
        bed_broadband_weight=0.65,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.8,
        bed_max_lag=14,
        bed_long_tail=True,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.62,
        n_posture_rolls=5,
        coincident_roll_bouts=2,
        resp_amp_g=0.012,
        tremor_amp_g=0.009,
        bout_freq_max_hz=11.5,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="11_subtle_tremor_and_twitches",
        duration_min_pair=(18.0, 20.0),
        nom_rate_hz_pair=(92.0, 108.0),
        clock_jitter_frac=0.08,
        clock_drift_frac=0.006,
        gap_count_per_min=0.5,
        gap_len_range=(2, 4),
        impulse_rate_per_min=0.7,
        impulse_amp_range=(2.0, 6.0),
        noise_std_g=0.0054,
        calib_epochs_pair=(500, 720),
        calib_eig_range=(0.89, 1.11),
        calib_bias_max=0.075,
        calib_temp_slope_max=0.0065,
        calib_lowvar_outlier_frac=0.08,
        calib_highvar_outlier_frac=0.10,
        temp_span_c=10.0,
        bed_rms_g=0.20,
        bed_broadband_weight=0.60,
        bed_n_drifting_lines=2,
        bed_line_drift_hz=1.6,
        bed_max_lag=12,
        bed_long_tail=False,
        bed_anisotropic_grav=False,
        bed_contact_swing=0.35,
        n_posture_rolls=4,
        coincident_roll_bouts=1,
        resp_amp_g=0.022,
        tremor_amp_g=0.013,
        bout_freq_max_hz=11.0,
        bout_amp_scale=0.62,
        include_close_twitches=True,
    ),
    RegimeSpec(
        name="12_long_horizon_combined_stress",
        duration_min_pair=(30.0, 45.0),
        nom_rate_hz_pair=(84.0, 116.0),
        clock_jitter_frac=0.11,
        clock_drift_frac=0.010,
        gap_count_per_min=1.0,
        gap_len_range=(2, 5),
        impulse_rate_per_min=1.8,
        impulse_amp_range=(2.0, 7.2),
        noise_std_g=0.0054,
        calib_epochs_pair=(620, 800),
        calib_eig_range=(0.865, 1.135),
        calib_bias_max=0.090,
        calib_temp_slope_max=0.0085,
        calib_lowvar_outlier_frac=0.12,
        calib_highvar_outlier_frac=0.12,
        temp_span_c=16.0,
        bed_rms_g=0.23,
        bed_broadband_weight=0.55,
        bed_n_drifting_lines=3,
        bed_line_drift_hz=2.2,
        bed_max_lag=15,
        bed_long_tail=True,
        bed_anisotropic_grav=True,
        bed_contact_swing=0.56,
        n_posture_rolls=8,
        coincident_roll_bouts=3,
        resp_amp_g=0.015,
        tremor_amp_g=0.010,
        bout_freq_max_hz=12.5,
        bout_amp_scale=0.85,
        include_close_twitches=True,
    ),
)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    m = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(m)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    kx, ky, kz = a
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _generate_sensor_params(rng: np.random.Generator, spec: RegimeSpec):
    q = _random_so3(rng)
    lo, hi = spec.calib_eig_range
    # Ensure distinct eigenvalues spanning the range so cross-axis terms are meaningful
    eigs = np.array([
        rng.uniform(lo, lo + 0.35 * (hi - lo)),
        rng.uniform(0.96, 1.04),
        rng.uniform(hi - 0.35 * (hi - lo), hi),
    ], dtype=np.float64)
    rng.shuffle(eigs)
    A = q @ np.diag(eigs) @ q.T
    A = 0.5 * (A + A.T)
    b = rng.uniform(-spec.calib_bias_max, spec.calib_bias_max, size=3)
    k = rng.uniform(-spec.calib_temp_slope_max, spec.calib_temp_slope_max, size=3)
    return A, b, k


def _generate_epochs(
    rng: np.random.Generator,
    A: np.ndarray,
    b: np.ndarray,
    k: np.ndarray,
    M: int,
    lowvar_frac: float,
    highvar_frac: float,
) -> np.ndarray:
    n_lowvar = max(1, int(round(M * lowvar_frac)))
    n_highvar = max(1, int(round(M * highvar_frac)))
    n_clean = M - n_lowvar - n_highvar

    # Broad pose coverage via Fibonacci sphere + random rotation & jitter
    idx = np.arange(n_clean, dtype=np.float64)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    z_fib = 1.0 - 2.0 * (idx + 0.5) / n_clean
    r_fib = np.sqrt(np.maximum(0.0, 1.0 - z_fib * z_fib))
    theta = phi * idx
    poses = np.column_stack((r_fib * np.cos(theta), r_fib * np.sin(theta), z_fib))
    poses = poses @ _random_so3(rng).T
    poses += rng.normal(0.0, 0.06, size=poses.shape)
    poses /= np.linalg.norm(poses, axis=1, keepdims=True)

    # Broad temperature coverage in [20, 40] C uncorrelated with pose
    temps_clean = rng.uniform(20.0, 40.0, size=n_clean)
    # Stratified edge coverage so 20..40 C is well spanned even for M=200
    n_edge = min(20, n_clean // 8)
    temps_clean[:n_edge] = rng.uniform(20.0, 22.5, size=n_edge)
    temps_clean[n_edge:2 * n_edge] = rng.uniform(37.5, 40.0, size=n_edge)
    rng.shuffle(temps_clean)

    raw_clean = poses @ A.T + b[None, :] + (temps_clean[:, None] - 30.0) * k[None, :]
    raw_clean += rng.normal(0.0, 0.00045, size=raw_clean.shape)
    std_clean = rng.uniform(0.0022, 0.0098, size=(n_clean, 3))
    clean_rows = np.column_stack((raw_clean, std_clean, temps_clean))

    # Low-variance contamination: std < 0.015 g, but norm of true x deviates from 1.0
    lv_dirs = rng.normal(size=(n_lowvar, 3))
    lv_dirs /= np.linalg.norm(lv_dirs, axis=1, keepdims=True)
    lv_norms = np.where(
        rng.random(n_lowvar) < 0.7,
        rng.uniform(0.74, 0.92, size=n_lowvar),   # e.g. slow uniform rotation over 10s
        rng.uniform(1.08, 1.24, size=n_lowvar),   # e.g. steady linear acceleration/bias
    )
    lv_x = lv_dirs * lv_norms[:, None]
    temps_lv = rng.uniform(20.0, 40.0, size=n_lowvar)
    raw_lv = lv_x @ A.T + b[None, :] + (temps_lv[:, None] - 30.0) * k[None, :]
    raw_lv += rng.normal(0.0, 0.0010, size=raw_lv.shape)
    std_lv = rng.uniform(0.0035, 0.0135, size=(n_lowvar, 3))
    lv_rows = np.column_stack((raw_lv, std_lv, temps_lv))

    # High-variance movement contamination
    hv_dirs = rng.normal(size=(n_highvar, 3))
    hv_dirs /= np.linalg.norm(hv_dirs, axis=1, keepdims=True)
    hv_norms = rng.uniform(0.60, 1.40, size=n_highvar)
    hv_x = hv_dirs * hv_norms[:, None]
    temps_hv = rng.uniform(20.0, 40.0, size=n_highvar)
    raw_hv = hv_x @ A.T + b[None, :] + (temps_hv[:, None] - 30.0) * k[None, :]
    raw_hv += rng.normal(0.0, 0.008, size=raw_hv.shape)
    std_hv = rng.uniform(0.022, 0.32, size=(n_highvar, 3))
    hv_rows = np.column_stack((raw_hv, std_hv, temps_hv))

    epochs = np.vstack((clean_rows, lv_rows, hv_rows))
    perm = rng.permutation(M)
    return np.ascontiguousarray(epochs[perm], dtype=np.float64)


def _generate_gravity_trajectory(
    rng: np.random.Generator, P: int, n_rolls: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Generate smooth unit gravity trajectory u(t) with C^3 SO(3) postural rolls."""
    R_cur = _random_so3(rng)
    g_lab = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = np.empty((P, 3), dtype=np.float64)

    # Space roll centers well inside [500, P - 500]
    margin = max(600, P // 20)
    if n_rolls <= 0:
        u[:] = R_cur.T @ g_lab
        return u, []

    centers = np.linspace(margin, P - margin, n_rolls + 2)[1:-1]
    centers = centers + rng.uniform(-0.18, 0.18, size=n_rolls) * ((P - 2 * margin) / (n_rolls + 1))
    centers = np.sort(np.clip(centers, margin, P - margin)).astype(int)

    roll_windows: list[tuple[int, int]] = []
    roll_specs = []
    for c in centers:
        dur = int(rng.integers(180, 420))  # 1.8 s to 4.2 s smooth roll
        s0 = max(350, c - dur // 2)
        s1 = min(P - 350, s0 + dur)
        # Predominantly forearm roll (y-axis) mixed with arbitrary tilt
        axis = np.array([rng.normal(0.0, 0.45), rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.3), rng.normal(0.0, 0.45)])
        axis /= np.linalg.norm(axis)
        angle = float(rng.uniform(np.deg2rad(55.0), np.deg2rad(165.0)) * rng.choice([-1.0, 1.0]))
        roll_specs.append((s0, s1, axis, angle))
        roll_windows.append((s0, s1))

    # Avoid overlapping roll windows
    filtered_rolls = []
    last_end = 0
    for s0, s1, axis, angle in roll_specs:
        if s0 > last_end + 150:
            filtered_rolls.append((s0, s1, axis, angle))
            last_end = s1
    roll_windows = [(s0, s1) for s0, s1, _, _ in filtered_rolls]

    idx = 0
    for s0, s1, axis, angle in filtered_rolls:
        if s0 > idx:
            u[idx:s0] = R_cur.T @ g_lab
        n_step = s1 - s0
        tau = np.linspace(0.0, 1.0, n_step, dtype=np.float64)
        # Minimum-jerk C^3 profile
        p = tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)
        # Vectorized Rodrigues rotation of g_cur = R_cur.T @ g_lab around axis
        g_start = R_cur.T @ g_lab
        angles = angle * p
        ca = np.cos(angles)[:, None]
        sa = np.sin(angles)[:, None]
        ax = axis[None, :]
        dot = float(np.dot(axis, g_start))
        cross = np.cross(axis, g_start)[None, :]
        # Rotating device by R(t) = R_cur @ exp(angle*p [axis]_x) rotates g_dev by exp(-angle*p [axis]_x)
        u[s0:s1] = g_start[None, :] * ca - cross * sa + ax * (dot * (1.0 - ca))
        u[s0:s1] /= np.linalg.norm(u[s0:s1], axis=1, keepdims=True)
        R_cur = R_cur @ _rodrigues(axis, angle)
        idx = s1

    if idx < P:
        u[idx:P] = R_cur.T @ g_lab

    return u, roll_windows


def _make_burst_waveform(
    rng: np.random.Generator,
    length: int,
    f_max: float,
    amp_scale: float,
    is_twitch: bool = False,
) -> np.ndarray:
    """Create a realistic 3D band-limited physiological movement burst on 100 Hz grid."""
    t = np.arange(length, dtype=np.float64) / 100.0
    # Smooth C^2 gradual onset/offset envelope (natural sleep movement flanks)
    taper_len = min(length // 2 - 2, 35 if is_twitch else 75)
    env = np.ones(length, dtype=np.float64)
    if taper_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_len) / (taper_len - 1)))
        env[:taper_len] = ramp**1.5
        env[-taper_len:] = (ramp[::-1])**1.5

    # Sum of smooth multi-frequency modulated components inside [1.6, f_max] Hz
    n_comp = 4 if is_twitch else 6
    sig = np.zeros((length, 3), dtype=np.float64)
    freqs = rng.uniform(1.8, f_max, size=n_comp)
    freqs.sort()
    for ci, f0 in enumerate(freqs):
        # Mild frequency chirp
        df = rng.uniform(-0.8, 0.8)
        phase = 2.0 * np.pi * (f0 * t + 0.5 * df * (t**2) / max(t[-1], 0.2)) + rng.uniform(0, 2 * np.pi)
        # Smooth sub-envelope per component
        sub_center = rng.uniform(0.25, 0.75) * max(t[-1], 0.2)
        sub_width = rng.uniform(0.22, 0.65) * max(t[-1], 0.2)
        sub_env = np.exp(-0.5 * ((t - sub_center) / max(sub_width, 0.08)) ** 2)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        # Weight lower/mid frequencies more strongly, keep realistic tail to f_max
        w = (1.0 / (1.0 + 0.14 * ci)) * rng.uniform(0.4, 1.0)
        sig += (w * sub_env * np.sin(phase))[:, None] * direction[None, :]

    sig *= env[:, None]
    # Normalize peak magnitude cleanly above 0.1 g threshold
    peak = float(np.max(np.linalg.norm(sig, axis=1)))
    if peak > 1e-8:
        target_peak = (rng.uniform(0.28, 0.65) if is_twitch else rng.uniform(0.40, 1.45)) * amp_scale
        target_peak = max(target_peak, 0.24)
        sig *= target_peak / peak
    return sig


def _generate_wrist_signal(
    rng: np.random.Generator, P: int, spec: RegimeSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean physical wrist specific force X (P, 3) and unit gravity u (P, 3)."""
    t = np.arange(P, dtype=np.float64) / 100.0
    u, roll_windows = _generate_gravity_trajectory(rng, P, spec.n_posture_rolls)

    # 1. Respiration (0.20 - 0.34 Hz, below 0.8 Hz bandpass)
    f_resp = rng.uniform(0.21, 0.33)
    resp_phase = 2.0 * np.pi * f_resp * t + 0.5 * np.sin(2.0 * np.pi * 0.004 * t + rng.uniform(0, 6.28))
    resp_dir = rng.normal(size=3)
    resp_dir /= np.linalg.norm(resp_dir)
    x_resp = (spec.resp_amp_g * np.sin(resp_phase))[:, None] * resp_dir[None, :]

    # 2. Fine physiological tremor (4.5 - 10.5 Hz, low amplitude inside bandpass)
    f_tr1 = rng.uniform(4.5, 7.5)
    f_tr2 = rng.uniform(7.8, 10.8)
    tr_mod1 = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.005, 0.02) * t + rng.uniform(0, 6.28))
    tr_mod2 = 0.55 + 0.45 * np.cos(2.0 * np.pi * rng.uniform(0.006, 0.022) * t + rng.uniform(0, 6.28))
    d1 = rng.normal(size=3); d1 /= np.linalg.norm(d1)
    d2 = rng.normal(size=3); d2 /= np.linalg.norm(d2)
    x_trem = (
        (0.65 * spec.tremor_amp_g * tr_mod1 * np.sin(2.0 * np.pi * f_tr1 * t + rng.uniform(0, 6.28)))[:, None] * d1[None, :]
        + (0.45 * spec.tremor_amp_g * tr_mod2 * np.sin(2.0 * np.pi * f_tr2 * t + rng.uniform(0, 6.28)))[:, None] * d2[None, :]
    )

    # 3. Voluntary movement bursts & brief twitch pairs
    x_move = np.zeros((P, 3), dtype=np.float64)
    occupied = np.zeros(P, dtype=bool)
    occupied[:450] = True
    occupied[-450:] = True

    def try_place(start: int, length: int, min_gap: int = 260) -> bool:
        if start < 450 or start + length > P - 450:
            return False
        lo = max(0, start - min_gap)
        hi = min(P, start + length + min_gap)
        if np.any(occupied[lo:hi]):
            return False
        occupied[start:start + length] = True
        return True

    # Place bursts coinciding with postural rolls
    if roll_windows and spec.coincident_roll_bouts > 0:
        chosen = rng.choice(len(roll_windows), size=min(len(roll_windows), spec.coincident_roll_bouts), replace=False)
        for ci in chosen:
            rs0, rs1 = roll_windows[int(ci)]
            length = int(rng.integers(180, 480))
            start = int(np.clip((rs0 + rs1) // 2 - length // 2, 460, P - 460 - length))
            if try_place(start, length, min_gap=200):
                x_move[start:start + length] += _make_burst_waveform(
                    rng, length, spec.bout_freq_max_hz, spec.bout_amp_scale, is_twitch=False
                )

    # Place closely-spaced twitch pairs (1.25 - 1.50 s apart, strictly > 1.0 s merge gap)
    if spec.include_close_twitches:
        n_pairs = max(2, int(round(P / 35000.0)))
        for _ in range(n_pairs * 8):
            if n_pairs <= 0:
                break
            l1 = int(rng.integers(75, 130))
            l2 = int(rng.integers(75, 130))
            gap = int(rng.integers(132, 165))  # > 100 ticks between hits even with edge flanks
            total = l1 + gap + l2
            start = int(rng.integers(500, P - 500 - total))
            if try_place(start, total, min_gap=250):
                x_move[start:start + l1] += _make_burst_waveform(
                    rng, l1, min(spec.bout_freq_max_hz, 12.5), spec.bout_amp_scale, is_twitch=True
                )
                x_move[start + l1 + gap:start + total] += _make_burst_waveform(
                    rng, l2, min(spec.bout_freq_max_hz, 12.5), spec.bout_amp_scale, is_twitch=True
                )
                n_pairs -= 1

    # Place regular nocturnal movement bouts (~0.8 to 1.2 bouts per minute)
    target_bouts = max(7, int(round((P / 6000.0) * 0.9)))
    placed = 0
    for _ in range(target_bouts * 12):
        if placed >= target_bouts:
            break
        length = int(rng.integers(120, 750))
        start = int(rng.integers(500, P - 500 - length))
        if try_place(start, length, min_gap=260):
            x_move[start:start + length] += _make_burst_waveform(
                rng, length, spec.bout_freq_max_hz, spec.bout_amp_scale, is_twitch=False
            )
            placed += 1

    X = u + x_resp + x_trem + x_move
    # Safety cap so physical specific force norm stays comfortably below 3.5 g
    norms = np.linalg.norm(X, axis=1)
    max_n = float(np.max(norms))
    if max_n > 3.3:
        excess = np.maximum(1.0, norms / 3.3)
        X = u + (X - u) / excess[:, None]
    return np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(u, dtype=np.float64)


def _generate_bed_and_transmission(
    rng_bed: np.random.Generator,
    u: np.ndarray,
    spec: RegimeSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent scalar bed excitation and causal transmitted acceleration V."""
    P = len(u)
    t = np.arange(P, dtype=np.float64) / 100.0

    # 1. Broadband colored bed excitation strictly inside the 0.8-20 Hz movement band
    raw_noise = rng_bed.normal(size=P)
    sos_bb = butter(4, [0.85 / 50.0, 19.5 / 50.0], btype="bandpass", output="sos")
    bb = sosfiltfilt(sos_bb, raw_noise)
    bb /= max(float(np.std(bb)), 1e-8)

    # Smooth non-stationary envelope for broadband bed rumble
    env = np.full(P, 0.55, dtype=np.float64)
    n_episodes = max(4, int(round(P / 9000.0)))
    for _ in range(n_episodes):
        c = rng_bed.uniform(0.05 * t[-1], 0.95 * t[-1])
        w = rng_bed.uniform(12.0, 45.0)
        amp = rng_bed.uniform(0.5, 1.35)
        env += amp * np.exp(-0.5 * ((t - c) / w) ** 2)
    bb = bb * env
    bb /= max(float(np.std(bb)), 1e-8)

    # 2. Drifting narrow spectral lines inside the movement band (1.8 - 17.5 Hz)
    narrow = np.zeros(P, dtype=np.float64)
    if spec.bed_n_drifting_lines > 0:
        base_freqs = np.linspace(2.4, 15.5, spec.bed_n_drifting_lines)
        for bf in base_freqs:
            f0 = float(np.clip(bf + rng_bed.uniform(-0.8, 0.8), 1.8, 16.5))
            # Smooth wandering frequency trajectory
            f_mod_rate = rng_bed.uniform(0.0015, 0.0065)
            f_inst = f0 + 0.5 * spec.bed_line_drift_hz * np.sin(
                2.0 * np.pi * f_mod_rate * t + rng_bed.uniform(0, 2 * np.pi)
            ) + 0.25 * spec.bed_line_drift_hz * np.cos(
                2.0 * np.pi * 1.73 * f_mod_rate * t + rng_bed.uniform(0, 2 * np.pi)
            )
            f_inst = np.clip(f_inst, 1.2, 18.5)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / 100.0 + rng_bed.uniform(0, 2 * np.pi)
            amp_mod = 0.65 + 0.35 * np.sin(
                2.0 * np.pi * rng_bed.uniform(0.002, 0.009) * t + rng_bed.uniform(0, 2 * np.pi)
            )
            narrow += amp_mod * np.sin(phase)
        narrow /= max(float(np.std(narrow)), 1e-8)

    w_bb = spec.bed_broadband_weight
    w_nb = np.sqrt(max(0.0, 1.0 - w_bb * w_bb))
    bed = w_bb * bb + w_nb * narrow
    bed *= spec.bed_rms_g / max(float(np.std(bed)), 1e-8)
    # Ensure nonzero sample at t=0 to test zero-prehistory handling
    if abs(bed[0]) < 0.05 * spec.bed_rms_g:
        bed[0] = rng_bed.choice([-1.0, 1.0]) * 0.6 * spec.bed_rms_g

    # 3. Causal FIR kernels (lags 0..L with L <= 15, i.e., <= 150 ms)
    L = min(15, spec.bed_max_lag)
    lags = np.arange(L + 1, dtype=np.float64)
    if spec.bed_long_tail:
        # Resonant underdamped mattress mode with significant energy out to lag 12-15
        decay = np.exp(-lags / 8.5)
        h_fixed = np.zeros((L + 1, 3), dtype=np.float64)
        for a in range(3):
            f_res = rng_bed.uniform(0.11, 0.24)
            ph = rng_bed.uniform(0, 2 * np.pi)
            h_fixed[:, a] = decay * (np.cos(2.0 * np.pi * f_res * lags + ph) + 0.35 * rng_bed.normal(size=L + 1))
        # Ensure tail lags 10..L have genuine energy
        h_fixed[max(10, L - 5):] *= 1.45
    else:
        decay = np.exp(-lags / 4.2)
        h_fixed = decay[:, None] * rng_bed.normal(0.0, 0.6, size=(L + 1, 3))
        h_fixed[0] += rng_bed.normal(0.0, 0.4, size=3)

    G_grav = np.zeros((L + 1, 3, 3), dtype=np.float64)
    if spec.bed_anisotropic_grav:
        # General linear map in unit gravity direction u(t)
        for l in range(L + 1):
            w_l = decay[l] * (1.35 if (spec.bed_long_tail and l >= 10) else 1.0)
            # Combine isotropic vertical transmission + anisotropic strap compliance
            g_iso = rng_bed.normal(0.0, 0.65)
            g_aniso = rng_bed.normal(0.0, 0.35, size=(3, 3))
            G_grav[l] = w_l * (g_iso * np.eye(3) + g_aniso)
    else:
        # Gravity-aligned scalar impulse response * I_3 (still linear in u(t))
        for l in range(L + 1):
            w_l = decay[l]
            G_grav[l] = (w_l * rng_bed.normal(0.0, 0.85)) * np.eye(3)

    # Normalize combined response so transmitted RMS is physically substantial (~80-150 mg)
    # Compute unscaled causal response with zero prehistory
    v_fixed = np.column_stack([np.convolve(bed, h_fixed[:, a], mode="full")[:P] for a in range(3)])
    v_grav = np.zeros((P, 3), dtype=np.float64)
    for a in range(3):
        for c in range(3):
            if np.any(G_grav[:, a, c] != 0.0):
                conv_ac = np.convolve(bed, G_grav[:, a, c], mode="full")[:P]
                v_grav[:, a] += conv_ac * u[:, c]

    v_raw = v_fixed + v_grav
    cur_rms = float(np.sqrt(np.mean(np.sum(v_raw**2, axis=1))))
    target_v_rms = rng_bed.uniform(0.085, 0.145) * (spec.bed_rms_g / 0.20)
    scale = target_v_rms / max(cur_rms, 1e-8)

    # 4. Smoothly varying scalar contact strength s(t)
    # Slow smooth oscillations (periods 200 - 520 s) ensuring smooth variation
    s_t = np.ones(P, dtype=np.float64)
    f_c1 = rng_bed.uniform(1.0 / 520.0, 1.0 / 260.0)
    f_c2 = rng_bed.uniform(1.0 / 300.0, 1.0 / 160.0)
    wave = (
        0.65 * np.sin(2.0 * np.pi * f_c1 * t + rng_bed.uniform(0, 2 * np.pi))
        + 0.35 * np.cos(2.0 * np.pi * f_c2 * t + rng_bed.uniform(0, 2 * np.pi))
    )
    wave /= max(float(np.max(np.abs(wave))), 1e-8)
    s_t = 1.0 + spec.bed_contact_swing * wave
    s_t = np.clip(s_t, 0.32, 1.75)

    V = (scale * s_t)[:, None] * v_raw
    return np.ascontiguousarray(bed, dtype=np.float64), np.ascontiguousarray(V, dtype=np.float64)


def _generate_irregular_timestamps(
    rng: np.random.Generator, P: int, nom_rate_hz: float, spec: RegimeSpec
) -> np.ndarray:
    """Generate strictly increasing off-grid timestamps in [0, (P-1)/100] with jitter & gaps."""
    t_end = (P - 1) / 100.0
    n_approx = int(round(t_end * nom_rate_hz))
    dt_nom = 1.0 / nom_rate_hz

    # Smooth clock rate drift
    idx = np.arange(n_approx, dtype=np.float64)
    frac = idx / max(n_approx - 1, 1)
    drift = 1.0 + spec.clock_drift_frac * (
        0.7 * np.sin(2.0 * np.pi * rng.uniform(0.4, 1.4) * frac + rng.uniform(0, 6.28))
        + 0.3 * np.cos(2.0 * np.pi * rng.uniform(1.5, 3.0) * frac + rng.uniform(0, 6.28))
    )
    jitter = rng.normal(0.0, spec.clock_jitter_frac, size=n_approx)
    jitter = np.clip(jitter, -0.42, 0.55)
    dts = dt_nom * drift * (1.0 + jitter)
    dts = np.maximum(dts, 0.45 * dt_nom)

    t_raw = np.concatenate(([0.0], np.cumsum(dts)))
    # Rescale linearly to exact endpoints 0 and (P-1)/100
    t_raw *= t_end / t_raw[-1]
    t_raw[0] = 0.0
    t_raw[-1] = t_end

    # Drop multi-sample packet gaps cleanly away from endpoints
    n_full = len(t_raw)
    n_gaps = max(1, int(round((t_end / 60.0) * spec.gap_count_per_min)))
    keep = np.ones(n_full, dtype=bool)
    min_sep = max(180, int(1.8 * nom_rate_hz))
    used_centers: list[int] = []
    for _ in range(n_gaps * 10):
        if len(used_centers) >= n_gaps:
            break
        g_len = int(rng.integers(spec.gap_len_range[0], spec.gap_len_range[1] + 1))
        c = int(rng.integers(min_sep, n_full - min_sep - g_len))
        if all(abs(c - u0) >= min_sep for u0 in used_centers):
            keep[c:c + g_len] = False
            used_centers.append(c)

    time = np.ascontiguousarray(t_raw[keep], dtype=np.float64)
    assert time[0] == 0.0 and time[-1] == t_end
    assert np.all(np.diff(time) > 0.0)
    return time


def generate_case(regime_idx: int, rep_idx: int) -> dict:
    """Generate one independent hidden phantom recording for (regime_idx, rep_idx)."""
    spec = REGIME_SPECS[regime_idx]
    # Deterministic independent seeds for wrist, bed, sensor/sampling
    base_seed = 202619700 + regime_idx * 1009 + rep_idx * 313
    rng_sensor = np.random.default_rng(base_seed + 11)
    rng_wrist = np.random.default_rng(base_seed + 23)
    rng_bed = np.random.default_rng(base_seed + 37)
    rng_sample = np.random.default_rng(base_seed + 53)

    dur_min = spec.duration_min_pair[rep_idx]
    P = int(round(dur_min * 60.0 * 100.0)) + 1  # inclusive of both endpoints 0 and (P-1)/100
    t_grid = np.arange(P, dtype=np.float64) / 100.0

    # 1. Sensor model & field calibration epochs
    A, b, k = _generate_sensor_params(rng_sensor, spec)
    M = spec.calib_epochs_pair[rep_idx]
    epochs = _generate_epochs(
        rng_sensor, A, b, k, M,
        spec.calib_lowvar_outlier_frac,
        spec.calib_highvar_outlier_frac,
    )

    # 2. Clean wrist signal X and unit gravity u
    X, u = _generate_wrist_signal(rng_wrist, P, spec)

    # 3. Independent bed excitation and causal transmitted bed acceleration V
    bed, V = _generate_bed_and_transmission(rng_bed, u, spec)

    # 4. Off-grid continuous sampling via not-a-knot cubic spline of X + V
    nom_rate = spec.nom_rate_hz_pair[rep_idx]
    time = _generate_irregular_timestamps(rng_sample, P, nom_rate, spec)
    cs = CubicSpline(t_grid, X + V, axis=0, bc_type="not-a-knot")
    Z_obs = cs(time)

    # 5. Smooth temperature profile in [20, 40] C over the sleep recording
    t_center = rng_sample.uniform(20.5 + 0.5 * spec.temp_span_c, 39.5 - 0.5 * spec.temp_span_c)
    direction = 1.0 if rep_idx == 0 else -1.0
    frac = time / time[-1]
    temp = t_center + direction * (0.5 * spec.temp_span_c) * (2.0 * frac - 1.0)
    temp += 0.6 * np.sin(2.0 * np.pi * 1.5 * frac + rng_sample.uniform(0, 6.28))
    temp = np.clip(temp, 20.0, 40.0).astype(np.float64)

    # 6. Ideal device response + sensor noise + isolated single-axis impulses + ADC quantization
    raw = Z_obs @ A.T + b[None, :] + (temp[:, None] - 30.0) * k[None, :]
    raw += rng_sample.normal(0.0, spec.noise_std_g, size=raw.shape)

    # Isolated impulsive faults on individual axes (never at endpoints, separated by >= 30 samples)
    N = len(time)
    n_imp = max(1, int(round((time[-1] / 60.0) * spec.impulse_rate_per_min)))
    imp_indices: list[int] = []
    for _ in range(n_imp * 12):
        if len(imp_indices) >= n_imp:
            break
        idx = int(rng_sample.integers(35, N - 35))
        if all(abs(idx - prev) >= 35 for prev in imp_indices):
            imp_indices.append(idx)
            axis = int(rng_sample.integers(0, 3))
            sign = float(rng_sample.choice([-1.0, 1.0]))
            amp = float(rng_sample.uniform(spec.impulse_amp_range[0], spec.impulse_amp_range[1]))
            raw[idx, axis] += sign * amp

    xyz = np.clip(np.round(raw * 4096.0) / 4096.0, -8.0, 8.0)

    return {
        "case_id": f"{spec.name}_r{rep_idx + 1}",
        "regime": spec.name,
        "rep": rep_idx + 1,
        "epochs": epochs,
        "time": time,
        "xyz": np.ascontiguousarray(xyz, dtype=np.float64),
        "temp": np.ascontiguousarray(temp, dtype=np.float64),
        "bed": bed,
        "X": X,
        "A": A,
        "b": b,
        "k": k,
    }
