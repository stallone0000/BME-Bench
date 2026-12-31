"""Independent 12-regime cardiac cine k-space phantom generator."""

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import label as cc_label
from scipy.special import erf
import torch

from operators import fft2c_mri

BATCH_SHAPE = (40, 2, 8, 32, 32)
STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
CORE_COLS = (15, 16, 17)
OUTER_COLS = np.array([w for w in range(32) if w not in CORE_COLS], dtype=np.int64)


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    family: str
    k_lines: int
    r_ed_range: tuple[float, float]
    wall_ed_range: tuple[float, float]
    taper_range: tuple[float, float]
    contraction_range: tuple[float, float]
    ecc2_range: tuple[float, float]
    ecc3_range: tuple[float, float]
    wall_harm_range: tuple[float, float]
    twist_range: tuple[float, float]
    motion_amp_range: tuple[float, float]
    h2_wave_range: tuple[float, float]
    center_offset_max: float
    slice_shift_max: float
    pv_sigma_range: tuple[float, float]
    contrast_range: tuple[float, float]
    gain_range: tuple[float, float]
    bias_lin_max: float
    bias_quad_max: float
    phase_grad_max: float
    phase_curv_max: float
    phase_drift_max: float
    noise_rel: float
    fault_prob: float
    fault_phi_range: tuple[float, float]
    fault_slope_max: float
    vd_scale: float
    vd_power: float


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_baseline_cine",
        family="nominal_cine",
        k_lines=6,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.84, 0.92),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.05, 0.10),
        ecc3_range=(0.015, 0.045),
        wall_harm_range=(0.05, 0.11),
        twist_range=(0.12, 0.22),
        motion_amp_range=(0.40, 0.78),
        h2_wave_range=(0.09, 0.19),
        center_offset_max=1.8,
        slice_shift_max=0.45,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.38, 0.48),
        gain_range=(0.91, 1.09),
        bias_lin_max=0.17,
        bias_quad_max=0.10,
        phase_grad_max=0.52,
        phase_curv_max=0.30,
        phase_drift_max=0.18,
        noise_rel=0.012,
        fault_prob=0.05,
        fault_phi_range=(0.40, 0.95),
        fault_slope_max=0.18,
        vd_scale=4.2,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R02_high_accel_4line",
        family="extreme_undersampling",
        k_lines=4,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.84, 0.92),
        contraction_range=(0.20, 0.29),
        ecc2_range=(0.05, 0.105),
        ecc3_range=(0.015, 0.045),
        wall_harm_range=(0.05, 0.11),
        twist_range=(0.12, 0.22),
        motion_amp_range=(0.40, 0.82),
        h2_wave_range=(0.09, 0.19),
        center_offset_max=1.8,
        slice_shift_max=0.48,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.19,
        bias_quad_max=0.11,
        phase_grad_max=0.56,
        phase_curv_max=0.32,
        phase_drift_max=0.20,
        noise_rel=0.013,
        fault_prob=0.07,
        fault_phi_range=(0.45, 1.05),
        fault_slope_max=0.20,
        vd_scale=3.6,
        vd_power=2.0,
    ),
    RegimeSpec(
        name="R03_severe_bias_contrast",
        family="bias_contrast_shift",
        k_lines=6,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.4),
        taper_range=(0.83, 0.92),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.05, 0.105),
        ecc3_range=(0.015, 0.045),
        wall_harm_range=(0.05, 0.11),
        twist_range=(0.12, 0.22),
        motion_amp_range=(0.40, 0.80),
        h2_wave_range=(0.09, 0.20),
        center_offset_max=1.8,
        slice_shift_max=0.48,
        pv_sigma_range=(0.33, 0.41),
        contrast_range=(0.34, 0.52),
        gain_range=(0.86, 1.14),
        bias_lin_max=0.28,
        bias_quad_max=0.16,
        phase_grad_max=0.56,
        phase_curv_max=0.33,
        phase_drift_max=0.20,
        noise_rel=0.013,
        fault_prob=0.07,
        fault_phi_range=(0.45, 1.05),
        fault_slope_max=0.20,
        vd_scale=4.2,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R04_strong_phase_drift",
        family="complex_phase_drift",
        k_lines=6,
        r_ed_range=(5.1, 6.7),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.83, 0.92),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.05, 0.105),
        ecc3_range=(0.015, 0.045),
        wall_harm_range=(0.05, 0.11),
        twist_range=(0.13, 0.24),
        motion_amp_range=(0.42, 0.85),
        h2_wave_range=(0.09, 0.20),
        center_offset_max=1.8,
        slice_shift_max=0.48,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.20,
        bias_quad_max=0.12,
        phase_grad_max=1.05,
        phase_curv_max=0.65,
        phase_drift_max=0.42,
        noise_rel=0.013,
        fault_prob=0.07,
        fault_phi_range=(0.45, 1.15),
        fault_slope_max=0.22,
        vd_scale=4.3,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R05_line_phase_faults",
        family="peripheral_line_faults",
        k_lines=8,
        r_ed_range=(5.1, 6.7),
        wall_ed_range=(2.5, 3.4),
        taper_range=(0.83, 0.92),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.05, 0.11),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.06, 0.12),
        twist_range=(0.13, 0.24),
        motion_amp_range=(0.42, 0.85),
        h2_wave_range=(0.09, 0.20),
        center_offset_max=1.8,
        slice_shift_max=0.48,
        pv_sigma_range=(0.33, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.20,
        bias_quad_max=0.12,
        phase_grad_max=0.65,
        phase_curv_max=0.40,
        phase_drift_max=0.24,
        noise_rel=0.014,
        fault_prob=0.24,
        fault_phi_range=(0.60, 1.70),
        fault_slope_max=0.38,
        vd_scale=4.8,
        vd_power=1.8,
    ),
    RegimeSpec(
        name="R06_hypertrophic_thick_wall",
        family="pathology_morphology",
        k_lines=6,
        r_ed_range=(4.9, 6.0),
        wall_ed_range=(3.1, 4.1),
        taper_range=(0.83, 0.91),
        contraction_range=(0.22, 0.32),
        ecc2_range=(0.05, 0.105),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.08, 0.15),
        twist_range=(0.15, 0.28),
        motion_amp_range=(0.42, 0.85),
        h2_wave_range=(0.10, 0.22),
        center_offset_max=1.7,
        slice_shift_max=0.48,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.36, 0.50),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.21,
        bias_quad_max=0.12,
        phase_grad_max=0.60,
        phase_curv_max=0.38,
        phase_drift_max=0.22,
        noise_rel=0.014,
        fault_prob=0.09,
        fault_phi_range=(0.45, 1.20),
        fault_slope_max=0.22,
        vd_scale=4.2,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R07_dilated_thin_wall",
        family="pathology_morphology",
        k_lines=7,
        r_ed_range=(6.1, 7.4),
        wall_ed_range=(2.1, 2.7),
        taper_range=(0.84, 0.92),
        contraction_range=(0.14, 0.24),
        ecc2_range=(0.06, 0.12),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.06, 0.12),
        twist_range=(0.10, 0.20),
        motion_amp_range=(0.42, 0.82),
        h2_wave_range=(0.08, 0.20),
        center_offset_max=1.6,
        slice_shift_max=0.45,
        pv_sigma_range=(0.33, 0.40),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.21,
        bias_quad_max=0.12,
        phase_grad_max=0.60,
        phase_curv_max=0.38,
        phase_drift_max=0.22,
        noise_rel=0.014,
        fault_prob=0.10,
        fault_phi_range=(0.45, 1.25),
        fault_slope_max=0.22,
        vd_scale=4.5,
        vd_power=1.85,
    ),
    RegimeSpec(
        name="R08_strong_twist_motion",
        family="kinematic_motion_stress",
        k_lines=6,
        r_ed_range=(5.1, 6.6),
        wall_ed_range=(2.5, 3.4),
        taper_range=(0.83, 0.91),
        contraction_range=(0.22, 0.32),
        ecc2_range=(0.07, 0.13),
        ecc3_range=(0.025, 0.055),
        wall_harm_range=(0.07, 0.14),
        twist_range=(0.22, 0.36),
        motion_amp_range=(0.75, 1.25),
        h2_wave_range=(0.14, 0.25),
        center_offset_max=1.6,
        slice_shift_max=0.55,
        pv_sigma_range=(0.33, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.21,
        bias_quad_max=0.12,
        phase_grad_max=0.65,
        phase_curv_max=0.40,
        phase_drift_max=0.25,
        noise_rel=0.014,
        fault_prob=0.09,
        fault_phi_range=(0.45, 1.25),
        fault_slope_max=0.24,
        vd_scale=4.3,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R09_noncircular_taper",
        family="geometry_taper_stress",
        k_lines=5,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.80, 0.88),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.08, 0.135),
        ecc3_range=(0.025, 0.06),
        wall_harm_range=(0.08, 0.14),
        twist_range=(0.15, 0.26),
        motion_amp_range=(0.45, 0.90),
        h2_wave_range=(0.10, 0.22),
        center_offset_max=1.7,
        slice_shift_max=0.62,
        pv_sigma_range=(0.33, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.90, 1.10),
        bias_lin_max=0.21,
        bias_quad_max=0.12,
        phase_grad_max=0.60,
        phase_curv_max=0.38,
        phase_drift_max=0.24,
        noise_rel=0.014,
        fault_prob=0.09,
        fault_phi_range=(0.45, 1.25),
        fault_slope_max=0.22,
        vd_scale=4.0,
        vd_power=1.95,
    ),
    RegimeSpec(
        name="R10_noisy_5line",
        family="low_snr_undersampling",
        k_lines=5,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.83, 0.92),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.05, 0.11),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.06, 0.12),
        twist_range=(0.13, 0.24),
        motion_amp_range=(0.42, 0.85),
        h2_wave_range=(0.09, 0.20),
        center_offset_max=1.8,
        slice_shift_max=0.48,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.37, 0.49),
        gain_range=(0.89, 1.11),
        bias_lin_max=0.21,
        bias_quad_max=0.12,
        phase_grad_max=0.65,
        phase_curv_max=0.40,
        phase_drift_max=0.24,
        noise_rel=0.023,
        fault_prob=0.09,
        fault_phi_range=(0.45, 1.25),
        fault_slope_max=0.22,
        vd_scale=4.0,
        vd_power=1.95,
    ),
    RegimeSpec(
        name="R11_compound_phase_fault_5line",
        family="compound_acquisition_stress",
        k_lines=5,
        r_ed_range=(5.1, 6.6),
        wall_ed_range=(2.5, 3.3),
        taper_range=(0.83, 0.91),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.06, 0.115),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.06, 0.13),
        twist_range=(0.14, 0.26),
        motion_amp_range=(0.45, 0.90),
        h2_wave_range=(0.10, 0.21),
        center_offset_max=1.7,
        slice_shift_max=0.52,
        pv_sigma_range=(0.33, 0.41),
        contrast_range=(0.36, 0.50),
        gain_range=(0.89, 1.11),
        bias_lin_max=0.22,
        bias_quad_max=0.13,
        phase_grad_max=0.88,
        phase_curv_max=0.52,
        phase_drift_max=0.34,
        noise_rel=0.016,
        fault_prob=0.17,
        fault_phi_range=(0.55, 1.55),
        fault_slope_max=0.30,
        vd_scale=4.1,
        vd_power=1.9,
    ),
    RegimeSpec(
        name="R12_compound_clinical_stress",
        family="compound_clinical_stress",
        k_lines=4,
        r_ed_range=(5.2, 6.7),
        wall_ed_range=(2.5, 3.4),
        taper_range=(0.82, 0.90),
        contraction_range=(0.20, 0.30),
        ecc2_range=(0.06, 0.12),
        ecc3_range=(0.02, 0.05),
        wall_harm_range=(0.06, 0.13),
        twist_range=(0.15, 0.28),
        motion_amp_range=(0.55, 1.00),
        h2_wave_range=(0.11, 0.22),
        center_offset_max=1.7,
        slice_shift_max=0.52,
        pv_sigma_range=(0.34, 0.41),
        contrast_range=(0.36, 0.50),
        gain_range=(0.89, 1.11),
        bias_lin_max=0.23,
        bias_quad_max=0.13,
        phase_grad_max=0.78,
        phase_curv_max=0.44,
        phase_drift_max=0.28,
        noise_rel=0.015,
        fault_prob=0.12,
        fault_phi_range=(0.50, 1.35),
        fault_slope_max=0.24,
        vd_scale=3.7,
        vd_power=2.0,
    ),
)

assert len(REGIMES) == 12


def _check_plane_topology(c_mask: np.ndarray, e_mask: np.ndarray) -> bool:
    if not c_mask.any() or not e_mask.any():
        return False
    if (
        c_mask[0, :].any()
        or c_mask[-1, :].any()
        or c_mask[:, 0].any()
        or c_mask[:, -1].any()
    ):
        return False
    if (
        e_mask[0, :].any()
        or e_mask[-1, :].any()
        or e_mask[:, 0].any()
        or e_mask[:, -1].any()
    ):
        return False
    if np.any(c_mask & ~e_mask):
        return False
    c_in = c_mask[1:-1, 1:-1]
    if np.any(c_in & ~e_mask[:-2, 1:-1]):
        return False
    if np.any(c_in & ~e_mask[2:, 1:-1]):
        return False
    if np.any(c_in & ~e_mask[1:-1, :-2]):
        return False
    if np.any(c_in & ~e_mask[1:-1, 2:]):
        return False
    _, nc = cc_label(c_mask, structure=STRUCT_4)
    if nc != 1:
        return False
    _, ne = cc_label(e_mask, structure=STRUCT_4)
    if ne != 1:
        return False
    return True


def _normalized_contraction_curve(omega: np.ndarray, h2: float, h2_phase: float) -> np.ndarray:
    grid = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    ref_wave = -np.cos(grid) + h2 * np.cos(2.0 * grid - h2_phase)
    lo = float(ref_wave.min())
    hi = float(ref_wave.max())
    raw = -np.cos(omega) + h2 * np.cos(2.0 * omega - h2_phase)
    return (raw - lo) / max(hi - lo, 1e-8)


def _generate_subject(rng: np.random.Generator, spec: RegimeSpec, yy: np.ndarray, xx: np.ndarray):
    """Generate one valid subject (S=2, T=8, H=32, W=32)."""
    S, T, H, W = 2, 8, 32, 32
    yn = yy / 16.0
    xn = xx / 16.0

    for _attempt in range(32):
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
        t_idx = np.arange(T, dtype=np.float64)
        omega = 2.0 * np.pi * t_idx / T + phi0

        h2 = float(rng.uniform(*spec.h2_wave_range))
        h2_phase = float(rng.uniform(0.30, 0.85))
        u_t = _normalized_contraction_curve(omega, h2, h2_phase)

        r_ed_basal = float(rng.uniform(*spec.r_ed_range))
        taper = float(rng.uniform(*spec.taper_range))
        wall_ed_basal = float(rng.uniform(*spec.wall_ed_range))
        wall_taper = float(rng.uniform(0.92, 1.02))
        cf_basal = float(rng.uniform(*spec.contraction_range))
        cf_apical = float(np.clip(cf_basal * rng.uniform(0.94, 1.06), 0.10, 0.36))

        cy0 = float(rng.uniform(-spec.center_offset_max, spec.center_offset_max))
        cx0 = float(rng.uniform(-spec.center_offset_max, spec.center_offset_max))
        dcy_slice = float(rng.uniform(-spec.slice_shift_max, spec.slice_shift_max))
        dcx_slice = float(rng.uniform(-spec.slice_shift_max, spec.slice_shift_max))

        amp_y = float(rng.uniform(*spec.motion_amp_range)) * float(rng.choice([-1.0, 1.0]))
        amp_x = float(rng.uniform(*spec.motion_amp_range)) * float(rng.choice([-1.0, 1.0]))
        phase_my = float(rng.uniform(0.0, 2.0 * np.pi))
        phase_mx = float(rng.uniform(0.0, 2.0 * np.pi))
        amp_y2 = float(rng.uniform(0.0, 0.22)) * abs(amp_y)
        amp_x2 = float(rng.uniform(0.0, 0.22)) * abs(amp_x)
        phase_my2 = float(rng.uniform(0.0, 2.0 * np.pi))
        phase_mx2 = float(rng.uniform(0.0, 2.0 * np.pi))

        e2_ed = float(rng.uniform(*spec.ecc2_range))
        e2_sys_delta = float(rng.uniform(-0.025, 0.035))
        a2_base = float(rng.uniform(0.0, np.pi))
        a2_slice_diff = float(rng.uniform(-0.18, 0.18))

        e3_ed = float(rng.uniform(*spec.ecc3_range))
        a3_base = float(rng.uniform(0.0, 2.0 * np.pi / 3.0))
        a3_slice_diff = float(rng.uniform(-0.16, 0.16))

        wh1_0 = float(rng.uniform(*spec.wall_harm_range))
        wh1_sys = float(rng.uniform(-0.05, 0.08))
        b1_base = float(rng.uniform(0.0, 2.0 * np.pi))
        wh2_0 = float(rng.uniform(0.0, 0.60 * spec.wall_harm_range[1]))
        wh2_sys = float(rng.uniform(-0.04, 0.07))
        b2_base = float(rng.uniform(0.0, np.pi))

        twist_mag = float(rng.uniform(*spec.twist_range))
        twist_sign = float(rng.choice([-1.0, 1.0]))
        psi_basal_amp = -0.45 * twist_sign * twist_mag
        psi_apical_amp = 0.65 * twist_sign * twist_mag

        pv_sigma = float(rng.uniform(*spec.pv_sigma_range))
        inv_pv = 1.0 / (math.sqrt(2.0) * pv_sigma)

        c_ref = np.zeros((S, T, H, W), dtype=bool)
        e_ref = np.zeros((S, T, H, W), dtype=bool)
        p_soft = np.zeros((S, T, H, W), dtype=np.float64)
        q_soft = np.zeros((S, T, H, W), dtype=np.float64)

        valid = True
        for s in range(S):
            r_ed_s = r_ed_basal if s == 0 else r_ed_basal * taper
            w_ed_s = wall_ed_basal if s == 0 else wall_ed_basal * wall_taper
            cf_s = cf_basal if s == 0 else cf_apical
            a_myo_s = math.pi * ((r_ed_s + w_ed_s) ** 2 - r_ed_s ** 2)
            area_comp = float(rng.uniform(0.93, 1.07))
            psi_amp_s = psi_basal_amp if s == 0 else psi_apical_amp
            a2_s = a2_base + (0.0 if s == 0 else a2_slice_diff)
            a3_s = a3_base + (0.0 if s == 0 else a3_slice_diff)
            cy_s0 = cy0 + (-0.5 if s == 0 else 0.5) * dcy_slice
            cx_s0 = cx0 + (-0.5 if s == 0 else 0.5) * dcx_slice
            motion_scale = 1.0 if s == 0 else float(rng.uniform(0.86, 1.04))

            for t in range(T):
                ut = float(u_t[t])
                omt = float(omega[t])
                cy = cy_s0 + motion_scale * (
                    amp_y * math.sin(omt + phase_my)
                    + amp_y2 * math.sin(2.0 * omt + phase_my2)
                )
                cx = cx_s0 + motion_scale * (
                    amp_x * math.sin(omt + phase_mx)
                    + amp_x2 * math.sin(2.0 * omt + phase_mx2)
                )
                psi = psi_amp_s * ut

                dy = yy - cy
                dx = xx - cx
                rho = np.hypot(dy, dx)
                theta = np.arctan2(dy, dx) - psi

                r_mean = r_ed_s * (1.0 - cf_s * ut)
                e2 = float(np.clip(e2_ed + e2_sys_delta * ut, 0.0, 0.16))
                e3 = e3_ed

                r_endo = r_mean * (
                    1.0
                    + e2 * np.cos(2.0 * (theta - a2_s))
                    + e3 * np.cos(3.0 * (theta - a3_s))
                )
                dr_endo = r_mean * (
                    -2.0 * e2 * np.sin(2.0 * (theta - a2_s))
                    - 3.0 * e3 * np.sin(3.0 * (theta - a3_s))
                )

                w_mean = math.sqrt(r_mean * r_mean + (area_comp * a_myo_s) / math.pi) - r_mean
                w_mod = (
                    1.0
                    + (wh1_0 + wh1_sys * ut) * np.cos(theta - b1_base)
                    + (wh2_0 + wh2_sys * ut) * np.cos(2.0 * (theta - b2_base))
                )
                dw_mod = (
                    -(wh1_0 + wh1_sys * ut) * np.sin(theta - b1_base)
                    - 2.0 * (wh2_0 + wh2_sys * ut) * np.sin(2.0 * (theta - b2_base))
                )
                wall = w_mean * w_mod
                dwall = w_mean * dw_mod

                if float(r_endo.min()) < 2.75 or float(wall.min()) < 1.72:
                    valid = False
                    break

                r_epi = r_endo + wall
                dr_epi = dr_endo + dwall

                if max(abs(cy), abs(cx)) + float(r_epi.max()) > 13.7:
                    valid = False
                    break

                slope_endo = dr_endo / np.maximum(r_endo, 1e-6)
                slope_epi = dr_epi / np.maximum(r_epi, 1e-6)
                sd_endo = (r_endo - rho) / np.sqrt(1.0 + slope_endo * slope_endo)
                sd_epi = (r_epi - rho) / np.sqrt(1.0 + slope_epi * slope_epi)

                c_plane = rho <= r_endo
                e_plane = rho <= r_epi
                if not _check_plane_topology(c_plane, e_plane):
                    valid = False
                    break

                c_ref[s, t] = c_plane
                e_ref[s, t] = e_plane
                p_soft[s, t] = 0.5 * (1.0 + erf(sd_endo * inv_pv))
                q_soft[s, t] = 0.5 * (1.0 + erf(sd_epi * inv_pv))

            if not valid:
                break

        if not valid:
            continue

        alpha = float(rng.uniform(*spec.contrast_range))
        gain = float(np.exp(rng.uniform(math.log(spec.gain_range[0]), math.log(spec.gain_range[1]))))
        b_y = float(rng.uniform(-spec.bias_lin_max, spec.bias_lin_max))
        b_x = float(rng.uniform(-spec.bias_lin_max, spec.bias_lin_max))
        b_yy = float(rng.uniform(-spec.bias_quad_max, spec.bias_quad_max))
        b_xx = float(rng.uniform(-spec.bias_quad_max, spec.bias_quad_max))
        b_xy = float(rng.uniform(-0.75 * spec.bias_quad_max, 0.75 * spec.bias_quad_max))

        bias = np.zeros((S, 1, H, W), dtype=np.float64)
        for s in range(S):
            ds = -0.5 if s == 0 else 0.5
            db0 = float(rng.uniform(-0.04, 0.04))
            dby = float(rng.uniform(-0.05, 0.05))
            dbx = float(rng.uniform(-0.05, 0.05))
            log_b = (
                ds * db0
                + (b_y + ds * dby) * yn
                + (b_x + ds * dbx) * xn
                + b_yy * (yn * yn - 1.0 / 3.0)
                + b_xx * (xn * xn - 1.0 / 3.0)
                + b_xy * (yn * xn)
            )
            bias[s, 0] = np.exp(log_b)

        mag_clean = gain * bias * ((1.0 - alpha) * p_soft + alpha * q_soft)

        phi_const = float(rng.uniform(-np.pi, np.pi))
        phi_slice = float(rng.uniform(-0.22, 0.22))
        pg_y = float(rng.uniform(-spec.phase_grad_max, spec.phase_grad_max))
        pg_x = float(rng.uniform(-spec.phase_grad_max, spec.phase_grad_max))
        pc_yy = float(rng.uniform(-spec.phase_curv_max, spec.phase_curv_max))
        pc_xx = float(rng.uniform(-spec.phase_curv_max, spec.phase_curv_max))
        pc_xy = float(rng.uniform(-0.75 * spec.phase_curv_max, 0.75 * spec.phase_curv_max))

        drift_cyc_amp = float(rng.uniform(-spec.phase_drift_max, spec.phase_drift_max))
        drift_cyc_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        drift_lin_amp = float(rng.uniform(-0.60 * spec.phase_drift_max, 0.60 * spec.phase_drift_max))
        drift_gx_amp = float(rng.uniform(-0.30 * spec.phase_drift_max, 0.30 * spec.phase_drift_max))
        drift_gy_amp = float(rng.uniform(-0.30 * spec.phase_drift_max, 0.30 * spec.phase_drift_max))

        phase_base = (
            phi_const
            + pg_y * yn
            + pg_x * xn
            + pc_yy * (yn * yn - 1.0 / 3.0)
            + pc_xx * (xn * xn - 1.0 / 3.0)
            + pc_xy * (yn * xn)
        )
        phase = np.zeros((S, T, H, W), dtype=np.float64)
        for s in range(S):
            s_off = (-0.5 if s == 0 else 0.5) * phi_slice
            for t in range(T):
                tau = (t - 3.5) / 3.5
                t_ang = 2.0 * np.pi * t / T
                d_t = drift_cyc_amp * math.cos(t_ang + drift_cyc_ph) + drift_lin_amp * tau
                d_spatial = (drift_gy_amp * yn + drift_gx_amp * xn) * math.sin(t_ang + drift_cyc_ph)
                phase[s, t] = phase_base + s_off + d_t + d_spatial

        clean_img = (mag_clean * np.exp(1j * phase)).astype(np.complex64)
        return clean_img, c_ref, e_ref, gain

    raise RuntimeError(f"Failed to generate valid subject for regime {spec.name}")


def generate_batch(regime_idx: int, batch_idx: int, master_seed: int = 20261231):
    """Deterministically generate one independent evaluation batch of shape (40,2,8,32,32)."""
    spec = REGIMES[regime_idx]
    B, S, T, H, W = BATCH_SHAPE
    seed = master_seed + regime_idx * 1009 + batch_idx * 37
    rng = np.random.default_rng(seed)

    y = np.arange(H, dtype=np.float64) - 16.0
    x = np.arange(W, dtype=np.float64) - 16.0
    yy, xx = np.meshgrid(y, x, indexing="ij")
    yn_col = y / 16.0

    clean_img = np.zeros((B, S, T, H, W), dtype=np.complex64)
    c_ref = np.zeros((B, S, T, H, W), dtype=bool)
    e_ref = np.zeros((B, S, T, H, W), dtype=bool)
    gains = np.zeros((B,), dtype=np.float64)

    for b in range(B):
        img_b, c_b, e_b, g_b = _generate_subject(rng, spec, yy, xx)
        clean_img[b] = img_b
        c_ref[b] = c_b
        e_ref[b] = e_b
        gains[b] = g_b

    k_clean = fft2c_mri(clean_img, axes=(-2, -1)).astype(np.complex64)

    dist = np.abs(OUTER_COLS - 16.0)
    weights = 1.0 / (1.0 + (dist / spec.vd_scale) ** spec.vd_power)
    probs = weights / weights.sum()
    n_outer = spec.k_lines - len(CORE_COLS)
    assert 1 <= n_outer <= 5

    missing_mask = np.ones((B, S, T, H, W), dtype=bool)
    missing_mask[:, :, :, :, list(CORE_COLS)] = False
    for b in range(B):
        for s in range(S):
            for t in range(T):
                chosen = rng.choice(OUTER_COLS, size=n_outer, replace=False, p=probs)
                missing_mask[b, s, t, :, chosen] = False

    k_obs = k_clean.copy()

    for b in range(B):
        for s in range(S):
            for t in range(T):
                acq_cols = np.where(~missing_mask[b, s, t, 0, :])[0]
                for w in acq_cols:
                    if w in CORE_COLS:
                        continue
                    if rng.random() < spec.fault_prob:
                        sign = 1.0 if rng.random() < 0.5 else -1.0
                        phi_f = sign * float(rng.uniform(*spec.fault_phi_range))
                        slope_f = float(rng.uniform(-spec.fault_slope_max, spec.fault_slope_max))
                        factor = np.exp(1j * (phi_f + slope_f * yn_col)).astype(np.complex64)
                        k_obs[b, s, t, :, w] *= factor

    sigma_per_sub = (spec.noise_rel * gains / math.sqrt(2.0)).reshape(B, 1, 1, 1, 1)
    noise_re = rng.standard_normal((B, S, T, H, W)) * sigma_per_sub
    noise_im = rng.standard_normal((B, S, T, H, W)) * sigma_per_sub
    k_obs = (k_obs + (noise_re + 1j * noise_im)).astype(np.complex64)
    k_obs[missing_mask] = 0.0j

    return {
        "regime": spec.name,
        "family": spec.family,
        "k_lines": spec.k_lines,
        "k_obs": torch.from_numpy(k_obs),
        "missing_mask": torch.from_numpy(missing_mask),
        "k_clean": torch.from_numpy(k_clean),
        "clean_mag": torch.from_numpy(np.abs(clean_img).astype(np.float32)),
        "c_ref": torch.from_numpy(c_ref),
        "e_ref": torch.from_numpy(e_ref),
    }
