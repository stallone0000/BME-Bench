"""Independent cardiac short-axis cine MRI forward simulator for hidden verification.

Generates 24 independent batches across 6 clinical/physical regimes (2 profiles per
regime, 2 batches per profile) strictly adhering to CONTRACT.md.
"""

from dataclasses import dataclass
import hashlib
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage
import torch


STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
STRUCT8 = np.ones((3, 3), dtype=np.int8)

BATCH_SHAPE = (40, 2, 8, 32, 32)
CENTRAL_COLS = (15, 16, 17)
OUTER_COLS = np.array([w for w in range(32) if w not in CENTRAL_COLS], dtype=np.int64)


@dataclass(frozen=True)
class ProfileSpec:
    regime: str
    profile: str
    n_lines: int
    sample_tau: float
    r_base_range: Tuple[float, float]
    ef_amp_range: Tuple[float, float]
    w_base_range: Tuple[float, float]
    taper_range: Tuple[float, float]
    offset_range: float
    s1_offset_range: float
    move_amp_range: Tuple[float, float]
    e2_range: Tuple[float, float]
    e3_range: Tuple[float, float]
    e4_range: Tuple[float, float]
    w1_range: Tuple[float, float]
    w2_range: Tuple[float, float]
    twist_range: Tuple[float, float]
    pv_width_range: Tuple[float, float]
    alpha_range: Tuple[float, float]
    gain_range: Tuple[float, float]
    shade_grad_max: float
    shade_curv_max: float
    shade_slice_diff: float
    bg_grad_max: float
    bg_curv_max: float
    bg_cyc_max: float
    bg_sec_max: float
    blood_log_amp_std: float
    blood_phase_amp_max: float
    blood_phase_grad_max: float
    p_gate_fault: float
    p_phase_fault: float
    fault_c_max: float
    fault_d_max: float
    pol_a_max: float
    pol_b_max: float
    pol_step_prob: float
    pol_step_a_max: float
    pol_step_b_max: float
    noise_rel_range: Tuple[float, float]


PROFILES: Tuple[ProfileSpec, ...] = (
    # Regime 1: routine imaging with variable shading
    ProfileSpec(
        regime="regime_1_routine_shading",
        profile="routine_grad_shading",
        n_lines=8,
        sample_tau=2.2,
        r_base_range=(4.6, 6.6),
        ef_amp_range=(0.17, 0.28),
        w_base_range=(2.4, 3.6),
        taper_range=(0.80, 0.92),
        offset_range=2.8,
        s1_offset_range=0.9,
        move_amp_range=(0.45, 1.15),
        e2_range=(0.03, 0.13),
        e3_range=(0.00, 0.05),
        e4_range=(0.00, 0.02),
        w1_range=(0.04, 0.16),
        w2_range=(0.00, 0.06),
        twist_range=(0.08, 0.22),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.35, 0.51),
        gain_range=(0.86, 1.14),
        shade_grad_max=0.40,
        shade_curv_max=0.18,
        shade_slice_diff=0.12,
        bg_grad_max=0.55,
        bg_curv_max=0.22,
        bg_cyc_max=0.25,
        bg_sec_max=0.30,
        blood_log_amp_std=0.16,
        blood_phase_amp_max=0.65,
        blood_phase_grad_max=0.28,
        p_gate_fault=0.04,
        p_phase_fault=0.04,
        fault_c_max=1.35,
        fault_d_max=0.30,
        pol_a_max=0.95,
        pol_b_max=0.70,
        pol_step_prob=0.25,
        pol_step_a_max=0.45,
        pol_step_b_max=0.35,
        noise_rel_range=(0.012, 0.0155),
    ),
    ProfileSpec(
        regime="regime_1_routine_shading",
        profile="routine_strong_shading",
        n_lines=7,
        sample_tau=2.2,
        r_base_range=(4.5, 6.7),
        ef_amp_range=(0.17, 0.29),
        w_base_range=(2.4, 3.6),
        taper_range=(0.79, 0.91),
        offset_range=2.8,
        s1_offset_range=0.95,
        move_amp_range=(0.45, 1.20),
        e2_range=(0.04, 0.14),
        e3_range=(0.01, 0.05),
        e4_range=(0.00, 0.02),
        w1_range=(0.05, 0.18),
        w2_range=(0.00, 0.07),
        twist_range=(0.08, 0.24),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.35, 0.51),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.48,
        shade_curv_max=0.24,
        shade_slice_diff=0.18,
        bg_grad_max=0.60,
        bg_curv_max=0.25,
        bg_cyc_max=0.30,
        bg_sec_max=0.35,
        blood_log_amp_std=0.18,
        blood_phase_amp_max=0.70,
        blood_phase_grad_max=0.32,
        p_gate_fault=0.05,
        p_phase_fault=0.05,
        fault_c_max=1.45,
        fault_d_max=0.32,
        pol_a_max=1.10,
        pol_b_max=0.80,
        pol_step_prob=0.35,
        pol_step_a_max=0.55,
        pol_step_b_max=0.40,
        noise_rel_range=(0.0125, 0.0165),
    ),
    # Regime 2: eightfold acceleration (4 lines per plane)
    ProfileSpec(
        regime="regime_2_accel_8x",
        profile="accel_8x_standard",
        n_lines=4,
        sample_tau=2.0,
        r_base_range=(4.6, 6.6),
        ef_amp_range=(0.17, 0.28),
        w_base_range=(2.5, 3.6),
        taper_range=(0.80, 0.92),
        offset_range=2.8,
        s1_offset_range=0.9,
        move_amp_range=(0.45, 1.15),
        e2_range=(0.03, 0.14),
        e3_range=(0.00, 0.05),
        e4_range=(0.00, 0.02),
        w1_range=(0.04, 0.16),
        w2_range=(0.00, 0.06),
        twist_range=(0.08, 0.24),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.35, 0.51),
        gain_range=(0.86, 1.14),
        shade_grad_max=0.28,
        shade_curv_max=0.14,
        shade_slice_diff=0.10,
        bg_grad_max=0.60,
        bg_curv_max=0.22,
        bg_cyc_max=0.28,
        bg_sec_max=0.30,
        blood_log_amp_std=0.18,
        blood_phase_amp_max=0.75,
        blood_phase_grad_max=0.30,
        p_gate_fault=0.05,
        p_phase_fault=0.05,
        fault_c_max=1.45,
        fault_d_max=0.32,
        pol_a_max=1.15,
        pol_b_max=0.85,
        pol_step_prob=0.35,
        pol_step_a_max=0.55,
        pol_step_b_max=0.40,
        noise_rel_range=(0.012, 0.016),
    ),
    ProfileSpec(
        regime="regime_2_accel_8x",
        profile="accel_8x_dynamic",
        n_lines=4,
        sample_tau=2.0,
        r_base_range=(4.5, 6.7),
        ef_amp_range=(0.18, 0.29),
        w_base_range=(2.4, 3.6),
        taper_range=(0.79, 0.91),
        offset_range=2.9,
        s1_offset_range=0.95,
        move_amp_range=(0.50, 1.25),
        e2_range=(0.04, 0.15),
        e3_range=(0.01, 0.06),
        e4_range=(0.00, 0.02),
        w1_range=(0.05, 0.18),
        w2_range=(0.00, 0.07),
        twist_range=(0.10, 0.26),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.32,
        shade_curv_max=0.16,
        shade_slice_diff=0.12,
        bg_grad_max=0.68,
        bg_curv_max=0.26,
        bg_cyc_max=0.32,
        bg_sec_max=0.35,
        blood_log_amp_std=0.21,
        blood_phase_amp_max=0.90,
        blood_phase_grad_max=0.35,
        p_gate_fault=0.06,
        p_phase_fault=0.06,
        fault_c_max=1.55,
        fault_d_max=0.35,
        pol_a_max=1.30,
        pol_b_max=0.95,
        pol_step_prob=0.45,
        pol_step_a_max=0.65,
        pol_step_b_max=0.48,
        noise_rel_range=(0.013, 0.017),
    ),
    # Regime 3: phase instability
    ProfileSpec(
        regime="regime_3_phase_instability",
        profile="phase_drift_step",
        n_lines=7,
        sample_tau=2.2,
        r_base_range=(4.5, 6.6),
        ef_amp_range=(0.17, 0.28),
        w_base_range=(2.4, 3.6),
        taper_range=(0.80, 0.92),
        offset_range=2.8,
        s1_offset_range=0.9,
        move_amp_range=(0.45, 1.15),
        e2_range=(0.03, 0.14),
        e3_range=(0.00, 0.05),
        e4_range=(0.00, 0.02),
        w1_range=(0.04, 0.17),
        w2_range=(0.00, 0.06),
        twist_range=(0.08, 0.24),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.30,
        shade_curv_max=0.15,
        shade_slice_diff=0.11,
        bg_grad_max=1.10,
        bg_curv_max=0.42,
        bg_cyc_max=0.55,
        bg_sec_max=0.85,
        blood_log_amp_std=0.18,
        blood_phase_amp_max=1.05,
        blood_phase_grad_max=0.45,
        p_gate_fault=0.05,
        p_phase_fault=0.14,
        fault_c_max=1.68,
        fault_d_max=0.37,
        pol_a_max=1.82,
        pol_b_max=1.35,
        pol_step_prob=0.85,
        pol_step_a_max=1.10,
        pol_step_b_max=0.80,
        noise_rel_range=(0.0135, 0.018),
    ),
    ProfileSpec(
        regime="regime_3_phase_instability",
        profile="phase_blood_flow",
        n_lines=6,
        sample_tau=2.2,
        r_base_range=(4.5, 6.6),
        ef_amp_range=(0.17, 0.29),
        w_base_range=(2.4, 3.6),
        taper_range=(0.79, 0.91),
        offset_range=2.8,
        s1_offset_range=0.95,
        move_amp_range=(0.45, 1.20),
        e2_range=(0.04, 0.15),
        e3_range=(0.01, 0.06),
        e4_range=(0.00, 0.02),
        w1_range=(0.05, 0.18),
        w2_range=(0.00, 0.07),
        twist_range=(0.08, 0.25),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.32,
        shade_curv_max=0.16,
        shade_slice_diff=0.12,
        bg_grad_max=1.15,
        bg_curv_max=0.45,
        bg_cyc_max=0.60,
        bg_sec_max=0.90,
        blood_log_amp_std=0.22,
        blood_phase_amp_max=1.25,
        blood_phase_grad_max=0.55,
        p_gate_fault=0.06,
        p_phase_fault=0.14,
        fault_c_max=1.70,
        fault_d_max=0.38,
        pol_a_max=1.83,
        pol_b_max=1.37,
        pol_step_prob=0.80,
        pol_step_a_max=1.15,
        pol_step_b_max=0.85,
        noise_rel_range=(0.014, 0.0185),
    ),
    # Regime 4: ventricular remodeling (dilated vs hypertrophic)
    ProfileSpec(
        regime="regime_4_remodeling",
        profile="remodeling_dilated",
        n_lines=7,
        sample_tau=2.2,
        r_base_range=(5.7, 7.2),
        ef_amp_range=(0.12, 0.21),
        w_base_range=(2.05, 2.75),
        taper_range=(0.76, 0.90),
        offset_range=2.5,
        s1_offset_range=1.0,
        move_amp_range=(0.40, 1.05),
        e2_range=(0.04, 0.16),
        e3_range=(0.01, 0.06),
        e4_range=(0.00, 0.02),
        w1_range=(0.05, 0.18),
        w2_range=(0.00, 0.07),
        twist_range=(0.06, 0.20),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.32,
        shade_curv_max=0.16,
        shade_slice_diff=0.12,
        bg_grad_max=0.65,
        bg_curv_max=0.25,
        bg_cyc_max=0.32,
        bg_sec_max=0.35,
        blood_log_amp_std=0.18,
        blood_phase_amp_max=0.80,
        blood_phase_grad_max=0.32,
        p_gate_fault=0.06,
        p_phase_fault=0.06,
        fault_c_max=1.50,
        fault_d_max=0.34,
        pol_a_max=1.25,
        pol_b_max=0.90,
        pol_step_prob=0.45,
        pol_step_a_max=0.65,
        pol_step_b_max=0.45,
        noise_rel_range=(0.013, 0.0175),
    ),
    ProfileSpec(
        regime="regime_4_remodeling",
        profile="remodeling_hypertrophic",
        n_lines=6,
        sample_tau=2.2,
        r_base_range=(3.9, 5.3),
        ef_amp_range=(0.21, 0.31),
        w_base_range=(3.3, 4.4),
        taper_range=(0.78, 0.92),
        offset_range=2.8,
        s1_offset_range=1.0,
        move_amp_range=(0.50, 1.25),
        e2_range=(0.04, 0.16),
        e3_range=(0.01, 0.06),
        e4_range=(0.00, 0.02),
        w1_range=(0.10, 0.24),
        w2_range=(0.02, 0.10),
        twist_range=(0.10, 0.28),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.34,
        shade_curv_max=0.17,
        shade_slice_diff=0.13,
        bg_grad_max=0.70,
        bg_curv_max=0.28,
        bg_cyc_max=0.35,
        bg_sec_max=0.40,
        blood_log_amp_std=0.20,
        blood_phase_amp_max=0.85,
        blood_phase_grad_max=0.35,
        p_gate_fault=0.07,
        p_phase_fault=0.07,
        fault_c_max=1.55,
        fault_d_max=0.35,
        pol_a_max=1.35,
        pol_b_max=0.95,
        pol_step_prob=0.50,
        pol_step_a_max=0.70,
        pol_step_b_max=0.50,
        noise_rel_range=(0.0135, 0.018),
    ),
    # Regime 5: noncircular shape and torsion
    ProfileSpec(
        regime="regime_5_noncircular_torsion",
        profile="noncircular_harmonics",
        n_lines=7,
        sample_tau=2.2,
        r_base_range=(4.6, 6.5),
        ef_amp_range=(0.17, 0.28),
        w_base_range=(2.5, 3.6),
        taper_range=(0.79, 0.91),
        offset_range=2.8,
        s1_offset_range=1.0,
        move_amp_range=(0.55, 1.30),
        e2_range=(0.12, 0.23),
        e3_range=(0.04, 0.10),
        e4_range=(0.01, 0.04),
        w1_range=(0.12, 0.24),
        w2_range=(0.05, 0.14),
        twist_range=(0.22, 0.42),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.30,
        shade_curv_max=0.15,
        shade_slice_diff=0.11,
        bg_grad_max=0.65,
        bg_curv_max=0.25,
        bg_cyc_max=0.30,
        bg_sec_max=0.35,
        blood_log_amp_std=0.18,
        blood_phase_amp_max=0.80,
        blood_phase_grad_max=0.34,
        p_gate_fault=0.07,
        p_phase_fault=0.06,
        fault_c_max=1.50,
        fault_d_max=0.34,
        pol_a_max=1.25,
        pol_b_max=0.90,
        pol_step_prob=0.45,
        pol_step_a_max=0.65,
        pol_step_b_max=0.45,
        noise_rel_range=(0.013, 0.0175),
    ),
    ProfileSpec(
        regime="regime_5_noncircular_torsion",
        profile="noncircular_high_torsion",
        n_lines=6,
        sample_tau=2.2,
        r_base_range=(4.5, 6.5),
        ef_amp_range=(0.18, 0.29),
        w_base_range=(2.5, 3.6),
        taper_range=(0.78, 0.91),
        offset_range=2.8,
        s1_offset_range=1.0,
        move_amp_range=(0.55, 1.35),
        e2_range=(0.10, 0.22),
        e3_range=(0.05, 0.11),
        e4_range=(0.01, 0.04),
        w1_range=(0.10, 0.23),
        w2_range=(0.04, 0.13),
        twist_range=(0.30, 0.52),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.32,
        shade_curv_max=0.16,
        shade_slice_diff=0.12,
        bg_grad_max=0.70,
        bg_curv_max=0.28,
        bg_cyc_max=0.35,
        bg_sec_max=0.40,
        blood_log_amp_std=0.19,
        blood_phase_amp_max=0.85,
        blood_phase_grad_max=0.36,
        p_gate_fault=0.08,
        p_phase_fault=0.07,
        fault_c_max=1.55,
        fault_d_max=0.35,
        pol_a_max=1.35,
        pol_b_max=0.95,
        pol_step_prob=0.50,
        pol_step_a_max=0.70,
        pol_step_b_max=0.50,
        noise_rel_range=(0.0135, 0.018),
    ),
    # Regime 6: low-quality five-line imaging
    ProfileSpec(
        regime="regime_6_low_quality_5line",
        profile="lowq_5line_noisy",
        n_lines=5,
        sample_tau=2.1,
        r_base_range=(4.5, 6.6),
        ef_amp_range=(0.17, 0.29),
        w_base_range=(2.4, 3.6),
        taper_range=(0.79, 0.91),
        offset_range=2.8,
        s1_offset_range=0.95,
        move_amp_range=(0.45, 1.25),
        e2_range=(0.04, 0.16),
        e3_range=(0.01, 0.06),
        e4_range=(0.00, 0.02),
        w1_range=(0.05, 0.19),
        w2_range=(0.01, 0.08),
        twist_range=(0.10, 0.28),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.36,
        shade_curv_max=0.18,
        shade_slice_diff=0.14,
        bg_grad_max=0.80,
        bg_curv_max=0.32,
        bg_cyc_max=0.40,
        bg_sec_max=0.50,
        blood_log_amp_std=0.22,
        blood_phase_amp_max=0.95,
        blood_phase_grad_max=0.40,
        p_gate_fault=0.10,
        p_phase_fault=0.11,
        fault_c_max=1.65,
        fault_d_max=0.37,
        pol_a_max=1.65,
        pol_b_max=1.20,
        pol_step_prob=0.65,
        pol_step_a_max=0.95,
        pol_step_b_max=0.70,
        noise_rel_range=(0.019, 0.023),
    ),
    ProfileSpec(
        regime="regime_6_low_quality_5line",
        profile="lowq_5line_faulty",
        n_lines=5,
        sample_tau=2.1,
        r_base_range=(4.4, 6.6),
        ef_amp_range=(0.17, 0.29),
        w_base_range=(2.4, 3.6),
        taper_range=(0.78, 0.91),
        offset_range=2.8,
        s1_offset_range=0.95,
        move_amp_range=(0.45, 1.25),
        e2_range=(0.05, 0.17),
        e3_range=(0.01, 0.07),
        e4_range=(0.00, 0.02),
        w1_range=(0.06, 0.20),
        w2_range=(0.01, 0.09),
        twist_range=(0.10, 0.30),
        pv_width_range=(0.20, 0.24),
        alpha_range=(0.34, 0.52),
        gain_range=(0.85, 1.15),
        shade_grad_max=0.38,
        shade_curv_max=0.19,
        shade_slice_diff=0.15,
        bg_grad_max=0.85,
        bg_curv_max=0.34,
        bg_cyc_max=0.45,
        bg_sec_max=0.55,
        blood_log_amp_std=0.23,
        blood_phase_amp_max=1.05,
        blood_phase_grad_max=0.42,
        p_gate_fault=0.12,
        p_phase_fault=0.12,
        fault_c_max=1.70,
        fault_d_max=0.38,
        pol_a_max=1.75,
        pol_b_max=1.30,
        pol_step_prob=0.75,
        pol_step_a_max=1.00,
        pol_step_b_max=0.75,
        noise_rel_range=(0.0185, 0.023),
    ),
)

REGIME_ORDER: Tuple[str, ...] = (
    "regime_1_routine_shading",
    "regime_2_accel_8x",
    "regime_3_phase_instability",
    "regime_4_remodeling",
    "regime_5_noncircular_torsion",
    "regime_6_low_quality_5line",
)


def _derive_seed(tag: str) -> int:
    digest = hashlib.sha256(f"bme314-r1-independent-v1::{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def check_plane_topology(c_mask: np.ndarray, e_mask: np.ndarray) -> Tuple[bool, str]:
    """Verify exact 7-part anatomical topology on a single 32x32 plane."""
    if not c_mask.any():
        return False, "empty_cavity"
    if not e_mask.any():
        return False, "empty_epicardium"
    if (
        c_mask[0, :].any()
        or c_mask[-1, :].any()
        or c_mask[:, 0].any()
        or c_mask[:, -1].any()
    ):
        return False, "cavity_touches_border"
    if (
        e_mask[0, :].any()
        or e_mask[-1, :].any()
        or e_mask[:, 0].any()
        or e_mask[:, -1].any()
    ):
        return False, "epicardium_touches_border"
    if not (
        e_mask[1:, :][c_mask[:-1, :]].all()
        and e_mask[:-1, :][c_mask[1:, :]].all()
        and e_mask[:, 1:][c_mask[:, :-1]].all()
        and e_mask[:, :-1][c_mask[:, 1:]].all()
    ):
        return False, "cavity_neighbor_outside_epi"
    if ndimage.label(c_mask, structure=STRUCT4)[1] != 1:
        return False, "cavity_not_single_4cc"
    if ndimage.label(e_mask, structure=STRUCT4)[1] != 1:
        return False, "epi_not_single_4cc"
    if ndimage.label(~c_mask, structure=STRUCT8)[1] != 1:
        return False, "cavity_complement_not_single_8cc"
    if ndimage.label(~e_mask, structure=STRUCT8)[1] != 1:
        return False, "epi_complement_not_single_8cc"
    return True, "ok"


def _fft1c_h(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft(np.fft.ifftshift(x, axes=-2), norm="ortho", axis=-2), axes=-2
    )


def _ifft1c_h(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(x, axes=-2), norm="ortho", axis=-2), axes=-2
    )


def _fft2c(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho", axes=(-2, -1)),
        axes=(-2, -1),
    )


def _generate_subject(
    rng: np.random.Generator,
    spec: ProfileSpec,
    yy: np.ndarray,
    xx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate one valid subject (S=2, T=8, H=32, W=32) satisfying exact topology."""
    S, T, H, W = 2, 8, 32, 32
    yn = yy / 16.0
    xn = xx / 16.0
    t_idx = np.arange(T, dtype=np.float64)
    t_norm = (t_idx - 3.5) / 3.5

    for _attempt in range(64):
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        r_base = rng.uniform(*spec.r_base_range)
        ef_amp = rng.uniform(*spec.ef_amp_range)
        h2_ratio = rng.uniform(0.14, 0.28)
        h2_lag = rng.uniform(-0.6, 0.6)
        w_base = rng.uniform(*spec.w_base_range)
        taper = rng.uniform(*spec.taper_range)
        wall_taper = rng.uniform(0.90, 1.02)

        cy0 = rng.uniform(-spec.offset_range, spec.offset_range)
        cx0 = rng.uniform(-spec.offset_range, spec.offset_range)
        s1_dy = rng.uniform(-spec.s1_offset_range, spec.s1_offset_range)
        s1_dx = rng.uniform(-spec.s1_offset_range, spec.s1_offset_range)
        my = rng.uniform(*spec.move_amp_range) * rng.choice([-1.0, 1.0])
        mx = rng.uniform(*spec.move_amp_range) * rng.choice([-1.0, 1.0])
        pmy = rng.uniform(0.0, 2.0 * math.pi)
        pmx = rng.uniform(0.0, 2.0 * math.pi)
        my_s1_scale = rng.uniform(0.85, 1.15)
        mx_s1_scale = rng.uniform(0.85, 1.15)

        e2 = rng.uniform(*spec.e2_range)
        p2 = rng.uniform(0.0, math.pi)
        e2_mod = rng.uniform(-0.03, 0.03)
        e3 = rng.uniform(*spec.e3_range)
        p3 = rng.uniform(0.0, 2.0 * math.pi / 3.0)
        e4 = rng.uniform(*spec.e4_range)
        p4 = rng.uniform(0.0, 0.5 * math.pi)

        w1 = rng.uniform(*spec.w1_range)
        pw1 = rng.uniform(0.0, 2.0 * math.pi)
        w1_mod = rng.uniform(-0.05, 0.05)
        w2 = rng.uniform(*spec.w2_range)
        pw2 = rng.uniform(0.0, math.pi)
        twist_amp = rng.uniform(*spec.twist_range) * rng.choice([-1.0, 1.0])
        twist_lag = rng.uniform(-0.4, 0.4)
        pv_width = rng.uniform(*spec.pv_width_range)

        alpha = rng.uniform(*spec.alpha_range)
        gain = rng.uniform(*spec.gain_range)

        U = np.empty((S, T, H, W), dtype=np.float32)
        V = np.empty((S, T, H, W), dtype=np.float32)
        C_ref = np.empty((S, T, H, W), dtype=bool)
        E_ref = np.empty((S, T, H, W), dtype=bool)

        valid_topo = True
        for s in range(S):
            s_taper = 1.0 if s == 0 else taper
            s_wtaper = 1.0 if s == 0 else wall_taper
            cy_s = cy0 + (0.0 if s == 0 else s1_dy)
            cx_s = cx0 + (0.0 if s == 0 else s1_dx)
            my_s = my * (1.0 if s == 0 else my_s1_scale)
            mx_s = mx * (1.0 if s == 0 else mx_s1_scale)
            twist_s = (-0.45 if s == 0 else 0.75) * twist_amp
            p2_s = p2 + (0.0 if s == 0 else rng.uniform(-0.18, 0.18))
            pw1_s = pw1 + (0.0 if s == 0 else rng.uniform(-0.20, 0.20))

            for t in range(T):
                wt = 2.0 * math.pi * t / T + phi0
                cyc = math.cos(wt) + h2_ratio * math.cos(2.0 * wt - h2_lag)
                cyc_norm = cyc / (1.0 + h2_ratio)
                r_endo0 = r_base * s_taper * (1.0 + ef_amp * cyc_norm)
                # Area-conserving radial thickening with mild physiological modulation
                r_ref = r_base * s_taper
                w_ref = w_base * s_wtaper
                myo_area_ref = (r_ref + w_ref) ** 2 - r_ref**2
                w0 = math.sqrt(max(r_endo0**2 + myo_area_ref, r_endo0**2 + 4.0)) - r_endo0
                w0 *= 1.0 - 0.06 * cyc_norm

                cy = cy_s + my_s * math.sin(wt + pmy)
                cx = cx_s + mx_s * math.cos(wt + pmx)
                twist = twist_s * math.sin(wt + twist_lag)

                dy = yy - cy
                dx = xx - cx
                rho = np.sqrt(dy * dy + dx * dx)
                th = np.arctan2(dy, dx) - twist

                e2_t = max(0.0, e2 + e2_mod * cyc_norm)
                r_endo = r_endo0 * (
                    1.0
                    + e2_t * np.cos(2.0 * (th - p2_s))
                    + e3 * np.cos(3.0 * (th - p3))
                    + e4 * np.cos(4.0 * (th - p4))
                )
                dr_endo = r_endo0 * (
                    -2.0 * e2_t * np.sin(2.0 * (th - p2_s))
                    - 3.0 * e3 * np.sin(3.0 * (th - p3))
                    - 4.0 * e4 * np.sin(4.0 * (th - p4))
                )
                w1_t = w1 + w1_mod * cyc_norm
                w_th = w0 * (
                    1.0
                    + w1_t * np.cos(th - pw1_s)
                    + w2 * np.cos(2.0 * (th - pw2))
                )
                dw_th = w0 * (
                    -w1_t * np.sin(th - pw1_s) - 2.0 * w2 * np.sin(2.0 * (th - pw2))
                )
                if np.min(r_endo) < 2.2 or np.min(w_th) < 1.65:
                    valid_topo = False
                    break
                r_epi = r_endo + w_th
                dr_epi = dr_endo + dw_th

                sdf_endo = (rho - r_endo) / np.sqrt(
                    1.0 + (dr_endo / np.maximum(r_endo, 1.0)) ** 2
                )
                sdf_epi = (rho - r_epi) / np.sqrt(
                    1.0 + (dr_epi / np.maximum(r_epi, 1.0)) ** 2
                )

                c_plane = sdf_endo <= 0.0
                e_plane = sdf_epi <= 0.0
                ok, _ = check_plane_topology(c_plane, e_plane)
                if not ok:
                    valid_topo = False
                    break

                u_plane = 1.0 / (1.0 + np.exp(np.clip(sdf_endo / pv_width, -40.0, 40.0)))
                v_plane = 1.0 / (1.0 + np.exp(np.clip(sdf_epi / pv_width, -40.0, 40.0)))
                u_plane = np.minimum(u_plane, v_plane)

                U[s, t] = u_plane.astype(np.float32)
                V[s, t] = v_plane.astype(np.float32)
                C_ref[s, t] = c_plane
                E_ref[s, t] = e_plane
            if not valid_topo:
                break

        if not valid_topo:
            continue

        # Receive field G (positive, stable over T, differs between slices)
        G = np.empty((S, 1, H, W), dtype=np.float32)
        gy_base = rng.uniform(-spec.shade_grad_max, spec.shade_grad_max)
        gx_base = rng.uniform(-spec.shade_grad_max, spec.shade_grad_max)
        gyy_base = rng.uniform(-spec.shade_curv_max, spec.shade_curv_max)
        gxy_base = rng.uniform(-spec.shade_curv_max, spec.shade_curv_max)
        gxx_base = rng.uniform(-spec.shade_curv_max, spec.shade_curv_max)
        for s in range(S):
            ds = 0.0 if s == 0 else rng.uniform(-spec.shade_slice_diff, spec.shade_slice_diff)
            dgy = 0.0 if s == 0 else rng.uniform(-0.35 * spec.shade_grad_max, 0.35 * spec.shade_grad_max)
            dgx = 0.0 if s == 0 else rng.uniform(-0.35 * spec.shade_grad_max, 0.35 * spec.shade_grad_max)
            log_g = (
                math.log(gain)
                + ds
                + (gy_base + dgy) * yn
                + (gx_base + dgx) * xn
                + gyy_base * (yn * yn - 1.0 / 3.0)
                + gxy_base * (yn * xn)
                + gxx_base * (xn * xn - 1.0 / 3.0)
            )
            G[s, 0] = np.exp(log_g).astype(np.float32)

        # Background phase phi (arbitrary offset, spatial grad/curv, cyclic + secular drift)
        phi_bg = np.empty((S, T, H, W), dtype=np.float64)
        for s in range(S):
            p0_s = rng.uniform(-math.pi, math.pi)
            p_cyc1 = rng.uniform(-spec.bg_cyc_max, spec.bg_cyc_max)
            p_cyc_lag = rng.uniform(0.0, 2.0 * math.pi)
            p_sec = rng.uniform(-spec.bg_sec_max, spec.bg_sec_max)
            py0 = rng.uniform(-spec.bg_grad_max, spec.bg_grad_max)
            px0 = rng.uniform(-spec.bg_grad_max, spec.bg_grad_max)
            py_sec = rng.uniform(-0.25 * spec.bg_grad_max, 0.25 * spec.bg_grad_max)
            px_sec = rng.uniform(-0.25 * spec.bg_grad_max, 0.25 * spec.bg_grad_max)
            pyy = rng.uniform(-spec.bg_curv_max, spec.bg_curv_max)
            pxy = rng.uniform(-spec.bg_curv_max, spec.bg_curv_max)
            pxx = rng.uniform(-spec.bg_curv_max, spec.bg_curv_max)
            for t in range(T):
                wt = 2.0 * math.pi * t / T
                phi_bg[s, t] = (
                    p0_s
                    + p_cyc1 * math.cos(wt - p_cyc_lag)
                    + p_sec * t_norm[t]
                    + (py0 + py_sec * t_norm[t]) * yn
                    + (px0 + px_sec * t_norm[t]) * xn
                    + pyy * (yn * yn - 1.0 / 3.0)
                    + pxy * (yn * xn)
                    + pxx * (xn * xn - 1.0 / 3.0)
                )

        # Blood complex factor F (independent timing from wall motion, correlated across slices)
        lag_amp1 = rng.uniform(0.0, 2.0 * math.pi)
        lag_amp2 = rng.uniform(0.0, 2.0 * math.pi)
        lag_ph1 = rng.uniform(0.0, 2.0 * math.pi)
        lag_ph2 = rng.uniform(0.0, 2.0 * math.pi)
        amp_dc_base = rng.uniform(-0.08, 0.08)
        amp_c1_base = rng.uniform(0.5, 1.3) * spec.blood_log_amp_std
        amp_c2_base = rng.uniform(0.15, 0.45) * spec.blood_log_amp_std
        ph_dc_base = rng.uniform(-0.55 * spec.blood_phase_amp_max, 0.55 * spec.blood_phase_amp_max)
        ph_c1_base = rng.uniform(0.35, 1.0) * spec.blood_phase_amp_max
        ph_c2_base = rng.uniform(0.10, 0.35) * spec.blood_phase_amp_max
        bgy_base = rng.uniform(-spec.blood_phase_grad_max, spec.blood_phase_grad_max)
        bgx_base = rng.uniform(-spec.blood_phase_grad_max, spec.blood_phase_grad_max)

        F = np.empty((S, T, H, W), dtype=np.complex64)
        for s in range(S):
            amp_dc = amp_dc_base + (0.0 if s == 0 else rng.uniform(-0.05, 0.05))
            amp_c1 = amp_c1_base * (1.0 if s == 0 else rng.uniform(0.82, 1.18))
            amp_c2 = amp_c2_base * (1.0 if s == 0 else rng.uniform(0.82, 1.18))
            ph_dc = ph_dc_base + (0.0 if s == 0 else rng.uniform(-0.18, 0.18))
            ph_c1 = ph_c1_base * (1.0 if s == 0 else rng.uniform(0.82, 1.18))
            ph_c2 = ph_c2_base * (1.0 if s == 0 else rng.uniform(0.82, 1.18))
            bgy = bgy_base + (0.0 if s == 0 else rng.uniform(-0.10, 0.10))
            bgx = bgx_base + (0.0 if s == 0 else rng.uniform(-0.10, 0.10))
            for t in range(T):
                wt = 2.0 * math.pi * t / T
                log_a = (
                    amp_dc
                    + amp_c1 * math.cos(wt - lag_amp1)
                    + amp_c2 * math.cos(2.0 * wt - lag_amp2)
                )
                a_blood = float(np.clip(math.exp(log_a), 0.68, 1.42))
                ph_t = (
                    ph_dc
                    + ph_c1 * math.cos(wt - lag_ph1)
                    + ph_c2 * math.cos(2.0 * wt - lag_ph2)
                    + bgy * (1.0 + 0.25 * math.cos(wt - lag_ph1)) * yn
                    + bgx * (1.0 + 0.25 * math.sin(wt - lag_ph1)) * xn
                )
                F[s, t] = (a_blood * np.exp(1j * ph_t)).astype(np.complex64)

        I_clean = (
            G
            * np.exp(1j * phi_bg).astype(np.complex64)
            * (F * U + np.float32(alpha) * (V - U))
        ).astype(np.complex64)
        M_struct = (G * (U + np.float32(alpha) * (V - U))).astype(np.float32)

        # Ensure |Z_ref| is well-conditioned on every plane
        min_z = float("inf")
        for s in range(S):
            for t in range(T):
                sc = np.sum(I_clean[s, t][C_ref[s, t]])
                sw = np.sum(I_clean[s, t][E_ref[s, t] & (~C_ref[s, t])])
                z_mag = abs(sc * np.conj(sw))
                if z_mag < min_z:
                    min_z = z_mag
        if min_z < 20.0:
            continue

        return I_clean, M_struct, C_ref, E_ref, np.array(gain, dtype=np.float32), gain

    raise RuntimeError(f"Failed to generate valid anatomy for profile {spec.profile}")


def generate_batch(
    spec: ProfileSpec,
    batch_idx: int,
) -> Dict[str, object]:
    """Generate one complete independent batch (B=40, S=2, T=8, H=32, W=32)."""
    B, S, T, H, W = BATCH_SHAPE
    rng = np.random.default_rng(_derive_seed(f"{spec.regime}:{spec.profile}:b{batch_idx}"))

    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64) - 16.0,
        np.arange(W, dtype=np.float64) - 16.0,
        indexing="ij",
    )

    I_clean = np.empty(BATCH_SHAPE, dtype=np.complex64)
    M_struct = np.empty(BATCH_SHAPE, dtype=np.float32)
    C_ref = np.empty(BATCH_SHAPE, dtype=bool)
    E_ref = np.empty(BATCH_SHAPE, dtype=bool)
    gains = np.empty(B, dtype=np.float64)

    for b in range(B):
        ic, ms, cr, er, _, g = _generate_subject(rng, spec, yy, xx)
        I_clean[b] = ic
        M_struct[b] = ms
        C_ref[b] = cr
        E_ref[b] = er
        gains[b] = g

    K_clean = _fft2c(I_clean).astype(np.complex64)

    # 1. Variable-density sampling mask (True = missing, False = retained)
    missing = np.ones(BATCH_SHAPE, dtype=bool)
    missing[..., list(CENTRAL_COLS)] = False
    n_outer = spec.n_lines - len(CENTRAL_COLS)
    outer_dist = np.abs(OUTER_COLS - 16.0)
    outer_weights = np.exp(-(outer_dist - 2.0) / spec.sample_tau)
    outer_probs = outer_weights / outer_weights.sum()

    K_obs = K_clean.copy()
    h_norm = (np.arange(H, dtype=np.float64) - 16.0) / 16.0
    r_norm = (np.arange(H, dtype=np.float64) - 16.0) / 8.0

    # 2. Outer column selection + outer line faults (gating or k-space linear phase)
    for b in range(B):
        for s in range(S):
            for t in range(T):
                chosen = rng.choice(OUTER_COLS, size=n_outer, replace=False, p=outer_probs)
                missing[b, s, t, :, chosen] = False
                for w in chosen:
                    u_f = rng.random()
                    if u_f < spec.p_gate_fault:
                        step = -1 if rng.random() < 0.5 else 1
                        K_obs[b, s, t, :, w] = K_clean[b, s, (t + step) % T, :, w]
                    elif u_f < spec.p_gate_fault + spec.p_phase_fault:
                        # Non-trivial k-space phase fault within contract bounds |c|<=1.7, |d|<=0.38
                        c_mag = rng.uniform(0.25, spec.fault_c_max)
                        c_val = c_mag if rng.random() < 0.5 else -c_mag
                        d_val = rng.uniform(-spec.fault_d_max, spec.fault_d_max)
                        K_obs[b, s, t, :, w] = (
                            K_obs[b, s, t, :, w] * np.exp(1j * (c_val + d_val * h_norm))
                        ).astype(np.complex64)

    # 3. Readout polarity mismatch on ALL retained odd w (including 15 and 17), shared across S
    t_norm = (np.arange(T, dtype=np.float64) - 3.5) / 3.5
    odd_cols = np.arange(1, W, 2)
    for b in range(B):
        a0 = rng.uniform(-0.55 * spec.pol_a_max, 0.55 * spec.pol_a_max)
        a_lin = rng.uniform(-0.35 * spec.pol_a_max, 0.35 * spec.pol_a_max)
        a_cyc = rng.uniform(-0.22 * spec.pol_a_max, 0.22 * spec.pol_a_max)
        a_lag = rng.uniform(0.0, 2.0 * math.pi)
        b0 = rng.uniform(-0.55 * spec.pol_b_max, 0.55 * spec.pol_b_max)
        b_lin = rng.uniform(-0.35 * spec.pol_b_max, 0.35 * spec.pol_b_max)
        b_cyc = rng.uniform(-0.22 * spec.pol_b_max, 0.22 * spec.pol_b_max)
        b_lag = rng.uniform(0.0, 2.0 * math.pi)

        a_t = a0 + a_lin * t_norm + a_cyc * np.cos(2.0 * math.pi * np.arange(T) / T - a_lag)
        b_t = b0 + b_lin * t_norm + b_cyc * np.cos(2.0 * math.pi * np.arange(T) / T - b_lag)

        if rng.random() < spec.pol_step_prob:
            t_step = int(rng.integers(1, T))
            da = rng.uniform(0.25 * spec.pol_step_a_max, spec.pol_step_a_max) * (
                1.0 if rng.random() < 0.5 else -1.0
            )
            db = rng.uniform(0.25 * spec.pol_step_b_max, spec.pol_step_b_max) * (
                1.0 if rng.random() < 0.5 else -1.0
            )
            a_t[t_step:] += da
            b_t[t_step:] += db

        a_t = np.clip(a_t, -1.83, 1.83)
        b_t = np.clip(b_t, -1.37, 1.37)

        # Apply to all odd columns (missing ones will be zeroed afterwards)
        k_odd = K_obs[b, :, :, :, 1::2]  # (S, T, H, 16)
        hyb = _ifft1c_h(k_odd)
        phase_pol = (
            a_t[None, :, None, None] + b_t[None, :, None, None] * r_norm[None, None, :, None]
        )
        K_obs[b, :, :, :, 1::2] = _fft1c_h(hyb * np.exp(1j * phase_pol)).astype(np.complex64)

    # 4. Additive circular complex Gaussian noise applied LAST (RMS 0.012-0.023 * gain)
    noise_rels = rng.uniform(spec.noise_rel_range[0], spec.noise_rel_range[1], size=B)
    sigma_1d = (noise_rels * gains / math.sqrt(2.0)).astype(np.float32)
    nr = rng.standard_normal(BATCH_SHAPE).astype(np.float32)
    ni = rng.standard_normal(BATCH_SHAPE).astype(np.float32)
    noise = (nr + 1j * ni) * sigma_1d[:, None, None, None, None]
    K_obs = (K_obs + noise).astype(np.complex64)

    # Zero unobserved lines before tokenization
    K_obs[missing] = 0.0

    return {
        "k_obs": torch.from_numpy(K_obs),
        "missing": torch.from_numpy(missing),
        "k_clean": torch.from_numpy(K_clean),
        "m_struct": torch.from_numpy(M_struct),
        "c_ref": torch.from_numpy(C_ref),
        "e_ref": torch.from_numpy(E_ref),
        "regime": spec.regime,
        "profile": spec.profile,
        "batch_idx": batch_idx,
        "n_lines": spec.n_lines,
    }


def list_all_batches() -> List[Tuple[ProfileSpec, int]]:
    batches: List[Tuple[ProfileSpec, int]] = []
    for spec in PROFILES:
        for batch_idx in (0, 1):
            batches.append((spec, batch_idx))
    return batches
