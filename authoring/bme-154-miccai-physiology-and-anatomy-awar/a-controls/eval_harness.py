#!/usr/bin/env python3
"""
Private Role-A Dual-Lock Evaluation Harness for Round-0 Calibration & Unseen-Seed Stress Testing.
Generates 16 adversarial clinical dev regimes AND 16 fresh independent unseen-seed stress regimes,
verifies Part A (exact forward physics engine repair + latency) AND Part B (coupled inverse MI inference).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

from fixture_lib import (
    NOMINAL_EP,
    build_biventricular_mesh,
    compute_canonical_mv_gain,
    corrupt_ecg_signal,
    make_bifocal_scar,
    make_scar_mask,
    reference_forward_simulate,
    save_case,
)

# Import public anatomical metrics directly from task workspace
TASK_ENV_DIR = "/workspace"
if os.path.isdir(TASK_ENV_DIR) and TASK_ENV_DIR not in sys.path:
    sys.path.insert(0, TASK_ENV_DIR)

from cardiac_dt.inference.anatomical_metrics import (
    check_bz_halo_consistency,
    compute_anatomical_penalties,
    compute_dice_scores,
    evaluate_aha_localization,
)
from cardiac_dt.simulation.discrepancy_functions import calculate_ecg_nrmse


def build_regime_specs(suite="dev"):
    """Return 16 clinically adversarial regime specifications for either 'dev' or 'unseen'."""
    if suite == "dev":
        return [
            dict(
                cid="R01_chronic_anterior_transmural",
                mesh_kw=dict(scale_xyz=(1.00, 1.00, 1.00), rot_deg=(0.0, 0.0, 0.0), wall_scale=1.00),
                scar_kind="single", aha=[1, 2, 7, 8, 13, 14], tm_type="transmural", rad=2.3, decay=0.14, seed=101,
                ep=dict(cv_scale=1.04, apd_max=336.0, apd_min=192.0, g_tm=0.25, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=0.0, snr_db=24.0, wander_amp=0.02, bad_lead=None, gain_std=0.0, seed=1101),
            ),
            dict(
                cid="R02_chronic_lateral_small_subendo",
                mesh_kw=dict(scale_xyz=(0.98, 1.02, 1.00), rot_deg=(2.0, -3.0, 1.0), wall_scale=1.02),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="subendo", rad=2.3, decay=0.26, seed=102,
                ep=dict(cv_scale=1.11, apd_max=314.0, apd_min=182.0, g_tm=0.20, apd_bz_ratio=1.28, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=0.0, snr_db=22.0, wander_amp=0.02, bad_lead=None, gain_std=0.0, seed=1102),
            ),
            dict(
                cid="R03_chronic_septal_subendo",
                mesh_kw=dict(scale_xyz=(1.02, 0.98, 1.01), rot_deg=(-2.0, 3.0, -2.0), wall_scale=1.05),
                scar_kind="single", aha=[7, 8, 9, 13, 14], tm_type="subendo", rad=2.3, decay=0.25, seed=103,
                ep=dict(cv_scale=0.86, apd_max=352.0, apd_min=198.0, g_tm=0.30, apd_bz_ratio=1.32, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-3.0, snr_db=22.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=1103),
            ),
            dict(
                cid="R04_chronic_inferior_wander_shift",
                mesh_kw=dict(scale_xyz=(1.00, 1.00, 0.98), rot_deg=(3.0, 2.0, -3.0), wall_scale=1.00),
                scar_kind="single", aha=[3, 4, 9, 10, 14, 15], tm_type="transmural", rad=2.4, decay=0.14, seed=104,
                ep=dict(cv_scale=0.96, apd_max=328.0, apd_min=186.0, g_tm=0.22, apd_bz_ratio=1.26, elec_dz_cm=0.0, global_gain=1.02),
                corr=dict(dt_shift_ms=9.0, snr_db=21.0, wander_amp=0.09, bad_lead=None, gain_std=0.0, seed=1104),
            ),
            dict(
                cid="R05_chronic_inferolateral_badV4",
                mesh_kw=dict(scale_xyz=(1.03, 1.00, 1.02), rot_deg=(-3.0, -2.0, 4.0), wall_scale=1.00),
                scar_kind="single", aha=[3, 4, 5, 9, 10, 11, 12, 15], tm_type="transmural", rad=2.5, decay=0.12, seed=105,
                ep=dict(cv_scale=0.94, apd_max=342.0, apd_min=194.0, g_tm=0.28, apd_bz_ratio=1.34, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=4.0, snr_db=22.0, wander_amp=0.04, bad_lead=5, gain_std=0.0, seed=1105),
            ),
            dict(
                cid="R06_chronic_apical_subendo_gtshift",
                mesh_kw=dict(scale_xyz=(0.97, 0.99, 1.04), rot_deg=(4.0, -4.0, 2.0), wall_scale=0.98),
                scar_kind="single", aha=[13, 14, 15, 16, 17], tm_type="subendo", rad=2.3, decay=0.24, seed=106,
                ep=dict(cv_scale=1.06, apd_max=360.0, apd_min=204.0, g_tm=0.52, apd_bz_ratio=1.28, elec_dz_cm=0.0, global_gain=0.98),
                corr=dict(dt_shift_ms=-8.0, snr_db=22.0, wander_amp=0.04, bad_lead=None, gain_std=0.0, seed=1106),
            ),
            dict(
                cid="R07_acute_anterior_transmural",
                mesh_kw=dict(scale_xyz=(1.01, 1.01, 1.00), rot_deg=(-2.0, 4.0, 1.0), wall_scale=1.00),
                scar_kind="single", aha=[1, 2, 7, 8, 13, 14], tm_type="transmural", rad=2.4, decay=0.14, seed=107,
                ep=dict(cv_scale=1.02, apd_max=332.0, apd_min=188.0, g_tm=0.25, apd_bz_ratio=0.62, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-5.0, snr_db=21.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=1107),
            ),
            dict(
                cid="R08_acute_inferior_subendo_badII",
                mesh_kw=dict(scale_xyz=(1.00, 0.97, 1.00), rot_deg=(2.0, 3.0, -4.0), wall_scale=1.04),
                scar_kind="single", aha=[3, 4, 9, 10, 14, 15], tm_type="subendo", rad=2.4, decay=0.26, seed=108,
                ep=dict(cv_scale=0.92, apd_max=346.0, apd_min=195.0, g_tm=0.22, apd_bz_ratio=0.66, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=5.0, snr_db=21.0, wander_amp=0.05, bad_lead=1, gain_std=0.0, seed=1108),
            ),
            dict(
                cid="R09_acute_lateral_elecshift",
                mesh_kw=dict(scale_xyz=(0.99, 1.01, 0.99), rot_deg=(-1.0, -2.0, 3.0), wall_scale=1.00),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="transmural", rad=2.2, decay=0.12, seed=109,
                ep=dict(cv_scale=0.96, apd_max=324.0, apd_min=185.0, g_tm=0.30, apd_bz_ratio=0.60, elec_dz_cm=1.8, global_gain=1.00),
                corr=dict(dt_shift_ms=3.0, snr_db=22.0, wander_amp=0.02, bad_lead=None, gain_std=0.0, seed=1109),
            ),
            dict(
                cid="R10_chronic_septal_hypertrophic",
                mesh_kw=dict(scale_xyz=(1.02, 1.02, 1.00), rot_deg=(6.0, -8.0, 8.0), wall_scale=1.22),
                scar_kind="single", aha=[2, 3, 8, 9, 14], tm_type="transmural", rad=2.4, decay=0.14, seed=110,
                ep=dict(cv_scale=0.84, apd_max=358.0, apd_min=200.0, g_tm=0.32, apd_bz_ratio=1.34, elec_dz_cm=0.0, global_gain=1.04),
                corr=dict(dt_shift_ms=-4.0, snr_db=20.0, wander_amp=0.04, bad_lead=None, gain_std=0.0, seed=1110),
            ),
            dict(
                cid="R11_chronic_antlat_dilated_badV2",
                mesh_kw=dict(scale_xyz=(1.14, 1.12, 1.08), rot_deg=(-4.0, 5.0, -5.0), wall_scale=0.84),
                scar_kind="single", aha=[1, 6, 7, 12, 13, 16], tm_type="transmural", rad=2.5, decay=0.13, seed=111,
                ep=dict(cv_scale=0.90, apd_max=344.0, apd_min=192.0, g_tm=0.18, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=0.96),
                corr=dict(dt_shift_ms=10.0, snr_db=21.0, wander_amp=0.06, bad_lead=3, gain_std=0.0, seed=1111),
            ),
            dict(
                cid="R12_bifocal_anterior_inferior",
                mesh_kw=dict(scale_xyz=(1.00, 1.00, 1.00), rot_deg=(1.0, -2.0, 2.0), wall_scale=1.00),
                scar_kind="bifocal", aha1=[1, 7, 13], aha2=[4, 10, 15], r1=2.0, r2=2.0, tm1="transmural", tm2="transmural", seed=112,
                ep=dict(cv_scale=1.00, apd_max=335.0, apd_min=190.0, g_tm=0.25, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=0.0, snr_db=22.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=1112),
            ),
            dict(
                cid="R13_healthy_slow_cv_long_qt",
                mesh_kw=dict(scale_xyz=(1.02, 1.00, 1.02), rot_deg=(3.0, -4.0, 2.0), wall_scale=1.05),
                scar_kind="healthy", seed=113,
                ep=dict(cv_scale=0.82, apd_max=370.0, apd_min=212.0, g_tm=0.36, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=1.06),
                corr=dict(dt_shift_ms=8.0, snr_db=20.0, wander_amp=0.08, bad_lead=None, gain_std=0.03, seed=1113),
            ),
            dict(
                cid="R14_healthy_fast_cv_badV3_shift",
                mesh_kw=dict(scale_xyz=(0.96, 0.98, 0.98), rot_deg=(-3.0, 3.0, -3.0), wall_scale=0.95),
                scar_kind="healthy", seed=114,
                ep=dict(cv_scale=1.17, apd_max=304.0, apd_min=176.0, g_tm=-0.05, apd_bz_ratio=1.30, elec_dz_cm=-1.5, global_gain=0.94),
                corr=dict(dt_shift_ms=-7.0, snr_db=21.0, wander_amp=0.05, bad_lead=4, gain_std=0.03, seed=1114),
            ),
            dict(
                cid="R15_chronic_postlat_subendo_noisy",
                mesh_kw=dict(scale_xyz=(1.01, 1.03, 0.99), rot_deg=(-5.0, 2.0, 4.0), wall_scale=1.02),
                scar_kind="single", aha=[4, 5, 10, 11, 15, 16], tm_type="subendo", rad=2.4, decay=0.25, seed=115,
                ep=dict(cv_scale=1.08, apd_max=320.0, apd_min=184.0, g_tm=0.28, apd_bz_ratio=1.28, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-9.0, snr_db=16.0, wander_amp=0.07, bad_lead=None, gain_std=0.06, seed=1115),
            ),
            dict(
                cid="R16_acute_bifocal_apical_lat_badV5",
                mesh_kw=dict(scale_xyz=(1.03, 1.01, 1.02), rot_deg=(2.0, -5.0, -2.0), wall_scale=0.98),
                scar_kind="bifocal", aha1=[6, 12], aha2=[14, 15, 17], r1=2.0, r2=2.0, tm1="transmural", tm2="transmural", seed=116,
                ep=dict(cv_scale=0.89, apd_max=348.0, apd_min=196.0, g_tm=0.24, apd_bz_ratio=0.64, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=6.0, snr_db=21.0, wander_amp=0.05, bad_lead=6, gain_std=0.0, seed=1116),
            ),
        ]
    elif suite == "unseen":
        # Fresh independent unseen-seed stress suite (different anatomies, AHA subsets, signs, bad leads, seeds!)
        return [
            dict(
                cid="U01_chronic_extant_transmural",
                mesh_kw=dict(scale_xyz=(1.04, 0.99, 1.03), rot_deg=(-3.0, 4.0, -2.0), wall_scale=0.97),
                scar_kind="single", aha=[1, 6, 7, 12, 13, 16], tm_type="transmural", rad=2.4, decay=0.13, seed=5101,
                ep=dict(cv_scale=0.93, apd_max=344.0, apd_min=196.0, g_tm=0.22, apd_bz_ratio=1.32, elec_dz_cm=0.0, global_gain=1.03),
                corr=dict(dt_shift_ms=5.0, snr_db=23.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=6101),
            ),
            dict(
                cid="U02_chronic_antlat_small_subendo",
                mesh_kw=dict(scale_xyz=(0.97, 1.03, 0.98), rot_deg=(4.0, -2.0, 3.0), wall_scale=1.04),
                scar_kind="single", aha=[1, 6, 7, 12], tm_type="subendo", rad=2.3, decay=0.26, seed=5102,
                ep=dict(cv_scale=1.13, apd_max=310.0, apd_min=178.0, g_tm=0.18, apd_bz_ratio=1.26, elec_dz_cm=0.0, global_gain=0.97),
                corr=dict(dt_shift_ms=-4.0, snr_db=22.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=6102),
            ),
            dict(
                cid="U03_chronic_infsept_subendo",
                mesh_kw=dict(scale_xyz=(1.01, 0.97, 1.02), rot_deg=(-4.0, 2.0, 5.0), wall_scale=1.06),
                scar_kind="single", aha=[3, 9, 14, 15], tm_type="subendo", rad=2.4, decay=0.24, seed=5103,
                ep=dict(cv_scale=0.85, apd_max=356.0, apd_min=202.0, g_tm=0.34, apd_bz_ratio=1.34, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=4.0, snr_db=21.0, wander_amp=0.04, bad_lead=None, gain_std=0.0, seed=6103),
            ),
            dict(
                cid="U04_chronic_lateral_wander_shift",
                mesh_kw=dict(scale_xyz=(1.02, 1.01, 0.97), rot_deg=(2.0, -5.0, -3.0), wall_scale=0.99),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="transmural", rad=2.3, decay=0.15, seed=5104,
                ep=dict(cv_scale=1.05, apd_max=322.0, apd_min=184.0, g_tm=0.26, apd_bz_ratio=1.28, elec_dz_cm=0.0, global_gain=0.98),
                corr=dict(dt_shift_ms=-9.0, snr_db=21.0, wander_amp=0.09, bad_lead=None, gain_std=0.0, seed=6104),
            ),
            dict(
                cid="U05_chronic_anterior_badV1",
                mesh_kw=dict(scale_xyz=(0.99, 1.02, 1.01), rot_deg=(3.0, 3.0, -4.0), wall_scale=1.01),
                scar_kind="single", aha=[1, 2, 7, 8, 13], tm_type="transmural", rad=2.4, decay=0.13, seed=5105,
                ep=dict(cv_scale=0.96, apd_max=338.0, apd_min=190.0, g_tm=0.24, apd_bz_ratio=1.32, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-5.0, snr_db=22.0, wander_amp=0.04, bad_lead=2, gain_std=0.0, seed=6105),
            ),
            dict(
                cid="U06_chronic_apical_subendo_gtshift",
                mesh_kw=dict(scale_xyz=(1.00, 0.96, 1.05), rot_deg=(-2.0, 5.0, 2.0), wall_scale=1.00),
                scar_kind="single", aha=[13, 14, 15, 16, 17], tm_type="subendo", rad=2.3, decay=0.25, seed=5106,
                ep=dict(cv_scale=1.08, apd_max=364.0, apd_min=208.0, g_tm=0.50, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=1.02),
                corr=dict(dt_shift_ms=8.0, snr_db=22.0, wander_amp=0.04, bad_lead=None, gain_std=0.0, seed=6106),
            ),
            dict(
                cid="U07_acute_inferior_transmural",
                mesh_kw=dict(scale_xyz=(0.98, 1.00, 1.02), rot_deg=(4.0, -3.0, -1.0), wall_scale=1.02),
                scar_kind="single", aha=[3, 4, 9, 10, 15], tm_type="transmural", rad=2.4, decay=0.14, seed=5107,
                ep=dict(cv_scale=1.04, apd_max=326.0, apd_min=186.0, g_tm=0.24, apd_bz_ratio=0.60, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=6.0, snr_db=21.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=6107),
            ),
            dict(
                cid="U08_acute_anterior_subendo_badI",
                mesh_kw=dict(scale_xyz=(1.02, 1.01, 0.99), rot_deg=(-3.0, -2.0, 4.0), wall_scale=1.03),
                scar_kind="single", aha=[1, 2, 7, 8, 13], tm_type="subendo", rad=2.4, decay=0.25, seed=5108,
                ep=dict(cv_scale=0.91, apd_max=348.0, apd_min=196.0, g_tm=0.20, apd_bz_ratio=0.64, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-5.0, snr_db=21.0, wander_amp=0.05, bad_lead=0, gain_std=0.0, seed=6108),
            ),
            dict(
                cid="U09_acute_inferolat_elecshift_neg",
                mesh_kw=dict(scale_xyz=(1.00, 0.99, 1.01), rot_deg=(1.0, 3.0, -3.0), wall_scale=1.00),
                scar_kind="single", aha=[4, 5, 10, 11, 16], tm_type="transmural", rad=2.3, decay=0.12, seed=5109,
                ep=dict(cv_scale=0.97, apd_max=320.0, apd_min=182.0, g_tm=0.28, apd_bz_ratio=0.62, elec_dz_cm=-1.7, global_gain=1.00),
                corr=dict(dt_shift_ms=-3.0, snr_db=22.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=6109),
            ),
            dict(
                cid="U10_chronic_lateral_hypertrophic",
                mesh_kw=dict(scale_xyz=(1.01, 1.03, 1.00), rot_deg=(-6.0, 7.0, -7.0), wall_scale=1.20),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="transmural", rad=2.4, decay=0.14, seed=5110,
                ep=dict(cv_scale=0.83, apd_max=362.0, apd_min=204.0, g_tm=0.30, apd_bz_ratio=1.34, elec_dz_cm=0.0, global_gain=0.96),
                corr=dict(dt_shift_ms=5.0, snr_db=20.0, wander_amp=0.04, bad_lead=None, gain_std=0.0, seed=6110),
            ),
            dict(
                cid="U11_chronic_inferior_dilated_badV6",
                mesh_kw=dict(scale_xyz=(1.13, 1.11, 1.09), rot_deg=(5.0, -4.0, 5.0), wall_scale=0.85),
                scar_kind="single", aha=[3, 4, 9, 10, 15], tm_type="transmural", rad=2.5, decay=0.13, seed=5111,
                ep=dict(cv_scale=0.92, apd_max=340.0, apd_min=190.0, g_tm=0.20, apd_bz_ratio=1.28, elec_dz_cm=0.0, global_gain=1.04),
                corr=dict(dt_shift_ms=-9.0, snr_db=21.0, wander_amp=0.06, bad_lead=7, gain_std=0.0, seed=6111),
            ),
            dict(
                cid="U12_bifocal_septal_lateral",
                mesh_kw=dict(scale_xyz=(1.00, 1.01, 0.99), rot_deg=(-2.0, 2.0, -1.0), wall_scale=1.00),
                scar_kind="bifocal", aha1=[2, 8, 9], aha2=[5, 11, 12], r1=2.0, r2=2.0, tm1="transmural", tm2="transmural", seed=5112,
                ep=dict(cv_scale=1.02, apd_max=332.0, apd_min=188.0, g_tm=0.25, apd_bz_ratio=1.32, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=0.0, snr_db=22.0, wander_amp=0.03, bad_lead=None, gain_std=0.0, seed=6112),
            ),
            dict(
                cid="U13_healthy_slow_cv_long_qt",
                mesh_kw=dict(scale_xyz=(0.98, 1.02, 1.03), rot_deg=(-4.0, 4.0, -2.0), wall_scale=1.06),
                scar_kind="healthy", seed=5113,
                ep=dict(cv_scale=0.81, apd_max=372.0, apd_min=214.0, g_tm=0.38, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=0.94),
                corr=dict(dt_shift_ms=-8.0, snr_db=20.0, wander_amp=0.08, bad_lead=None, gain_std=0.03, seed=6113),
            ),
            dict(
                cid="U14_healthy_fast_cv_badV4_shift",
                mesh_kw=dict(scale_xyz=(1.03, 0.97, 0.97), rot_deg=(3.0, -3.0, 4.0), wall_scale=0.94),
                scar_kind="healthy", seed=5114,
                ep=dict(cv_scale=1.18, apd_max=302.0, apd_min=174.0, g_tm=-0.05, apd_bz_ratio=1.30, elec_dz_cm=1.6, global_gain=1.05),
                corr=dict(dt_shift_ms=7.0, snr_db=21.0, wander_amp=0.05, bad_lead=5, gain_std=0.03, seed=6114),
            ),
            dict(
                cid="U15_chronic_septal_subendo_noisy",
                mesh_kw=dict(scale_xyz=(0.99, 1.02, 1.00), rot_deg=(4.0, -2.0, -4.0), wall_scale=1.01),
                scar_kind="single", aha=[2, 3, 8, 9, 14], tm_type="subendo", rad=2.4, decay=0.25, seed=5115,
                ep=dict(cv_scale=1.07, apd_max=318.0, apd_min=182.0, g_tm=0.26, apd_bz_ratio=1.30, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=9.0, snr_db=16.0, wander_amp=0.07, bad_lead=None, gain_std=0.06, seed=6115),
            ),
            dict(
                cid="U16_acute_bifocal_ant_inf_badV3",
                mesh_kw=dict(scale_xyz=(1.02, 0.99, 1.01), rot_deg=(-2.0, 4.0, 3.0), wall_scale=0.99),
                scar_kind="bifocal", aha1=[1, 7], aha2=[4, 10, 15], r1=2.0, r2=2.0, tm1="transmural", tm2="transmural", seed=5116,
                ep=dict(cv_scale=0.88, apd_max=350.0, apd_min=198.0, g_tm=0.24, apd_bz_ratio=0.62, elec_dz_cm=0.0, global_gain=1.00),
                corr=dict(dt_shift_ms=-6.0, snr_db=21.0, wander_amp=0.05, bad_lead=4, gain_std=0.0, seed=6116),
            ),
        ]
    elif suite == "simconf":
        # Brand-new 16-case simultaneous-confounder stress cohort strictly interior to CONTRACT.md Sec 4.2:
        # EVERY case combines non-zero elec_dz_cm, dt_shift_ms, per-lead gain jitter, respiratory wander, and 16-20 dB SNR!
        return [
            dict(
                cid="S01_healthy_hypertrophic_dz",
                mesh_kw=dict(scale_xyz=(0.97, 1.03, 1.02), rot_deg=(5.0, -6.0, 4.0), wall_scale=1.20),
                scar_kind="healthy", seed=8101,
                ep=dict(cv_scale=0.83, apd_max=366.0, apd_min=210.0, g_tm=0.40, apd_bz_ratio=1.30, elec_dz_cm=1.35, global_gain=1.06),
                corr=dict(dt_shift_ms=9.0, snr_db=18.0, wander_amp=0.07, bad_lead=None, gain_std=0.04, seed=9101),
            ),
            dict(
                cid="S02_healthy_dilated_dz_neg",
                mesh_kw=dict(scale_xyz=(1.12, 1.10, 1.07), rot_deg=(-6.0, 5.0, -4.0), wall_scale=0.84),
                scar_kind="healthy", seed=8102,
                ep=dict(cv_scale=1.16, apd_max=304.0, apd_min=176.0, g_tm=-0.08, apd_bz_ratio=1.30, elec_dz_cm=-1.65, global_gain=0.93),
                corr=dict(dt_shift_ms=-10.0, snr_db=18.0, wander_amp=0.08, bad_lead=None, gain_std=0.045, seed=9102),
            ),
            dict(
                cid="S03_healthy_v2_burst_dz",
                mesh_kw=dict(scale_xyz=(1.01, 0.98, 1.01), rot_deg=(3.0, 4.0, -5.0), wall_scale=1.02),
                scar_kind="healthy", seed=8103,
                ep=dict(cv_scale=0.91, apd_max=348.0, apd_min=196.0, g_tm=0.20, apd_bz_ratio=1.30, elec_dz_cm=0.95, global_gain=1.02),
                corr=dict(dt_shift_ms=6.0, snr_db=19.0, wander_amp=0.06, bad_lead=3, gain_std=0.035, seed=9103),
            ),
            dict(
                cid="S04_anterior_tm_chronic_dz",
                mesh_kw=dict(scale_xyz=(1.02, 1.00, 1.03), rot_deg=(-4.0, 5.0, 3.0), wall_scale=1.04),
                scar_kind="single", aha=[1, 2, 7, 8, 13, 14], tm_type="transmural", rad=2.35, decay=0.14, seed=8104,
                ep=dict(cv_scale=0.87, apd_max=352.0, apd_min=198.0, g_tm=0.26, apd_bz_ratio=1.32, elec_dz_cm=1.05, global_gain=1.04),
                corr=dict(dt_shift_ms=7.0, snr_db=18.0, wander_amp=0.06, bad_lead=None, gain_std=0.04, seed=9104),
            ),
            dict(
                cid="S05_inferior_tm_chronic_dz",
                mesh_kw=dict(scale_xyz=(0.98, 1.02, 0.98), rot_deg=(5.0, -4.0, -6.0), wall_scale=0.96),
                scar_kind="single", aha=[3, 4, 9, 10, 15], tm_type="transmural", rad=2.35, decay=0.13, seed=8105,
                ep=dict(cv_scale=1.12, apd_max=312.0, apd_min=180.0, g_tm=0.18, apd_bz_ratio=1.28, elec_dz_cm=-1.15, global_gain=0.96),
                corr=dict(dt_shift_ms=-8.0, snr_db=19.0, wander_amp=0.07, bad_lead=None, gain_std=0.04, seed=9105),
            ),
            dict(
                cid="S06_lateral_tm_chronic_dz",
                mesh_kw=dict(scale_xyz=(1.04, 1.01, 1.00), rot_deg=(-5.0, -5.0, 5.0), wall_scale=1.14),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="transmural", rad=2.35, decay=0.14, seed=8106,
                ep=dict(cv_scale=0.84, apd_max=360.0, apd_min=204.0, g_tm=0.32, apd_bz_ratio=1.35, elec_dz_cm=1.45, global_gain=1.03),
                corr=dict(dt_shift_ms=8.0, snr_db=18.0, wander_amp=0.07, bad_lead=None, gain_std=0.04, seed=9106),
            ),
            dict(
                cid="S07_septal_subendo_chronic_dz",
                mesh_kw=dict(scale_xyz=(1.02, 0.98, 1.02), rot_deg=(4.0, -3.0, 2.0), wall_scale=1.06),
                scar_kind="single", aha=[2, 3, 8, 9, 14], tm_type="subendo", rad=2.35, decay=0.25, seed=8107,
                ep=dict(cv_scale=0.94, apd_max=340.0, apd_min=194.0, g_tm=0.28, apd_bz_ratio=1.28, elec_dz_cm=-0.90, global_gain=0.97),
                corr=dict(dt_shift_ms=6.0, snr_db=18.0, wander_amp=0.06, bad_lead=None, gain_std=0.04, seed=9107),
            ),
            dict(
                cid="S08_inferolat_subendo_chronic_dz",
                mesh_kw=dict(scale_xyz=(0.99, 1.04, 1.01), rot_deg=(-3.0, 6.0, -4.0), wall_scale=1.02),
                scar_kind="single", aha=[4, 5, 10, 11, 15, 16], tm_type="subendo", rad=2.35, decay=0.25, seed=8108,
                ep=dict(cv_scale=1.08, apd_max=318.0, apd_min=182.0, g_tm=0.24, apd_bz_ratio=1.34, elec_dz_cm=1.25, global_gain=1.02),
                corr=dict(dt_shift_ms=-7.0, snr_db=18.0, wander_amp=0.07, bad_lead=None, gain_std=0.04, seed=9108),
            ),
            dict(
                cid="S09_apical_subendo_acute_dz",
                mesh_kw=dict(scale_xyz=(0.98, 0.99, 1.05), rot_deg=(6.0, -5.0, 3.0), wall_scale=0.97),
                scar_kind="single", aha=[13, 14, 15, 16, 17], tm_type="subendo", rad=2.30, decay=0.24, seed=8109,
                ep=dict(cv_scale=0.88, apd_max=354.0, apd_min=200.0, g_tm=0.48, apd_bz_ratio=0.64, elec_dz_cm=-1.25, global_gain=0.96),
                corr=dict(dt_shift_ms=-9.0, snr_db=18.0, wander_amp=0.07, bad_lead=None, gain_std=0.04, seed=9109),
            ),
            dict(
                cid="S10_anterior_tm_acute_dz",
                mesh_kw=dict(scale_xyz=(1.03, 1.01, 0.99), rot_deg=(-4.0, 3.0, 6.0), wall_scale=0.95),
                scar_kind="single", aha=[1, 2, 7, 8, 13], tm_type="transmural", rad=2.35, decay=0.14, seed=8110,
                ep=dict(cv_scale=1.14, apd_max=310.0, apd_min=178.0, g_tm=0.22, apd_bz_ratio=0.60, elec_dz_cm=-1.45, global_gain=1.04),
                corr=dict(dt_shift_ms=8.0, snr_db=18.0, wander_amp=0.06, bad_lead=None, gain_std=0.04, seed=9110),
            ),
            dict(
                cid="S11_lateral_tm_acute_dz",
                mesh_kw=dict(scale_xyz=(1.01, 0.97, 1.02), rot_deg=(3.0, -7.0, -3.0), wall_scale=1.08),
                scar_kind="single", aha=[5, 6, 11, 12, 16], tm_type="transmural", rad=2.30, decay=0.13, seed=8111,
                ep=dict(cv_scale=0.86, apd_max=362.0, apd_min=206.0, g_tm=0.30, apd_bz_ratio=0.65, elec_dz_cm=1.55, global_gain=0.95),
                corr=dict(dt_shift_ms=-6.0, snr_db=18.0, wander_amp=0.07, bad_lead=None, gain_std=0.045, seed=9111),
            ),
            dict(
                cid="S12_inferior_tm_acute_dz",
                mesh_kw=dict(scale_xyz=(1.00, 1.02, 1.00), rot_deg=(-2.0, 5.0, -5.0), wall_scale=1.01),
                scar_kind="single", aha=[3, 4, 9, 10, 14, 15], tm_type="transmural", rad=2.40, decay=0.14, seed=8112,
                ep=dict(cv_scale=1.05, apd_max=338.0, apd_min=192.0, g_tm=0.20, apd_bz_ratio=0.58, elec_dz_cm=-0.95, global_gain=1.02),
                corr=dict(dt_shift_ms=9.0, snr_db=19.0, wander_amp=0.06, bad_lead=None, gain_std=0.035, seed=9112),
            ),
            dict(
                cid="S13_bifocal_ant_inf_chronic_dz",
                mesh_kw=dict(scale_xyz=(1.01, 1.00, 1.01), rot_deg=(2.0, -3.0, 3.0), wall_scale=1.00),
                scar_kind="bifocal", aha1=[1, 7, 13], aha2=[4, 10, 15], r1=1.95, r2=1.95, tm1="transmural", tm2="transmural", seed=8113,
                ep=dict(cv_scale=0.92, apd_max=336.0, apd_min=190.0, g_tm=0.25, apd_bz_ratio=1.30, elec_dz_cm=0.80, global_gain=1.02),
                corr=dict(dt_shift_ms=7.0, snr_db=19.0, wander_amp=0.06, bad_lead=None, gain_std=0.035, seed=9113),
            ),
            dict(
                cid="S14_bifocal_lat_inf_acute_dz",
                mesh_kw=dict(scale_xyz=(1.02, 0.99, 1.01), rot_deg=(-3.0, 4.0, -2.0), wall_scale=0.99),
                scar_kind="bifocal", aha1=[6, 12], aha2=[3, 9, 15], r1=1.95, r2=1.95, tm1="transmural", tm2="transmural", seed=8114,
                ep=dict(cv_scale=1.08, apd_max=324.0, apd_min=185.0, g_tm=0.24, apd_bz_ratio=0.62, elec_dz_cm=-1.05, global_gain=0.98),
                corr=dict(dt_shift_ms=-7.0, snr_db=19.0, wander_amp=0.06, bad_lead=None, gain_std=0.035, seed=9114),
            ),
            dict(
                cid="S15_ant_v3_burst_extreme_dz",
                mesh_kw=dict(scale_xyz=(0.98, 1.03, 1.01), rot_deg=(-6.0, 6.0, -4.0), wall_scale=1.05),
                scar_kind="single", aha=[1, 2, 7, 8, 13, 14], tm_type="transmural", rad=2.40, decay=0.14, seed=8115,
                ep=dict(cv_scale=0.84, apd_max=358.0, apd_min=204.0, g_tm=0.24, apd_bz_ratio=1.33, elec_dz_cm=-1.80, global_gain=1.05),
                corr=dict(dt_shift_ms=-11.0, snr_db=16.0, wander_amp=0.09, bad_lead=4, gain_std=0.055, seed=9115),
            ),
            dict(
                cid="S16_inferolat_ii_burst_extreme_dz",
                mesh_kw=dict(scale_xyz=(1.05, 1.02, 0.98), rot_deg=(6.0, -5.0, 5.0), wall_scale=0.90),
                scar_kind="single", aha=[4, 5, 10, 11, 16], tm_type="transmural", rad=2.40, decay=0.13, seed=8116,
                ep=dict(cv_scale=1.16, apd_max=304.0, apd_min=176.0, g_tm=0.20, apd_bz_ratio=0.62, elec_dz_cm=1.80, global_gain=0.94),
                corr=dict(dt_shift_ms=11.0, snr_db=16.0, wander_amp=0.09, bad_lead=1, gain_std=0.055, seed=9116),
            ),
        ]
    else:
        raise ValueError(f"Unknown suite: {suite}")


def verify_part_a_forward(suite_cases, tmpdir):
    """Part A: Direct verification of repaired cardiac_dt.simulation forward engine parity & speed."""
    # Test on 3 diverse cases (healthy, chronic subendo, acute transmural with elec_dz)
    test_indices = [12, 1, 8]
    max_lat_mae = 0.0
    max_apd_mae = 0.0
    max_ecg_diff = 0.0
    timings_ms = []

    for idx in test_indices:
        c = suite_cases[idx]
        cdir = c["case_dir"]
        f_out = os.path.join(tmpdir, f"part_a_{c['cid']}")
        scar_path = os.path.join(tmpdir, f"gt_scar_{c['cid']}.npy")
        ep_path = os.path.join(tmpdir, f"gt_ep_{c['cid']}.json")
        np.save(scar_path, c["gt_mask"])
        with open(ep_path, "w", encoding="utf-8") as f:
            json.dump(c["gt_ep"], f)
        subprocess.run(
            [
                sys.executable, "/workspace/cli.py", "forward",
                "--case-dir", cdir, "--scar-mask", scar_path,
                "--params-json", ep_path, "--out-dir", f_out,
            ],
            check=True,
        )
        lat = np.load(os.path.join(f_out, "lat.npy"))
        apd = np.load(os.path.join(f_out, "apd.npy"))
        ecg = np.load(os.path.join(f_out, "ecg.npy"))
        with open(os.path.join(f_out, "forward_stats.json"), "r", encoding="utf-8") as f:
            st = json.load(f)
        max_lat_mae = max(max_lat_mae, float(np.mean(np.abs(lat - c["ref_lat"]))))
        max_apd_mae = max(max_apd_mae, float(np.mean(np.abs(apd - c["ref_apd"]))))
        max_ecg_diff = max(max_ecg_diff, float(np.max(np.abs(ecg - c["ref_ecg_clean"]))))
        timings_ms.append(float(st["elapsed_ms"]))

    # Also test in-process steady-state forward call latency (amortizing mesh/MS setup, as during inverse optimization!)
    from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
    from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
    from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
    from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
    from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
    from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params

    c_bench = suite_cases[1]
    p_bench = resolve_forward_params(c_bench["gt_ep"])
    ms_dict = get_shared_ms_dictionary(100, 450, 480)
    geom = EikonalGeometry_withScar(c_bench["mesh"])
    geom.set_scar_mask(c_bench["gt_mask"])
    prop = EikonalDjikstraTet_withScar(geometry=geom, scar_scale=p_bench["scar_cv_scale"], border_zone_scale=p_bench["bz_cv_scale"])
    ep_m = ElectrophysiologyAPDmap(cellular_model=ms_dict, propagation_model=prop, apd_bz_nz_ratio=p_bench["apd_bz_ratio"], scar_vm_scale=p_bench["scar_vm_scale"], cycle_length=480)
    ecg_m = PseudoEcgTetFromVM(geom.get_electrode_xyz(), geom.get_node_xyz(), geom.get_tetra(), geom.get_tetra_centre(), mv_gain_scale=c_bench["mv_gain_scale"])
    sim_m = SimulateECG(ecg_m, ep_m)
    sim_m.simulate_particle(p_bench)  # warmup
    t0 = time.perf_counter()
    for _ in range(5):
        sim_m.simulate_particle(p_bench)
    steady_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    passed = (max_lat_mae < 1e-3) and (max_apd_mae < 1e-3) and (max_ecg_diff < 1e-4) and (steady_ms < 80.0)
    return {
        "passed": passed,
        "max_lat_mae": max_lat_mae,
        "max_apd_mae": max_apd_mae,
        "max_ecg_diff": max_ecg_diff,
        "steady_ms": steady_ms,
    }


DUAL_LOCK_THRESHOLDS = {
    # Part B pooled competing axes (5 axes)
    "mean_dice_scar_mi": (">=", 0.750),
    "mean_dice_bz_mi": (">=", 0.630),
    "mean_tm_mae_mi": ("<=", 0.032),
    "mean_ep_comp_err": ("<=", 0.192),
    "mean_fwd_nrmse": ("<=", 0.112),
    # Part B per-regime worst-case ceilings (5 locks)
    "min_dice_scar_mi": (">=", 0.500),
    "max_tm_mae_mi": ("<=", 0.105),
    "max_ep_comp_err": ("<=", 0.580),
    "max_fwd_nrmse": ("<=", 0.340),
    "phenotype_acc_mi": (">=", 0.920),
    # Hard clinical & physical safety invariants (4 locks)
    "total_rv_fp": ("==", 0),
    "max_bz_viol": ("<=", 0.0),
    "max_healthy_burden": ("<=", 0.010),
    "max_self_cons": ("<=", 1e-4),
}


def evaluate_dual_lock(summary):
    """Apply exact Dual-Lock grading gates and compute relative headroom % on each axis."""
    checks = {}
    all_passed = bool(summary["part_a"]["passed"])
    checks["part_a_forward"] = {
        "passed": bool(summary["part_a"]["passed"]),
        "steady_ms": summary["part_a"]["steady_ms"],
        "max_lat_mae": summary["part_a"]["max_lat_mae"],
        "max_apd_mae": summary["part_a"]["max_apd_mae"],
        "max_ecg_diff": summary["part_a"]["max_ecg_diff"],
    }

    for k, (op, thresh) in DUAL_LOCK_THRESHOLDS.items():
        val = float(summary[k])
        if op == ">=":
            ok = val >= thresh
            headroom_pct = 100.0 * (val - thresh) / thresh if thresh > 0 else 0.0
        elif op == "<=":
            ok = val <= thresh
            headroom_pct = 100.0 * (thresh - val) / thresh if thresh > 0 else (100.0 if ok else -100.0)
        elif op == "==":
            ok = (val == thresh)
            headroom_pct = 0.0 if ok else -100.0
        else:
            raise ValueError(op)
        checks[k] = {
            "value": val,
            "op": op,
            "threshold": thresh,
            "passed": bool(ok),
            "headroom_pct": float(headroom_pct),
        }
        if not ok:
            all_passed = False

    # Count regimes violating any per-regime lock
    failed_regimes = []
    for r in summary["rows"]:
        reasons = []
        if r["scar_kind"] != "healthy":
            if r["dice_scar"] < 0.500:
                reasons.append("dice_scar")
            if r["tm_mae"] > 0.105:
                reasons.append("tm_mae")
            if not r["phenotype_ok"]:
                reasons.append("phenotype")
        else:
            if r["scar_burden_pred"] > 0.010:
                reasons.append("healthy_fp")
        if r["ep_comp_err"] > 0.580:
            reasons.append("ep_comp_err")
        if r["fwd_nrmse"] > 0.340:
            reasons.append("fwd_nrmse")
        if r["self_cons"] > 1e-4:
            reasons.append("self_cons")
        if r["rv_fp_count"] > 0:
            reasons.append("rv_fp")
        if r["bz_viol"] > 0.0:
            reasons.append("bz_viol")
        if reasons:
            failed_regimes.append({"cid": r["cid"], "reasons": reasons})

    return {
        "overall_passed": bool(all_passed),
        "reward": 1.0 if all_passed else 0.0,
        "failed_check_names": [k for k, v in checks.items() if not v["passed"]],
        "failed_regime_count": len(failed_regimes),
        "failed_regimes": failed_regimes,
        "checks": checks,
    }


def run_evaluation(suite="dev", thresholds=None):
    specs = build_regime_specs(suite)
    with tempfile.TemporaryDirectory() as tmpdir:
        cases_root = os.path.join(tmpdir, "cases")
        out_root = os.path.join(tmpdir, "outputs")
        manifest = {"cases": []}
        suite_cases = []

        for sp in specs:
            mesh = build_biventricular_mesh(**sp["mesh_kw"])
            mv_scale = compute_canonical_mv_gain(mesh)
            if sp["scar_kind"] == "healthy":
                gt_mask = np.zeros(mesh["xyz"].shape[0], dtype=np.int32)
            elif sp["scar_kind"] == "single":
                gt_mask = make_scar_mask(
                    mesh, sp["aha"], transmural_type=sp["tm_type"],
                    radius_cm=sp["rad"], decay=sp["decay"], bz_radius_cm=0.85, seed=sp["seed"],
                )
            else:
                gt_mask = make_bifocal_scar(
                    mesh, sp["aha1"], sp["aha2"], r1=sp["r1"], r2=sp["r2"],
                    tm1=sp["tm1"], tm2=sp["tm2"], bz_radius_cm=0.85, seed=sp["seed"],
                )
            ref_lat, ref_apd, _, ref_ecg_clean, _ = reference_forward_simulate(
                mesh, gt_mask, sp["ep"], mv_gain_scale=mv_scale
            )
            ecg_obs = corrupt_ecg_signal(ref_ecg_clean, **sp["corr"])
            cdir = os.path.join(cases_root, sp["cid"])
            save_case(cdir, sp["cid"], mesh, ecg_obs, mv_scale, bz_radius_cm=0.85, save_truth=False)
            manifest["cases"].append({"case_id": sp["cid"], "case_dir": cdir})
            suite_cases.append({
                "cid": sp["cid"], "case_dir": cdir, "mesh": mesh, "mv_gain_scale": mv_scale,
                "scar_kind": sp["scar_kind"], "gt_mask": gt_mask, "gt_ep": sp["ep"],
                "ref_lat": ref_lat, "ref_apd": ref_apd, "ref_ecg_clean": ref_ecg_clean,
            })

        part_a = verify_part_a_forward(suite_cases, tmpdir)
        print(
            f"[PART A FORWARD ({suite})] passed={part_a['passed']} | LAT_MAE={part_a['max_lat_mae']:.3e} "
            f"APD_MAE={part_a['max_apd_mae']:.3e} ECG_MAX={part_a['max_ecg_diff']:.3e} steady={part_a['steady_ms']:.1f}ms"
        )

        manifest_path = os.path.join(tmpdir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, "/workspace/cli.py", "infer-batch", "--manifest", manifest_path, "--out-root", out_root],
            check=True,
        )
        total_infer_sec = time.perf_counter() - t0

        rows = []
        for c in suite_cases:
            odir = os.path.join(out_root, c["cid"])
            pred = np.load(os.path.join(odir, "node_labels.npy")).astype(np.int32)
            with open(os.path.join(odir, "ep_params.json"), "r", encoding="utf-8") as f:
                ep_pred = json.load(f)
            ecg_pred_reported = np.load(os.path.join(odir, "ecg_reconstructed.npy")).astype(np.float64)

            dices = compute_dice_scores(pred, c["gt_mask"])
            aha_res = evaluate_aha_localization(pred, c["gt_mask"], c["mesh"]["xyz"], c["mesh"]["aha"])
            pen_pred = compute_anatomical_penalties(pred, c["mesh"]["xyz"], c["mesh"]["tv"], c["mesh"]["tm"])
            pen_gt = compute_anatomical_penalties(c["gt_mask"], c["mesh"]["xyz"], c["mesh"]["tv"], c["mesh"]["tm"])
            bz_viol = check_bz_halo_consistency(pred, c["mesh"]["xyz"], c["mesh"]["tv"], bz_radius_cm=0.85)

            # Independent grader re-simulation through exact reference physics engine!
            _, _, _, ecg_resim, _ = reference_forward_simulate(
                c["mesh"], pred, ep_pred, mv_gain_scale=c["mv_gain_scale"]
            )
            fwd_nrmse = calculate_ecg_nrmse(ecg_resim, c["ref_ecg_clean"])
            self_consistency = calculate_ecg_nrmse(ecg_pred_reported, ecg_resim)

            cv_err = abs(float(ep_pred["cv_scale"]) - float(c["gt_ep"]["cv_scale"]))
            apd_err = abs(float(ep_pred["apd_max"]) - float(c["gt_ep"]["apd_max"]))
            bzr_err = abs(float(ep_pred["apd_bz_ratio"]) - float(c["gt_ep"]["apd_bz_ratio"])) if c["scar_kind"] != "healthy" else 0.0
            is_acute_gt = float(c["gt_ep"]["apd_bz_ratio"]) < 0.90
            is_acute_pred = float(ep_pred["apd_bz_ratio"]) < 0.95
            phenotype_ok = True if c["scar_kind"] == "healthy" else (is_acute_gt == is_acute_pred)
            tm_err = abs(pen_pred["mean_scar_tm"] - pen_gt["mean_scar_tm"]) if c["scar_kind"] != "healthy" else 0.0

            # Normalized EP composite error: CV_err/0.10 + APD_max_err/30.0 + (BZ_ratio_err/0.25 if MI)
            if c["scar_kind"] == "healthy":
                ep_comp_err = 0.5 * (cv_err / 0.10) + 0.5 * (apd_err / 30.0)
            else:
                ep_comp_err = (cv_err / 0.10 + apd_err / 30.0 + bzr_err / 0.25) / 3.0

            row = {
                "cid": c["cid"],
                "scar_kind": c["scar_kind"],
                "dice_scar": dices["scar"],
                "dice_bz": dices["bz"],
                "aha_score": aha_res["aha_score"],
                "tm_mae": tm_err,
                "fwd_nrmse": fwd_nrmse,
                "self_cons": self_consistency,
                "cv_err": cv_err,
                "apd_err": apd_err,
                "bzr_err": bzr_err,
                "ep_comp_err": ep_comp_err,
                "phenotype_ok": phenotype_ok,
                "rv_fp_count": pen_pred["rv_fp_count"],
                "bz_viol": bz_viol,
                "scar_burden_pred": pen_pred["scar_burden"],
                "scar_burden_gt": pen_gt["scar_burden"],
            }
            rows.append(row)
            print(
                f"{row['cid']:36s} | Ds={row['dice_scar']:.3f} Dbz={row['dice_bz']:.3f} "
                f"AHA={row['aha_score']:.3f} tmE={row['tm_mae']:.3f} | "
                f"fECG={row['fwd_nrmse']:.3f} sC={row['self_cons']:.3f} | "
                f"EPe={row['ep_comp_err']:.3f} ph={int(row['phenotype_ok'])} | "
                f"RV={row['rv_fp_count']} bzv={row['bz_viol']:.2f} b={100*row['scar_burden_pred']:4.1f}/{100*row['scar_burden_gt']:4.1f}%"
            )

        mi_rows = [r for r in rows if r["scar_kind"] != "healthy"]
        h_rows = [r for r in rows if r["scar_kind"] == "healthy"]

        summary = {
            "suite": suite,
            "total_infer_sec": total_infer_sec,
            "part_a": part_a,
            "mean_dice_scar_mi": float(np.mean([r["dice_scar"] for r in mi_rows])),
            "min_dice_scar_mi": float(np.min([r["dice_scar"] for r in mi_rows])),
            "mean_dice_bz_mi": float(np.mean([r["dice_bz"] for r in mi_rows])),
            "min_dice_bz_mi": float(np.min([r["dice_bz"] for r in mi_rows])),
            "mean_aha_mi": float(np.mean([r["aha_score"] for r in mi_rows])),
            "min_aha_mi": float(np.min([r["aha_score"] for r in mi_rows])),
            "mean_tm_mae_mi": float(np.mean([r["tm_mae"] for r in mi_rows])),
            "max_tm_mae_mi": float(np.max([r["tm_mae"] for r in mi_rows])),
            "mean_ep_comp_err": float(np.mean([r["ep_comp_err"] for r in rows])),
            "max_ep_comp_err": float(np.max([r["ep_comp_err"] for r in rows])),
            "phenotype_acc_mi": float(np.mean([1.0 if r["phenotype_ok"] else 0.0 for r in mi_rows])),
            "mean_fwd_nrmse": float(np.mean([r["fwd_nrmse"] for r in rows])),
            "max_fwd_nrmse": float(np.max([r["fwd_nrmse"] for r in rows])),
            "max_self_cons": float(np.max([r["self_cons"] for r in rows])),
            "total_rv_fp": int(sum(r["rv_fp_count"] for r in rows)),
            "max_bz_viol": float(np.max([r["bz_viol"] for r in rows])),
            "max_healthy_burden": float(np.max([r["scar_burden_pred"] for r in h_rows])),
            "rows": rows,
        }
        summary["dual_lock"] = evaluate_dual_lock(summary)
        print("\n=== AGGREGATE SUMMARY & DUAL-LOCK VERDICT ===")
        for k, v in summary.items():
            if k not in ("rows", "part_a", "dual_lock"):
                print(f"  {k:24s}: {v}")
        dl = summary["dual_lock"]
        print(f"\n  OVERALL VERDICT         : {'PASS (reward=1.0)' if dl['overall_passed'] else 'FAIL (reward=0.0)'}")
        print(f"  FAILED CHECKS ({len(dl['failed_check_names']):2d})       : {dl['failed_check_names']}")
        print(f"  FAILED REGIMES ({dl['failed_regime_count']:2d}/16)   : {[x['cid'] for x in dl['failed_regimes']]}")
        for k, cinfo in dl["checks"].items():
            if k == "part_a_forward":
                print(f"    [PART A] {'PASS' if cinfo['passed'] else 'FAIL'} steady={cinfo['steady_ms']:.1f}ms")
            else:
                tag = "PASS" if cinfo["passed"] else "FAIL"
                print(f"    [{tag}] {k:22s}: {cinfo['value']:.4f} {cinfo['op']} {cinfo['threshold']:.4f} (headroom={cinfo['headroom_pct']:+5.1f}%)")
        return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["dev", "unseen", "simconf"], default="dev")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    res = run_evaluation(suite=args.suite)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
