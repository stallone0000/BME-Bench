"""Fifth-pass calibration: dialing all 4 regimes squarely into 17-22% headroom on all 25 SLA cells."""
import time
import numpy as np
import torch
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/work")
from sim_calibrate_v4 import run_calib

if __name__ == "__main__":
    CFGS = {
        # Regime 1 (LIMIT: [0.568, 0.621, 0.556, 0.581, 0.515]) -> target PM ~ [0.455, 0.497, 0.445, 0.465, 0.412]
        # Heavy carryover + high burst + correlated cov + strong shift/HMM
        1: dict(
            dk_choices=[(5, 2), (6, 2), (5, 3)],
            n_range=(3, 5),
            w_scale=0.14, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.62,
            act_lo=3, act_hi=7,
            dir_scale=0.68, dir_coherence=0.45,
            prec_mu=-1.1, prec_sd=0.8,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(1.5, 4.0),
            re_r2_range=(0.12, 0.30),
            tf_rho_range=(0.2, 0.65),
            drop_range=(0.12, 0.25), eval_drop_range=(0.05, 0.15),
            start_conc=0.20,
            bridge_stay=(0.90, 0.97), move_stay=(0.88, 0.96),
            zero_trans_prob=0.25,
            retain_range=(0.62, 0.88),
            keep_range=(0.92, 0.98),
            shift_scale=1.15,
            burst_range=(0.18, 0.26),
            noise_sd_range=(0.25, 0.36),
            cov_rho_range=(0.68, 0.86),
        ),
        # Regime 2 (LIMIT: [0.431, 0.474, 0.415, 0.442, 0.371]) -> target PM ~ [0.345, 0.379, 0.332, 0.354, 0.297]
        # Severe dropout + tight TF->RE + unsticky scrambling + coherent motif prior
        2: dict(
            dk_choices=[(5, 2), (6, 2), (4, 2), (7, 2)],
            n_range=(3, 5),
            w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
            act_lo=3, act_hi=7,
            dir_scale=0.68, dir_coherence=0.80,
            prec_mu=-1.3, prec_sd=1.0,
            motif_density=0.85, isolated_prob=0.15,
            smooth_range=(4.0, 8.5),
            re_r2_range=(0.93, 0.985),
            tf_rho_range=(0.65, 0.88),
            drop_range=(0.35, 0.52), eval_drop_range=(0.06, 0.16),
            start_conc=1.5,
            bridge_stay=(0.08, 0.22), move_stay=(0.08, 0.22),
            zero_trans_prob=0.25,
            retain_range=(0.50, 0.78),
            keep_range=(0.82, 0.94),
            shift_scale=0.75,
            burst_range=(0.14, 0.22),
            noise_sd_range=(0.33, 0.48),
            cov_rho_range=(0.55, 0.80),
        ),
        # Regime 3 (LIMIT: [0.497, 0.545, 0.468, 0.497, 0.445]) -> target PM ~ [0.398, 0.436, 0.374, 0.398, 0.356]
        # Concentrated start + very sticky cross-release HMM + weak TF->RE + strong shift + high cov_rho + heavy carryover
        3: dict(
            dk_choices=[(5, 2), (6, 2), (4, 3), (7, 2)],
            n_range=(2, 4),
            w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
            act_lo=3, act_hi=7,
            dir_scale=0.68, dir_coherence=0.40,
            prec_mu=-1.1, prec_sd=0.8,
            motif_density=0.70, isolated_prob=0.15,
            smooth_range=(1.0, 3.0),
            re_r2_range=(0.02, 0.08),
            tf_rho_range=(-0.45, 0.55),
            drop_range=(0.10, 0.22), eval_drop_range=(0.05, 0.15),
            start_conc=0.06,
            bridge_stay=(0.95, 0.99), move_stay=(0.94, 0.985),
            zero_trans_prob=0.35,
            retain_range=(0.58, 0.85),
            keep_range=(0.96, 0.995),
            shift_scale=1.35,
            burst_range=(0.16, 0.25),
            noise_sd_range=(0.30, 0.43),
            cov_rho_range=(0.76, 0.90),
        ),
        # Regime 4 (LIMIT: [0.353, 0.377, 0.329, 0.345, 0.315]) -> target PM ~ [0.282, 0.302, 0.263, 0.276, 0.252]
        # Full domain spread (d up to 11, k up to 4) + sharper precision + coupled stresses
        4: dict(
            dk_choices=[(6, 2), (7, 2), (8, 1), (9, 1), (10, 1), (11, 1), (4, 3), (5, 4)],
            n_range=(3, 5),
            w_scale=0.13, b_scale=0.12, v_scale=0.35, c_scale=0.10, u_scale=0.60,
            act_lo=4, act_hi=8,
            dir_scale=0.68, dir_coherence=0.55,
            prec_mu=-1.2, prec_sd=0.9,
            motif_density=0.75, isolated_prob=0.15,
            smooth_range=(2.0, 4.5),
            re_r2_range=(0.35, 0.65),
            tf_rho_range=(0.25, 0.70),
            drop_range=(0.15, 0.28), eval_drop_range=(0.05, 0.15),
            start_conc=0.25,
            bridge_stay=(0.88, 0.96), move_stay=(0.88, 0.96),
            zero_trans_prob=0.25,
            retain_range=(0.58, 0.84),
            keep_range=(0.92, 0.98),
            shift_scale=1.10,
            burst_range=(0.16, 0.24),
            noise_sd_range=(0.36, 0.52),
            cov_rho_range=(0.70, 0.88),
        ),
    }
    run_calib(CFGS, n_streams=160, seed=5050)
