"""Independent synthetic 12-lead ECG + PPG telemetry generator for hidden verification.

Implements 12 distinct acquisition regimes (24 independent subjects x 48 query beats each)
strictly honoring every physical, temporal, gain, artifact, and packet-loss specification
in CONTRACT.md.
"""

from __future__ import annotations

import numpy as np
import torch
from network.backbone import encode

NUM_SAMPLES = 200
NUM_PATCHES = 8
PATCH_SIZE = 25
EFFORT_GRID = np.linspace(-1.0, 1.0, 9, dtype=np.float64)

# Canonical 3D torso lead-field vectors for leads I, II, and V1..V6.
# Leads III, aVR, aVL, aVF are derived identically from I and II per Einthoven/Goldberger.
_BASE_I = np.array([0.92, 0.14, -0.08], dtype=np.float64)
_BASE_II = np.array([0.44, 0.88, -0.06], dtype=np.float64)
_BASE_V = np.array([
    [-0.48, -0.08, 0.72],   # V1
    [-0.18, -0.04, 0.96],   # V2
    [0.18, 0.10, 0.94],     # V3
    [0.56, 0.22, 0.72],     # V4
    [0.82, 0.24, 0.34],     # V5
    [0.90, 0.20, -0.04],    # V6
], dtype=np.float64)

REGIME_SPECS = [
    {
        "name": "regime_00_baseline_multilead",
        "description": "3 electrical leads + PPG, moderate variation, mild noise and low packet loss",
        "channel_sets": [[0, 1, 10], [0, 7, 10], [1, 7, 10]],
        "p1_prob": 0.45,
        "effort_range": (-1.0, 1.0),
        "dt_max": 6.5,
        "sqrs_dev": 0.14,
        "dT_max": 7.5,
        "dppg_max": 3.5,
        "amp_dev": 0.045,
        "gain_mode": "moderate",
        "beat_gain_sd": 0.010,
        "bw_max": 0.045,
        "noise_sd": 0.010,
        "mains_max": 0.015,
        "transient_prob": 0.12,
        "transient_amp": (0.20, 0.45),
        "loss_mode": "mild",
    },
    {
        "name": "regime_01_single_lead_I_ppg",
        "description": "Single limb lead I + PPG only, strong spatial underdetermination",
        "channel_sets": [[0]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 7.5,
        "sqrs_dev": 0.16,
        "dT_max": 8.0,
        "dppg_max": 4.0,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.010,
        "bw_max": 0.050,
        "noise_sd": 0.010,
        "mains_max": 0.015,
        "transient_prob": 0.15,
        "transient_amp": (0.22, 0.50),
        "loss_mode": "low_single",
    },
    {
        "name": "regime_02_single_lead_V2_ppg",
        "description": "Single precordial lead V2 + PPG only, limb recovery from calibration dipole",
        "channel_sets": [[7]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 7.5,
        "sqrs_dev": 0.16,
        "dT_max": 8.0,
        "dppg_max": 4.0,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.010,
        "bw_max": 0.050,
        "noise_sd": 0.010,
        "mains_max": 0.015,
        "transient_prob": 0.15,
        "transient_amp": (0.22, 0.50),
        "loss_mode": "low_single",
    },
    {
        "name": "regime_03_single_lead_V5_gain",
        "description": "Single lateral lead V5 + PPG with strong subject gain deviations",
        "channel_sets": [[10]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 7.5,
        "sqrs_dev": 0.16,
        "dT_max": 8.0,
        "dppg_max": 4.0,
        "amp_dev": 0.050,
        "gain_mode": "extreme",
        "beat_gain_sd": 0.012,
        "bw_max": 0.055,
        "noise_sd": 0.011,
        "mains_max": 0.018,
        "transient_prob": 0.15,
        "transient_amp": (0.22, 0.50),
        "loss_mode": "low_single",
    },
    {
        "name": "regime_04_heavy_qrs_packet_loss",
        "description": "2 ECG + PPG with high packet loss targeting QRS patches (p=2,3)",
        "channel_sets": [[0, 7], [1, 10], [0, 10], [1, 7]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 8.0,
        "sqrs_dev": 0.18,
        "dT_max": 8.5,
        "dppg_max": 4.0,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.011,
        "bw_max": 0.055,
        "noise_sd": 0.012,
        "mains_max": 0.018,
        "transient_prob": 0.18,
        "transient_amp": (0.25, 0.55),
        "loss_mode": "qrs_heavy",
    },
    {
        "name": "regime_05_burst_multichannel_dropout",
        "description": "2-3 ECG + PPG with multi-packet contiguous bursts including full-QRS dropout",
        "channel_sets": [[0, 1, 7], [0, 1, 10], [1, 7, 10], [0, 7]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 8.0,
        "sqrs_dev": 0.18,
        "dT_max": 8.5,
        "dppg_max": 4.0,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.011,
        "bw_max": 0.055,
        "noise_sd": 0.012,
        "mains_max": 0.018,
        "transient_prob": 0.18,
        "transient_amp": (0.25, 0.55),
        "loss_mode": "burst",
    },
    {
        "name": "regime_06_severe_gain_calibration",
        "description": "2 ECG + PPG with extreme subject channel gain bias near +/-20%",
        "channel_sets": [[0, 1], [1, 10], [0, 7], [7, 10]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 8.0,
        "sqrs_dev": 0.18,
        "dT_max": 9.0,
        "dppg_max": 4.5,
        "amp_dev": 0.050,
        "gain_mode": "extreme",
        "beat_gain_sd": 0.015,
        "bw_max": 0.060,
        "noise_sd": 0.012,
        "mains_max": 0.020,
        "transient_prob": 0.18,
        "transient_amp": (0.25, 0.55),
        "loss_mode": "moderate",
    },
    {
        "name": "regime_07_extreme_timing_qrs_warp",
        "description": "2 ECG + PPG with full +/-10 sample shift, +/-25% QRS scaling, +/-12 T shift",
        "channel_sets": [[0, 10], [1, 7], [0, 1], [7, 10]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 10.0,
        "sqrs_dev": 0.25,
        "dT_max": 12.0,
        "dppg_max": 5.5,
        "amp_dev": 0.050,
        "gain_mode": "standard",
        "beat_gain_sd": 0.012,
        "bw_max": 0.055,
        "noise_sd": 0.012,
        "mains_max": 0.018,
        "transient_prob": 0.18,
        "transient_amp": (0.25, 0.55),
        "loss_mode": "moderate",
    },
    {
        "name": "regime_08_severe_baseline_and_mains",
        "description": "2 ECG + PPG with strong slow baseline wander and 50/60 Hz mains pickup",
        "channel_sets": [[0, 1], [0, 10], [1, 7], [7, 10]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 8.0,
        "sqrs_dev": 0.18,
        "dT_max": 9.0,
        "dppg_max": 4.5,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.012,
        "bw_max": 0.115,
        "noise_sd": 0.016,
        "mains_max": 0.042,
        "transient_prob": 0.15,
        "transient_amp": (0.25, 0.50),
        "loss_mode": "moderate",
    },
    {
        "name": "regime_09_contact_transients_motion",
        "description": "2-3 ECG + PPG with frequent localized contact spikes and motion pops",
        "channel_sets": [[0, 1, 7], [0, 1, 10], [1, 7, 10], [0, 10]],
        "p1_prob": 0.50,
        "effort_range": (-1.0, 1.0),
        "dt_max": 8.0,
        "sqrs_dev": 0.18,
        "dT_max": 9.0,
        "dppg_max": 4.5,
        "amp_dev": 0.048,
        "gain_mode": "standard",
        "beat_gain_sd": 0.012,
        "bw_max": 0.065,
        "noise_sd": 0.015,
        "mains_max": 0.022,
        "transient_prob": 0.55,
        "transient_amp": (0.35, 0.90),
        "loss_mode": "moderate",
    },
    {
        "name": "regime_10_conduction_shift_st_stress",
        "description": "2 ECG + PPG with elevated pattern-1 delayed conduction, ST stress, full T/PPG shift",
        "channel_sets": [[0, 1], [1, 10], [0, 7], [7, 10]],
        "p1_prob": 0.65,
        "effort_range": (-1.0, 1.0),
        "dt_max": 9.0,
        "sqrs_dev": 0.22,
        "dT_max": 12.0,
        "dppg_max": 6.0,
        "amp_dev": 0.050,
        "gain_mode": "standard",
        "beat_gain_sd": 0.012,
        "bw_max": 0.070,
        "noise_sd": 0.014,
        "mains_max": 0.022,
        "transient_prob": 0.22,
        "transient_amp": (0.28, 0.60),
        "loss_mode": "moderate",
    },
    {
        "name": "regime_11_compound_adversarial",
        "description": "1-2 ECG + PPG combining gain bias, timing/QRS/T/PPG warp, dropout, wander, mains, transients",
        "channel_sets": [[1], [0, 7], [1, 10], [0, 10]],
        "p1_prob": 0.55,
        "effort_range": (-1.0, 1.0),
        "dt_max": 9.5,
        "sqrs_dev": 0.22,
        "dT_max": 11.0,
        "dppg_max": 5.5,
        "amp_dev": 0.050,
        "gain_mode": "extreme",
        "beat_gain_sd": 0.014,
        "bw_max": 0.085,
        "noise_sd": 0.016,
        "mains_max": 0.028,
        "transient_prob": 0.35,
        "transient_amp": (0.30, 0.72),
        "loss_mode": "compound",
    },
]


def _random_rotation_3d(rng: np.random.Generator, max_angle: float = 0.24) -> np.ndarray:
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = axis / norm
    angle = float(rng.uniform(-max_angle, max_angle))
    k = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _rot_batch(angles_b3: np.ndarray) -> np.ndarray:
    """Euler XYZ small rotation matrices for batch shape (..., 3) -> (..., 3, 3)."""
    rx, ry, rz = angles_b3[..., 0], angles_b3[..., 1], angles_b3[..., 2]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    out = np.empty(angles_b3.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = cz * cy
    out[..., 0, 1] = cz * sy * sx - sz * cx
    out[..., 0, 2] = cz * sy * cx + sz * sx
    out[..., 1, 0] = sz * cy
    out[..., 1, 1] = sz * sy * sx + cz * cx
    out[..., 1, 2] = sz * sy * cx - cz * sx
    out[..., 2, 0] = -sy
    out[..., 2, 1] = cy * sx
    out[..., 2, 2] = cy * cx
    return out


def sample_subject_params(rng: np.random.Generator) -> dict:
    """Sample fixed subject-specific 3D lead geometry and dipole/optical physiology."""
    rot = _random_rotation_3d(rng, max_angle=0.25)
    l_i = (_BASE_I + rng.normal(0.0, 0.06, 3)) @ rot.T * rng.uniform(0.86, 1.14)
    l_ii = (_BASE_II + rng.normal(0.0, 0.06, 3)) @ rot.T * rng.uniform(0.86, 1.14)
    l_iii = l_ii - l_i
    l_avr = -0.5 * (l_i + l_ii)
    l_avl = l_i - 0.5 * l_ii
    l_avf = l_ii - 0.5 * l_i
    l_v = (_BASE_V + rng.normal(0.0, 0.07, (6, 3))) @ rot.T * rng.uniform(0.84, 1.16, (6, 1))
    lead_field = np.vstack([l_i, l_ii, l_iii, l_avr, l_avl, l_avf, l_v])  # (12, 3)

    return {
        "L": lead_field,
        # P wave
        "p_vec": np.array([0.09, 0.12, -0.02]) + rng.normal(0.0, 0.02, 3),
        "p_delay0": float(rng.uniform(32.0, 35.5)),
        "p_width": float(rng.uniform(4.0, 5.0)),
        # QRS narrow (pattern 0)
        "q_vec": np.array([-0.14, -0.08, 0.12]) + rng.normal(0.0, 0.03, 3),
        "r_vec": np.array([0.78, 0.65, -0.34]) + rng.normal(0.0, 0.10, 3),
        "s_vec": np.array([-0.18, -0.22, -0.26]) + rng.normal(0.0, 0.05, 3),
        "q_pos": float(rng.uniform(-5.0, -3.7)),
        "s_pos": float(rng.uniform(3.7, 5.0)),
        "q_w": float(rng.uniform(1.6, 2.0)),
        "r_w": float(rng.uniform(2.2, 2.8)),
        "s_w": float(rng.uniform(1.8, 2.3)),
        # Delayed ventricular conduction (pattern 1)
        "p1_delay_vec": (np.array([0.46, 0.24, -0.44]) * rng.choice([-1.0, 1.0])
                         + rng.normal(0.0, 0.08, 3)),
        "p1_delay_pos": float(rng.uniform(4.8, 7.0)),
        "p1_delay_w": float(rng.uniform(2.9, 4.0)),
        "p1_r_scale": float(rng.uniform(0.76, 0.92)),
        "p1_r_w_mult": float(rng.uniform(1.16, 1.32)),
        "p1_st_shift": np.array([-0.045, -0.035, 0.050]) + rng.normal(0.0, 0.015, 3),
        "p1_t_shift_vec": np.array([-0.18, -0.14, 0.20]) + rng.normal(0.0, 0.04, 3),
        # Smooth effort dependence (e in [-1, 1])
        "eff_axis_rot": rng.uniform(-0.18, 0.18, 3),
        "eff_r_amp": float(rng.uniform(-0.12, 0.16)),
        "eff_r_quad": float(rng.uniform(-0.04, 0.04)),
        "eff_qrs_w": float(rng.uniform(-0.07, 0.07)),
        "eff_st_lin": np.array([-0.060, -0.048, 0.038]) + rng.normal(0.0, 0.020, 3),
        "eff_st_quad": np.array([-0.024, -0.020, 0.015]) + rng.normal(0.0, 0.010, 3),
        "st_base": rng.normal(0.0, 0.016, 3),
        # T wave (centered at ~73..79 samples after t0 so ST [102,116) stays cleanly separated)
        "t_vec": np.array([0.24, 0.22, 0.10]) + rng.normal(0.0, 0.05, 3),
        "eff_t_vec": np.array([-0.06, -0.05, 0.04]) + rng.normal(0.0, 0.025, 3),
        "t_delay0": float(rng.uniform(73.0, 79.0)),
        "eff_t_delay": float(rng.uniform(-6.5, -3.5)),
        "p1_t_delay_extra": float(rng.uniform(3.0, 6.0)),
        "t_w_left": float(rng.uniform(11.5, 13.8)),
        "t_w_right": float(rng.uniform(8.8, 11.0)),
        # Optical PPG (positive-going with delayed upstroke and dicrotic reflection)
        "ppg_amp0": float(rng.uniform(0.68, 1.02)),
        "ppg_eff_amp": float(rng.uniform(0.14, 0.28)),
        "ppg_p1_amp_mult": float(rng.uniform(0.82, 0.95)),
        "ppg_ptt0": float(rng.uniform(50.0, 58.0)),
        "ppg_eff_ptt": float(rng.uniform(-7.0, -3.5)),
        "ppg_p1_ptt_extra": float(rng.uniform(4.5, 8.5)),
        "ppg_w_rise": float(rng.uniform(9.5, 12.2)),
        "ppg_w_fall": float(rng.uniform(15.5, 19.0)),
        "ppg_ref_ratio": float(rng.uniform(0.28, 0.44)),
        "ppg_ref_delay": float(rng.uniform(28.0, 35.0)),
        "ppg_ref_w": float(rng.uniform(14.0, 17.5)),
    }


def synth_clean_batch(
    sub: dict,
    pattern: np.ndarray,
    effort: np.ndarray,
    delta_t: np.ndarray,
    s_qrs: np.ndarray,
    delta_T: np.ndarray,
    delta_ppg: np.ndarray,
    a_beat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized clean 12-lead ECG (B, 12, 200) and optical PPG (B, 200)."""
    b = len(pattern)
    t = np.arange(NUM_SAMPLES, dtype=np.float64)[None, :]  # (1, 200)
    p1 = (pattern == 1).astype(np.float64)[:, None]        # (B, 1)
    e = effort[:, None]                                    # (B, 1)
    t0 = 70.0 + delta_t[:, None]                           # (B, 1)
    sq = s_qrs[:, None]                                    # (B, 1)
    dt_rep = delta_T[:, None]                              # (B, 1)
    dt_opt = delta_ppg[:, None]                            # (B, 1)
    ab = a_beat[:, None, None]                             # (B, 1, 1)

    rot_e = _rot_batch(e * sub["eff_axis_rot"][None, :])   # (B, 3, 3)

    def rot_vec(vec3: np.ndarray) -> np.ndarray:
        # vec3: (3,) or (B, 3) -> (B, 3, 1)
        if vec3.ndim == 1:
            return np.einsum("bij,j->bi", rot_e, vec3)[:, :, None]
        return np.einsum("bij,bj->bi", rot_e, vec3)[:, :, None]

    # P wave
    t_p = t0 - (sub["p_delay0"] - 2.0 * e)
    p_env = np.exp(-0.5 * ((t - t_p) / sub["p_width"]) ** 2)[:, None, :]
    p_dip = rot_vec(sub["p_vec"]) * p_env

    # QRS complex centered at t0 and scaled by s_qrs
    u = (t - t0) / sq
    w_eff = 1.0 + sub["eff_qrs_w"] * e
    amp_eff = (1.0 + sub["eff_r_amp"] * e + sub["eff_r_quad"] * (e ** 2))[:, :, None]
    q_env = np.exp(-0.5 * ((u - sub["q_pos"] * w_eff) / (sub["q_w"] * w_eff)) ** 2)[:, None, :]
    r_w = sub["r_w"] * w_eff * (1.0 + p1 * (sub["p1_r_w_mult"] - 1.0))
    r_scale = (1.0 + p1 * (sub["p1_r_scale"] - 1.0))[:, :, None]
    r_env = np.exp(-0.5 * (u / r_w) ** 2)[:, None, :]
    s_env = np.exp(-0.5 * ((u - sub["s_pos"] * w_eff) / (sub["s_w"] * w_eff)) ** 2)[:, None, :]

    qrs_dip = (
        rot_vec(sub["q_vec"]) * q_env
        + rot_vec(sub["r_vec"]) * (r_scale * r_env)
        + rot_vec(sub["s_vec"]) * s_env
    ) * amp_eff

    d_env = np.exp(-0.5 * ((u - sub["p1_delay_pos"] * w_eff) / (sub["p1_delay_w"] * w_eff)) ** 2)[:, None, :]
    qrs_dip = qrs_dip + rot_vec(sub["p1_delay_vec"]) * (p1[:, :, None] * amp_eff * d_env)

    # ST segment smoothly bridging J-point to T-wave onset
    st_vec_raw = (
        sub["st_base"][None, :]
        + e * sub["eff_st_lin"][None, :]
        + (e ** 2) * sub["eff_st_quad"][None, :]
        + p1 * sub["p1_st_shift"][None, :]
    )
    t_center = t0 + sub["t_delay0"] + sub["eff_t_delay"] * e + p1 * sub["p1_t_delay_extra"] + dt_rep
    st_on = 1.0 / (1.0 + np.exp(-(t - (t0 + 14.5 * sq)) / 2.8))
    st_off = 1.0 / (1.0 + np.exp((t - (t_center - 15.0)) / 5.0))
    st_dip = rot_vec(st_vec_raw) * (st_on * st_off)[:, None, :]

    # T wave (asymmetric Gaussian)
    dt_t = t - t_center
    tw_w = np.where(
        dt_t < 0.0,
        sub["t_w_left"] * (1.0 - 0.06 * e),
        sub["t_w_right"] * (1.0 - 0.06 * e),
    )
    t_env = np.exp(-0.5 * (dt_t / tw_w) ** 2)[:, None, :]
    t_vec_raw = sub["t_vec"][None, :] + e * sub["eff_t_vec"][None, :] + p1 * sub["p1_t_shift_vec"][None, :]
    t_dip = rot_vec(t_vec_raw) * t_env

    dipole = ab * (p_dip + qrs_dip + st_dip + t_dip)  # (B, 3, 200)
    ecg12 = np.einsum("lc,bct->blt", sub["L"], dipole)  # (B, 12, 200)

    # Optical PPG (channel 12)
    ptt = sub["ppg_ptt0"] + sub["ppg_eff_ptt"] * e + p1 * sub["ppg_p1_ptt_extra"]
    t_sys = t0 + ptt + dt_opt
    dt_p = t - t_sys
    w_p = np.where(dt_p < 0.0, sub["ppg_w_rise"], sub["ppg_w_fall"])
    sys_wave = np.exp(-0.5 * (dt_p / w_p) ** 2)
    ref_delay = sub["ppg_ref_delay"] * (1.0 - 0.06 * e)
    ref_wave = (
        sub["ppg_ref_ratio"]
        * (1.0 - 0.14 * e)
        * np.exp(-0.5 * ((t - (t_sys + ref_delay)) / sub["ppg_ref_w"]) ** 2)
    )
    ppg_amp = sub["ppg_amp0"] * (1.0 + sub["ppg_eff_amp"] * e) * (1.0 + p1 * (sub["ppg_p1_amp_mult"] - 1.0))
    ppg = a_beat[:, None] * ppg_amp * (sys_wave + ref_wave)  # (B, 200)

    return ecg12, ppg


def build_calibration(sub: dict) -> np.ndarray:
    """Build clean calibration tensor [2, 9, 13, 200] in float64."""
    cal = np.zeros((2, 9, 13, NUM_SAMPLES), dtype=np.float64)
    zeros = np.zeros(9, dtype=np.float64)
    ones = np.ones(9, dtype=np.float64)
    for p in range(2):
        pat = np.full(9, p, dtype=np.int64)
        ecg, ppg = synth_clean_batch(sub, pat, EFFORT_GRID, zeros, ones, zeros, zeros, ones)
        cal[p, :, :12, :] = ecg
        cal[p, :, 12, :] = ppg
    return cal


def _sample_gains(rng: np.random.Generator, ids: np.ndarray, gain_mode: str) -> np.ndarray:
    gains = np.ones(len(ids), dtype=np.float64)
    for idx, ch in enumerate(ids):
        if ch == 12:
            # Relatively stable optical gain
            gains[idx] = float(rng.uniform(0.94, 1.06))
        elif gain_mode == "moderate":
            gains[idx] = float(rng.uniform(0.87, 1.13))
        elif gain_mode == "extreme":
            if rng.random() < 0.5:
                gains[idx] = float(rng.uniform(0.80, 0.87))
            else:
                gains[idx] = float(rng.uniform(1.13, 1.20))
        else:
            gains[idx] = float(rng.uniform(0.82, 1.18))
    return gains


def _sample_packet_loss(
    rng: np.random.Generator,
    n_beats: int,
    ids: np.ndarray,
    loss_mode: str,
) -> np.ndarray:
    c = len(ids)
    lost = np.zeros((n_beats, c, NUM_PATCHES), dtype=bool)
    ecg_idx = [i for i, ch in enumerate(ids) if ch != 12]
    ppg_idx = [i for i, ch in enumerate(ids) if ch == 12][0]

    for b in range(n_beats):
        if loss_mode == "mild":
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.08
            lost[b, ppg_idx, :] = rng.random(NUM_PATCHES) < 0.06
        elif loss_mode == "low_single":
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.12
            lost[b, ppg_idx, :] = rng.random(NUM_PATCHES) < 0.08
            # Occasionally drop one QRS patch on the single ECG lead (PPG + T remain)
            if rng.random() < 0.16:
                p_drop = int(rng.choice([2, 3]))
                lost[b, ecg_idx[0], p_drop] = True
                lost[b, ppg_idx, 4:7] = False
        elif loss_mode == "qrs_heavy":
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.12
            for ei in ecg_idx:
                if rng.random() < 0.40:
                    lost[b, ei, 2] = True
                if rng.random() < 0.35:
                    lost[b, ei, 3] = True
            lost[b, ppg_idx, :] = rng.random(NUM_PATCHES) < 0.08
            # If all ECG QRS patches are dropped simultaneously, keep PPG systolic/reflected intact
            if all(lost[b, ei, 2] and lost[b, ei, 3] for ei in ecg_idx):
                lost[b, ppg_idx, 4:7] = False
        elif loss_mode == "burst":
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.08
            for ei in ecg_idx:
                if rng.random() < 0.45:
                    start = int(rng.integers(0, NUM_PATCHES - 1))
                    length = int(rng.choice([2, 3]))
                    lost[b, ei, start : min(NUM_PATCHES, start + length)] = True
            if rng.random() < 0.25:
                start = int(rng.integers(0, NUM_PATCHES - 1))
                lost[b, ppg_idx, start : min(NUM_PATCHES, start + 2)] = True
        elif loss_mode == "compound":
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.18
            for ei in ecg_idx:
                if rng.random() < 0.24:
                    lost[b, ei, int(rng.choice([2, 3, 4, 5]))] = True
            lost[b, ppg_idx, :] = rng.random(NUM_PATCHES) < 0.12
        else:  # moderate
            lost[b, ecg_idx, :] = rng.random((len(ecg_idx), NUM_PATCHES)) < 0.15
            lost[b, ppg_idx, :] = rng.random(NUM_PATCHES) < 0.10

        # Ensure every beat retains usable information across received channels:
        # never blank out ALL patches on ALL channels simultaneously.
        if lost[b].all():
            lost[b, ecg_idx[0], 2] = False
            lost[b, ppg_idx, 5] = False
        # Guarantee at least 3 non-lost ECG patches total across electrical leads OR intact PPG + 2 ECG patches
        ecg_retained = int((~lost[b, ecg_idx]).sum())
        if ecg_retained < 3:
            # Restore a couple of non-QRS or QRS patches deterministically via rng
            avail = [(ei, p) for ei in ecg_idx for p in range(NUM_PATCHES) if lost[b, ei, p]]
            rng.shuffle(avail)
            for ei, p in avail[: 3 - ecg_retained]:
                lost[b, ei, p] = False
        if int((~lost[b, ppg_idx, 4:7]).sum()) == 0 and all(lost[b, ei, 2] and lost[b, ei, 3] for ei in ecg_idx):
            lost[b, ppg_idx, 5] = False

    return lost


def _add_artifacts(
    rng: np.random.Generator,
    clean_obs: np.ndarray,
    ids: np.ndarray,
    lost: np.ndarray,
    spec: dict,
    mains_hz: float,
) -> np.ndarray:
    """Apply subject/beat gains, baseline wander, broadband noise, mains pickup, and transients."""
    n_beats, c, n_t = clean_obs.shape
    t = np.arange(n_t, dtype=np.float64)
    sec = t / 250.0
    g_sub = _sample_gains(rng, ids, spec["gain_mode"])
    g_beat = np.ones((n_beats, c), dtype=np.float64)
    for idx, ch in enumerate(ids):
        sd = 0.008 if ch == 12 else spec["beat_gain_sd"]
        g_beat[:, idx] = np.clip(1.0 + rng.normal(0.0, sd, n_beats), 0.96, 1.04)

    obs = clean_obs * (g_sub[None, :, None] * g_beat[:, :, None])

    for b in range(n_beats):
        for idx, ch in enumerate(ids):
            is_ppg = (ch == 12)
            # Slow baseline wander: low-frequency sinusoid + gentle linear tilt
            bw_amp = spec["bw_max"] * (0.45 if is_ppg else 1.0)
            f1 = rng.uniform(0.35, 1.15)
            ph1 = rng.uniform(0.0, 2.0 * np.pi)
            a1 = rng.uniform(0.25, 1.0) * bw_amp
            slope = rng.uniform(-0.4, 0.4) * bw_amp
            bw = a1 * np.sin(2.0 * np.pi * f1 * sec + ph1) + slope * ((t - 100.0) / 100.0)
            # Keep mean DC offset modest so signals stay inside receiver operating window
            bw -= 0.4 * np.mean(bw)
            obs[b, idx] += bw

            # Broadband electronic noise
            nsd = spec["noise_sd"] * (0.75 if is_ppg else 1.0)
            obs[b, idx] += rng.normal(0.0, nsd, n_t)

            # Mains pickup (ECG only)
            if not is_ppg and spec["mains_max"] > 0.0:
                ma = rng.uniform(0.25, 1.0) * spec["mains_max"]
                mph = rng.uniform(0.0, 2.0 * np.pi)
                obs[b, idx] += ma * np.sin(2.0 * np.pi * mains_hz * sec + mph)

            # Localized contact transients on retained packets
            tprob = spec["transient_prob"] * (0.55 if is_ppg else 1.0)
            if rng.random() < tprob:
                retained_patches = np.where(~lost[b, idx])[0]
                if len(retained_patches) > 0:
                    n_tr = 2 if (not is_ppg and rng.random() < 0.25) else 1
                    for _ in range(n_tr):
                        p_sel = int(rng.choice(retained_patches))
                        center = float(rng.uniform(p_sel * PATCH_SIZE + 2, (p_sel + 1) * PATCH_SIZE - 2))
                        lo_a, hi_a = spec["transient_amp"]
                        amp = float(rng.uniform(lo_a, hi_a)) * (0.55 if is_ppg else 1.0) * float(rng.choice([-1.0, 1.0]))
                        kind = int(rng.integers(0, 3))
                        if kind == 0:
                            # Sharp Gaussian electrode pop
                            w = float(rng.uniform(1.4, 3.2))
                            obs[b, idx] += amp * np.exp(-0.5 * ((t - center) / w) ** 2)
                        elif kind == 1:
                            # Biphasic motion artifact
                            w = float(rng.uniform(2.0, 4.0))
                            dt_c = (t - center) / w
                            obs[b, idx] += amp * 1.4 * dt_c * np.exp(-0.5 * dt_c ** 2)
                        else:
                            # Short step-decay contact glitch
                            tau_d = float(rng.uniform(4.0, 9.0))
                            mask_pos = t >= center
                            obs[b, idx, mask_pos] += amp * 0.75 * np.exp(-(t[mask_pos] - center) / tau_d)

    # Zero out lost packets strictly BEFORE receiver encoding
    for b in range(n_beats):
        for idx in range(c):
            for p in range(NUM_PATCHES):
                if lost[b, idx, p]:
                    obs[b, idx, p * PATCH_SIZE : (p + 1) * PATCH_SIZE] = 0.0

    return obs


def generate_subject_case(
    rx: torch.nn.Module,
    spec: dict,
    subject_seed: int,
    n_beats: int = 48,
) -> dict:
    """Generate one independent subject call (tokens, ids, lost, calibration, target_ecg)."""
    rng = np.random.default_rng(subject_seed)
    sub = sample_subject_params(rng)
    calibration = build_calibration(sub)  # float64 (2, 9, 13, 200)

    # Choose received electrical channel subset + optical PPG (12), then shuffle order arbitrarily
    ch_sets = spec["channel_sets"]
    elec_chs = list(ch_sets[int(rng.integers(0, len(ch_sets)))])
    ids_list = elec_chs + [12]
    rng.shuffle(ids_list)
    ids = np.array(ids_list, dtype=np.int64)

    # Sample independent query beats (no temporal adjacency or ordering)
    pattern = (rng.random(n_beats) < spec["p1_prob"]).astype(np.int64)
    e_lo, e_hi = spec["effort_range"]
    effort = rng.uniform(e_lo, e_hi, n_beats)
    delta_t = rng.uniform(-spec["dt_max"], spec["dt_max"], n_beats)
    s_qrs = rng.uniform(1.0 - spec["sqrs_dev"], 1.0 + spec["sqrs_dev"], n_beats)
    delta_T = rng.uniform(-spec["dT_max"], spec["dT_max"], n_beats)
    delta_ppg = rng.uniform(-spec["dppg_max"], spec["dppg_max"], n_beats)
    a_beat = rng.uniform(1.0 - spec["amp_dev"], 1.0 + spec["amp_dev"], n_beats)

    target_ecg, target_ppg = synth_clean_batch(
        sub, pattern, effort, delta_t, s_qrs, delta_T, delta_ppg, a_beat
    )

    # Safety clamp check: ensure ground truth strictly obeys [-3.5, 3.5] mV
    peak = float(np.max(np.abs(target_ecg)))
    if peak > 3.5:
        scale = 3.2 / peak
        target_ecg = target_ecg * scale
        calibration[:, :, :12, :] *= scale

    # Extract clean channels in ids order
    clean_all = np.concatenate([target_ecg, target_ppg[:, None, :]], axis=1)  # (B, 13, 200)
    clean_obs = clean_all[:, ids, :]  # (B, C, 200)

    lost = _sample_packet_loss(rng, n_beats, ids, spec["loss_mode"])
    mains_hz = 50.0 if rng.random() < 0.5 else 60.0
    obs = _add_artifacts(rng, clean_obs, ids, lost, spec, mains_hz)

    obs_t = torch.from_numpy(obs.astype(np.float32))
    ids_t = torch.from_numpy(ids)
    lost_t = torch.from_numpy(lost)
    cal_t = torch.from_numpy(calibration)

    with torch.no_grad():
        tokens_t = encode(rx, obs_t, ids_t, lost_t)

    return {
        "tokens": tokens_t,          # float32 [B, C, 8, 48]
        "ids": ids_t,                # int64 [C]
        "lost": lost_t,              # bool [B, C, 8]
        "calibration": cal_t,        # float64 [2, 9, 13, 200]
        "target_ecg": target_ecg,    # float64 [B, 12, 200]
    }
