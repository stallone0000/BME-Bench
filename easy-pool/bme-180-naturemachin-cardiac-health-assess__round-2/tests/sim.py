"""Independent blind synthetic biomedical signal & acquisition simulator.

Implements the exact clean 12-lead ECG + PPG dipole loop physiology, transient
repolarization/vascular coupling, non-stationary acquisition shifts, artifacts,
and packet erasure rules specified in CONTRACT.md.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

LEAD_PAIRS: List[Tuple[str, Tuple[int, int]]] = [
    ("I + V2", (0, 7)),
    ("II + V2", (1, 7)),
    ("I + II", (0, 1)),
    ("V2 + V5", (7, 10)),
]

CONTACT_CONDITIONS: Dict[str, Dict[str, float]] = {
    "Rotation": {
        "theta_max": 0.84,
        "gain_dev": 0.22,
        "bb_sd": 0.022,
        "p_contact": 0.22,
        "p_loss": 0.075,
    },
    "Motion": {
        "theta_max": 0.63,
        "gain_dev": 0.16,
        "bb_sd": 0.030,
        "p_contact": 0.53,
        "p_loss": 0.080,
    },
    "Loss": {
        "theta_max": 0.74,
        "gain_dev": 0.18,
        "bb_sd": 0.025,
        "p_contact": 0.36,
        "p_loss": 0.155,
    },
}

ACTIVITY_CONDITIONS: Dict[str, Dict[str, float]] = {
    "Gradual": {
        "cycles": 1.20,
        "sd_D": 0.73,
        "sd_S": 0.037,
        "sd_Q": 1.4,
    },
    "Moderate": {
        "cycles": 1.65,
        "sd_D": 0.88,
        "sd_S": 0.046,
        "sd_Q": 1.7,
    },
    "Brisk": {
        "cycles": 2.10,
        "sd_D": 1.04,
        "sd_S": 0.053,
        "sd_Q": 2.0,
    },
}

# Precomputed valid 3-part positive integer partitions of 16 for quiet beat gaps
_QUIET_PARTITIONS: List[Tuple[int, int, int]] = [
    (g0, g1, 16 - g0 - g1)
    for g0 in range(1, 15)
    for g1 in range(1, 16 - g0)
    if (16 - g0 - g1) >= 1
]

# Precomputed all 6 permutations of 3 channels
_PERMS_3: List[Tuple[int, int, int]] = list(itertools.permutations((0, 1, 2)))

# Precomputed valid 4 two-beat burst start indices in [1..30] with >= 1 beat gap
# Beat 0 has electrical reception; burst m occupies {b_m, b_m+1} so b_{m+1} >= b_m + 3
# and b_3 <= 30 (occupies 30, 31).
_BURST_STARTS: List[Tuple[int, int, int, int]] = []
for _b0 in range(1, 31):
    for _b1 in range(_b0 + 3, 31):
        for _b2 in range(_b1 + 3, 31):
            for _b3 in range(_b2 + 3, 31):
                _BURST_STARTS.append((_b0, _b1, _b2, _b3))

_SAMPLES_F64 = np.arange(200, dtype=np.float64)
_EFFORTS_F64 = -1.0 + np.arange(9, dtype=np.float64) / 4.0
_V_KNOTS = np.array([0.0, 36.0, 50.0, 90.0, 126.0, 199.0], dtype=np.float64)


@dataclass
class RecordingData:
    rec_id: int
    lead_pair_name: str
    contact_name: str
    activity_name: str
    ids: np.ndarray          # int64 [3], arbitrary permutation of (e_lo, e_hi, 12)
    calibration: np.ndarray  # float64 [2, 9, 13, 200]
    signals_erased: np.ndarray  # float32 [32, 3, 200], packets zeroed where lost
    lost: np.ndarray         # bool [32, 3, 8]
    targets: np.ndarray      # float64 [32, 12, 200]
    active_mask: np.ndarray  # bool [32], 16 True / 16 False
    outage_mask: np.ndarray  # bool [32], 8 True / 24 False


def _catmull_rom(arr: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Catmull-Rom cubic interpolation along the last axis (length 200)."""
    vc = np.clip(v, 0.0, 199.0)
    i = np.floor(vc).astype(np.int64)
    f = vc - i
    im1 = np.clip(i - 1, 0, 199)
    i0 = np.clip(i, 0, 199)
    ip1 = np.clip(i + 1, 0, 199)
    ip2 = np.clip(i + 2, 0, 199)
    a = arr[..., im1]
    b = arr[..., i0]
    c1 = arr[..., ip1]
    d = arr[..., ip2]
    return b + 0.5 * f * (
        (c1 - a) + f * ((2.0 * a - 5.0 * b + 4.0 * c1 - d) + f * (3.0 * (b - c1) + d - a))
    )


def _eval_F_ecg(cal_p_ecg: np.ndarray, z_samples: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Evaluate F(p, c, z(j), v(j)) for c in [0, 12), returning [12, 200]."""
    zf = np.clip((z_samples + 1.0) * 4.0, 0.0, 8.0)
    k0 = np.minimum(np.floor(zf).astype(np.int64), 7)
    alpha = zf - k0
    vals = _catmull_rom(cal_p_ecg, v)  # [9, 12, 200]
    j_idx = np.arange(200)
    v0 = vals[k0, :, j_idx].T  # [12, 200]
    v1 = vals[k0 + 1, :, j_idx].T
    return (1.0 - alpha) * v0 + alpha * v1


def _eval_F_ppg(cal_p_ppg: np.ndarray, z_scalar: float, v: np.ndarray) -> np.ndarray:
    """Evaluate F(p, 12, z, v(j)), returning [200]."""
    zf = float(np.clip((z_scalar + 1.0) * 4.0, 0.0, 8.0))
    k0 = min(int(math.floor(zf)), 7)
    alpha = zf - k0
    row = (1.0 - alpha) * cal_p_ppg[k0] + alpha * cal_p_ppg[k0 + 1]
    return _catmull_rom(row, v)


def _gauss_H(x: np.ndarray, m: float, s: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - m) / s) ** 2)


def _plateau_L(x: np.ndarray, l: float, r: float) -> np.ndarray:
    return 0.25 * (1.0 + np.tanh((x - l) / 5.0)) * (1.0 - np.tanh((x - r) / 8.0))


def _ar1_series(rng: np.random.Generator, n: int, bound: float, sd: float) -> np.ndarray:
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.uniform(-0.78 * bound, 0.78 * bound)
    for k in range(1, n):
        out[k] = float(np.clip(0.95 * out[k - 1] + rng.normal(0.0, sd), -bound, bound))
    return out


def make_subject_calibration(rng: np.random.Generator) -> np.ndarray:
    """Generate a subject-specific 3D cardiac dipole + PPG calibration [2, 9, 13, 200]."""
    # Subject-specific lead-field matrix L [12, 3] obeying exact Einthoven & Goldberger laws
    a_i = rng.uniform(-0.18, 0.18)
    a_ii = math.pi / 3.0 + rng.uniform(-0.18, 0.18)
    g_i = rng.uniform(0.85, 1.15)
    g_ii = rng.uniform(0.95, 1.25)

    L = np.zeros((12, 3), dtype=np.float64)
    L[0] = g_i * np.array([math.cos(a_i), math.sin(a_i), rng.uniform(-0.10, 0.10)])
    L[1] = g_ii * np.array([math.cos(a_ii), math.sin(a_ii), rng.uniform(-0.10, 0.10)])
    L[2] = L[1] - L[0]                # III = II - I
    L[3] = -0.5 * (L[0] + L[1])       # aVR = -(I + II)/2
    L[4] = L[0] - 0.5 * L[1]          # aVL = I - II/2
    L[5] = L[1] - 0.5 * L[0]          # aVF = II - I/2

    # Precordial leads V1..V6 spanning anterior-right to left-lateral horizontal plane
    az_shift = rng.uniform(-0.14, 0.14)
    base_az = np.array([1.85, 1.30, 0.88, 0.48, 0.16, -0.10]) + az_shift
    base_el = np.array([-0.12, -0.02, 0.10, 0.22, 0.28, 0.26])
    for idx in range(6):
        az = base_az[idx] + rng.uniform(-0.10, 0.10)
        el = base_el[idx] + rng.uniform(-0.08, 0.08)
        g = rng.uniform(0.90, 1.25)
        L[6 + idx] = g * np.array([
            math.cos(az) * math.cos(el),
            math.sin(el),
            math.sin(az) * math.cos(el),
        ])

    # Subject-specific dipole morphology parameters
    scale = 0.95
    axis_ang = rng.uniform(0.65, 1.15)
    r_z = rng.uniform(-0.90, -0.50)
    r_amp = scale * rng.uniform(0.85, 1.15)
    q_amp = scale * rng.uniform(0.22, 0.38)
    s_amp = scale * rng.uniform(0.42, 0.65)
    s_z = rng.uniform(-0.85, -0.45)
    p_amp = scale * rng.uniform(0.10, 0.18)
    t_amp = scale * rng.uniform(0.28, 0.45)
    t_ang = axis_ang + rng.uniform(-0.28, 0.28)
    t_z = rng.uniform(0.45, 0.85)
    w_r = rng.uniform(2.8, 3.8)
    w_q = rng.uniform(2.2, 3.0)
    w_s = rng.uniform(3.0, 4.0)
    w_t = rng.uniform(12.5, 16.0)
    t_p0 = rng.uniform(31.0, 36.0)
    t_t0 = rng.uniform(141.0, 148.0)

    # Delayed conduction pattern (pattern 1) additional depolarization & discordant repolarization
    d1_sign = float(rng.choice([-1.0, 1.0]))
    d1_ang = axis_ang + d1_sign * rng.uniform(0.45, 0.85)
    d1_z = r_z + float(rng.choice([-1.0, 1.0])) * rng.uniform(0.45, 0.85)
    d1_amp = scale * rng.uniform(0.48, 0.78)
    d1_shift = rng.uniform(5.5, 9.0)
    d1_w = rng.uniform(4.2, 6.0)

    # Subject-specific PPG parameters
    ppg_t0 = rng.uniform(122.0, 134.0)
    ppg_w1 = rng.uniform(12.5, 16.0)
    ppg_amp0 = rng.uniform(0.75, 1.05)
    ppg_ref_dt = rng.uniform(24.0, 34.0)
    ppg_ref_ratio = rng.uniform(0.28, 0.46)
    ppg_w2 = rng.uniform(14.0, 18.0)

    t = _SAMPLES_F64
    cal = np.zeros((2, 9, 13, 200), dtype=np.float64)
    st_env = _plateau_L(t, 91.0, 128.0)

    for p in range(2):
        for k, z in enumerate(_EFFORTS_F64):
            ang = axis_ang + 0.14 * z + (0.25 if p == 1 else 0.0)
            tp = t_p0 - 2.2 * z
            wp = 5.5 - 0.5 * z
            dp_vec = p_amp * (1.0 + 0.18 * z) * np.array([math.cos(0.9), math.sin(0.9), 0.25])
            p_wave = np.exp(-0.5 * ((t - tp) / wp) ** 2)[:, None] * dp_vec[None, :]

            dq_vec = q_amp * np.array([-math.cos(ang - 0.4), -math.sin(ang - 0.4), 0.85])
            dr_vec = r_amp * (1.0 + 0.08 * z) * np.array([math.cos(ang), math.sin(ang), r_z + 0.10 * z])
            ds_vec = s_amp * (1.0 + 0.10 * z) * np.array([-math.cos(ang + 0.45), -math.sin(ang + 0.45), s_z])

            q_wave = np.exp(-0.5 * ((t - (64.5 + 0.4 * z)) / w_q) ** 2)[:, None] * dq_vec[None, :]
            r_wave = np.exp(-0.5 * ((t - 70.0) / (w_r * (1.0 + 0.25 * p))) ** 2)[:, None] * dr_vec[None, :]
            s_wave = np.exp(-0.5 * ((t - (76.0 - 0.4 * z)) / (w_s * (1.0 + 0.20 * p))) ** 2)[:, None] * ds_vec[None, :]

            dipole = p_wave + q_wave + r_wave + s_wave
            if p == 1:
                dd1 = d1_amp * np.array([math.cos(d1_ang), math.sin(d1_ang), d1_z])
                dipole = dipole + np.exp(-0.5 * ((t - (70.0 + d1_shift)) / d1_w) ** 2)[:, None] * dd1[None, :]

            st_vec = (-0.045 * z) * np.array([math.cos(ang), math.sin(ang), -0.35])
            if p == 1:
                st_vec = st_vec - 0.08 * np.array([math.cos(d1_ang), math.sin(d1_ang), d1_z])
            dipole = dipole + st_env[:, None] * st_vec[None, :]

            tt = t_t0 - 5.5 * z + 4.5 * p
            wt = w_t * (1.0 - 0.08 * z + 0.12 * p)
            tang = t_ang + 0.12 * z
            tz_cur = t_z - 0.12 * z
            t_vec = t_amp * (1.0 + 0.22 * z) * np.array([math.cos(tang), math.sin(tang), tz_cur])
            if p == 1:
                t_vec = 0.65 * t_vec - 0.22 * np.array([math.cos(d1_ang), math.sin(d1_ang), d1_z])
            dipole = dipole + np.exp(-0.5 * ((t - tt) / wt) ** 2)[:, None] * t_vec[None, :]

            cal[p, k, :12, :] = L @ dipole.T

            # Optical PPG waveform: positive delayed systolic pulse + reflection
            tsys = ppg_t0 - 5.5 * z + 3.5 * p
            wsys = ppg_w1 * (1.0 - 0.08 * z + 0.06 * p)
            amp = ppg_amp0 * (1.0 + 0.22 * z - 0.08 * p)
            tref = tsys + ppg_ref_dt * (1.0 - 0.06 * z)
            ref_r = ppg_ref_ratio * (1.0 - 0.15 * z + 0.10 * p)
            cal[p, k, 12, :] = amp * (
                np.exp(-0.5 * ((t - tsys) / wsys) ** 2)
                + ref_r * np.exp(-0.5 * ((t - tref) / ppg_w2) ** 2)
            )

    return cal


def generate_recording(
    rec_id: int,
    lead_pair_name: str,
    lead_pair_ids: Tuple[int, int],
    contact_name: str,
    activity_name: str,
    seed: int,
) -> RecordingData:
    """Generate one complete 32-beat recording strictly per CONTRACT.md."""
    rng = np.random.default_rng(seed)
    c_cfg = CONTACT_CONDITIONS[contact_name]
    a_cfg = ACTIVITY_CONDITIONS[activity_name]

    cal = make_subject_calibration(rng)

    # Spatial fields U, V, W from pattern 0, effort index 4, samples 70, 144, 76
    U = cal[0, 4, :12, 70].copy()
    V = cal[0, 4, :12, 144].copy()
    W = cal[0, 4, :12, 76].copy()
    U /= math.sqrt(float(np.mean(U * U)))
    V /= math.sqrt(float(np.mean(V * V)))
    W /= math.sqrt(float(np.mean(W * W)))

    n_beats = 32

    # Outage bursts: four 2-beat bursts in [1..31] separated by >= 1 reception beat
    burst_starts = _BURST_STARTS[int(rng.integers(0, len(_BURST_STARTS)))]
    outage_mask = np.zeros(n_beats, dtype=bool)
    for b_s in burst_starts:
        outage_mask[b_s] = True
        outage_mask[b_s + 1] = True

    # Effort schedule e_n and lagged recovery h_n
    phase = rng.uniform(0.0, 2.0 * math.pi)
    cycles = a_cfg["cycles"] + rng.uniform(-0.24, 0.24)
    beat_idx = np.arange(n_beats, dtype=np.float64)
    e_seq = np.clip(
        0.86 * np.sin(2.0 * math.pi * cycles * beat_idx / float(n_beats) + phase)
        + rng.normal(0.0, 0.075, size=n_beats),
        -1.0,
        1.0,
    )
    h_seq = np.empty(n_beats, dtype=np.float64)
    h_seq[0] = e_seq[0]
    for n in range(1, n_beats):
        h_seq[n] = 0.8 * h_seq[n - 1] + 0.2 * e_seq[n]

    # Conduction pattern p_n: switches with p=0.14 on subsequent reception beats, frozen in outage
    p_seq = np.empty(n_beats, dtype=np.int64)
    p_seq[0] = int(rng.integers(0, 2))
    for n in range(1, n_beats):
        if (not outage_mask[n]) and (rng.random() < 0.14):
            p_seq[n] = 1 - p_seq[n - 1]
        else:
            p_seq[n] = p_seq[n - 1]

    # AR(1) timing warps and background/optical drift
    D_seq = _ar1_series(rng, n_beats, 10.0, a_cfg["sd_D"])
    S_seq = _ar1_series(rng, n_beats, 0.22, a_cfg["sd_S"])
    Q_seq = _ar1_series(rng, n_beats, 11.0, a_cfg["sd_Q"])
    P_seq = _ar1_series(rng, n_beats, 5.0, 1.25)
    w_seq = _ar1_series(rng, n_beats, 0.042, 0.014)
    r_seq = _ar1_series(rng, n_beats, 0.095, 0.038)
    A_seq = rng.uniform(0.96, 1.04, size=n_beats)

    # Transient episodes: one run with nonzero a, one with nonzero d, 6..10 beats each, 16 total
    len1 = int(rng.integers(6, 11))
    len2 = 16 - len1
    g0, g1, g2 = _QUIET_PARTITIONS[int(rng.integers(0, len(_QUIET_PARTITIONS)))]
    a_first = bool(rng.integers(0, 2))

    a_seq = np.zeros(n_beats, dtype=np.float64)
    d_seq = np.zeros(n_beats, dtype=np.float64)
    active_mask = np.zeros(n_beats, dtype=bool)

    s1 = g0
    e1 = s1 + len1
    s2 = e1 + g1
    e2 = s2 + len2
    active_mask[s1:e1] = True
    active_mask[s2:e2] = True

    peak_a = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.095, 0.165)
    peak_d = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.095, 0.165)
    if a_first:
        a_seq[s1:e1] = peak_a * rng.uniform(0.82, 1.18, size=len1)
        d_seq[s2:e2] = peak_d * rng.uniform(0.82, 1.18, size=len2)
    else:
        d_seq[s1:e1] = peak_d * rng.uniform(0.82, 1.18, size=len1)
        a_seq[s2:e2] = peak_a * rng.uniform(0.82, 1.18, size=len2)

    # Subject optical response parameters
    tau = rng.uniform(-3.0, 3.0)
    c1, c2, c3 = rng.uniform(0.70, 1.25, size=3)

    # Placement changes: 2 unannounced boundaries
    pl1 = int(rng.integers(7, 15))
    pl2 = int(rng.integers(max(pl1 + 5, 17), 27))
    theta_nom = rng.uniform(-c_cfg["theta_max"], c_cfg["theta_max"], size=3)
    gain_nom = rng.uniform(1.0 - c_cfg["gain_dev"], 1.0 + c_cfg["gain_dev"], size=3)
    delta_1 = rng.uniform(-0.032, 0.032)
    delta_2 = rng.uniform(-0.032, 0.032)
    delta_opt = rng.uniform(-0.02, 0.02)

    e_lo, e_hi = sorted(lead_pair_ids)
    # Arbitrary permutation of [e_lo, e_hi, 12], fixed within the recording
    perm = _PERMS_3[int(rng.integers(0, len(_PERMS_3)))]
    base_ids = (e_lo, e_hi, 12)
    ids = np.array([base_ids[idx] for idx in perm], dtype=np.int64)

    mains_freq = 50.0 if rng.random() < 0.5 else 60.0
    bb_sd = c_cfg["bb_sd"]
    p_contact = c_cfg["p_contact"]
    p_loss = c_cfg["p_loss"]

    targets = np.empty((n_beats, 12, 200), dtype=np.float64)
    signals_erased = np.empty((n_beats, 3, 200), dtype=np.float32)
    lost = np.empty((n_beats, 3, 8), dtype=bool)

    j_arr = _SAMPLES_F64

    for n in range(n_beats):
        p_n = int(p_seq[n])
        D_n, S_n, Q_n, P_n = D_seq[n], S_seq[n], Q_seq[n], P_seq[n]
        u = j_arr - D_n
        u_knots = np.array(
            [0.0, 36.0, 50.0 - 20.0 * S_n, 90.0 + 20.0 * S_n, 126.0 + Q_n, 199.0 + Q_n],
            dtype=np.float64,
        )
        v = np.interp(u, u_knots, _V_KNOTS)
        b_blend = np.clip((v - 90.0) / 12.0, 0.0, 1.0)
        z_eff = (1.0 - b_blend) * e_seq[n] + b_blend * h_seq[n]

        B = A_seq[n] * _eval_F_ecg(cal[p_n, :, :12, :], z_eff, v)
        J_env = _plateau_L(v, 91.0, 128.0)
        K_env = _gauss_H(v, 146.0, 14.0)

        Y = (
            B
            + a_seq[n] * U[:, None] * (J_env - 0.75 * K_env)[None, :]
            + d_seq[n] * V[:, None] * (J_env + 0.75 * K_env)[None, :]
            + w_seq[n] * W[:, None] * (J_env + 0.4 * K_env)[None, :]
        )
        targets[n] = Y

        # Clean optical signal
        x_opt = u - P_n - tau
        ppg_clean = (
            _eval_F_ppg(cal[p_n, :, 12, :], float(e_seq[n]), u - P_n)
            + c1 * a_seq[n] * _gauss_H(x_opt, 137.0, 10.0)
            + c2 * d_seq[n] * _gauss_H(x_opt, 155.0, 10.0)
            + c3 * r_seq[n] * _gauss_H(x_opt, 146.0, 10.0)
        )

        # Placement regime
        pl_idx = 0 if n < pl1 else (1 if n < pl2 else 2)
        G_n = gain_nom[pl_idx]
        theta_n = theta_nom[pl_idx] + rng.normal(0.0, 0.018)
        ct, st = math.cos(theta_n), math.sin(theta_n)

        # Electrical mixing in ascending ID order (e_lo, e_hi)
        y1 = Y[e_lo]
        y2 = Y[e_hi]
        w_e1 = G_n * (1.0 + delta_1) * (ct * y1 - st * y2)
        w_e2 = G_n * (1.0 + delta_2) * (st * y1 + ct * y2)
        w_opt = ppg_clean * G_n * (1.0 + delta_opt + rng.normal(0.0, 0.01))

        # Contact offset artifact (p=0.32 per beat, one random electrical channel, AFTER mixing/gain)
        if rng.random() < 0.32:
            C_amp = rng.uniform(-0.26, 0.26)
            l_off = rng.uniform(83.0, 107.0)
            q_off = rng.uniform(24.0, 54.0)
            offset_wave = C_amp * _plateau_L(j_arr, l_off, l_off + q_off)
            if rng.random() < 0.5:
                w_e1 = w_e1 + offset_wave
            else:
                w_e2 = w_e2 + offset_wave

        # Additive artifacts per channel (wander, broadband, mains, localized contact transient)
        raw_base = [w_e1, w_e2, w_opt]
        for ch_i in range(3):
            is_opt = (ch_i == 2)
            opt_scale = 0.38 if is_opt else 1.0

            # Baseline wander
            w_amp = rng.uniform(0.025, 0.14) * opt_scale
            w_omega = rng.uniform(0.004, 0.029)
            w_phi = rng.uniform(0.0, 2.0 * math.pi)
            wander = w_amp * np.sin(w_omega * j_arr + w_phi)

            # Broadband Gaussian noise
            bb = rng.normal(0.0, bb_sd, size=200)

            # Mains pickup at 50 or 60 Hz
            m_phi = rng.uniform(0.0, 2.0 * math.pi)
            mains = (0.65 * bb_sd) * np.sin(2.0 * math.pi * mains_freq * j_arr / 250.0 + m_phi)

            # Localized contact/motion transient
            contact = 0.0
            if rng.random() < p_contact:
                c_pos = rng.uniform(0.0, 199.0)
                c_w = rng.uniform(1.5, 10.0)
                c_h = rng.uniform(-0.5, 0.5)
                env = np.exp(-0.5 * ((j_arr - c_pos) / c_w) ** 2)
                contact = opt_scale * env * (c_h + rng.normal(0.0, 0.11, size=200))

            raw_base[ch_i] = raw_base[ch_i] + wander + bb + mains + contact

        # Packet loss mask in canonical (e_lo, e_hi, ppg) order
        lost_base = rng.random((3, 8)) < p_loss
        if outage_mask[n]:
            lost_base[0, :] = True
            lost_base[1, :] = True
        else:
            # Outside bursts at least one electrical channel retains patches 2 and 3 together
            ch0_ok = (not lost_base[0, 2]) and (not lost_base[0, 3])
            ch1_ok = (not lost_base[1, 2]) and (not lost_base[1, 3])
            if not (ch0_ok or ch1_ok):
                keep_ch = int(rng.integers(0, 2))
                lost_base[keep_ch, 2] = False
                lost_base[keep_ch, 3] = False
        # Optical patches 3 through 6 always remain available
        lost_base[2, 3:7] = False

        # Reorder into recording's permuted ids order and zero out erased packets before encoding
        for slot_i, base_idx in enumerate(perm):
            sig_ch = raw_base[base_idx].astype(np.float32, copy=True)
            l_ch = lost_base[base_idx]
            for p_idx in range(8):
                if l_ch[p_idx]:
                    sig_ch[25 * p_idx : 25 * (p_idx + 1)] = 0.0
            signals_erased[n, slot_i] = sig_ch
            lost[n, slot_i] = l_ch

    # Sanity invariants on generated recording
    assert int(active_mask.sum()) == 16
    assert int(outage_mask.sum()) == 8
    assert not outage_mask[0]
    assert np.max(np.abs(targets)) < 4.0

    return RecordingData(
        rec_id=rec_id,
        lead_pair_name=lead_pair_name,
        contact_name=contact_name,
        activity_name=activity_name,
        ids=ids,
        calibration=cal,
        signals_erased=signals_erased,
        lost=lost,
        targets=targets,
        active_mask=active_mask,
        outage_mask=outage_mask,
    )


def score_recording(
    preds: np.ndarray,
    targets: np.ndarray,
    active_mask: np.ndarray,
    outage_mask: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Compute the 6 float64 recording error metrics (in uV), max abs amplitude, and max limb identity error.

    preds, targets: float64 [32, 12, 200]
    Returns:
        metrics: float64 [6] -> [Wave, Excursion, ActiveST, QuietST, Late, Outage]
        max_amp: float64 max(abs(preds))
        max_limb_err: float64 max limb identity absolute error in mV
    """
    max_amp = float(np.max(np.abs(preds)))

    lead_I = preds[:, 0, :]
    lead_II = preds[:, 1, :]
    e_iii = np.max(np.abs(preds[:, 2, :] - (lead_II - lead_I)))
    e_avr = np.max(np.abs(preds[:, 3, :] - (-0.5 * (lead_I + lead_II))))
    e_avl = np.max(np.abs(preds[:, 4, :] - (lead_I - 0.5 * lead_II)))
    e_avf = np.max(np.abs(preds[:, 5, :] - (lead_II - 0.5 * lead_I)))
    max_limb_err = float(max(e_iii, e_avr, e_avl, e_avf))

    E = preds - targets  # [32, 12, 200]
    wave_beat = np.mean(np.abs(E), axis=(1, 2)) * 1000.0  # [32]

    r_x = np.max(preds[:, :, 40:106], axis=2) - np.min(preds[:, :, 40:106], axis=2)
    r_y = np.max(targets[:, :, 40:106], axis=2) - np.min(targets[:, :, 40:106], axis=2)
    exc_beat = np.mean(np.abs(r_x - r_y), axis=1) * 1000.0  # [32]

    base_e = np.mean(E[:, :, 4:14], axis=2)  # [32, 12]
    st_e = np.mean(E[:, :, 102:116], axis=2)  # [32, 12]
    st_beat = np.mean(np.abs(st_e - base_e), axis=1) * 1000.0  # [32]

    Z = E - base_e[:, :, None]
    late_beat = np.mean(np.abs(Z[:, :, 124:180]), axis=(1, 2)) * 1000.0  # [32]

    metrics = np.array(
        [
            float(np.mean(wave_beat)),
            float(np.mean(exc_beat)),
            float(np.mean(st_beat[active_mask])),
            float(np.mean(st_beat[~active_mask])),
            float(np.mean(late_beat)),
            float(np.mean(wave_beat[outage_mask])),
        ],
        dtype=np.float64,
    )
    return metrics, max_amp, max_limb_err


def build_population_schedule(master_seed: int = 2026123101) -> List[Tuple[int, str, Tuple[int, int], str, str, int]]:
    """Build deterministic 4 x 3 x 3 x 32 = 1,152 recording schedule."""
    rng = np.random.default_rng(master_seed)
    schedule: List[Tuple[int, str, Tuple[int, int], str, str, int]] = []
    rec_id = 0
    for lp_name, lp_ids in LEAD_PAIRS:
        for c_name in ("Rotation", "Motion", "Loss"):
            for a_name in ("Gradual", "Moderate", "Brisk"):
                for _ in range(32):
                    seed = int(rng.integers(1, 2**63 - 1))
                    schedule.append((rec_id, lp_name, lp_ids, c_name, a_name, seed))
                    rec_id += 1
    return schedule
