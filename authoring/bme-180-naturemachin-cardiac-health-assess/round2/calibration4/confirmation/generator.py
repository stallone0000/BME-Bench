"""Independent hidden synthetic benchmark generator strictly per CONTRACT.md."""

from __future__ import annotations

import numpy as np

LEAD_PAIRS = [
    ("I + V2", (0, 7)),
    ("II + V2", (1, 7)),
    ("I + II", (0, 1)),
    ("V2 + V5", (7, 10)),
]

CONTACT_CONDITIONS = {
    "Rotation": {
        "angle_ceil": 0.84,
        "gain_dev": 0.22,
        "bb_sd": 0.022,
        "p_contact": 0.22,
        "p_loss": 0.075,
    },
    "Motion": {
        "angle_ceil": 0.63,
        "gain_dev": 0.16,
        "bb_sd": 0.030,
        "p_contact": 0.53,
        "p_loss": 0.080,
    },
    "Loss": {
        "angle_ceil": 0.74,
        "gain_dev": 0.18,
        "bb_sd": 0.025,
        "p_contact": 0.36,
        "p_loss": 0.155,
    },
}

ACTIVITY_CONDITIONS = {
    "Gradual": {
        "nom_cycles": 1.20,
        "d_sd": 0.73,
        "s_sd": 0.037,
        "q_sd": 1.4,
    },
    "Moderate": {
        "nom_cycles": 1.65,
        "d_sd": 0.88,
        "s_sd": 0.046,
        "q_sd": 1.7,
    },
    "Brisk": {
        "nom_cycles": 2.10,
        "d_sd": 1.04,
        "s_sd": 0.053,
        "q_sd": 2.0,
    },
}

CONTACT_ORDER = ["Rotation", "Motion", "Loss"]
ACTIVITY_ORDER = ["Gradual", "Moderate", "Brisk"]

BOUNDS = {"D": 10.0, "S": 0.22, "Q": 11.0, "P": 5.0}
P_SD = 1.25
N_BEATS = 32
N_SAMPLES = 200
SUBJECTS_PER_CELL = 32
BASE_SEEDS = (4248873265, 2955307315)

PERMS_3 = [
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
]

_T = np.arange(N_SAMPLES, dtype=np.float64)


def _asym_gauss(t: np.ndarray, center: float, s_left: float, s_right: float) -> np.ndarray:
    s = np.where(t < center, s_left, s_right)
    return np.exp(-0.5 * ((t - center) / s) ** 2)


def _rot3(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def generate_calibration(rng: np.random.Generator) -> np.ndarray:
    """Generate clean subject calibration [2, 9, 13, 200] float64 via 3D cardiac dipole + PPG."""
    # Realistic anatomical heart orientation variation (frontal axis ~+-28 deg, 3D tilt ~+-14 deg)
    r_heart = _rot3(rng.uniform(-0.24, 0.24), rng.uniform(-0.24, 0.24), rng.uniform(-0.48, 0.48))

    # Fixed subject-specific limb and chest lead fields
    v_i = np.array([1.0, 0.0, 0.0]) + rng.normal(0.0, 0.04, 3)
    v_ii = np.array([0.5, 0.8660254, 0.0]) + rng.normal(0.0, 0.04, 3)
    v_iii = v_ii - v_i
    v_avr = -0.5 * (v_i + v_ii)
    v_avl = v_i - 0.5 * v_ii
    v_avf = v_ii - 0.5 * v_i

    prec_base = np.array([
        [-0.45, 0.05, 0.88],
        [-0.10, 0.12, 0.96],
        [0.42, 0.28, 0.72],
        [0.78, 0.35, 0.38],
        [0.92, 0.28, 0.08],
        [0.95, 0.18, -0.15],
    ])
    prec = prec_base + rng.normal(0.0, 0.05, prec_base.shape)
    lead_mat = np.vstack([v_i, v_ii, v_iii, v_avr, v_avl, v_avf, prec]) @ r_heart.T

    # Subject-specific dipole component templates (anatomically balanced 3D VCG loop)
    p_c = rng.uniform(40.0, 46.0)
    p_w = rng.uniform(4.2, 5.4)
    p_vec = np.array([0.165, 0.19, 0.085]) * rng.uniform(0.80, 1.25, 3)

    q_dt = rng.uniform(-5.6, -4.0)
    s_dt = rng.uniform(4.2, 6.0)
    q_vec = np.array([-0.25, 0.16, 0.55]) * rng.uniform(0.80, 1.25, 3)
    r_vec = np.array([1.165, 0.99, -0.428]) * rng.uniform(0.85, 1.20, 3)
    s_vec = np.array([-0.35, 0.25, -1.02]) * rng.uniform(0.80, 1.25, 3)
    d2_vec = np.array([0.65, -0.22, 0.59]) * rng.uniform(0.75, 1.25, 3)

    st_vec = np.array([-0.037, -0.038, 0.022]) * rng.uniform(0.75, 1.25, 3)
    t_c0 = rng.uniform(138.0, 148.0)
    t_vec = np.array([0.295, 0.277, 0.239]) * rng.uniform(0.80, 1.25, 3)
    t_pat_shift = np.array([0.185, 0.171, 0.145]) * rng.uniform(0.75, 1.25, 3)

    ppg_c0 = rng.uniform(104.0, 114.0)
    ppg_amp0 = rng.uniform(0.92, 1.16)
    ppg_refl_dt = rng.uniform(32.0, 42.0)
    ppg_refl_r = rng.uniform(0.28, 0.40)

    eff_az_sign = -1.0 if rng.random() < 0.5 else 1.0

    cal = np.zeros((2, 9, 13, N_SAMPLES), dtype=np.float64)
    for pat in range(2):
        for k in range(9):
            z = -1.0 + 0.25 * k
            # Gentle realistic QRS axis shift with effort; larger shift with conduction pattern
            ax = 0.025 * z - 0.08 * pat
            ay = 0.025 * z - 0.10 * pat
            az = (eff_az_sign * 0.075) * z + 0.22 * pat
            r_eff = _rot3(ax, ay, az)

            w_scale = 1.0 + 0.45 * pat - 0.04 * z
            # Physiologically opposite QRS vs pulse amplitude modulation with exertion
            amp_qrs = 1.0 - 0.075 * z - 0.04 * pat

            d = np.zeros((3, N_SAMPLES), dtype=np.float64)
            # P wave (vanishes near baseline [4, 14))
            d += np.outer(p_vec * (1.0 + 0.10 * z), np.exp(-0.5 * ((_T - (p_c - 1.2 * z)) / p_w) ** 2))
            # Ventricular QRS dipole loop anchored at sample 70
            d += np.outer(r_eff @ (q_vec * amp_qrs), np.exp(-0.5 * ((_T - (70.0 + q_dt * w_scale)) / (2.30 * w_scale)) ** 2))
            d += np.outer(r_eff @ (r_vec * amp_qrs), np.exp(-0.5 * ((_T - (70.0 + 0.8 * pat)) / (3.02 * w_scale)) ** 2))
            d += np.outer(r_eff @ (s_vec * amp_qrs), np.exp(-0.5 * ((_T - (70.0 + s_dt * w_scale)) / (2.78 * w_scale)) ** 2))
            if pat == 1:
                d += np.outer(r_eff @ d2_vec, np.exp(-0.5 * ((_T - (78.5 - 0.5 * z)) / 4.25) ** 2))
            # ST segment displacement (smooth physiological plateau across [90, 130])
            st_env = 0.5 * (1.0 + np.tanh((_T - 89.0) / 6.0)) * 0.5 * (1.0 - np.tanh((_T - 132.0) / 10.0))
            d += np.outer(st_vec * (0.20 + 1.25 * z - 0.55 * pat), st_env)
            # Repolarization T wave (strong effort dependence -> couples ST/T to lagged h_n and PPG)
            tc = t_c0 - 5.2 * z + 5.8 * pat
            tw_l = 13.5 - 1.2 * z + 2.0 * pat
            tw_r = 11.5 - 1.0 * z + 1.5 * pat
            t_v = r_eff @ (t_vec * (1.0 + 0.30 * z) - pat * t_pat_shift)
            d += np.outer(t_v, _asym_gauss(_T, tc, tw_l, tw_r))

            ecg = lead_mat @ d
            # Enforce exact Einthoven & Goldberger identities
            ecg[2] = ecg[1] - ecg[0]
            ecg[3] = -0.5 * (ecg[0] + ecg[1])
            ecg[4] = ecg[0] - 0.5 * ecg[1]
            ecg[5] = ecg[1] - 0.5 * ecg[0]
            cal[pat, k, :12, :] = ecg

            # Optical PPG: positive delayed pulse + diastolic reflection (coupled gain & effort)
            pc = ppg_c0 - 2.5 * z + 3.0 * pat
            p_amp = ppg_amp0 * (1.0 + 0.165 * z - 0.08 * pat)
            ppg = p_amp * (
                _asym_gauss(_T, pc, 9.8 - 0.6 * z, 16.4 - 0.8 * z)
                + (ppg_refl_r * (1.0 - 0.13 * z)) * _asym_gauss(_T, pc + ppg_refl_dt - 2.4 * z, 11.4, 17.4)
            )
            cal[pat, k, 12, :] = ppg

    # Keep clean ECG comfortably within [-2.9, 2.9] mV so A in [0.96, 1.04] is far from +-4 mV
    peak_ecg = np.max(np.abs(cal[:, :, :12, :]))
    if peak_ecg > 2.85:
        cal[:, :, :12, :] *= 2.85 / peak_ecg

    return cal


def catmull_rom_eval(arr: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Evaluate Catmull-Rom cubic interpolation along last axis of arr [..., 200] at positions v [200]."""
    vc = np.clip(v, 0.0, float(N_SAMPLES - 1))
    i = np.floor(vc).astype(np.int64)
    f = vc - i
    im1 = np.clip(i - 1, 0, N_SAMPLES - 1)
    i0 = np.clip(i, 0, N_SAMPLES - 1)
    ip1 = np.clip(i + 1, 0, N_SAMPLES - 1)
    ip2 = np.clip(i + 2, 0, N_SAMPLES - 1)

    a = arr[..., im1]
    b = arr[..., i0]
    c1 = arr[..., ip1]
    d = arr[..., ip2]
    return b + 0.5 * f * (
        (c1 - a) + f * ((2.0 * a - 5.0 * b + 4.0 * c1 - d) + f * (3.0 * (b - c1) + d - a))
    )


def eval_F_vec(cal: np.ndarray, pat: int, channels: slice | int, z_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
    """Evaluate F(pat, channels, z_arr, v_arr) with linear effort interpolation and Catmull-Rom sample interpolation."""
    zc = np.clip(z_arr, -1.0, 1.0)
    u_z = (zc + 1.0) * 4.0
    k0 = np.clip(np.floor(u_z).astype(np.int64), 0, 7)
    alpha = u_z - k0

    # Evaluate Catmull-Rom for all 9 effort settings on requested channels, then linearly mix per sample
    sub = cal[pat, :, channels, :]  # [9, C, 200] or [9, 200]
    interp_all = catmull_rom_eval(sub, v_arr)  # [9, C, 200] or [9, 200]
    idx = np.arange(N_SAMPLES)
    if interp_all.ndim == 3:
        low = interp_all[k0, :, idx].T   # [C, 200]
        high = interp_all[k0 + 1, :, idx].T
        return low * (1.0 - alpha)[None, :] + high * alpha[None, :]
    low = interp_all[k0, idx]
    high = interp_all[k0 + 1, idx]
    return low * (1.0 - alpha) + high * alpha


def _sample_outage_starts(rng: np.random.Generator) -> list[int]:
    """Sample 4 disjoint two-beat burst starts in [1, 30] separated by >= 1 non-outage beat."""
    # Map 4 starts s0 < s1 < s2 < s3 in [1, 30] with s_{k+1} >= s_k + 3
    # Let y_k = s_k - 3*k; then 1 <= y0 <= y1 <= y2 <= y3 <= 30 - 9 = 21
    # Sample 4 integers with replacement in [1, 21] and sort, or without replacement in [1, 24]
    y = np.sort(rng.integers(1, 22, size=4))
    return [int(y[k] + 3 * k) for k in range(4)]


def generate_recording(
    lead_pair_idx: int,
    contact_name: str,
    activity_name: str,
    subject_idx: int,
) -> dict:
    """Generate one complete deterministic 32-beat recording strictly per CONTRACT.md."""
    contact_idx = CONTACT_ORDER.index(contact_name)
    activity_idx = ACTIVITY_ORDER.index(activity_name)
    rec_id = ((lead_pair_idx * 3 + contact_idx) * 3 + activity_idx) * SUBJECTS_PER_CELL + subject_idx
    # Two independent, equally weighted 16-subject panels per cell.
    panel, within_cell = divmod(subject_idx, 16)
    panel_id = (rec_id // SUBJECTS_PER_CELL) * 16 + within_cell
    rng = np.random.default_rng(BASE_SEEDS[panel] + panel_id * 104729)

    pair_name, (id_lo, id_hi) = LEAD_PAIRS[lead_pair_idx]
    assert id_lo < id_hi < 12
    c_cfg = CONTACT_CONDITIONS[contact_name]
    a_cfg = ACTIVITY_CONDITIONS[activity_name]

    cal = generate_calibration(rng)

    # Channel permutation for ids (cycles across all 6 permutations)
    perm = PERMS_3[panel_id % 6]
    canon_ids = [id_lo, id_hi, 12]
    ids = np.array([canon_ids[p] for p in perm], dtype=np.int64)

    # Packet loss mask in canonical order [32, 3, 8] (0: id_lo, 1: id_hi, 2: PPG)
    lost_canon = rng.random((N_BEATS, 3, 8)) < c_cfg["p_loss"]

    outage_starts = _sample_outage_starts(rng)
    is_outage = np.zeros(N_BEATS, dtype=bool)
    for bs in outage_starts:
        is_outage[bs] = True
        is_outage[bs + 1] = True
        lost_canon[bs, 0, :] = True
        lost_canon[bs, 1, :] = True
        lost_canon[bs + 1, 0, :] = True
        lost_canon[bs + 1, 1, :] = True

    assert not is_outage[0]
    assert int(is_outage.sum()) == 8

    # Outside bursts: at least one electrical channel retains patches 2 and 3 together
    for n in range(N_BEATS):
        if not is_outage[n]:
            ok0 = (not lost_canon[n, 0, 2]) and (not lost_canon[n, 0, 3])
            ok1 = (not lost_canon[n, 1, 2]) and (not lost_canon[n, 1, 3])
            if not (ok0 or ok1):
                keep = int(rng.integers(0, 2))
                lost_canon[n, keep, 2] = False
                lost_canon[n, keep, 3] = False
        # Optical patches 3 through 6 always retained
        lost_canon[n, 2, 3:7] = False

    # Effort schedule e_n and lagged repolarization h_n
    cycles = rng.uniform(a_cfg["nom_cycles"] - 0.24, a_cfg["nom_cycles"] + 0.24)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    beats = np.arange(N_BEATS, dtype=np.float64)
    e_seq = np.clip(
        0.86 * np.sin(2.0 * np.pi * cycles * beats / float(N_BEATS) + phase)
        + rng.normal(0.0, 0.075, size=N_BEATS),
        -1.0,
        1.0,
    )
    h_seq = np.empty(N_BEATS, dtype=np.float64)
    h_seq[0] = e_seq[0]
    for n in range(1, N_BEATS):
        h_seq[n] = 0.8 * h_seq[n - 1] + 0.2 * e_seq[n]

    # Pattern sequence p_n (constant during total electrical loss; 0.14 flip prob otherwise)
    p_seq = np.empty(N_BEATS, dtype=np.int64)
    p_seq[0] = int(rng.integers(0, 2))
    for n in range(1, N_BEATS):
        if is_outage[n]:
            p_seq[n] = p_seq[n - 1]
        elif rng.random() < 0.14:
            p_seq[n] = 1 - p_seq[n - 1]
        else:
            p_seq[n] = p_seq[n - 1]

    # AR(1) beat warp parameters D, S, Q, P
    def _sample_ar1(bound: float, sd: float) -> np.ndarray:
        seq = np.empty(N_BEATS, dtype=np.float64)
        seq[0] = rng.uniform(-0.78 * bound, 0.78 * bound)
        for n in range(1, N_BEATS):
            seq[n] = np.clip(0.95 * seq[n - 1] + rng.normal(0.0, sd), -bound, bound)
        return seq

    d_seq = _sample_ar1(BOUNDS["D"], a_cfg["d_sd"])
    s_seq = _sample_ar1(BOUNDS["S"], a_cfg["s_sd"])
    q_seq = _sample_ar1(BOUNDS["Q"], a_cfg["q_sd"])
    p_off_seq = _sample_ar1(BOUNDS["P"], P_SD)
    a_seq = rng.uniform(0.96, 1.04, size=N_BEATS)

    # Two unannounced placement changes (3 segments)
    s1 = int(rng.integers(7, 15))
    s2 = int(rng.integers(max(s1 + 5, 17), 27))
    # Recording-level electrical gain deviations and optical bias
    delta1 = float(rng.uniform(-0.032, 0.032))
    delta2 = float(rng.uniform(-0.032, 0.032))
    opt_bias = float(rng.uniform(-0.02, 0.02))
    mains_hz = 50.0 if rng.random() < 0.5 else 60.0

    # Per-placement nominal angle and shared gain
    seg_theta = rng.uniform(-c_cfg["angle_ceil"], c_cfg["angle_ceil"], size=3)
    seg_gain = rng.uniform(1.0 - c_cfg["gain_dev"], 1.0 + c_cfg["gain_dev"], size=3)

    # Two recurrent repolarization episodes. The direction and sign are
    # stable within each run, independent of the conduction switches.
    axes = cal[0, 4, :12][:, [70, 144, 76]].copy()
    axes /= np.sqrt(np.mean(axes**2, axis=0))
    loads = np.zeros((N_BEATS, 2))
    length = int(rng.integers(6, 11))
    cuts = np.sort(rng.choice(np.arange(1, 16), size=2, replace=False))
    mode = int(rng.integers(2))
    for start, size in [(cuts[0], length), (cuts[1]+length, 16-length)]:
        peak = rng.choice([-1., 1.]) * rng.uniform(.095, .165)
        loads[start:start+size, mode] = peak * rng.uniform(.82, 1.18, size)
        mode = 1-mode
    background = _sample_ar1(.042, .014)
    reflection = _sample_ar1(.095, .038)
    response = rng.uniform(.70, 1.25, 3)
    transit = rng.uniform(-3., 3.)

    targets = np.empty((N_BEATS, 12, N_SAMPLES), dtype=np.float64)
    wearable_canon = np.empty((N_BEATS, 3, N_SAMPLES), dtype=np.float64)

    v_knots = np.array([0.0, 36.0, 50.0, 90.0, 126.0, 199.0], dtype=np.float64)

    for n in range(N_BEATS):
        pat = int(p_seq[n])
        u = _T - d_seq[n]
        u_knots = np.array(
            [0.0, 36.0, 50.0 - 20.0 * s_seq[n], 90.0 + 20.0 * s_seq[n], 126.0 + q_seq[n], 199.0 + q_seq[n]],
            dtype=np.float64,
        )
        v = np.interp(u, u_knots, v_knots)
        b_blend = np.clip((v - 90.0) / 12.0, 0.0, 1.0)
        z_ecg = (1.0 - b_blend) * e_seq[n] + b_blend * h_seq[n]

        y_ecg = a_seq[n] * eval_F_vec(cal, pat, slice(0, 12), z_ecg, v)
        plateau = .25 * (1 + np.tanh((v-91)/5)) * (1 - np.tanh((v-128)/8))
        late = np.exp(-.5*((v-146)/14)**2)
        first, second = loads[n]
        y_ecg += np.outer(axes[:, 0] * first, plateau - .75*late)
        y_ecg += np.outer(axes[:, 1] * second, plateau + .75*late)
        y_ecg += np.outer(axes[:, 2] * background[n], plateau + .4*late)
        # Re-enforce exact float64 limb identities to avoid floating-point rounding drift
        y_ecg[2] = y_ecg[1] - y_ecg[0]
        y_ecg[3] = -0.5 * (y_ecg[0] + y_ecg[1])
        y_ecg[4] = y_ecg[0] - 0.5 * y_ecg[1]
        y_ecg[5] = y_ecg[1] - 0.5 * y_ecg[0]
        targets[n] = y_ecg

        y_ppg = eval_F_vec(cal, pat, 12, np.full(N_SAMPLES, e_seq[n]), u - p_off_seq[n])

        # Vascular covariation, with a separately drifting reflection.
        for offset, value, scale in zip((137., 155., 146.), (first, second, reflection[n]), response):
            y_ppg += scale * value * np.exp(-.5*((u-p_off_seq[n]-offset-transit)/10)**2)

        seg = 0 if n < s1 else (1 if n < s2 else 2)
        g_cur = float(seg_gain[seg])
        th = float(seg_theta[seg] + rng.normal(0.0, 0.018))
        cth, sth = np.cos(th), np.sin(th)

        y1 = y_ecg[id_lo]
        y2 = y_ecg[id_hi]
        w1 = g_cur * (1.0 + delta1) * (cth * y1 - sth * y2)
        w2 = g_cur * (1.0 + delta2) * (sth * y1 + cth * y2)
        w_opt = g_cur * (1.0 + opt_bias + rng.normal(0.0, 0.01)) * y_ppg

        w_beat = np.stack([w1, w2, w_opt], axis=0)

        # A transient on a single contact can resemble ST displacement.
        if rng.random() < .32:
            onset = rng.uniform(83., 107.)
            release = onset + rng.uniform(24., 54.)
            w_beat[rng.integers(2)] += rng.uniform(-.26, .26) * .25 * (
                1 + np.tanh((_T-onset)/5)) * (1 - np.tanh((_T-release)/8))

        # Additive artifacts per channel independently, before packet erasure
        for ch in range(3):
            opt_scale = 0.38 if ch == 2 else 1.0
            # Broadband noise
            w_beat[ch] += rng.normal(0.0, c_cfg["bb_sd"], size=N_SAMPLES)
            # Sinusoidal baseline wander
            w_amp = rng.uniform(0.025, 0.14) * opt_scale
            w_rate = rng.uniform(0.004, 0.029)
            w_phi = rng.uniform(0.0, 2.0 * np.pi)
            w_beat[ch] += w_amp * np.sin(w_rate * _T + w_phi)
            # Mains pickup (50 or 60 Hz)
            m_phi = rng.uniform(0.0, 2.0 * np.pi)
            w_beat[ch] += (0.65 * c_cfg["bb_sd"]) * np.sin(2.0 * np.pi * mains_hz * _T / 250.0 + m_phi)
            # Localized motion/contact transient
            if rng.random() < c_cfg["p_contact"]:
                c_pos = rng.uniform(0.0, 199.0)
                c_wid = rng.uniform(1.5, 10.0)
                c_ht = rng.uniform(-0.5, 0.5)
                env = np.exp(-0.5 * ((_T - c_pos) / c_wid) ** 2)
                w_beat[ch] += opt_scale * env * (c_ht + rng.normal(0.0, 0.11, size=N_SAMPLES))

            # Zero erased packets before encoding
            for patch in range(8):
                if lost_canon[n, ch, patch]:
                    w_beat[ch, 25 * patch : 25 * (patch + 1)] = 0.0

        wearable_canon[n] = w_beat

    # Apply recording channel permutation to wearable signals and lost mask
    perm_idx = np.array(perm, dtype=np.int64)
    signals = wearable_canon[:, perm_idx, :].astype(np.float32)
    lost = lost_canon[:, perm_idx, :]

    return {
        "rec_id": rec_id,
        "lead_pair": pair_name,
        "contact": contact_name,
        "activity": activity_name,
        "subject_idx": subject_idx,
        "ids": ids,
        "calibration": cal,
        "signals": signals,
        "lost": lost,
        "targets": targets,
        "active": np.any(loads != 0, axis=1),
        "is_outage": is_outage,
    }


def iter_all_specs():
    """Yield (lead_pair_idx, contact_name, activity_name, subject_idx) for all 1152 recordings."""
    for lp_idx in range(len(LEAD_PAIRS)):
        for contact in CONTACT_ORDER:
            for activity in ACTIVITY_ORDER:
                for subj in range(SUBJECTS_PER_CELL):
                    yield lp_idx, contact, activity, subj
