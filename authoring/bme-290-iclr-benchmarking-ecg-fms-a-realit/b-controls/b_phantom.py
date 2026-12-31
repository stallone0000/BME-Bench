"""Independent 12-regime synthetic 12-lead ECG acquisition & morphology generator.

Strictly constructed from CONTRACT.md without inspecting any solution code.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit

N_SAMPLES = 1000
FS = 100.0
N_LEADS = 12
REGIMES_PER_SUITE = 12
RECORDS_PER_REGIME = 96

REGIME_NAMES = (
    "R01_sinus_baseline_drift",
    "R02_st_elevation_plateau",
    "R03_broad_discordant_ectopic",
    "R04_t_wave_alternans",
    "R05_tachycardia_overlap",
    "R06_bradycardia_edge_beats",
    "R07_muscle_tremor_bursts",
    "R08_line_interference_coherent",
    "R09_electrode_transients",
    "R10_rank_deficient_precordial_drop",
    "R11_simultaneous_multi_lead_gaps",
    "R12_combined_multifault_stress",
)

_EINTHOVEN = np.array(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-0.5, -0.5],
        [1.0, -0.5],
        [-0.5, 1.0],
    ],
    dtype=np.float64,
)

# Canonical horizontal-plane precordial vectors (X=leftward, Y=inferior, Z=posterior)
_PRECORDIAL_BASE = np.array(
    [
        [-0.38, -0.10, -0.92],
        [0.02, -0.06, -0.99],
        [0.40, 0.06, -0.91],
        [0.70, 0.16, -0.69],
        [0.90, 0.15, -0.40],
        [0.97, 0.08, -0.20],
    ],
    dtype=np.float64,
)

_SOS_EMG = butter(4, [15.0, 44.0], btype="bandpass", fs=FS, output="sos")


def _rot3(rng, max_deg=11.0):
    ax, ay, az = np.deg2rad(rng.uniform(-max_deg, max_deg, size=3))
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def sample_field(rng):
    """Subject-specific (12,3) lead field obeying exact Einthoven/Goldberger limb laws."""
    R = _rot3(rng, max_deg=11.0)
    axis_scale = rng.uniform(0.90, 1.12, size=3)
    M = R * axis_scale[None, :]

    limb_base = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, np.sqrt(0.75), 0.0],
        ],
        dtype=np.float64,
    )
    limb_jitter = rng.normal(0.0, 0.035, size=(2, 3))
    limb_gain = rng.uniform(0.92, 1.10, size=(2, 1))
    f_12 = ((limb_base + limb_jitter) @ M.T) * limb_gain
    f_limb = _EINTHOVEN @ f_12

    prec_jitter = rng.normal(0.0, 0.055, size=(6, 3))
    prec_gain = rng.uniform(0.90, 1.12, size=(6, 1))
    f_prec = ((_PRECORDIAL_BASE + prec_jitter) @ M.T) * prec_gain

    field = np.vstack([f_limb, f_prec]).astype(np.float64)
    return field


def _unit_vec(az_deg, el_deg):
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    return np.array(
        [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)],
        dtype=np.float64,
    )


def sample_triggers(rng, regime):
    """Generate realistic adult beat clock with regime-specific rhythm patterns."""
    if regime == "R05_tachycardia_overlap":
        base_rr = rng.uniform(56.0, 67.0)
        start = rng.uniform(14.0, base_rr - 4.0)
    elif regime == "R06_bradycardia_edge_beats":
        base_rr = rng.uniform(96.0, 132.0)
        if rng.random() < 0.5:
            start = rng.uniform(4.0, 14.0)
        else:
            start = rng.uniform(25.0, 75.0)
    elif regime in ("R03_broad_discordant_ectopic", "R12_combined_multifault_stress"):
        base_rr = rng.uniform(72.0, 96.0)
        start = rng.uniform(20.0, base_rr)
    else:
        base_rr = rng.uniform(70.0, 100.0)
        start = rng.uniform(16.0, base_rr)

    rsa_amp = rng.uniform(0.02, 0.06) * base_rr
    rsa_freq = rng.uniform(0.14, 0.28)
    rsa_phase = rng.uniform(0.0, 2.0 * np.pi)

    irregular_af = regime == "R06_bradycardia_edge_beats" and rng.random() < 0.35

    pos = float(start)
    beats = []
    ectopic_flags = []

    ectopic_targets = set()
    if regime == "R03_broad_discordant_ectopic":
        n_ect = int(rng.integers(2, 4))
        ectopic_targets = set(rng.choice(np.arange(1, 9), size=n_ect, replace=False).tolist())
    elif regime == "R12_combined_multifault_stress":
        n_ect = int(rng.integers(1, 3))
        ectopic_targets = set(rng.choice(np.arange(1, 9), size=n_ect, replace=False).tolist())

    k = 0
    while pos < N_SAMPLES - 1:
        r = int(np.round(pos))
        if 0 <= r < N_SAMPLES and (not beats or r > beats[-1] + 24):
            is_ect = k in ectopic_targets
            beats.append(r)
            ectopic_flags.append(is_ect)
        if irregular_af:
            step = rng.uniform(66.0, 128.0)
        else:
            step = base_rr + rsa_amp * np.sin(2.0 * np.pi * rsa_freq * (pos / FS) + rsa_phase) + rng.normal(0.0, 1.3)
            if (k + 1) in ectopic_targets:
                step *= rng.uniform(0.72, 0.82)
            elif k in ectopic_targets:
                step *= rng.uniform(1.16, 1.28)
        pos += max(step, 42.0)
        k += 1

    if regime == "R06_bradycardia_edge_beats" and beats and beats[-1] < 982 and rng.random() < 0.5:
        edge_r = int(rng.integers(986, 997))
        if edge_r > beats[-1] + 50:
            beats.append(edge_r)
            ectopic_flags.append(False)

    if len(beats) < 2:
        beats = [160, 660]
        ectopic_flags = [False, False]

    triggers = np.array(beats, dtype=np.int64)
    return triggers, np.array(ectopic_flags, dtype=bool), base_rr, irregular_af


def synthesize_cardiac_dipole(rng, triggers, ectopic_flags, base_rr, irregular_af, regime):
    """Synthesize clean (1000,3) 3D equivalent cardiac dipole C(t) with isoelectric zero."""
    t = np.arange(N_SAMPLES, dtype=np.float64)
    C = np.zeros((N_SAMPLES, 3), dtype=np.float64)

    qrs_az = rng.uniform(-25.0, 95.0)
    qrs_el = rng.uniform(-35.0, 15.0)
    t_az = qrs_az + rng.uniform(-32.0, 32.0)
    t_el = rng.uniform(-28.0, 15.0)
    p_az = rng.uniform(25.0, 75.0)
    p_el = rng.uniform(-18.0, 10.0)

    qrs_amp_base = rng.uniform(0.85, 1.50)
    t_amp_base = rng.uniform(0.24, 0.46)
    p_amp_base = rng.uniform(0.08, 0.15)
    qrs_w_base = rng.uniform(1.55, 2.25)
    pr_base = rng.uniform(13.0, 17.5)

    q_dir = _unit_vec(qrs_az - rng.uniform(95.0, 145.0), -qrs_el + rng.uniform(-15.0, 15.0))
    r_dir = _unit_vec(qrs_az, qrs_el)
    s_dir = _unit_vec(qrs_az + rng.uniform(105.0, 160.0), rng.uniform(10.0, 42.0))
    t_dir_base = _unit_vec(t_az, t_el)
    p_dir = _unit_vec(p_az, p_el)

    q_ratio = rng.uniform(0.10, 0.26)
    s_ratio = rng.uniform(0.15, 0.36)

    if regime == "R02_st_elevation_plateau":
        st_amp_base = rng.uniform(0.14, 0.26) * rng.choice([-1.0, 1.0])
    elif regime == "R12_combined_multifault_stress":
        st_amp_base = rng.uniform(0.10, 0.20) * rng.choice([-1.0, 1.0])
    else:
        st_amp_base = rng.uniform(-0.035, 0.035)
    st_dir = _unit_vec(qrs_az + rng.uniform(-40.0, 40.0), rng.uniform(-32.0, 22.0))

    has_alternans = regime in ("R04_t_wave_alternans", "R12_combined_multifault_stress")
    alt_depth = rng.uniform(0.28, 0.45) if regime == "R04_t_wave_alternans" else (
        rng.uniform(0.18, 0.30) if regime == "R12_combined_multifault_stress" else 0.0
    )
    alt_tilt = rng.uniform(14.0, 26.0) if has_alternans else 0.0

    ect_az = qrs_az + rng.choice([-1.0, 1.0]) * rng.uniform(75.0, 150.0)
    ect_el = rng.uniform(-40.0, 40.0)
    ect_r_dir = _unit_vec(ect_az, ect_el)
    ect_s_dir = _unit_vec(ect_az + rng.uniform(110.0, 160.0), -ect_el)
    ect_t_dir = _unit_vec(ect_az + 180.0 + rng.uniform(-22.0, 22.0), -ect_el * 0.7)
    ect_w_base = rng.uniform(3.1, 4.1)

    n_beats = len(triggers)
    for k, (r, is_ect) in enumerate(zip(triggers, ectopic_flags)):
        if k > 0:
            rr_loc = float(triggers[k] - triggers[k - 1])
        elif n_beats > 1:
            rr_loc = float(triggers[1] - triggers[0])
        else:
            rr_loc = base_rr
        rr_clamped = np.clip(rr_loc, 48.0, 128.0)

        resp_mod = 1.0 + 0.04 * np.sin(2.0 * np.pi * 0.22 * (r / FS)) + rng.normal(0.0, 0.018)
        dt = t - float(r)

        if is_ect:
            w_e = ect_w_base * rng.uniform(0.96, 1.04)
            amp_e = qrs_amp_base * rng.uniform(1.00, 1.18)
            qrs = (
                amp_e * np.exp(-0.5 * ((dt + 0.7) / w_e) ** 2)[:, None] * ect_r_dir
                + 0.42 * amp_e * np.exp(-0.5 * ((dt - 3.4) / (w_e * 0.90)) ** 2)[:, None] * ect_s_dir
            )
            qt_e = np.clip(22.0 + 0.09 * rr_clamped + rng.normal(0.0, 0.9), 24.0, 32.0)
            dt_t = dt - qt_e
            w_tl = rng.uniform(5.2, 6.4)
            w_tr = rng.uniform(4.0, 5.0)
            tw_env = np.where(dt_t < 0.0, np.exp(-0.5 * (dt_t / w_tl) ** 2), np.exp(-0.5 * (dt_t / w_tr) ** 2))
            t_wave = (t_amp_base * rng.uniform(1.05, 1.32)) * tw_env[:, None] * ect_t_dir
            st_win = expit((dt - 5.5) / 1.6) * expit((qt_e - 4.0 - dt) / 2.4)
            st_wave = (0.09 * amp_e) * st_win[:, None] * ect_t_dir
            C += qrs + st_wave + t_wave
        else:
            if not irregular_af:
                pr = pr_base + rng.normal(0.0, 0.4)
                wp = rng.uniform(2.3, 3.2)
                if regime == "R05_tachycardia_overlap":
                    pr = rng.uniform(12.0, 13.8)
                    wp = rng.uniform(2.0, 2.5)
                p_wave = (p_amp_base * resp_mod) * np.exp(-0.5 * ((dt + pr) / wp) ** 2)[:, None] * p_dir
                C += p_wave

            w_r = qrs_w_base * rng.uniform(0.97, 1.03)
            amp_qrs = qrs_amp_base * resp_mod
            d_q = 1.25 * w_r
            d_s = 1.38 * w_r
            qrs = (
                (q_ratio * amp_qrs) * np.exp(-0.5 * ((dt + d_q) / (0.72 * w_r)) ** 2)[:, None] * q_dir
                + amp_qrs * np.exp(-0.5 * (dt / w_r) ** 2)[:, None] * r_dir
                + (s_ratio * amp_qrs) * np.exp(-0.5 * ((dt - d_s) / (0.85 * w_r)) ** 2)[:, None] * s_dir
            )

            qt_k = np.clip(16.5 + 0.135 * rr_clamped + rng.normal(0.0, 0.6), 20.0, 32.0)
            if regime == "R05_tachycardia_overlap":
                qt_k = np.clip(qt_k, 19.5, 24.5)

            if abs(st_amp_base) > 1e-4:
                j_on = 4.2 + 0.5 * w_r
                j_off = qt_k - 4.0
                if j_off > j_on + 3.5:
                    st_env = expit((dt - j_on) / 1.3) * expit((j_off - dt) / 2.2)
                    C += (st_amp_base * resp_mod) * st_env[:, None] * st_dir

            dt_t = dt - qt_k
            w_tl = rng.uniform(4.6, 6.0) if regime != "R05_tachycardia_overlap" else rng.uniform(3.9, 4.8)
            w_tr = w_tl * rng.uniform(0.72, 0.84)
            tw_env = np.where(dt_t < 0.0, np.exp(-0.5 * (dt_t / w_tl) ** 2), np.exp(-0.5 * (dt_t / w_tr) ** 2))

            if has_alternans:
                sign = 1.0 if (k % 2 == 0) else -1.0
                t_scale = 1.0 + sign * alt_depth
                t_dir_k = _unit_vec(t_az + sign * alt_tilt, t_el)
            else:
                t_scale = 1.0 + rng.normal(0.0, 0.025)
                t_dir_k = t_dir_base

            t_wave = (t_amp_base * resp_mod * t_scale) * tw_env[:, None] * t_dir_k
            C += qrs + t_wave

    return C


def synthesize_displacement(rng, regime):
    """Smooth sub-Hz source-space displacement D(t) + constant DC offset.

    Strictly respects max |diff(D)| <= 0.022 mV/sample (well under 0.0345 limit).
    """
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    D = np.zeros((N_SAMPLES, 3), dtype=np.float64)

    strong_drift = regime in ("R01_sinus_baseline_drift", "R06_bradycardia_edge_beats", "R12_combined_multifault_stress")
    dc_lim = 0.85 if strong_drift else 0.60
    ac_scale = 0.50 if strong_drift else 0.36
    f_max = 0.37 if strong_drift else 0.31

    for j in range(3):
        dc = rng.uniform(-dc_lim, dc_lim)
        drift = np.full(N_SAMPLES, dc, dtype=np.float64)
        drift += rng.uniform(-0.16, 0.16) * (t - 5.0) / 5.0
        n_comp = 3
        freqs = rng.uniform(0.05, f_max, size=n_comp)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_comp)
        amps = rng.uniform(0.05, ac_scale / np.sqrt(n_comp), size=n_comp)
        for f, p, a in zip(freqs, phases, amps):
            drift += a * np.sin(2.0 * np.pi * f * t + p)
        D[:, j] = drift

    max_step = float(np.max(np.abs(np.diff(D, axis=0))))
    cap = 0.022
    if max_step > cap:
        mean_d = D.mean(axis=0, keepdims=True)
        D = mean_d + (D - mean_d) * (cap / max_step)
    return D


def _add_emg_bursts(rng, noise, field, n_bursts, rms_lead, rms_coh):
    for _ in range(n_bursts):
        dur = int(rng.integers(70, 200))
        start = int(rng.integers(0, N_SAMPLES - dur))
        env = np.zeros(N_SAMPLES, dtype=np.float64)
        env[start : start + dur] = np.hanning(dur)
        n_ch = int(rng.integers(4, 10))
        chs = rng.choice(N_LEADS, size=n_ch, replace=False)
        raw = rng.standard_normal((N_SAMPLES, n_ch))
        bp = sosfiltfilt(_SOS_EMG, raw, axis=0)
        bp /= np.maximum(np.std(bp, axis=0, keepdims=True), 1e-6)
        noise[:, chs] += env[:, None] * bp * rms_lead
        if rms_coh > 0.0:
            raw_c = rng.standard_normal((N_SAMPLES, 3))
            bp_c = sosfiltfilt(_SOS_EMG, raw_c, axis=0)
            bp_c /= np.maximum(np.std(bp_c, axis=0, keepdims=True), 1e-6)
            noise += (env[:, None] * bp_c * rms_coh) @ field.T


def _add_line_interference(rng, noise, field, amp_lead, amp_coh):
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    freqs = [40.0] if rng.random() < 0.65 else [40.0, 49.6]
    for f0 in freqs:
        if amp_coh > 0.0:
            v = rng.normal(0.0, 1.0, size=3)
            v /= np.linalg.norm(v) + 1e-9
            ph = rng.uniform(0.0, 2.0 * np.pi)
            mod = 1.0 + 0.10 * np.sin(2.0 * np.pi * 0.22 * t + rng.uniform(0, 6.28))
            sig = (amp_coh * mod * np.cos(2.0 * np.pi * f0 * t + ph))[:, None] * v[None, :]
            noise += sig @ field.T
        if amp_lead > 0.0:
            chs = rng.choice(N_LEADS, size=int(rng.integers(3, 8)), replace=False)
            for ch in chs:
                ph = rng.uniform(0.0, 2.0 * np.pi)
                a = amp_lead * rng.uniform(0.5, 1.15)
                noise[:, ch] += a * np.cos(2.0 * np.pi * f0 * t + ph)


def _add_transients(rng, noise, triggers, n_events, amp_range):
    t = np.arange(N_SAMPLES, dtype=np.float64)
    for idx in range(n_events):
        if idx % 2 == 0 and len(triggers) > 0:
            t0 = int(np.clip(rng.choice(triggers) + rng.integers(-6, 12), 5, N_SAMPLES - 15))
        else:
            t0 = int(rng.integers(10, N_SAMPLES - 20))
        n_ch = int(rng.choice([1, 1, 2]))
        chs = rng.choice(N_LEADS, size=n_ch, replace=False)
        amp = rng.uniform(*amp_range) * rng.choice([-1.0, 1.0])
        if rng.random() < 0.60:
            tau = rng.uniform(5.0, 15.0)
            wave = np.where(t >= t0, np.exp(-(t - t0) / tau), 0.0)
        else:
            w = rng.uniform(0.7, 1.6)
            wave = np.exp(-0.5 * ((t - t0) / w) ** 2)
        for ch in chs:
            scale = rng.uniform(0.65, 1.1) * rng.choice([-1.0, 1.0])
            noise[:, ch] += (amp * scale) * wave


def _make_missing_mask(rng, triggers, ectopic_flags, regime):
    mask = np.zeros((N_SAMPLES, N_LEADS), dtype=bool)
    sinus_triggers = triggers[~ectopic_flags] if np.any(~ectopic_flags) else triggers

    n_single = int(rng.integers(3, 6))
    for _ in range(n_single):
        ch = int(rng.integers(0, N_LEADS))
        dur = int(rng.integers(25, 120))
        s = int(rng.integers(0, N_SAMPLES - dur))
        mask[s : s + dur, ch] = True

    n_multi = int(rng.integers(1, 3))
    for _ in range(n_multi):
        chs = rng.choice(N_LEADS, size=int(rng.integers(2, 4)), replace=False)
        dur = int(rng.integers(14, 48))
        s = int(rng.integers(0, N_SAMPLES - dur))
        mask[s : s + dur, chs] = True

    if regime == "R10_rank_deficient_precordial_drop":
        for _ in range(2):
            dur = int(rng.integers(32, 62))
            if len(sinus_triggers) > 2:
                center = int(rng.choice(sinus_triggers[1:-1]))
                s = int(np.clip(center - dur // 2, 0, N_SAMPLES - dur))
            else:
                s = int(rng.integers(20, N_SAMPLES - dur - 20))
            if rng.random() < 0.72:
                k_drop = int(rng.choice([5, 6]))
                chs = rng.choice(np.arange(6, 12), size=k_drop, replace=False)
            else:
                chs = np.arange(0, 6)
            mask[s : s + dur, chs] = True

    elif regime == "R11_simultaneous_multi_lead_gaps":
        n_blackout = int(rng.integers(2, 4))
        for b_i in range(n_blackout):
            dur = int(rng.integers(7, 15))
            if len(sinus_triggers) > 2:
                r = int(rng.choice(sinus_triggers[1:-1]))
                offset = int(rng.integers(-5, 7)) if b_i % 2 == 0 else int(rng.integers(12, 28))
                s = int(np.clip(r + offset - dur // 2, 0, N_SAMPLES - dur))
            else:
                s = int(rng.integers(20, N_SAMPLES - dur - 20))
            k_drop = int(rng.choice([10, 11, 12]))
            chs = rng.choice(N_LEADS, size=k_drop, replace=False)
            mask[s : s + dur, chs] = True

    elif regime == "R12_combined_multifault_stress":
        # One rank-deficient precordial drop over a sinus beat + one simultaneous 10-12 lead blackout
        dur1 = int(rng.integers(28, 52))
        if len(sinus_triggers) > 2:
            c1 = int(rng.choice(sinus_triggers[1:-1]))
            s1 = int(np.clip(c1 - dur1 // 2, 20, N_SAMPLES - dur1 - 20))
        else:
            s1 = int(rng.integers(50, N_SAMPLES - dur1 - 50))
        mask[s1 : s1 + dur1, 6:12] = True

        dur2 = int(rng.integers(7, 13))
        if len(sinus_triggers) > 2:
            c2 = int(rng.choice(sinus_triggers[1:-1]))
            s2 = int(np.clip(c2 + int(rng.integers(-4, 20)) - dur2 // 2, 20, N_SAMPLES - dur2 - 20))
        else:
            s2 = int(rng.integers(50, N_SAMPLES - dur2 - 50))
        k_drop = int(rng.choice([10, 11, 12]))
        chs = rng.choice(N_LEADS, size=k_drop, replace=False)
        mask[s2 : s2 + dur2, chs] = True

    if not mask.any():
        mask[100:130, 0] = True
    if mask.all():
        mask[:10, :] = False
    return mask


def generate_record(regime_idx, record_idx, master_seed=20261231):
    """Generate one complete independent record: (leads, field, triggers, C, D, Y)."""
    regime = REGIME_NAMES[regime_idx]
    seed = int(master_seed + regime_idx * 100003 + record_idx * 997)
    rng = np.random.default_rng(seed)

    field = sample_field(rng)
    triggers, ectopic_flags, base_rr, irregular_af = sample_triggers(rng, regime)
    C = synthesize_cardiac_dipole(rng, triggers, ectopic_flags, base_rr, irregular_af, regime)
    D = synthesize_displacement(rng, regime)

    max_cd = float(np.max(np.abs(C + D)))
    if max_cd > 6.0:
        scale = 6.0 / max_cd
        C *= scale
        D *= scale

    Y = C @ field.T
    clean_plus_drift = Y + D @ field.T

    sigma_w = 0.029 if regime != "R12_combined_multifault_stress" else 0.031
    if regime == "R07_muscle_tremor_bursts":
        sigma_w = 0.026
    noise = rng.normal(0.0, sigma_w, size=(N_SAMPLES, N_LEADS))

    if regime == "R07_muscle_tremor_bursts":
        _add_emg_bursts(rng, noise, field, n_bursts=3, rms_lead=0.082, rms_coh=0.048)
        _add_transients(rng, noise, triggers, n_events=2, amp_range=(0.40, 0.95))
    elif regime == "R08_line_interference_coherent":
        _add_line_interference(rng, noise, field, amp_lead=0.072, amp_coh=0.060)
        _add_emg_bursts(rng, noise, field, n_bursts=1, rms_lead=0.032, rms_coh=0.018)
    elif regime == "R09_electrode_transients":
        _add_transients(rng, noise, triggers, n_events=5, amp_range=(0.50, 1.65))
        _add_emg_bursts(rng, noise, field, n_bursts=1, rms_lead=0.032, rms_coh=0.018)
    elif regime == "R12_combined_multifault_stress":
        _add_emg_bursts(rng, noise, field, n_bursts=2, rms_lead=0.056, rms_coh=0.032)
        _add_line_interference(rng, noise, field, amp_lead=0.050, amp_coh=0.042)
        _add_transients(rng, noise, triggers, n_events=3, amp_range=(0.45, 1.35))
    else:
        _add_emg_bursts(rng, noise, field, n_bursts=1, rms_lead=0.036, rms_coh=0.020)
        if rng.random() < 0.5:
            _add_line_interference(rng, noise, field, amp_lead=0.030, amp_coh=0.022)
        _add_transients(rng, noise, triggers, n_events=2, amp_range=(0.40, 1.15))

    mask = _make_missing_mask(rng, triggers, ectopic_flags, regime)

    obs = ~mask
    med_n = float(np.median(np.abs(noise[obs])))
    if med_n > 0.044:
        noise *= 0.044 / med_n

    leads = clean_plus_drift + noise
    leads[mask] = np.nan

    leads.setflags(write=False)
    field.setflags(write=False)
    triggers.setflags(write=False)
    return leads, field, triggers, C, D, Y
