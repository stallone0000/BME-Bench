"""Independent hidden physical workload generator for wrist tremor recovery.

Strictly obeys CONTRACT.md:
- 16 hidden regimes (12 individual stress + 4 combined stress), 32 triplets each = 512 triplets.
- Both fs=100 Hz and fs=200 Hz (16 each per regime -> exact 50/50 sample-rate balance).
- N = 21 * fs samples per recording, 3 recordings per triplet (walking, chair rises, drinking).
- Latent tremor: characteristic person axis u0 & f0 in [4.0, 6.25] Hz, direction deviation <= 20 deg,
  frequency wander <= 0.6 Hz, smooth envelope < 1.3 m/s^2, bouts and quiet stretches.
- Additive mixture: tremor + gravity under time-varying tilt (9.81 m/s^2) + voluntary acceleration
  (0.2-1.6 Hz & harmonics, distinct directions) + task-dependent AM mechanical vibration crossing
  the tremor band with weaker overtone in the same direction + impulsive contacts & damped
  oscillations in arbitrary directions + axis offsets + slow bias drift + broadband sensor noise,
  rounded to 0.001 m/s^2 before processing.
"""
import math
import numpy as np


REGIME_SPECS = [
    # --- 12 Individual Stress Regimes (C <= 0.0344) ---
    dict(
        name="R01_nominal_mix",
        family="individual_stress_vibration_and_spectral",
        kind="indiv",
        amp=(0.38, 0.88), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.45, 0.82), vib_cross=False, vib_quiet_boost=1.05, vib_min_deg=34.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R02_crossing_vibration",
        family="individual_stress_vibration_and_spectral",
        kind="indiv",
        amp=(0.38, 0.88), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.75, 1.25), vib_cross=True, vib_quiet_boost=1.25, vib_min_deg=30.0,
        vib_overtone=(0.18, 0.28),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R03_quiet_decoy_vibration",
        family="individual_stress_vibration_and_spectral",
        kind="indiv",
        amp=(0.34, 0.82), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.70, 1.25), vib_cross=True, vib_quiet_boost=2.0, vib_min_deg=30.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R04_close_axis_vibration",
        family="individual_stress_vibration_and_spectral",
        kind="indiv",
        amp=(0.38, 0.88), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.55, 0.95), vib_cross=True, vib_quiet_boost=1.15, vib_min_deg=26.0,
        vib_close_one=True, vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.032), drift=0.12,
    ),
    dict(
        name="R05_axis_deviation",
        family="individual_stress_nonstationary_tremor",
        kind="indiv",
        amp=(0.40, 0.92), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=19.5, ellip=0.045,
        vib_amp=(0.48, 0.85), vib_cross=False, vib_quiet_boost=1.05, vib_min_deg=34.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R06_wide_freq_wander",
        family="individual_stress_nonstationary_tremor",
        kind="indiv",
        amp=(0.40, 0.92), f0=(4.40, 5.80), df_max=0.58, ang_max_deg=10.0, ellip=0.02,
        vib_amp=(0.48, 0.85), vib_cross=True, vib_quiet_boost=1.05, vib_min_deg=32.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R07_band_edge_freq",
        family="individual_stress_vibration_and_spectral",
        kind="indiv",
        amp=(0.38, 0.88), f0="edges", df_max=0.30, ang_max_deg=10.0, ellip=0.02,
        vib_amp=(0.50, 0.88), vib_cross=True, vib_quiet_boost=1.05, vib_min_deg=32.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.1, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R08_impulsive_damped",
        family="individual_stress_artifacts_and_noise",
        kind="indiv",
        amp=(0.38, 0.88), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.45, 0.82), vib_cross=False, vib_quiet_boost=1.05, vib_min_deg=34.0,
        vib_overtone=(0.22, 0.32),
        imp_n=(3, 6), imp_amp=(1.2, 2.6), ring_n=(2, 4), ring_amp=(0.45, 0.95), ring_f=(4.8, 13.0),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.034), drift=0.12,
    ),
    dict(
        name="R09_strong_voluntary",
        family="individual_stress_artifacts_and_noise",
        kind="indiv",
        amp=(0.38, 0.88), f0=(4.30, 5.90), df_max=0.24, ang_max_deg=9.0, ellip=0.02,
        vib_amp=(0.50, 0.88), vib_cross=True, vib_quiet_boost=1.05, vib_min_deg=32.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 3), imp_amp=(0.8, 1.6), ring_n=(1, 2), ring_amp=(0.30, 0.65), ring_f=(6.0, 13.5),
        vol_scale=1.9, tilt_scale=1.35, noise=(0.022, 0.036), drift=0.18,
    ),
    dict(
        name="R10_weak_intermittent",
        family="individual_stress_nonstationary_tremor",
        kind="indiv",
        amp=(0.26, 0.46), f0=(4.30, 5.90), df_max=0.26, ang_max_deg=10.0, ellip=0.02,
        vib_amp=(0.50, 0.88), vib_cross=True, vib_quiet_boost=1.25, vib_min_deg=32.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.020, 0.032), drift=0.12, n_bouts=(2, 3),
    ),
    dict(
        name="R11_high_amp_dynamic",
        family="individual_stress_nonstationary_tremor",
        kind="indiv",
        amp=(0.86, 1.24), f0=(4.30, 5.90), df_max=0.30, ang_max_deg=11.5, ellip=0.03,
        vib_amp=(0.55, 0.92), vib_cross=True, vib_quiet_boost=1.15, vib_min_deg=32.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(1, 3), imp_amp=(0.8, 1.6), ring_n=(0, 2), ring_amp=(0.30, 0.60), ring_f=(6.0, 13.5),
        vol_scale=1.1, tilt_scale=1.05, noise=(0.022, 0.036), drift=0.14, ramp=(0.38, 0.72),
    ),
    dict(
        name="R12_high_noise_drift",
        family="individual_stress_artifacts_and_noise",
        kind="indiv",
        amp=(0.40, 0.90), f0=(4.30, 5.90), df_max=0.26, ang_max_deg=10.0, ellip=0.02,
        vib_amp=(0.45, 0.85), vib_cross=False, vib_quiet_boost=1.05, vib_min_deg=34.0,
        vib_overtone=(0.22, 0.32),
        imp_n=(1, 2), imp_amp=(0.7, 1.4), ring_n=(0, 1), ring_amp=(0.25, 0.55), ring_f=(6.0, 13.5),
        vol_scale=1.05, tilt_scale=1.0, noise=(0.068, 0.098), drift=0.45,
    ),
    # --- 4 Combined Stress Regimes (C <= 0.0365) ---
    dict(
        name="R13_comb_vib_wander",
        family="combined_stress_regimes",
        kind="comb",
        amp=(0.40, 0.90), f0=(4.35, 5.85), df_max=0.46, ang_max_deg=13.0, ellip=0.03,
        vib_amp=(0.68, 1.12), vib_cross=True, vib_quiet_boost=1.6, vib_min_deg=30.0,
        vib_close_one=True, vib_overtone=(0.20, 0.30),
        imp_n=(1, 3), imp_amp=(0.8, 1.6), ring_n=(1, 2), ring_amp=(0.30, 0.65), ring_f=(5.5, 13.5),
        vol_scale=1.15, tilt_scale=1.05, noise=(0.024, 0.038), drift=0.16,
    ),
    dict(
        name="R14_comb_impulses_vol",
        family="combined_stress_regimes",
        kind="comb",
        amp=(0.40, 0.90), f0=(4.30, 5.90), df_max=0.28, ang_max_deg=11.0, ellip=0.02,
        vib_amp=(0.58, 0.98), vib_cross=True, vib_quiet_boost=1.35, vib_min_deg=30.0,
        vib_overtone=(0.20, 0.30),
        imp_n=(3, 5), imp_amp=(1.1, 2.3), ring_n=(2, 3), ring_amp=(0.40, 0.85), ring_f=(4.8, 13.0),
        vol_scale=1.7, tilt_scale=1.25, noise=(0.024, 0.038), drift=0.20,
    ),
    dict(
        name="R15_comb_weak_noise_decoy",
        family="combined_stress_regimes",
        kind="comb",
        amp=(0.28, 0.54), f0=(4.30, 5.90), df_max=0.28, ang_max_deg=11.0, ellip=0.02,
        vib_amp=(0.60, 1.02), vib_cross=True, vib_quiet_boost=1.65, vib_min_deg=29.0,
        vib_close_one=True, vib_overtone=(0.20, 0.30),
        imp_n=(1, 3), imp_amp=(0.8, 1.5), ring_n=(1, 2), ring_amp=(0.30, 0.60), ring_f=(5.5, 13.5),
        vol_scale=1.15, tilt_scale=1.05, noise=(0.046, 0.068), drift=0.28, n_bouts=(2, 3),
    ),
    dict(
        name="R16_comb_full_stress",
        family="combined_stress_regimes",
        kind="comb",
        amp=(0.38, 0.88), f0="edges", df_max=0.38, ang_max_deg=11.5, ellip=0.025,
        vib_amp=(0.62, 1.05), vib_cross=True, vib_quiet_boost=1.55, vib_min_deg=30.0,
        vib_close_one=True, vib_overtone=(0.20, 0.30),
        imp_n=(2, 4), imp_amp=(0.9, 1.8), ring_n=(1, 3), ring_amp=(0.30, 0.68), ring_f=(5.5, 13.5),
        vol_scale=1.35, tilt_scale=1.20, noise=(0.030, 0.046), drift=0.22,
    ),
]


def _rand_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _rand_rot(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def _apply_rodrigues(vec_arr, axis, theta):
    c = np.cos(theta)[:, None]
    sn = np.sin(theta)[:, None]
    k = axis[None, :]
    kxv = np.cross(k, vec_arr)
    kdv = np.sum(k * vec_arr, axis=1, keepdims=True)
    return vec_arr * c + kxv * sn + k * kdv * (1.0 - c)


def _smooth_bout_envelope(t, rng, peak_range, n_bouts_range, min_quiet_frac=0.34, ramp_range=(0.55, 1.10)):
    N = len(t)
    T_dur = float(t[-1])
    env = np.zeros(N, dtype=np.float64)
    n_bouts = int(rng.integers(n_bouts_range[0], n_bouts_range[1] + 1))
    total_active = T_dur * rng.uniform(0.32, max(0.38, 1.0 - min_quiet_frac - 0.12))
    bout_durs = rng.dirichlet(np.ones(n_bouts) * 2.5) * total_active
    bout_durs = np.clip(bout_durs, 2.4, 9.0)
    rem = T_dur - float(bout_durs.sum())
    if rem < 5.5:
        bout_durs *= (T_dur - 5.5) / float(bout_durs.sum())
        rem = T_dur - float(bout_durs.sum())
    gaps = rng.dirichlet(np.ones(n_bouts + 1) * 1.8) * rem
    if float(gaps.max()) < 3.0:
        idx = int(np.argmax(gaps))
        need = 3.0 - float(gaps[idx])
        gaps[idx] += need
        other = [i for i in range(len(gaps)) if i != idx]
        gaps[other] = np.maximum(0.3, gaps[other] - need / len(other))
        if float(gaps.sum() + bout_durs.sum()) > T_dur:
            bout_durs *= (T_dur - float(gaps.sum())) / float(bout_durs.sum())

    cur = float(gaps[0])
    for b in range(n_bouts):
        dur = float(bout_durs[b])
        t0 = cur
        t1 = cur + dur
        cur = t1 + float(gaps[b + 1])
        ramp = min(float(rng.uniform(*ramp_range)), 0.32 * dur)
        amp = float(rng.uniform(*peak_range))
        w = np.zeros(N, dtype=np.float64)
        m_up = (t >= t0) & (t < t0 + ramp)
        m_mid = (t >= t0 + ramp) & (t <= t1 - ramp)
        m_dn = (t > t1 - ramp) & (t <= t1)
        w[m_up] = 0.5 * (1.0 - np.cos(np.pi * (t[m_up] - t0) / ramp))
        w[m_mid] = 1.0
        w[m_dn] = 0.5 * (1.0 + np.cos(np.pi * (t[m_dn] - (t1 - ramp)) / ramp))
        mod_f = rng.uniform(0.12, 0.40)
        mod_p = rng.uniform(0.0, 2.0 * np.pi)
        mod_d = rng.uniform(0.04, 0.14)
        w = w * amp * (1.0 + mod_d * np.sin(2.0 * np.pi * mod_f * t + mod_p))
        env = np.maximum(env, w)
    return np.clip(env, 0.0, 1.25)


def generate_triplet(spec, fs, seed):
    """Generate one (raw, latent_tremor) pair of shape (3, 21*fs, 3) float64."""
    rng = np.random.default_rng(seed)
    N = 21 * fs
    t = np.arange(N, dtype=np.float64) / fs

    R_mount = _rand_rot(rng)
    u0 = _rand_unit(rng)
    if spec["f0"] == "edges":
        f0 = float(rng.uniform(4.0, 4.35) if rng.random() < 0.5 else rng.uniform(5.90, 6.25))
    else:
        f0 = float(rng.uniform(*spec["f0"]))

    e1 = _rand_unit(rng)
    e1 = e1 - np.dot(e1, u0) * u0
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u0, e1)

    Q_vib = _rand_rot(rng)
    v_dirs = [Q_vib[:, s].copy() for s in range(3)]
    min_deg = spec["vib_min_deg"]
    for s in range(3):
        ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(v_dirs[s], u0))))))
        if ang < min_deg:
            perp = v_dirs[s] - np.dot(v_dirs[s], u0) * u0
            nrm = float(np.linalg.norm(perp))
            perp = (e1 if s != 0 else e2) if nrm < 1e-6 else perp / nrm
            target_ang = math.radians(float(rng.uniform(min_deg, min_deg + 14.0)))
            sign = 1.0 if float(np.dot(v_dirs[s], u0)) >= 0.0 else -1.0
            v_dirs[s] = sign * math.cos(target_ang) * u0 + math.sin(target_ang) * perp

    if spec.get("vib_close_one", False):
        close_s = int(rng.integers(0, 3))
        perp = v_dirs[close_s] - np.dot(v_dirs[close_s], u0) * u0
        perp /= max(1e-8, float(np.linalg.norm(perp)))
        target_ang = math.radians(float(rng.uniform(23.0, 31.0)))
        v_dirs[close_s] = math.cos(target_ang) * u0 + math.sin(target_ang) * perp

    Q_vol = _rand_rot(rng)
    raw_triplet = np.zeros((3, N, 3), dtype=np.float64)
    trem_triplet = np.zeros((3, N, 3), dtype=np.float64)

    # Walking (slot 0), repeated chair rises (slot 1), repeated drinking (slot 2)
    rep_ranges = [(0.85, 1.45), (0.22, 0.52), (0.28, 0.72)]
    tilt_ranges = [(0.16, 0.36), (0.40, 0.78), (0.50, 0.95)]

    for s in range(3):
        n_bouts = spec.get("n_bouts", (1, 3))
        ramp = spec.get("ramp", (0.55, 1.10))
        env = _smooth_bout_envelope(t, rng, spec["amp"], n_bouts, min_quiet_frac=0.34, ramp_range=ramp)

        df_max = spec["df_max"]
        df_act = rng.uniform(-0.42 * df_max, 0.42 * df_max)
        df_amp = rng.uniform(0.15 * df_max, 0.55 * df_max)
        df_rate = rng.uniform(0.06, 0.17)
        df_phi = rng.uniform(0.0, 2.0 * np.pi)
        f_inst = f0 + df_act + df_amp * np.sin(2.0 * np.pi * df_rate * t + df_phi)
        f_inst = np.clip(f_inst, max(3.40, f0 - 0.59), min(6.85, f0 + 0.59))
        phase = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_inst) / fs

        ang_max = math.radians(spec["ang_max_deg"])
        th_act = rng.uniform(0.15 * ang_max, 0.65 * ang_max)
        az_act = rng.uniform(0.0, 2.0 * np.pi)
        az_drift = rng.uniform(0.05, 0.14)
        th_wob = rng.uniform(0.0, 0.30 * ang_max)
        th_t = np.clip(
            th_act + th_wob * np.sin(2.0 * np.pi * rng.uniform(0.05, 0.14) * t + rng.uniform(0.0, 2.0 * np.pi)),
            0.0,
            ang_max * 0.98,
        )
        az_t = az_act + 0.55 * np.sin(2.0 * np.pi * az_drift * t + rng.uniform(0.0, 2.0 * np.pi))
        u_t = (
            np.cos(th_t)[:, None] * u0[None, :]
            + (np.sin(th_t) * np.cos(az_t))[:, None] * e1[None, :]
            + (np.sin(th_t) * np.sin(az_t))[:, None] * e2[None, :]
        )
        ell = rng.uniform(0.0, spec["ellip"])
        w_orth = (-np.sin(az_t))[:, None] * e1[None, :] + (np.cos(az_t))[:, None] * e2[None, :]
        trem = (env * np.cos(phase))[:, None] * u_t + (ell * env * np.sin(phase))[:, None] * w_orth
        trem_triplet[s] = trem

        # Gravity under time-varying tilt + voluntary acceleration
        f_rep0 = rng.uniform(*rep_ranges[s])
        f_rep_t = f_rep0 * (1.0 + 0.10 * np.sin(2.0 * np.pi * rng.uniform(0.05, 0.14) * t + rng.uniform(0.0, 2.0 * np.pi)))
        phi_rep = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_rep_t) / fs

        tilt_axis1 = Q_vol[:, s]
        tilt_axis2 = Q_vol[:, (s + 1) % 3]
        tilt_amp = rng.uniform(*tilt_ranges[s]) * spec["tilt_scale"]
        ang1 = tilt_amp * np.sin(phi_rep) + 0.12 * tilt_amp * np.sin(2.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))
        ang2 = 0.28 * tilt_amp * np.sin(phi_rep + rng.uniform(0.0, 2.0 * np.pi))

        g0 = R_mount @ np.array([0.0, 0.0, 9.81])
        g_t = _apply_rodrigues(
            _apply_rodrigues(np.broadcast_to(g0, (N, 3)).copy(), tilt_axis1, ang1),
            tilt_axis2,
            ang2,
        )

        vol_dir1 = Q_vol[:, s]
        vol_dir2 = Q_vol[:, (s + 2) % 3]
        v_scale = spec["vol_scale"]
        a_vol = (
            v_scale * rng.uniform(0.7, 2.0) * np.sin(phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir1[None, :]
            + v_scale * rng.uniform(0.25, 0.75) * np.sin(2.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir2[None, :]
            + v_scale * rng.uniform(0.03, 0.10) * np.sin(3.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir1[None, :]
        )

        # Task-dependent AM mechanical vibration + weaker overtone in the same direction
        v_dir = v_dirs[s]
        A_vib = rng.uniform(*spec["vib_amp"])
        if spec["vib_cross"]:
            f_start = f0 + rng.uniform(-1.1, -0.25)
            f_end = f0 + rng.uniform(0.25, 1.1)
            if rng.random() < 0.5:
                f_start, f_end = f_end, f_start
            f_vib_t = np.clip(
                f_start + (f_end - f_start) * (t / t[-1])
                + 0.20 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.20) * t + rng.uniform(0.0, 2.0 * np.pi)),
                3.1,
                7.6,
            )
        else:
            offset = rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.6)
            f_vib_c = np.clip(f0 + offset, 3.3, 7.4)
            f_vib_t = np.clip(
                f_vib_c + rng.uniform(0.15, 0.45) * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.22) * t + rng.uniform(0.0, 2.0 * np.pi)),
                3.1,
                7.6,
            )
        psi_vib = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_vib_t) / fs

        am_base = 0.22 + 0.78 * (0.5 + 0.5 * np.sin(phi_rep + rng.uniform(0.0, 2.0 * np.pi))) ** 1.5
        if spec["vib_quiet_boost"] > 1.05:
            quiet_w = np.clip(1.0 - env / 0.15, 0.0, 1.0)
            am_env = A_vib * am_base * (0.65 + (spec["vib_quiet_boost"] - 0.65) * quiet_w)
        else:
            am_env = A_vib * am_base
        rho_ov = rng.uniform(*spec["vib_overtone"])
        ov_phi = rng.uniform(0.0, 2.0 * np.pi)
        vib = (am_env * (np.cos(psi_vib) + rho_ov * np.cos(2.0 * psi_vib + ov_phi)))[:, None] * v_dir[None, :]

        # Impulsive contacts & damped oscillations in arbitrary directions
        imp = np.zeros((N, 3), dtype=np.float64)
        n_imp = int(rng.integers(spec["imp_n"][0], spec["imp_n"][1] + 1))
        for _ in range(n_imp):
            t_k = rng.uniform(0.5, 20.5)
            w_k = _rand_unit(rng)
            amp_k = rng.uniform(*spec["imp_amp"]) * rng.choice([-1.0, 1.0])
            width = rng.uniform(0.008, 0.018)
            pulse = amp_k * np.exp(-0.5 * ((t - t_k) / width) ** 2)
            imp += pulse[:, None] * w_k[None, :]

        n_ring = int(rng.integers(spec["ring_n"][0], spec["ring_n"][1] + 1))
        ring_f_lo, ring_f_hi = spec.get("ring_f", (6.0, 13.5))
        for _ in range(n_ring):
            t_k = rng.uniform(0.5, 20.2)
            w_k = _rand_unit(rng)
            amp_k = rng.uniform(*spec["ring_amp"])
            f_rk = rng.uniform(ring_f_lo, ring_f_hi)
            tau_k = rng.uniform(0.04, 0.11)
            dt = t - t_k
            m = dt >= 0.0
            ring = np.zeros(N, dtype=np.float64)
            ring[m] = amp_k * np.exp(-dt[m] / tau_k) * np.sin(2.0 * np.pi * f_rk * dt[m])
            tap = 0.6 * amp_k * np.exp(-0.5 * ((t - t_k) / 0.010) ** 2)
            imp += (ring + tap)[:, None] * w_k[None, :]

        # Offsets, slow drift, broadband noise, 0.001 m/s^2 quantization
        offset = rng.uniform(-0.4, 0.4, size=3)
        drift_f = rng.uniform(0.02, 0.09, size=3)
        drift_p = rng.uniform(0.0, 2.0 * np.pi, size=3)
        drift = spec["drift"] * np.sin(2.0 * np.pi * t[:, None] * drift_f[None, :] + drift_p[None, :])
        sigma = rng.uniform(*spec["noise"])
        noise = rng.normal(0.0, sigma, size=(N, 3))

        raw = trem + g_t + a_vol + vib + imp + offset[None, :] + drift + noise
        raw_triplet[s] = np.round(raw, 3)

    return raw_triplet, trem_triplet


def generate_boundary_cases():
    """Return boundary triplets testing range cap, zero-variance channel, and pure-quiet resilience."""
    cases = {}

    fs = 100
    N = 21 * fs
    t = np.arange(N, dtype=np.float64) / fs
    raw_zv = np.zeros((3, N, 3), dtype=np.float64)
    rng = np.random.default_rng(991001)
    env = 0.55 * np.clip(np.sin(np.pi * t / 21.0) ** 2, 0.0, 1.0)
    for s in range(3):
        raw_zv[s, :, 0] = env * np.cos(2.0 * np.pi * 5.0 * t + s) + 0.8 * np.sin(2.0 * np.pi * (0.4 + 0.3 * s) * t) + rng.normal(0, 0.02, N)
        raw_zv[s, :, 1] = 0.3 * env * np.cos(2.0 * np.pi * 5.0 * t + s) + 0.5 * np.cos(2.0 * np.pi * (0.5 + 0.2 * s) * t) + rng.normal(0, 0.02, N)
        raw_zv[s, :, 2] = 9.81
        raw_zv[s] = np.round(raw_zv[s], 3)
    cases["zero_variance_channel"] = (raw_zv, fs)

    raw_hi, _ = generate_triplet(REGIME_SPECS[10], 200, seed=991002)
    for s in range(3):
        raw_hi[s, 1000:1006, :] += np.array([3.5, -2.8, 2.2])
        raw_hi[s, 2500:2505, :] += np.array([-3.0, 3.2, -2.5])
        raw_hi[s] = np.round(raw_hi[s], 3)
    cases["high_amp_spike_cap"] = (raw_hi, 200)

    raw_q, trem_q = generate_triplet(REGIME_SPECS[0], 100, seed=991003)
    raw_q = np.round(raw_q - trem_q, 3)
    cases["pure_quiet_no_crash"] = (raw_q, 100)

    return cases
