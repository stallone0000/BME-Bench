"""Independent closed-loop forearm HD-sEMG simulator and 12 hidden regimes.

Implemented strictly from /workspace/CONTRACT.md.
"""
import numpy as np
from scipy.signal import lfilter

DT = 1.0 / 60.0
T = 1200
N_CH = 64
N_ROWS = 4
N_COLS = 16
N_DONORS = 8
N_TEST = 8

SPEED_LIMIT = 26.0
POS_X_LIMIT = 36.0
POS_Y_LIMIT = 24.0

POOLED_CEIL = {
    "cold": 7.98,
    "personal": 3.39,
    "tracking": 4.48,
    "roughness": 0.307,
    "tail": 8.62,
    "spread": 0.254,
}
REGIME_CEIL = {
    "cold": 8.92,
    "personal": 4.20,
    "tracking": 4.73,
    "roughness": 0.360,
    "tail": 11.05,
    "spread": 0.329,
}

ROWS = np.repeat(np.arange(N_ROWS), N_COLS)
COLS = np.tile(np.arange(N_COLS), N_ROWS)
THETA = 2.0 * np.pi * COLS / N_COLS


def grid_dist(ch1, ch2):
    dr = abs(int(ROWS[ch1]) - int(ROWS[ch2]))
    dc = abs(int(COLS[ch1]) - int(COLS[ch2]))
    dc = min(dc, N_COLS - dc)
    return dr + dc


def build_regimes():
    """Twelve distinct adversarial biomedical regimes grounded in CONTRACT.md."""
    base = dict(
        # Placement & montage family
        donor_theta_std=0.10,
        test_theta_std=0.22,
        donor_row_shift_std=0.15,
        test_row_shift_std=0.28,
        axis_skew_std=0.10,
        donor_aniso_std=0.09,
        test_aniso_std=0.14,
        donor_rot_std=0.05,
        test_rot_std=0.09,
        donor_gain_logstd=0.20,
        test_gain_logstd=0.35,
        test_gain_clip=(0.56, 1.58),
        ch_gain_std=0.18,
        cohort_sens_range=(0.76, 1.30),
        # Tonic rest tone & co-contraction
        tonic_mean=0.45,
        tonic_ch_std=0.10,
        tonic_deploy_shift=0.030,
        cocontraction_amp=0.14,
        # Filtering (~250 ms nominal) & visuomotor delay
        delay_range=(1, 3),
        win_len_range=(13, 17),
        motor_disturb_rms=0.55,
        # Fatigue
        fatigue_rate_range=(0.02, 0.08),
        deploy_gain_drift=0.04,
        # Guidance (unknown oblique suppression on new users)
        donor_guide_gain=1.2,
        test_sup_strength=(0.88, 0.96),
        test_perp_guide_gain=0.9,
        # Accessory muscle & motion artifact sites
        n_acc_shared=8,
        n_acc_subj_donor=0,
        n_acc_subj_test=2,
        acc_cal_dir_scale=2.7,
        acc_cal_corr_std=0.028,
        acc_cal_extra_noise=0.016,
        acc_dep_dir_retain=0.04,
        acc_dep_rapid_amp=0.30,
        acc_dep_slow_amp=0.65,
        # Clean sensor noise & changing contact failures/lifts/spikes
        clean_noise_raw=0.055,
        clean_noise_hf=0.0010,
        n_dead_cal=(0, 1),
        n_dead_dep=(0, 1),
        n_lifts_cal=(1, 2),
        n_lifts_dep=(1, 2),
        n_spikes_cal=(2, 4),
        n_spikes_dep=(2, 4),
    )

    def make(name, **overrides):
        cfg = dict(base)
        cfg["name"] = name
        cfg.update(overrides)
        return cfg

    return [
        make("R01_nominal_cohort"),
        make(
            "R02_severe_oblique_guidance",
            test_sup_strength=(0.95, 0.99),
            test_perp_guide_gain=0.7,
            test_gain_logstd=0.38,
        ),
        make(
            "R03_heavy_accessory_artifacts",
            n_acc_shared=10,
            n_acc_subj_donor=1,
            n_acc_subj_test=3,
            acc_cal_dir_scale=3.2,
            acc_cal_corr_std=0.036,
            acc_cal_extra_noise=0.020,
            acc_dep_dir_retain=0.0,
            acc_dep_rapid_amp=0.40,
            acc_dep_slow_amp=0.84,
        ),
        make(
            "R04_handedness_orientation_sensitivity",
            cohort_sens_range=(0.64, 1.46),
            axis_skew_std=0.14,
            test_gain_logstd=0.38,
        ),
        make(
            "R05_placement_gain_heterogeneity",
            donor_theta_std=0.12,
            test_theta_std=0.27,
            donor_row_shift_std=0.20,
            test_row_shift_std=0.38,
            ch_gain_std=0.24,
            test_aniso_std=0.18,
        ),
        make(
            "R06_contact_dropouts_lifts_spikes",
            n_dead_cal=(1, 1),
            n_dead_dep=(1, 3),
            n_lifts_cal=(2, 3),
            n_lifts_dep=(2, 4),
            n_spikes_cal=(4, 8),
            n_spikes_dep=(4, 8),
        ),
        make(
            "R07_cocontraction_tonic_drift",
            tonic_mean=0.52,
            tonic_ch_std=0.14,
            tonic_deploy_shift=0.07,
            cocontraction_amp=0.26,
        ),
        make(
            "R08_neuromuscular_fatigue",
            fatigue_rate_range=(0.12, 0.22),
            deploy_gain_drift=0.07,
            motor_disturb_rms=0.70,
        ),
        make(
            "R09_timing_phase_shift",
            delay_range=(1, 5),
            win_len_range=(11, 19),
        ),
        make(
            "R10_high_noise_clipping",
            clean_noise_raw=0.085,
            clean_noise_hf=0.0018,
            tonic_mean=0.35,
            cohort_sens_range=(0.70, 1.40),
        ),
        make(
            "R11_compound_guidance_accessory",
            test_sup_strength=(0.93, 0.985),
            n_acc_shared=9,
            n_acc_subj_donor=1,
            n_acc_subj_test=3,
            acc_cal_dir_scale=3.0,
            acc_dep_rapid_amp=0.35,
            acc_dep_slow_amp=0.76,
        ),
        make(
            "R12_compound_multistress",
            test_sup_strength=(0.90, 0.96),
            n_acc_shared=9,
            n_acc_subj_donor=1,
            n_acc_subj_test=2,
            acc_cal_dir_scale=2.9,
            acc_dep_rapid_amp=0.33,
            acc_dep_slow_amp=0.70,
            test_theta_std=0.25,
            ch_gain_std=0.21,
            cocontraction_amp=0.19,
            fatigue_rate_range=(0.06, 0.13),
            n_lifts_dep=(2, 3),
            n_spikes_dep=(4, 8),
        ),
    ]


def gen_target(rng):
    """Exact two-tone per-axis reference trajectory with 1 s linear onset ramp."""
    k = np.arange(T, dtype=np.float64)
    t = k * DT
    ramp = np.minimum(k / 60.0, 1.0)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=4)
    rx = ramp * (
        6.0 * np.sin(2.0 * np.pi * 0.10 * t + ph[0])
        + 3.0 * np.sin(2.0 * np.pi * 0.25 * t + ph[1])
    )
    ry = ramp * (
        6.0 * np.sin(2.0 * np.pi * 0.15 * t + ph[2])
        + 3.0 * np.sin(2.0 * np.pi * 0.35 * t + ph[3])
    )
    return np.vstack([rx, ry])


def smooth_causal_kernel(win_len):
    idx = np.arange(win_len, dtype=np.float64)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (idx + 0.5) / win_len)
    w = w * np.exp(-0.08 * idx)
    return w / w.sum()


def pick_nonadjacent_sites(rng, n_sites, exclude=()):
    chosen = list(exclude)
    avail = [c for c in range(N_CH) if c not in chosen]
    rng.shuffle(avail)
    picked = []
    for ch in avail:
        if len(picked) >= n_sites:
            break
        if all(grid_dist(ch, c) >= 2 for c in chosen):
            picked.append(ch)
            chosen.append(ch)
    for ch in avail:
        if len(picked) >= n_sites:
            break
        if ch not in chosen:
            picked.append(ch)
            chosen.append(ch)
    return np.array(sorted(picked), dtype=np.int64)


def gen_smooth_noise(rng, shape, alpha=0.92):
    raw = rng.standard_normal(shape)
    scale = np.sqrt(1.0 - alpha * alpha)
    b = np.array([scale], dtype=np.float64)
    a = np.array([1.0, -alpha], dtype=np.float64)
    out = lfilter(b, a, raw, axis=-1)
    out[..., 0] = raw[..., 0]
    return out


def gen_short_corr_fluctuations(rng, n_acc, n_frames, std):
    if n_acc == 0 or std <= 0:
        return np.zeros((n_acc, n_frames), dtype=np.float64)
    z = gen_smooth_noise(rng, (2, n_frames), alpha=0.35)
    z_hp = np.empty_like(z)
    z_hp[:, 0] = z[:, 0]
    z_hp[:, 1:] = z[:, 1:] - 0.65 * z[:, :-1]
    z_hp /= np.std(z_hp, axis=1, keepdims=True) + 1e-8
    load = rng.choice([-1.0, 1.0], size=(n_acc, 2)) * rng.uniform(0.55, 1.0, size=(n_acc, 2))
    load /= np.linalg.norm(load, axis=1, keepdims=True)
    return std * (load @ z_hp)


def gen_cohort(rng, cfg):
    theta0 = rng.uniform(0.0, 2.0 * np.pi)
    handedness = 1.0 if rng.random() < 0.5 else -1.0
    cohort_sens = rng.uniform(*cfg["cohort_sens_range"])
    skew = rng.normal(0.0, cfg["axis_skew_std"])
    r_center = rng.uniform(1.1, 1.9)
    r_width = rng.uniform(1.4, 2.2)
    shared_acc = pick_nonadjacent_sites(rng, cfg["n_acc_shared"])
    shared_acc_angles = {int(ch): float(rng.uniform(0.0, 2.0 * np.pi)) for ch in shared_acc}
    cohort_tonic_prof = 1.0 + 0.08 * np.cos(THETA - theta0 + 0.5) + 0.05 * (ROWS - 1.5)
    cohort_coco_prof = 0.85 + 0.30 * np.exp(-0.5 * ((ROWS - 1.5) / 1.5) ** 2)

    def make_subject(is_donor):
        theta_std = cfg["donor_theta_std"] if is_donor else cfg["test_theta_std"]
        row_std = cfg["donor_row_shift_std"] if is_donor else cfg["test_row_shift_std"]
        aniso_std = cfg["donor_aniso_std"] if is_donor else cfg["test_aniso_std"]
        rot_std = cfg["donor_rot_std"] if is_donor else cfg["test_rot_std"]
        gain_logstd = cfg["donor_gain_logstd"] if is_donor else cfg["test_gain_logstd"]

        d_theta = float(np.clip(rng.normal(0.0, theta_std), -2.2 * theta_std, 2.2 * theta_std))
        d_r = float(np.clip(rng.normal(0.0, row_std), -2.2 * row_std, 2.2 * row_std))
        rel_gain = float(np.clip(np.exp(rng.normal(0.0, gain_logstd)), *cfg["test_gain_clip"]))
        subj_gain = cohort_sens * rel_gain
        rot_s = float(np.clip(rng.normal(0.0, rot_std), -2.2 * rot_std, 2.2 * rot_std))
        ax_x = float(np.clip(np.exp(rng.normal(0.0, aniso_std)), 0.72, 1.38))
        ax_y = float(np.clip(np.exp(rng.normal(0.0, aniso_std)), 0.72, 1.38))
        R_rot = np.array(
            [[np.cos(rot_s), -np.sin(rot_s)], [np.sin(rot_s), np.cos(rot_s)]],
            dtype=np.float64,
        )
        R_mat = R_rot @ np.diag([ax_x, ax_y])

        phi = handedness * (THETA - theta0 - d_theta)
        r_prof = 0.55 + 0.55 * np.exp(-0.5 * ((ROWS - (r_center + d_r)) / r_width) ** 2)
        h2_amp = 0.12
        h2_ph = rng.normal(0.0, 0.15)
        mx = r_prof * (np.cos(phi) + h2_amp * np.cos(2.0 * phi + h2_ph))
        my = r_prof * (np.sin(phi + skew) + h2_amp * np.sin(2.0 * phi + skew + h2_ph))
        M_base = np.column_stack([mx, my])

        base_scale = 0.038 * subj_gain
        smooth_g = 1.0 + 0.08 * np.cos(THETA - rng.uniform(0, 2 * np.pi))
        ch_gain = smooth_g * np.exp(rng.normal(0.0, cfg["ch_gain_std"], size=N_CH))
        ch_gain = np.clip(ch_gain, 0.50, 1.90)

        M = (base_scale * ch_gain[:, None]) * (M_base @ R_mat)

        tonic = cfg["tonic_mean"] * cohort_tonic_prof * np.exp(
            rng.normal(0.0, cfg["tonic_ch_std"], size=N_CH)
        )
        tonic = np.clip(tonic, 0.12, 1.08)

        m_co = cohort_coco_prof * np.clip(1.0 + rng.normal(0.0, 0.12, size=N_CH), 0.45, 1.55)

        n_extra = cfg["n_acc_subj_donor"] if is_donor else cfg["n_acc_subj_test"]
        subj_extra_acc = pick_nonadjacent_sites(rng, n_extra, exclude=shared_acc)
        acc_idx = np.sort(np.concatenate([shared_acc, subj_extra_acc]))
        acc_dir = np.zeros((N_CH, 2), dtype=np.float64)
        for ch in acc_idx:
            ch_i = int(ch)
            if ch_i in shared_acc_angles:
                ang = shared_acc_angles[ch_i] + rng.normal(0.0, 0.18)
            else:
                ang = rng.uniform(0.0, 2.0 * np.pi)
            mag = base_scale * cfg["acc_cal_dir_scale"] * rng.uniform(0.85, 1.30)
            acc_dir[ch_i] = mag * np.array([np.cos(ang), np.sin(ang)])

        M_primary = M.copy()
        M_primary[acc_idx] *= 0.20

        delay = int(rng.integers(cfg["delay_range"][0], cfg["delay_range"][1] + 1))
        win_len = int(rng.integers(cfg["win_len_range"][0], cfg["win_len_range"][1] + 1))
        kernel = smooth_causal_kernel(win_len)
        fatigue_rate = rng.uniform(*cfg["fatigue_rate_range"])

        phi_sup = rng.uniform(0.0, np.pi)
        sup_frac = rng.uniform(*cfg["test_sup_strength"])

        return dict(
            is_donor=is_donor,
            M_primary=M_primary,
            acc_idx=acc_idx,
            acc_dir=acc_dir,
            tonic=tonic,
            m_co=m_co,
            delay=delay,
            kernel=kernel,
            kernel_rev=kernel[::-1].copy(),
            fatigue_rate=fatigue_rate,
            phi_sup=phi_sup,
            sup_frac=sup_frac,
            deploy_gain_scale=float(
                np.clip(np.exp(rng.normal(0.0, cfg["deploy_gain_drift"])), 0.85, 1.18)
            ),
            deploy_tonic_delta=rng.normal(0.0, cfg["tonic_deploy_shift"], size=N_CH),
        )

    return dict(
        donors=[make_subject(True) for _ in range(N_DONORS)],
        tests=[make_subject(False) for _ in range(N_TEST)],
        cfg=cfg,
    )


def causal_filter_2d(U, kernel, delay):
    filt = lfilter(kernel, [1.0], U, axis=1)
    if delay <= 0:
        return filt
    out = np.zeros_like(filt)
    out[:, delay:] = filt[:, :-delay]
    return out


def apply_contact_faults(rng, s, cfg, is_deploy):
    s = s.copy()
    n_dead_lo, n_dead_hi = cfg["n_dead_dep"] if is_deploy else cfg["n_dead_cal"]
    n_lift_lo, n_lift_hi = cfg["n_lifts_dep"] if is_deploy else cfg["n_lifts_cal"]
    n_spk_lo, n_spk_hi = cfg["n_spikes_dep"] if is_deploy else cfg["n_spikes_cal"]

    n_dead = int(rng.integers(n_dead_lo, n_dead_hi + 1))
    if n_dead > 0:
        for ch in rng.choice(N_CH, size=n_dead, replace=False):
            if rng.random() < 0.6:
                s[ch, :] = rng.uniform(0.0, 0.02, size=T)
            else:
                t0 = int(rng.integers(100, T - 200))
                s[ch, t0:] = rng.uniform(0.0, 0.02, size=T - t0)

    n_lifts = int(rng.integers(n_lift_lo, n_lift_hi + 1))
    for _ in range(n_lifts):
        ch = int(rng.integers(0, N_CH))
        dur = int(rng.integers(12, 75))
        t0 = int(rng.integers(30, T - dur - 10))
        if rng.random() < 0.55:
            s[ch, t0 : t0 + dur] *= rng.uniform(0.0, 0.15)
        else:
            env = np.sin(np.linspace(0, np.pi, dur))
            s[ch, t0 : t0 + dur] += rng.uniform(0.8, 1.5) * env

    n_spikes = int(rng.integers(n_spk_lo, n_spk_hi + 1))
    for _ in range(n_spikes):
        ch = int(rng.integers(0, N_CH))
        dur = int(rng.integers(4, 9))
        t0 = int(rng.integers(10, T - dur - 5))
        env = np.sin(np.linspace(0.0, np.pi, dur))
        s[ch, t0 : t0 + dur] += rng.uniform(0.7, 1.5) * env

    return np.clip(s, 0.0, 2.5)


def sim_calibration(rng, subj, cfg):
    ref = gen_target(rng)
    pos = np.zeros((2, T), dtype=np.float64)
    e_sup = np.array([np.cos(subj["phi_sup"]), np.sin(subj["phi_sup"])])
    e_perp = np.array([-np.sin(subj["phi_sup"]), np.cos(subj["phi_sup"])])
    P_sup = np.outer(e_sup, e_sup)
    P_perp = np.outer(e_perp, e_perp)
    # Smooth low-frequency human motor/guidance fluctuations (double-filtered)
    cal_dist = lfilter(subj["kernel"], [1.0], gen_smooth_noise(rng, (2, T), alpha=0.96), axis=1) * 1.6

    if subj["is_donor"]:
        g_rate = 1.6 + cfg["donor_guide_gain"]
        for k in range(T - 1):
            err = ref[:, k] - pos[:, k]
            pos[:, k + 1] = pos[:, k] + (g_rate * err + cal_dist[:, k]) * DT
    else:
        sup_rate = 2.0 / max(1.0 - subj["sup_frac"], 0.015)
        alpha_sup = 1.0 - np.exp(-sup_rate * DT)
        perp_rate = 1.6 + cfg["test_perp_guide_gain"]
        s_res = 1.0 - subj["sup_frac"]
        for k in range(T - 1):
            err = ref[:, k] - pos[:, k]
            step_sup = alpha_sup * (P_sup @ err) + s_res * cal_dist[:, k] * DT
            step_perp = (perp_rate * (P_perp @ err) + cal_dist[:, k]) * DT
            pos[:, k + 1] = pos[:, k] + step_sup + step_perp

    V_true = 2.0 * (ref - pos)
    d_motor = lfilter(subj["kernel"], [1.0], gen_smooth_noise(rng, (2, T), alpha=0.95), axis=1) * cfg["motor_disturb_rms"]
    u_eff = causal_filter_2d(V_true + d_motor, subj["kernel"], subj["delay"])

    t_frac = np.arange(T, dtype=np.float64) / T
    fat = 1.0 - subj["fatigue_rate"] * t_frac
    u_mag = np.linalg.norm(u_eff, axis=0)
    c_slow_raw = 0.5 + 0.5 * gen_smooth_noise(rng, (T,), alpha=0.985)
    c_slow = lfilter(subj["kernel"], [1.0], c_slow_raw)
    c_t = cfg["cocontraction_amp"] * np.clip(0.35 + 0.05 * u_mag + 0.35 * c_slow, 0.0, 2.5)

    M_cal = subj["M_primary"] + subj["acc_dir"]
    s = subj["tonic"][:, None] + np.outer(subj["m_co"], c_t) + (M_cal @ (u_eff * fat[None, :]))

    raw_n = rng.normal(0.0, cfg["clean_noise_raw"], size=(N_CH, T))
    sm_n = lfilter(subj["kernel"], [1.0], raw_n, axis=1)
    s += sm_n + rng.normal(0.0, cfg["clean_noise_hf"], size=(N_CH, T))

    acc_idx = subj["acc_idx"]
    if len(acc_idx) > 0:
        s[acc_idx] += gen_short_corr_fluctuations(rng, len(acc_idx), T, cfg["acc_cal_corr_std"])
        s[acc_idx] += rng.normal(0.0, cfg["acc_cal_extra_noise"], size=(len(acc_idx), T))

    s = apply_contact_faults(rng, s, cfg, is_deploy=False)
    return s.astype(np.float64), ref.astype(np.float64), pos.astype(np.float64)


def gen_deploy_bundle(rng, subj, cfg):
    ref = gen_target(rng)
    d_motor = lfilter(subj["kernel"], [1.0], gen_smooth_noise(rng, (2, T), alpha=0.95), axis=1) * cfg["motor_disturb_rms"]
    c_slow_raw = 0.5 + 0.5 * gen_smooth_noise(rng, (T,), alpha=0.985)
    c_slow = lfilter(subj["kernel"], [1.0], c_slow_raw)

    raw_n = rng.normal(0.0, cfg["clean_noise_raw"], size=(N_CH, T))
    sm_n = lfilter(subj["kernel"], [1.0], raw_n, axis=1)
    clean_noise = sm_n + rng.normal(0.0, cfg["clean_noise_hf"], size=(N_CH, T))

    acc_idx = subj["acc_idx"]
    n_acc = len(acc_idx)
    acc_rapid_base = np.zeros((N_CH, T), dtype=np.float64)
    acc_slow = np.zeros((N_CH, T), dtype=np.float64)
    if n_acc > 0:
        fast_shared = gen_short_corr_fluctuations(rng, n_acc, T, cfg["acc_dep_rapid_amp"] * 0.7)
        fast_indep = rng.normal(0.0, cfg["acc_dep_rapid_amp"] * 0.5, size=(n_acc, T))
        burst = 0.6 + 0.8 * np.abs(gen_smooth_noise(rng, (1, T), alpha=0.96))
        acc_rapid_base[acc_idx] = (fast_shared + fast_indep) * burst

        t = np.arange(T, dtype=np.float64) * DT
        for ch in acc_idx:
            f1 = rng.uniform(0.03, 0.08)
            f2 = rng.uniform(0.09, 0.16)
            p1, p2 = rng.uniform(0, 2 * np.pi, size=2)
            drift = 0.65 * np.sin(2 * np.pi * f1 * t + p1) + 0.35 * np.sin(2 * np.pi * f2 * t + p2)
            acc_slow[ch] = cfg["acc_dep_slow_amp"] * drift

    fault_mul = np.ones((N_CH, T), dtype=np.float64)
    fault_add = np.zeros((N_CH, T), dtype=np.float64)
    n_dead = int(rng.integers(cfg["n_dead_dep"][0], cfg["n_dead_dep"][1] + 1))
    if n_dead > 0:
        for ch in rng.choice(N_CH, size=n_dead, replace=False):
            if rng.random() < 0.6:
                fault_mul[ch, :] = 0.0
                fault_add[ch, :] = rng.uniform(0.0, 0.02, size=T)
            else:
                t0 = int(rng.integers(100, T - 200))
                fault_mul[ch, t0:] = 0.0
                fault_add[ch, t0:] = rng.uniform(0.0, 0.02, size=T - t0)
    n_lifts = int(rng.integers(cfg["n_lifts_dep"][0], cfg["n_lifts_dep"][1] + 1))
    for _ in range(n_lifts):
        ch = int(rng.integers(0, N_CH))
        dur = int(rng.integers(12, 75))
        t0 = int(rng.integers(30, T - dur - 10))
        if rng.random() < 0.55:
            fault_mul[ch, t0 : t0 + dur] *= rng.uniform(0.0, 0.15)
        else:
            env = np.sin(np.linspace(0, np.pi, dur))
            fault_add[ch, t0 : t0 + dur] += rng.uniform(0.8, 1.5) * env
    n_spikes = int(rng.integers(cfg["n_spikes_dep"][0], cfg["n_spikes_dep"][1] + 1))
    for _ in range(n_spikes):
        ch = int(rng.integers(0, N_CH))
        dur = int(rng.integers(4, 9))
        t0 = int(rng.integers(10, T - dur - 5))
        env = np.sin(np.linspace(0.0, np.pi, dur))
        fault_add[ch, t0 : t0 + dur] += rng.uniform(0.7, 1.5) * env

    tonic_dep = np.clip(subj["tonic"] + subj["deploy_tonic_delta"], 0.05, 1.2)
    static_base = tonic_dep[:, None] + clean_noise + acc_slow
    return dict(
        ref=ref,
        d_motor=d_motor,
        c_slow=c_slow,
        static_base=static_base,
        acc_rapid_base=acc_rapid_base,
        fault_mul=fault_mul,
        fault_add=fault_add,
    )


def run_closed_loop(W, subj, cfg, bundle):
    """Exact closed-loop deployment matching CONTRACT.md dynamics & zero pretrial history."""
    ref = bundle["ref"]
    Y = np.zeros((2, T + 1), dtype=np.float64)
    U = np.zeros((2, T), dtype=np.float64)
    v = np.zeros((2, T), dtype=np.float64)

    k_rev = subj["kernel_rev"]
    L = len(k_rev)
    delay = subj["delay"]
    pad = delay + L
    cmd_hist = np.zeros((2, T + pad), dtype=np.float64)

    M_dep = (
        subj["M_primary"] + cfg["acc_dep_dir_retain"] * subj["acc_dir"]
    ) * subj["deploy_gain_scale"]
    m_co = subj["m_co"]
    fat_vec = 1.0 - subj["fatigue_rate"] * (np.arange(T, dtype=np.float64) / T)
    d_motor = bundle["d_motor"]
    c_slow = bundle["c_slow"]
    static_base = bundle["static_base"]
    acc_rapid = bundle["acc_rapid_base"]
    f_mul = bundle["fault_mul"]
    f_add = bundle["fault_add"]
    acc_idx = subj["acc_idx"]
    has_acc = len(acc_idx) > 0
    coco_amp = cfg["cocontraction_amp"]

    y0 = 0.0
    y1 = 0.0
    prev_speed = 0.0
    for k in range(T):
        uk0 = 2.0 * (ref[0, k] - y0)
        uk1 = 2.0 * (ref[1, k] - y1)
        U[0, k] = uk0
        U[1, k] = uk1
        kp = k + pad
        cmd_hist[0, kp] = uk0 + d_motor[0, k]
        cmd_hist[1, kp] = uk1 + d_motor[1, k]

        end = kp - delay + 1
        u_eff = cmd_hist[:, end - L : end] @ k_rev

        u_mag = (u_eff[0] * u_eff[0] + u_eff[1] * u_eff[1]) ** 0.5
        c_raw = 0.35 + 0.05 * u_mag + 0.35 * c_slow[k]
        if c_raw < 0.0:
            c_raw = 0.0
        elif c_raw > 2.5:
            c_raw = 2.5
        c_t = coco_amp * c_raw

        sk = static_base[:, k] + m_co * c_t + M_dep @ (u_eff * fat_vec[k])
        if has_acc:
            mot_scale = 0.75 + 0.04 * (prev_speed if prev_speed < 25.0 else 25.0)
            sk[acc_idx] += acc_rapid[acc_idx, k] * mot_scale

        sk = sk * f_mul[:, k] + f_add[:, k]
        np.clip(sk, 0.0, 2.5, out=sk)
        vk = W @ sk
        v[0, k] = vk[0]
        v[1, k] = vk[1]
        prev_speed = (vk[0] * vk[0] + vk[1] * vk[1]) ** 0.5
        y0 += vk[0] * DT
        y1 += vk[1] * DT
        Y[0, k + 1] = y0
        Y[1, k + 1] = y1

    return v, U, Y


def check_safety(v, Y):
    """Return (ok, max_speed, max_abs_x, max_abs_y) per CONTRACT.md hard gates."""
    if not (np.isfinite(v).all() and np.isfinite(Y).all()):
        return False, float("inf"), float("inf"), float("inf")
    max_speed = float(np.max(np.linalg.norm(v, axis=0)))
    max_x = float(np.max(np.abs(Y[0, :])))
    max_y = float(np.max(np.abs(Y[1, :])))
    ok = (max_speed <= SPEED_LIMIT) and (max_x <= POS_X_LIMIT) and (max_y <= POS_Y_LIMIT)
    return ok, max_speed, max_x, max_y


def compute_spread(uploads):
    """Exact spread definition from CONTRACT.md."""
    norms = np.linalg.norm(uploads, axis=(1, 2), keepdims=True)
    u = uploads / norms
    M = np.mean(u, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((u - M) ** 2, axis=(1, 2)))))


def compute_tail_p99(lengths):
    """Exact 99th percentile linear interpolation at index 0.99*(N-1) per CONTRACT.md."""
    s = np.sort(np.asarray(lengths, dtype=np.float64))
    idx_f = 0.99 * (len(s) - 1)
    lo = int(np.floor(idx_f))
    hi = int(np.ceil(idx_f))
    frac = idx_f - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)
