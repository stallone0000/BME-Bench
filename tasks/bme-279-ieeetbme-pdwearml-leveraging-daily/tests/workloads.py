"""Independent hidden physical rig workload generator strictly following CONTRACT.md."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.signal import butter, lfilter


@dataclass(frozen=True)
class RegimeSpec:
    key: str
    label: str
    seed_base: int
    tremor_peak_range: tuple[float, float]
    tremor_max_dev_deg: float
    tremor_quad_range: tuple[float, float]
    tremor_max_df_hz: float
    tremor_bouts_choices: tuple[int, ...]
    tremor_ramp_range: tuple[float, float]
    tremor_am_range: tuple[float, float]
    vib_peak_range: tuple[float, float]
    vib_regrip_swing_deg: tuple[float, float]
    vib_regrip_tau_range: tuple[float, float]
    vib_h2_range: tuple[float, float]
    vib_dropouts_range: tuple[int, int]
    vib_dropout_dur_range: tuple[float, float]
    vol_amp_range: tuple[float, float]
    tilt_deg_range: tuple[float, float]
    impact_count_range: tuple[int, int]
    impact_amp_range: tuple[float, float]
    noise_std_range: tuple[float, float]


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        key="regripping_strong_vib",
        label="Regripping under stronger vibration",
        seed_base=4101000,
        tremor_peak_range=(0.46, 1.22),
        tremor_max_dev_deg=13.5,
        tremor_quad_range=(0.04, 0.12),
        tremor_max_df_hz=0.52,
        tremor_bouts_choices=(2, 3),
        tremor_ramp_range=(0.38, 0.92),
        tremor_am_range=(0.07, 0.22),
        vib_peak_range=(0.92, 1.22),
        vib_regrip_swing_deg=(60.0, 110.0),
        vib_regrip_tau_range=(0.10, 0.20),
        vib_h2_range=(0.25, 0.41),
        vib_dropouts_range=(1, 2),
        vib_dropout_dur_range=(0.24, 0.50),
        vol_amp_range=(0.60, 1.40),
        tilt_deg_range=(14.0, 30.0),
        impact_count_range=(1, 2),
        impact_amp_range=(1.05, 2.25),
        noise_std_range=(0.055, 0.078),
    ),
    RegimeSpec(
        key="harmonic_dropouts_weak_bouts",
        label="Frequent harmonic interruptions and weaker bouts",
        seed_base=5202000,
        tremor_peak_range=(0.30, 0.76),
        tremor_max_dev_deg=16.0,
        tremor_quad_range=(0.05, 0.14),
        tremor_max_df_hz=0.65,
        tremor_bouts_choices=(2, 3),
        tremor_ramp_range=(0.35, 0.90),
        tremor_am_range=(0.08, 0.24),
        vib_peak_range=(0.72, 1.12),
        vib_regrip_swing_deg=(45.0, 92.0),
        vib_regrip_tau_range=(0.13, 0.25),
        vib_h2_range=(0.23, 0.37),
        vib_dropouts_range=(5, 8),
        vib_dropout_dur_range=(0.40, 0.95),
        vol_amp_range=(0.65, 1.50),
        tilt_deg_range=(14.0, 32.0),
        impact_count_range=(2, 4),
        impact_amp_range=(1.15, 2.35),
        noise_std_range=(0.064, 0.088),
    ),
    RegimeSpec(
        key="heavy_contact_strong_motion",
        label="Heavy contact and stronger motion",
        seed_base=6303000,
        tremor_peak_range=(0.42, 1.18),
        tremor_max_dev_deg=15.0,
        tremor_quad_range=(0.04, 0.14),
        tremor_max_df_hz=0.60,
        tremor_bouts_choices=(2, 3),
        tremor_ramp_range=(0.35, 0.90),
        tremor_am_range=(0.08, 0.22),
        vib_peak_range=(0.70, 1.14),
        vib_regrip_swing_deg=(45.0, 92.0),
        vib_regrip_tau_range=(0.13, 0.25),
        vib_h2_range=(0.24, 0.41),
        vib_dropouts_range=(2, 3),
        vib_dropout_dur_range=(0.25, 0.58),
        vol_amp_range=(0.90, 1.75),
        tilt_deg_range=(20.0, 44.0),
        impact_count_range=(3, 5),
        impact_amp_range=(1.40, 2.55),
        noise_std_range=(0.058, 0.080),
    ),
    RegimeSpec(
        key="combined_shifts_rapid_bouts",
        label="Combined shifts, interruptions and rapid bouts",
        seed_base=7404000,
        tremor_peak_range=(0.35, 1.15),
        tremor_max_dev_deg=18.5,
        tremor_quad_range=(0.05, 0.155),
        tremor_max_df_hz=0.80,
        tremor_bouts_choices=(3,),
        tremor_ramp_range=(0.24, 0.62),
        tremor_am_range=(0.10, 0.26),
        vib_peak_range=(0.76, 1.18),
        vib_regrip_swing_deg=(50.0, 100.0),
        vib_regrip_tau_range=(0.11, 0.24),
        vib_h2_range=(0.23, 0.40),
        vib_dropouts_range=(3, 6),
        vib_dropout_dur_range=(0.30, 0.80),
        vol_amp_range=(0.80, 1.65),
        tilt_deg_range=(18.0, 40.0),
        impact_count_range=(2, 5),
        impact_amp_range=(1.20, 2.50),
        noise_std_range=(0.064, 0.090),
    ),
)

_BANDPASS_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def reference_operator(target_record: np.ndarray, fs: int) -> np.ndarray:
    """Exact reference operator matching kernels.FeatureExtractWithProcess1 on XYZ."""
    if fs not in _BANDPASS_CACHE:
        nyq = 0.5 * fs
        _BANDPASS_CACHE[fs] = butter(3, [0.3 / nyq, 17.0 / nyq], btype="band")
    b, a = _BANDPASS_CACHE[fs]
    x = np.asarray(target_record, dtype=np.float64)
    scale = x.std(axis=0)
    normed = (x - x.mean(axis=0)) / np.where(scale > 0.0, scale, 1.0)
    out = np.empty_like(normed)
    for k in range(3):
        out[:, k] = lfilter(b, a, normed[:, k])
    return out * scale


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    n = float(np.linalg.norm(v))
    while n < 1e-8:
        v = rng.normal(size=3)
        n = float(np.linalg.norm(v))
    return v / n


def _orthonormal_frame(u0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(u0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, u0) * u0
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u0, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def _smooth_wave(rng: np.random.Generator, t: np.ndarray, f_lo: float, f_hi: float, n_terms: int = 3) -> np.ndarray:
    w = np.zeros_like(t)
    for _ in range(n_terms):
        f = rng.uniform(f_lo, f_hi)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        a = rng.uniform(0.4, 1.0)
        w += a * np.sin(2.0 * math.pi * f * t + ph)
    m = float(np.max(np.abs(w)))
    return w / m if m > 1e-12 else w


def _raised_cosine_bout(t: np.ndarray, t0: float, t1: float, ramp: float) -> np.ndarray:
    dur = t1 - t0
    r = min(ramp, 0.45 * dur)
    env = np.zeros_like(t)
    inside = (t >= t0) & (t <= t1)
    if not np.any(inside):
        return env
    ti = t[inside]
    val = np.ones_like(ti)
    up = ti < (t0 + r)
    dn = ti > (t1 - r)
    if r > 1e-9:
        val[up] = 0.5 * (1.0 - np.cos(math.pi * (ti[up] - t0) / r))
        val[dn] = 0.5 * (1.0 - np.cos(math.pi * (t1 - ti[dn]) / r))
    env[inside] = val
    return env


def _gen_tremor(
    rng: np.random.Generator,
    t: np.ndarray,
    fs: int,
    u0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    f0: float,
    spec: RegimeSpec,
) -> np.ndarray:
    n = len(t)
    dur = n / fs  # 21.0 s
    n_bouts = int(rng.choice(spec.tremor_bouts_choices))

    # Partition [0.5, 20.5] into n_bouts windows with guaranteed quiet stretches between/outside bouts.
    env = np.zeros(n, dtype=np.float64)
    if n_bouts == 2:
        # Leave >= 4.5 s quiet overall across start/middle/end
        b1_len = rng.uniform(3.6, 5.6)
        b2_len = rng.uniform(3.6, 5.6)
        gap_mid = rng.uniform(2.8, 5.0)
        rem = max(1.0, (dur - 1.0) - (b1_len + b2_len + gap_mid))
        t_start1 = 0.5 + rng.uniform(0.15, 0.85) * rem
        starts_ends = [(t_start1, t_start1 + b1_len), (t_start1 + b1_len + gap_mid, t_start1 + b1_len + gap_mid + b2_len)]
    else:
        # 3 bouts (including rapid bouts in regime 3)
        if spec.key == "combined_shifts_rapid_bouts":
            lens = rng.uniform(2.2, 3.6, size=3)
            gaps = rng.uniform(2.0, 3.2, size=2)
        else:
            lens = rng.uniform(2.6, 4.0, size=3)
            gaps = rng.uniform(2.0, 3.0, size=2)
        total = float(lens.sum() + gaps.sum())
        scale = min(1.0, (dur - 2.2) / max(total, 1e-6))
        lens *= scale
        gaps *= scale
        rem = max(0.4, (dur - 1.0) - float(lens.sum() + gaps.sum()))
        cur = 0.5 + rng.uniform(0.1, 0.9) * rem
        starts_ends = []
        for k in range(3):
            starts_ends.append((cur, cur + float(lens[k])))
            if k < 2:
                cur += float(lens[k] + gaps[k])

    for b0, b1 in starts_ends:
        ramp = float(rng.uniform(*spec.tremor_ramp_range))
        peak = float(rng.uniform(*spec.tremor_peak_range))
        am_depth = float(rng.uniform(*spec.tremor_am_range))
        am_freq = float(rng.uniform(0.25, 0.85))
        am_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        bout_env = _raised_cosine_bout(t, b0, b1, ramp)
        am = 1.0 + am_depth * np.sin(2.0 * math.pi * am_freq * (t - b0) + am_ph)
        # Keep peak strictly within [0.30, 1.25]
        am = am / max(1.0, float(np.max(am)))
        env += peak * bout_env * am

    # Instantaneous frequency strictly within f0 +/- min(spec.tremor_max_df_hz, 0.82)
    max_df = min(spec.tremor_max_df_hz, 0.815)
    df_base = float(rng.uniform(-0.35 * max_df, 0.35 * max_df))
    df_drift = 0.45 * max_df * _smooth_wave(rng, t, 0.04, 0.22, n_terms=3)
    # Load-related shift correlated modestly with envelope
    load_sign = float(rng.choice([-1.0, 1.0]))
    env_norm = env / max(float(np.max(env)), 1e-6)
    df_load = load_sign * float(rng.uniform(0.08, 0.30)) * max_df * env_norm
    df = df_base + df_drift + df_load
    max_abs_df = float(np.max(np.abs(df)))
    if max_abs_df > max_df:
        df *= max_df / max_abs_df
    f_inst = f0 + df

    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    phi = phi0 + 2.0 * math.pi * np.cumsum(f_inst) / fs

    # Major axis deviating <= spec.tremor_max_dev_deg (<= 19 deg) from u0
    max_dev = math.radians(min(spec.tremor_max_dev_deg, 18.8))
    theta_base = float(rng.uniform(0.15 * max_dev, 0.65 * max_dev))
    theta_var = 0.35 * max_dev * _smooth_wave(rng, t, 0.04, 0.20, n_terms=2)
    theta = np.clip(theta_base + theta_var, 0.0, max_dev)
    psi = float(rng.uniform(0.0, 2.0 * math.pi)) + float(rng.uniform(-1.4, 1.4)) * _smooth_wave(rng, t, 0.03, 0.14, n_terms=2)

    u_t = (
        np.cos(theta)[:, None] * u0[None, :]
        + np.sin(theta)[:, None] * (np.cos(psi)[:, None] * e1[None, :] + np.sin(psi)[:, None] * e2[None, :])
    )
    u_t /= np.linalg.norm(u_t, axis=1, keepdims=True)

    # Orthogonal quadrature direction q(t), amplitude <= 16% of major
    q_ang = float(rng.uniform(0.0, 2.0 * math.pi)) + 0.5 * _smooth_wave(rng, t, 0.03, 0.12, n_terms=2)
    q_raw = np.cos(q_ang)[:, None] * e1[None, :] + np.sin(q_ang)[:, None] * e2[None, :]
    q_t = q_raw - np.sum(q_raw * u_t, axis=1, keepdims=True) * u_t
    q_t /= np.linalg.norm(q_t, axis=1, keepdims=True)

    rho_base = float(rng.uniform(*spec.tremor_quad_range))
    rho = np.clip(rho_base * (1.0 + 0.2 * _smooth_wave(rng, t, 0.05, 0.20, n_terms=2)), 0.0, 0.158)

    tremor = env[:, None] * (np.cos(phi)[:, None] * u_t + (rho * np.sin(phi))[:, None] * q_t)
    return tremor


def _gen_voluntary_and_gravity(
    rng: np.random.Generator,
    t: np.ndarray,
    fs: int,
    slot: int,
    spec: RegimeSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Task-appropriate repetition rate in [0.2, 1.6] Hz
    if slot == 0:  # walking
        f_base = float(rng.uniform(0.88, 1.48))
    elif slot == 1:  # repeated chair rises
        f_base = float(rng.uniform(0.22, 0.62))
    else:  # repeated drinking motions
        f_base = float(rng.uniform(0.28, 0.82))

    f_mov = np.clip(f_base * (1.0 + 0.12 * _smooth_wave(rng, t, 0.04, 0.18, n_terms=2)), 0.20, 1.58)
    phi_mov = float(rng.uniform(0.0, 2.0 * math.pi)) + 2.0 * math.pi * np.cumsum(f_mov) / fs

    # Voluntary acceleration (fundamental + 2nd + 3rd harmonics along arbitrary 3D axes)
    a1 = float(rng.uniform(*spec.vol_amp_range))
    a2 = a1 * float(rng.uniform(0.22, 0.45))
    a3 = a1 * float(rng.uniform(0.05, 0.16))
    # Modulate amplitude slowly over record
    mod1 = 1.0 + 0.25 * _smooth_wave(rng, t, 0.05, 0.20, n_terms=2)
    mod2 = 1.0 + 0.30 * _smooth_wave(rng, t, 0.05, 0.25, n_terms=2)
    d1, d2, d3 = _unit_vec(rng), _unit_vec(rng), _unit_vec(rng)
    ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph3 = float(rng.uniform(0.0, 2.0 * math.pi))

    vol = (
        (a1 * mod1 * np.cos(phi_mov))[:, None] * d1[None, :]
        + (a2 * mod2 * np.cos(2.0 * phi_mov + ph2))[:, None] * d2[None, :]
        + (a3 * np.cos(3.0 * phi_mov + ph3))[:, None] * d3[None, :]
    )

    # Gravity under time-varying tilt (9.81 m/s^2)
    g0 = _unit_vec(rng)
    ge1, ge2 = _orthonormal_frame(g0)
    tilt_max = math.radians(float(rng.uniform(*spec.tilt_deg_range)))
    tilt_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    tilt_ang = tilt_max * (
        0.55 * np.sin(phi_mov + tilt_ph)
        + 0.25 * np.sin(2.0 * phi_mov + tilt_ph + 0.7)
        + 0.20 * _smooth_wave(rng, t, 0.04, 0.16, n_terms=2)
    )
    tilt_az = float(rng.uniform(0.0, 2.0 * math.pi)) + 0.9 * _smooth_wave(rng, t, 0.03, 0.12, n_terms=2)
    g_hat = (
        np.cos(tilt_ang)[:, None] * g0[None, :]
        + np.sin(tilt_ang)[:, None] * (np.cos(tilt_az)[:, None] * ge1[None, :] + np.sin(tilt_az)[:, None] * ge2[None, :])
    )
    g_hat /= np.linalg.norm(g_hat, axis=1, keepdims=True)
    gravity = 9.81 * g_hat
    return vol, gravity, phi_mov


def _gen_vibration(
    rng: np.random.Generator,
    t: np.ndarray,
    fs: int,
    u0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    f0: float,
    phi_mov: np.ndarray,
    beta_init: float,
    spec: RegimeSpec,
) -> np.ndarray:
    # Instantaneous frequency sweeping through [4.12, 6.95] Hz and crossing f0
    f_low = float(rng.uniform(4.15, min(5.05, f0 - 0.15)))
    f_high = float(rng.uniform(max(5.55, f0 + 0.25), 6.92))
    sweep_mode = int(rng.integers(0, 3))
    if sweep_mode == 0:
        # Upward/downward monotonic trend + oscillation
        s = t / (len(t) / fs)
        if rng.random() < 0.5:
            s = 1.0 - s
        f_vib = f_low + (f_high - f_low) * (0.75 * s + 0.25 * (0.5 + 0.5 * _smooth_wave(rng, t, 0.06, 0.22, n_terms=2)))
    elif sweep_mode == 1:
        # Oscillating sweep repeatedly crossing f0
        f_mid = 0.5 * (f_low + f_high)
        f_rad = 0.5 * (f_high - f_low)
        f_vib = f_mid + f_rad * _smooth_wave(rng, t, 0.07, 0.25, n_terms=2)
    else:
        # Sigmoid sweep centered near f0 plus smooth modulation
        t_cross = float(rng.uniform(5.0, 16.0))
        sig = 0.5 * (1.0 + np.tanh((t - t_cross) / float(rng.uniform(2.0, 4.5))))
        if rng.random() < 0.5:
            sig = 1.0 - sig
        f_vib = f_low + (f_high - f_low) * (0.8 * sig + 0.2 * (0.5 + 0.5 * _smooth_wave(rng, t, 0.08, 0.22, n_terms=2)))
    f_vib = np.clip(f_vib, 4.12, 6.95)
    phi_vib = float(rng.uniform(0.0, 2.0 * math.pi)) + 2.0 * math.pi * np.cumsum(f_vib) / fs

    # Amplitude modulated by movement cycle, peaking in spec.vib_peak_range (within [0.6, 1.22])
    a_peak = float(rng.uniform(*spec.vib_peak_range))
    mod_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    mod_depth = float(rng.uniform(0.28, 0.55))
    slow_mod = 1.0 + 0.15 * _smooth_wave(rng, t, 0.05, 0.18, n_terms=2)
    raw_env = (1.0 - 0.5 * mod_depth + 0.5 * mod_depth * np.cos(phi_mov + mod_ph)) * slow_mod
    raw_env = np.maximum(raw_env, 0.10)
    a_vib = a_peak * (raw_env / float(np.max(raw_env)))

    # Instantaneous direction v(t): strictly >= 43 deg from +/- u0 (contract requires >= 42 deg).
    # Continuous drift + TWO rapid reorientations per record!
    min_alpha = math.radians(43.5)
    max_alpha = math.radians(136.5)

    t_r1 = float(rng.uniform(3.5, 9.2))
    t_r2 = float(rng.uniform(11.8, 17.6))
    tau1 = float(rng.uniform(*spec.vib_regrip_tau_range))
    tau2 = float(rng.uniform(*spec.vib_regrip_tau_range))
    step1 = 0.5 * (1.0 + np.tanh((t - t_r1) / tau1))
    step2 = 0.5 * (1.0 + np.tanh((t - t_r2) / tau2))

    # Build alpha(t) and beta(t) with large rapid swings at t_r1, t_r2
    a0 = float(rng.uniform(min_alpha + 0.08, max_alpha - 0.08))
    a1 = float(rng.uniform(min_alpha + 0.08, max_alpha - 0.08))
    a2 = float(rng.uniform(min_alpha + 0.08, max_alpha - 0.08))
    alpha_drift = math.radians(10.0) * _smooth_wave(rng, t, 0.05, 0.22, n_terms=2)
    alpha = a0 + (a1 - a0) * step1 + (a2 - a1) * step2 + alpha_drift
    alpha = np.clip(alpha, min_alpha, max_alpha)

    sw1 = math.radians(float(rng.uniform(*spec.vib_regrip_swing_deg))) * float(rng.choice([-1.0, 1.0]))
    sw2 = math.radians(float(rng.uniform(*spec.vib_regrip_swing_deg))) * float(rng.choice([-1.0, 1.0]))
    beta_drift = math.radians(22.0) * _smooth_wave(rng, t, 0.05, 0.24, n_terms=3)
    beta = beta_init + sw1 * step1 + sw2 * step2 + beta_drift

    v_t = (
        np.cos(alpha)[:, None] * u0[None, :]
        + np.sin(alpha)[:, None] * (np.cos(beta)[:, None] * e1[None, :] + np.sin(beta)[:, None] * e2[None, :])
    )
    v_t /= np.linalg.norm(v_t, axis=1, keepdims=True)

    # Second harmonic: ratio in [0.23, 0.43], unknown phase offset, brief fade-outs
    h2_base = float(rng.uniform(*spec.vib_h2_range))
    psi2 = float(rng.uniform(0.0, 2.0 * math.pi))
    m2 = np.ones_like(t)
    n_drop = int(rng.integers(spec.vib_dropouts_range[0], spec.vib_dropouts_range[1] + 1))
    for _ in range(n_drop):
        d_dur = float(rng.uniform(*spec.vib_dropout_dur_range))
        d_t0 = float(rng.uniform(0.8, 20.2 - d_dur))
        d_floor = float(rng.uniform(0.0, 0.04))
        edge = min(0.06, 0.25 * d_dur)
        box = _raised_cosine_bout(t, d_t0, d_t0 + d_dur, edge)
        m2 *= (1.0 - (1.0 - d_floor) * box)

    scalar_vib = a_vib * (np.cos(phi_vib) + h2_base * m2 * np.cos(2.0 * phi_vib + psi2))
    return scalar_vib[:, None] * v_t


def _gen_impacts_and_bias(
    rng: np.random.Generator,
    t: np.ndarray,
    spec: RegimeSpec,
) -> np.ndarray:
    n = len(t)
    out = np.zeros((n, 3), dtype=np.float64)

    # Impulsive contacts + brief damped oscillations
    n_imp = int(rng.integers(spec.impact_count_range[0], spec.impact_count_range[1] + 1))
    for _ in range(n_imp):
        t0 = float(rng.uniform(0.5, 20.5))
        amp = float(rng.uniform(*spec.impact_amp_range))
        d_imp = _unit_vec(rng)
        w = float(rng.uniform(0.008, 0.024))
        dt = t - t0
        spike = amp * np.exp(-0.5 * (dt / w) ** 2)

        # Brief damped oscillation following contact (mostly outside sustained tremor rhythm)
        ring_amp = amp * float(rng.uniform(0.18, 0.42))
        ring_tau = float(rng.uniform(0.03, 0.11))
        ring_f = float(rng.uniform(8.2, 16.2))
        d_ring = _unit_vec(rng)
        mask = dt >= 0.0
        ring = np.zeros(n, dtype=np.float64)
        ring[mask] = ring_amp * np.exp(-dt[mask] / ring_tau) * np.sin(2.0 * math.pi * ring_f * dt[mask])
        out += spike[:, None] * d_imp[None, :] + ring[:, None] * d_ring[None, :]

    # Axis offsets and slow bias drift
    offset = rng.uniform(-0.35, 0.35, size=(1, 3))
    bias = np.column_stack([
        float(rng.uniform(0.04, 0.16)) * _smooth_wave(rng, t, 0.02, 0.08, n_terms=2)
        for _ in range(3)
    ])
    return out + offset + bias


def generate_triplet(regime_idx: int, triplet_idx: int, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (raw, ref) triplet of shape (3, 21*fs, 3) for the given regime and index."""
    spec = REGIMES[regime_idx]
    seed = spec.seed_base + triplet_idx * 17 + (1 if fs == 200 else 0)
    rng = np.random.Generator(np.random.PCG64(seed))

    n = 21 * fs
    t = np.arange(n, dtype=np.float64) / fs

    # Subject-level characteristic tremor axis u0 and frequency f0
    u0 = _unit_vec(rng)
    e1, e2 = _orthonormal_frame(u0)
    f0 = float(rng.uniform(4.65, 5.95))

    # Distinct starting vibration azimuths across the 3 activities
    base_beta = float(rng.uniform(0.0, 2.0 * math.pi))
    beta_inits = [
        base_beta,
        base_beta + float(rng.uniform(1.1, 2.2)),
        base_beta + float(rng.uniform(3.2, 4.7)),
    ]

    raw = np.empty((3, n, 3), dtype=np.float64)
    ref = np.empty((3, n, 3), dtype=np.float64)

    for slot in range(3):
        tremor = _gen_tremor(rng, t, fs, u0, e1, e2, f0, spec)
        vol, gravity, phi_mov = _gen_voluntary_and_gravity(rng, t, fs, slot, spec)
        vib = _gen_vibration(rng, t, fs, u0, e1, e2, f0, phi_mov, beta_inits[slot], spec)
        disturb = _gen_impacts_and_bias(rng, t, spec)
        noise_std = float(rng.uniform(*spec.noise_std_range))
        noise = rng.normal(0.0, noise_std, size=(n, 3))

        mix = tremor + gravity + vol + vib + disturb + noise
        raw[slot] = np.round(mix, 3)
        ref[slot] = reference_operator(tremor, fs)

    return raw, ref


def generate_boundary_cases() -> list[tuple[str, int, np.ndarray]]:
    """Boundary/stability full-length inputs required by CONTRACT.md (valid, finite, norm<=2.0)."""
    cases: list[tuple[str, int, np.ndarray]] = []
    rng = np.random.Generator(np.random.PCG64(9900123))

    for fs in (100, 200):
        n = 21 * fs
        t = np.arange(n, dtype=np.float64) / fs

        # 1. Constant channels (zero variance)
        const = np.zeros((3, n, 3), dtype=np.float64)
        const[0, :, :] = [0.0, 0.0, 9.81]
        const[1, :, :] = [1.234, -5.678, 7.890]
        const[2, :, :] = [0.0, 0.0, 0.0]
        cases.append((f"constant_channels_{fs}hz", fs, np.round(const, 3)))

        # 2. Tremor-free realistic input (gravity + voluntary + vibration + noise, zero tremor)
        raw_tf, _ = generate_triplet(0, 900 + fs, fs)
        # Re-generate strictly tremor-free using helper components
        u0 = _unit_vec(rng)
        e1, e2 = _orthonormal_frame(u0)
        f0 = float(rng.uniform(4.7, 5.9))
        tf = np.empty((3, n, 3), dtype=np.float64)
        for slot in range(3):
            vol, grav, phi_mov = _gen_voluntary_and_gravity(rng, t, fs, slot, REGIMES[0])
            vib = _gen_vibration(rng, t, fs, u0, e1, e2, f0, phi_mov, float(rng.uniform(0, 6.28)), REGIMES[0])
            disturb = _gen_impacts_and_bias(rng, t, REGIMES[0])
            noise = rng.normal(0.0, 0.07, size=(n, 3))
            tf[slot] = np.round(grav + vol + vib + disturb + noise, 3)
        cases.append((f"tremor_free_{fs}hz", fs, tf))

        # 3. Simple sinusoids
        sinu = np.empty((3, n, 3), dtype=np.float64)
        for slot, freq in enumerate((5.0, 5.2, 5.1)):
            sinu[slot, :, 0] = 0.6 * np.sin(2.0 * math.pi * freq * t)
            sinu[slot, :, 1] = 0.4 * np.cos(2.0 * math.pi * 1.1 * t)
            sinu[slot, :, 2] = 9.81 + 0.3 * np.sin(2.0 * math.pi * 10.2 * t)
        cases.append((f"simple_sinusoids_{fs}hz", fs, np.round(sinu, 3)))

        # 4. Large spikes (up to +3.5 m/s^2 extra per component on top of realistic triplet)
        spiky, _ = generate_triplet(2, 950 + fs, fs)
        spiky = spiky.copy()
        for slot in range(3):
            idxs = rng.integers(int(0.5 * fs), n - int(0.5 * fs), size=12)
            for idx in idxs:
                spiky[slot, idx, :] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(2.5, 3.5, size=3)
        cases.append((f"large_spikes_{fs}hz", fs, np.round(spiky, 3)))

    return cases
