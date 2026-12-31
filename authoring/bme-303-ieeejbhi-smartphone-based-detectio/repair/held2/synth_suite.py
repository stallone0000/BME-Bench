"""Independent hidden synthetic auscultation suite strictly following CONTRACT.md.

Generates 12 adversarial clinical/physical regimes x 16 paired recordings = 192 clips
on the 4 kHz acoustic grid and 48 kHz smartphone clock.
"""

from dataclasses import dataclass
import numpy as np
from scipy import signal

FS_ACOUSTIC = 4000
FS_PHONE = 48000
N_ACOUSTIC = 12000  # 3.0 seconds
N_PHONE = 144000    # 3.0 seconds
MASTER_SEED = 2333315779


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    gain_range: tuple[float, float]
    alpha_range: tuple[float, float]
    ambient_level_range: tuple[float, float]
    voiced_ratio_range: tuple[float, float]
    n_reflections_range: tuple[int, int]
    max_delay_samples: int
    refl_amp_range: tuple[float, float]
    direct_swing_range: tuple[float, float]
    mod_freq_range: tuple[float, float]
    wheeze_dur_range: tuple[float, float]
    wheeze_amp_range: tuple[float, float]
    wheeze_harmonic_prob: float
    wheeze_drift_hz_range: tuple[float, float]
    crackle_count_range: tuple[int, int]
    crackle_amp_range: tuple[float, float]
    cardiac_weight_range: tuple[float, float]
    resp_depth_range: tuple[float, float]
    unshared_rms_range: tuple[float, float]
    sensor_rms_range: tuple[float, float]
    hf_noise_rms_range: tuple[float, float]
    scope_tilt_db_range: tuple[float, float]
    event_pattern: tuple[tuple[bool, bool], ...]  # length 16: (has_wheeze, has_crackle)


def _make_pattern(n_neither: int, n_w: int, n_c: int, n_both: int) -> tuple[tuple[bool, bool], ...]:
    assert n_neither + n_w + n_c + n_both == 16
    items = (
        [(False, False)] * n_neither
        + [(True, False)] * n_w
        + [(False, True)] * n_c
        + [(True, True)] * n_both
    )
    # Interleave deterministically so first few clips cover all categories
    order = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    return tuple(items[i] for i in order)


BALANCED_PATTERN = _make_pattern(3, 4, 4, 5)
WHEEZE_HEAVY_PATTERN = _make_pattern(2, 7, 3, 4)
CRACKLE_HEAVY_PATTERN = _make_pattern(2, 3, 7, 4)
COUPLED_HEAVY_PATTERN = _make_pattern(2, 4, 4, 6)


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_nominal_balanced",
        description="Nominal clinical dual-mic auscultation with moderate leakage, reflections, and events",
        gain_range=(0.018, 0.036),
        alpha_range=(0.08, 0.16),
        ambient_level_range=(3.0, 4.8),
        voiced_ratio_range=(0.35, 0.65),
        n_reflections_range=(2, 3),
        max_delay_samples=8,
        refl_amp_range=(0.06, 0.18),
        direct_swing_range=(0.06, 0.14),
        mod_freq_range=(0.4, 2.5),
        wheeze_dur_range=(0.55, 1.20),
        wheeze_amp_range=(0.85, 1.40),
        wheeze_harmonic_prob=0.40,
        wheeze_drift_hz_range=(15.0, 45.0),
        crackle_count_range=(5, 9),
        crackle_amp_range=(1.15, 1.85),
        cardiac_weight_range=(0.20, 0.34),
        resp_depth_range=(0.50, 0.72),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.05, 0.18),
        scope_tilt_db_range=(3.0, 7.0),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R02_high_lung_leakage",
        description="High instantaneous lung-sound leakage into ambient mic approaching 1/3 limit",
        gain_range=(0.016, 0.040),
        alpha_range=(0.22, 0.31),
        ambient_level_range=(3.5, 5.5),
        voiced_ratio_range=(0.30, 0.70),
        n_reflections_range=(2, 4),
        max_delay_samples=9,
        refl_amp_range=(0.06, 0.16),
        direct_swing_range=(0.08, 0.16),
        mod_freq_range=(0.6, 3.5),
        wheeze_dur_range=(0.60, 1.30),
        wheeze_amp_range=(0.90, 1.50),
        wheeze_harmonic_prob=0.45,
        wheeze_drift_hz_range=(20.0, 50.0),
        crackle_count_range=(5, 10),
        crackle_amp_range=(1.20, 2.00),
        cardiac_weight_range=(0.22, 0.36),
        resp_depth_range=(0.50, 0.75),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.06, 0.20),
        scope_tilt_db_range=(3.5, 8.0),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R03_fast_channel_modulation",
        description="Rapidly time-varying direct and reflection gains (4.5-10.5 Hz, below 12 Hz limit)",
        gain_range=(0.015, 0.038),
        alpha_range=(0.10, 0.22),
        ambient_level_range=(3.5, 5.8),
        voiced_ratio_range=(0.35, 0.65),
        n_reflections_range=(3, 4),
        max_delay_samples=10,
        refl_amp_range=(0.08, 0.22),
        direct_swing_range=(0.14, 0.24),
        mod_freq_range=(4.5, 10.5),
        wheeze_dur_range=(0.55, 1.25),
        wheeze_amp_range=(0.85, 1.45),
        wheeze_harmonic_prob=0.45,
        wheeze_drift_hz_range=(18.0, 55.0),
        crackle_count_range=(5, 9),
        crackle_amp_range=(1.20, 1.95),
        cardiac_weight_range=(0.20, 0.34),
        resp_depth_range=(0.50, 0.74),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.08, 0.22),
        scope_tilt_db_range=(3.0, 7.5),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R04_dense_long_multipath",
        description="Dense mixed-polarity multipath reflections spanning up to full 3 ms (12 samples)",
        gain_range=(0.016, 0.038),
        alpha_range=(0.08, 0.20),
        ambient_level_range=(3.8, 6.0),
        voiced_ratio_range=(0.30, 0.65),
        n_reflections_range=(4, 5),
        max_delay_samples=12,
        refl_amp_range=(0.10, 0.26),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(1.2, 5.5),
        wheeze_dur_range=(0.60, 1.25),
        wheeze_amp_range=(0.90, 1.45),
        wheeze_harmonic_prob=0.50,
        wheeze_drift_hz_range=(20.0, 55.0),
        crackle_count_range=(6, 10),
        crackle_amp_range=(1.20, 2.00),
        cardiac_weight_range=(0.20, 0.35),
        resp_depth_range=(0.50, 0.74),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.06, 0.20),
        scope_tilt_db_range=(3.5, 8.0),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R05_severe_voiced_interference",
        description="High-amplitude voiced speech bursts overlapping wheeze frequency bands",
        gain_range=(0.015, 0.035),
        alpha_range=(0.08, 0.20),
        ambient_level_range=(5.5, 8.5),
        voiced_ratio_range=(0.75, 0.92),
        n_reflections_range=(2, 4),
        max_delay_samples=11,
        refl_amp_range=(0.08, 0.22),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(1.0, 5.0),
        wheeze_dur_range=(0.65, 1.35),
        wheeze_amp_range=(0.90, 1.55),
        wheeze_harmonic_prob=0.55,
        wheeze_drift_hz_range=(20.0, 60.0),
        crackle_count_range=(5, 10),
        crackle_amp_range=(1.25, 2.05),
        cardiac_weight_range=(0.20, 0.34),
        resp_depth_range=(0.52, 0.76),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.08, 0.25),
        scope_tilt_db_range=(4.0, 8.5),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R06_broadband_friction_bursts",
        description="Strong broadband friction bursts overlapping crackle trains plus heavy HF mic noise",
        gain_range=(0.015, 0.035),
        alpha_range=(0.08, 0.20),
        ambient_level_range=(5.0, 8.0),
        voiced_ratio_range=(0.08, 0.25),
        n_reflections_range=(3, 4),
        max_delay_samples=12,
        refl_amp_range=(0.08, 0.22),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(1.0, 5.5),
        wheeze_dur_range=(0.55, 1.20),
        wheeze_amp_range=(0.85, 1.45),
        wheeze_harmonic_prob=0.40,
        wheeze_drift_hz_range=(15.0, 50.0),
        crackle_count_range=(6, 11),
        crackle_amp_range=(1.20, 2.10),
        cardiac_weight_range=(0.20, 0.34),
        resp_depth_range=(0.50, 0.75),
        unshared_rms_range=(0.004, 0.010),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.20, 0.45),
        scope_tilt_db_range=(3.5, 8.0),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R07_sustained_harmonic_wheezes",
        description="Long-duration drifting harmonic wheezes heavily biasing uncorrected fbank moments",
        gain_range=(0.016, 0.040),
        alpha_range=(0.10, 0.22),
        ambient_level_range=(3.5, 5.8),
        voiced_ratio_range=(0.35, 0.65),
        n_reflections_range=(2, 4),
        max_delay_samples=10,
        refl_amp_range=(0.08, 0.20),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(0.8, 4.5),
        wheeze_dur_range=(1.25, 2.05),
        wheeze_amp_range=(1.05, 1.75),
        wheeze_harmonic_prob=0.85,
        wheeze_drift_hz_range=(35.0, 80.0),
        crackle_count_range=(5, 9),
        crackle_amp_range=(1.20, 1.95),
        cardiac_weight_range=(0.20, 0.35),
        resp_depth_range=(0.52, 0.78),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.06, 0.22),
        scope_tilt_db_range=(4.0, 9.0),
        event_pattern=WHEEZE_HEAVY_PATTERN,
    ),
    RegimeSpec(
        name="R08_dense_coarse_crackles",
        description="Dense fine and coarse crackle trains inflating fbank variance across broad bands",
        gain_range=(0.016, 0.040),
        alpha_range=(0.10, 0.22),
        ambient_level_range=(3.5, 5.8),
        voiced_ratio_range=(0.30, 0.65),
        n_reflections_range=(2, 4),
        max_delay_samples=10,
        refl_amp_range=(0.08, 0.20),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(0.8, 4.5),
        wheeze_dur_range=(0.60, 1.25),
        wheeze_amp_range=(0.85, 1.45),
        wheeze_harmonic_prob=0.45,
        wheeze_drift_hz_range=(20.0, 50.0),
        crackle_count_range=(10, 16),
        crackle_amp_range=(1.40, 2.40),
        cardiac_weight_range=(0.20, 0.35),
        resp_depth_range=(0.52, 0.78),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.06, 0.22),
        scope_tilt_db_range=(4.0, 9.0),
        event_pattern=CRACKLE_HEAVY_PATTERN,
    ),
    RegimeSpec(
        name="R09_low_gain_high_hf_noise",
        description="Near-minimum common gain [0.010, 0.016] with elevated HF noise and contact floor",
        gain_range=(0.010, 0.016),
        alpha_range=(0.10, 0.24),
        ambient_level_range=(3.5, 6.0),
        voiced_ratio_range=(0.30, 0.70),
        n_reflections_range=(3, 4),
        max_delay_samples=11,
        refl_amp_range=(0.08, 0.20),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(1.0, 5.5),
        wheeze_dur_range=(0.65, 1.40),
        wheeze_amp_range=(0.90, 1.50),
        wheeze_harmonic_prob=0.50,
        wheeze_drift_hz_range=(20.0, 55.0),
        crackle_count_range=(6, 11),
        crackle_amp_range=(1.25, 2.10),
        cardiac_weight_range=(0.22, 0.36),
        resp_depth_range=(0.50, 0.76),
        unshared_rms_range=(0.006, 0.013),
        sensor_rms_range=(0.003, 0.007),
        hf_noise_rms_range=(0.25, 0.55),
        scope_tilt_db_range=(4.0, 8.5),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R10_high_gain_strong_cardiac",
        description="Near-maximum common gain [0.038, 0.050] with strong cardiac motion and deep breathing",
        gain_range=(0.038, 0.050),
        alpha_range=(0.10, 0.24),
        ambient_level_range=(3.0, 4.8),
        voiced_ratio_range=(0.30, 0.70),
        n_reflections_range=(2, 4),
        max_delay_samples=11,
        refl_amp_range=(0.07, 0.20),
        direct_swing_range=(0.08, 0.18),
        mod_freq_range=(1.0, 5.0),
        wheeze_dur_range=(0.65, 1.40),
        wheeze_amp_range=(0.90, 1.50),
        wheeze_harmonic_prob=0.50,
        wheeze_drift_hz_range=(20.0, 55.0),
        crackle_count_range=(6, 11),
        crackle_amp_range=(1.20, 2.00),
        cardiac_weight_range=(0.32, 0.48),
        resp_depth_range=(0.72, 0.90),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.05, 0.18),
        scope_tilt_db_range=(5.0, 10.0),
        event_pattern=BALANCED_PATTERN,
    ),
    RegimeSpec(
        name="R11_combined_leakage_fast_mod",
        description="Coupled high lung leakage + fast channel modulation + long multipath",
        gain_range=(0.015, 0.036),
        alpha_range=(0.20, 0.29),
        ambient_level_range=(4.2, 6.8),
        voiced_ratio_range=(0.35, 0.70),
        n_reflections_range=(3, 5),
        max_delay_samples=12,
        refl_amp_range=(0.08, 0.20),
        direct_swing_range=(0.12, 0.22),
        mod_freq_range=(3.5, 9.5),
        wheeze_dur_range=(0.70, 1.45),
        wheeze_amp_range=(0.90, 1.55),
        wheeze_harmonic_prob=0.60,
        wheeze_drift_hz_range=(25.0, 65.0),
        crackle_count_range=(6, 11),
        crackle_amp_range=(1.25, 2.10),
        cardiac_weight_range=(0.22, 0.36),
        resp_depth_range=(0.55, 0.80),
        unshared_rms_range=(0.004, 0.009),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.10, 0.28),
        scope_tilt_db_range=(4.5, 9.0),
        event_pattern=COUPLED_HEAVY_PATTERN,
    ),
    RegimeSpec(
        name="R12_full_clinical_stress",
        description="Simultaneous harmonic wheezes, dense crackles, voiced+friction bursts, leakage, and fast multipath",
        gain_range=(0.014, 0.034),
        alpha_range=(0.16, 0.26),
        ambient_level_range=(4.5, 7.2),
        voiced_ratio_range=(0.40, 0.70),
        n_reflections_range=(3, 5),
        max_delay_samples=12,
        refl_amp_range=(0.08, 0.22),
        direct_swing_range=(0.10, 0.20),
        mod_freq_range=(2.5, 8.5),
        wheeze_dur_range=(1.00, 1.85),
        wheeze_amp_range=(1.00, 1.65),
        wheeze_harmonic_prob=0.75,
        wheeze_drift_hz_range=(30.0, 75.0),
        crackle_count_range=(8, 14),
        crackle_amp_range=(1.30, 2.25),
        cardiac_weight_range=(0.24, 0.40),
        resp_depth_range=(0.60, 0.84),
        unshared_rms_range=(0.005, 0.010),
        sensor_rms_range=(0.002, 0.005),
        hf_noise_rms_range=(0.12, 0.35),
        scope_tilt_db_range=(5.0, 10.0),
        event_pattern=COUPLED_HEAVY_PATTERN,
    ),
)

assert len(REGIMES) == 12


def _smooth_bandlimited_curve(rng: np.random.Generator, n: int, fs: float,
                              f_lo: float, f_hi: float, n_components: int = 3) -> np.ndarray:
    """Zero-mean smooth curve strictly bandlimited to [f_lo, f_hi] Hz with peak ~ 1."""
    t = np.arange(n, dtype=np.float64) / fs
    curve = np.zeros(n, dtype=np.float64)
    freqs = rng.uniform(f_lo, f_hi, size=n_components)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_components)
    weights = rng.uniform(0.4, 1.0, size=n_components)
    for f, ph, w in zip(freqs, phases, weights):
        curve += w * np.cos(2.0 * np.pi * f * t + ph)
    peak = np.max(np.abs(curve))
    if peak > 1e-12:
        curve /= peak
    return curve


def _generate_background(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    """Unit-RMS respiratory-modulated colored air flow + low-frequency cardiac motion."""
    t = np.arange(N_ACOUSTIC, dtype=np.float64) / FS_ACOUSTIC

    # Colored airflow in respiratory band (~85-880 Hz) with random spectral shape
    raw = rng.standard_normal(N_ACOUSTIC)
    f_low = rng.uniform(75.0, 125.0)
    f_high = rng.uniform(620.0, 880.0)
    sos_bp = signal.butter(4, [f_low, f_high], btype="bandpass", fs=FS_ACOUSTIC, output="sos")
    flow = signal.sosfiltfilt(sos_bp, raw)

    # Add gentle chest-wall resonance coloring (2nd-order peaking/rolloff via 1-pole tilt)
    pole = rng.uniform(0.25, 0.72)
    flow = signal.lfilter([1.0 - pole], [1.0, -pole], flow)
    flow /= np.sqrt(np.mean(flow ** 2)) + 1e-12

    # Smooth physiological respiratory envelope (1.0 to 1.6 cycles in 3s, asymmetric insp/exp)
    resp_rate = rng.uniform(0.32, 0.55)  # 19-33 breaths/min
    resp_phase = rng.uniform(0.0, 2.0 * np.pi)
    depth = rng.uniform(*spec.resp_depth_range)
    cycle = np.sin(2.0 * np.pi * resp_rate * t + resp_phase)
    asym = 0.22 * np.sin(4.0 * np.pi * resp_rate * t + 2.0 * resp_phase + 0.4)
    mod = 0.5 * (1.0 + np.clip(cycle + asym, -1.0, 1.0))
    # Smooth power shaping to mimic inspiratory peak + expiratory taper
    env = (1.0 - depth) + depth * (mod ** rng.uniform(1.1, 1.7))
    air = flow * env
    air /= np.sqrt(np.mean(air ** 2)) + 1e-12

    # Low-frequency cardiac motion (S1 & S2 beats at 55-108 bpm, 25-75 Hz)
    bpm = rng.uniform(56.0, 106.0)
    rr = 60.0 / bpm
    cardiac = np.zeros(N_ACOUSTIC, dtype=np.float64)
    t_beat = rng.uniform(0.05, rr)
    f_s1 = rng.uniform(28.0, 50.0)
    f_s2 = rng.uniform(40.0, 72.0)
    while t_beat < 2.95:
        for dt_sub, f_c, tau, amp in (
            (0.0, f_s1, rng.uniform(0.025, 0.042), 1.0),
            (rng.uniform(0.26, 0.34), f_s2, rng.uniform(0.018, 0.032), rng.uniform(0.55, 0.85)),
        ):
            t0 = t_beat + dt_sub
            if t0 >= 2.98:
                continue
            dt = t - t0
            mask = (dt >= 0.0) & (dt < 0.22)
            dtm = dt[mask]
            # Smooth onset (t/tau) * exp(-t/tau) envelope
            win = (dtm / tau) * np.exp(1.0 - dtm / tau)
            cardiac[mask] += amp * win * np.sin(2.0 * np.pi * f_c * dtm + rng.uniform(0.0, 2.0 * np.pi))
        t_beat += rr * rng.uniform(0.96, 1.04)

    c_rms = np.sqrt(np.mean(cardiac ** 2))
    if c_rms > 1e-12:
        cardiac /= c_rms
    w_card = rng.uniform(*spec.cardiac_weight_range)
    bg = np.sqrt(1.0 - w_card ** 2) * air + w_card * cardiac
    bg /= np.sqrt(np.mean(bg ** 2))
    return bg


def _generate_wheeze(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    """Sustained drifting, sometimes harmonic wheeze tone(s) in pre-gain units."""
    t = np.arange(N_ACOUSTIC, dtype=np.float64) / FS_ACOUSTIC
    W = np.zeros(N_ACOUSTIC, dtype=np.float64)

    n_episodes = 2 if (rng.random() < 0.25 and spec.wheeze_dur_range[1] < 1.35) else 1
    for _ in range(n_episodes):
        dur = rng.uniform(*spec.wheeze_dur_range)
        if n_episodes == 2:
            dur = min(dur, 0.95)
        start = rng.uniform(0.12, max(0.15, 2.88 - dur))
        i0 = int(round(start * FS_ACOUSTIC))
        length = int(round(dur * FS_ACOUSTIC))
        i1 = min(N_ACOUSTIC, i0 + length)
        length = i1 - i0
        if length < 800:
            continue

        tl = np.arange(length, dtype=np.float64) / FS_ACOUSTIC
        # Smooth Tukey envelope (50-90ms attack/release)
        alpha_t = min(0.35, max(0.10, 0.14 / max(dur, 0.4)))
        env = signal.windows.tukey(length, alpha=alpha_t)
        # Mild amplitude vibrato
        env *= 1.0 + rng.uniform(0.05, 0.18) * np.sin(
            2.0 * np.pi * rng.uniform(0.8, 3.0) * tl + rng.uniform(0.0, 2.0 * np.pi)
        )

        is_harmonic = rng.random() < spec.wheeze_harmonic_prob
        if is_harmonic:
            f0_base = rng.uniform(195.0, 390.0)  # so 2*f0 <= 780 Hz < 900 Hz
        else:
            f0_base = rng.uniform(220.0, 720.0)

        drift_hz = rng.uniform(*spec.wheeze_drift_hz_range)
        drift_rate = rng.uniform(0.35, 1.8)
        drift_phase = rng.uniform(0.0, 2.0 * np.pi)
        linear_glide = rng.uniform(-35.0, 35.0) * (tl / max(dur, 0.3) - 0.5)
        f_inst = np.clip(
            f0_base + linear_glide + drift_hz * np.sin(2.0 * np.pi * drift_rate * tl + drift_phase),
            160.0,
            840.0,
        )
        phase = 2.0 * np.pi * np.cumsum(f_inst) / FS_ACOUSTIC + rng.uniform(0.0, 2.0 * np.pi)

        amp = rng.uniform(*spec.wheeze_amp_range)
        tone = np.sin(phase)
        if is_harmonic:
            # Add 2nd harmonic (and 3rd if still < 870 Hz)
            h2_amp = rng.uniform(0.28, 0.58)
            tone += h2_amp * np.sin(2.0 * phase + rng.uniform(0.0, 2.0 * np.pi))
            if np.max(3.0 * f_inst) < 870.0 and rng.random() < 0.55:
                h3_amp = rng.uniform(0.14, 0.32)
                tone += h3_amp * np.sin(3.0 * phase + rng.uniform(0.0, 2.0 * np.pi))
            tone /= np.max(np.abs(tone)) + 1e-12

        W[i0:i1] += amp * env * tone

    return W


def _generate_crackles(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    """Short damped oscillatory crackle train in pre-gain units."""
    C = np.zeros(N_ACOUSTIC, dtype=np.float64)
    n_crackles = int(rng.integers(spec.crackle_count_range[0], spec.crackle_count_range[1] + 1))

    # Cluster crackles across 1-3 respiratory bursts while keeping minimum spacing
    n_clusters = int(rng.integers(1, 4))
    centers = rng.uniform(0.20, 2.78, size=n_clusters)
    times = []
    for _ in range(n_crackles):
        c0 = centers[int(rng.integers(0, n_clusters))]
        tc = float(np.clip(c0 + rng.normal(0.0, 0.28), 0.08, 2.90))
        times.append(tc)
    times.sort()

    for tc in times:
        i0 = int(round(tc * FS_ACOUSTIC))
        win_len = int(round(0.045 * FS_ACOUSTIC))  # 45 ms support
        i1 = min(N_ACOUSTIC, i0 + win_len)
        length = i1 - i0
        if length < 32:
            continue
        tl = np.arange(length, dtype=np.float64) / FS_ACOUSTIC
        f_c = rng.uniform(240.0, 760.0)
        tau_decay = rng.uniform(0.0038, 0.0105)  # fine-to-coarse crackle decay
        tau_attack = rng.uniform(0.0006, 0.0014)
        env = (1.0 - np.exp(-tl / tau_attack)) * np.exp(-tl / tau_decay)
        osc = env * np.sin(2.0 * np.pi * f_c * tl + rng.uniform(0.0, 2.0 * np.pi))
        peak = np.max(np.abs(osc))
        if peak > 1e-12:
            osc /= peak
        amp = rng.uniform(*spec.crackle_amp_range)
        C[i0:i1] += amp * osc

    return C


def _generate_ambient_envelope(rng: np.random.Generator) -> np.ndarray:
    """Dimensionless burst modulator E in [0, 1] with exact peak 1.0, clear bursts and quiet gaps."""
    t = np.arange(N_ACOUSTIC, dtype=np.float64) / FS_ACOUSTIC
    for _ in range(32):
        E = np.zeros(N_ACOUSTIC, dtype=np.float64)
        n_bursts = int(rng.integers(2, 5))
        # Partition time roughly so quiet gaps naturally appear
        slots = np.linspace(0.25, 2.75, n_bursts)
        for s in slots:
            center = float(np.clip(s + rng.uniform(-0.22, 0.22), 0.18, 2.82))
            dur = rng.uniform(0.22, 0.62)
            i0 = max(0, int(round((center - 0.5 * dur) * FS_ACOUSTIC)))
            i1 = min(N_ACOUSTIC, int(round((center + 0.5 * dur) * FS_ACOUSTIC)))
            length = i1 - i0
            if length < 160:
                continue
            height = rng.uniform(0.75, 1.0)
            win = signal.windows.tukey(length, alpha=rng.uniform(0.30, 0.65))
            E[i0:i1] = np.maximum(E[i0:i1], height * win)
        peak = np.max(E)
        if peak > 1e-9:
            E /= peak
        n_loud = int(np.sum(E > 0.60))
        n_quiet = int(np.sum(E < 0.15))
        if n_loud >= 2000 and n_quiet >= 2800:
            return np.clip(E, 0.0, 1.0)
    # Deterministic fallback
    E = np.zeros(N_ACOUSTIC, dtype=np.float64)
    for c, d in ((0.70, 0.55), (1.95, 0.65)):
        i0 = int(round((c - 0.5 * d) * FS_ACOUSTIC))
        i1 = int(round((c + 0.5 * d) * FS_ACOUSTIC))
        E[i0:i1] = signal.windows.tukey(i1 - i0, alpha=0.45)
    return E


def _generate_ambient_mixture(rng: np.random.Generator, spec: RegimeSpec, E: np.ndarray) -> np.ndarray:
    """Burst-modulated mixture of broadband friction and voiced sound (pre-gain units)."""
    t = np.arange(N_ACOUSTIC, dtype=np.float64) / FS_ACOUSTIC

    # 1. Broadband friction (colored noise in 70-1300 Hz)
    raw_f = rng.standard_normal(N_ACOUSTIC)
    sos_f = signal.butter(4, [rng.uniform(65.0, 110.0), rng.uniform(950.0, 1450.0)],
                          btype="bandpass", fs=FS_ACOUSTIC, output="sos")
    friction = signal.sosfiltfilt(sos_f, raw_f)
    friction /= np.sqrt(np.mean(friction ** 2)) + 1e-12

    # 2. Voiced sound (bandlimited harmonic glottal source with pitch contour + vocal formants)
    f0_base = rng.uniform(95.0, 225.0)
    f0_contour = f0_base * (1.0 + 0.10 * np.sin(2.0 * np.pi * rng.uniform(0.4, 1.5) * t + rng.uniform(0.0, 6.28)))
    phi = 2.0 * np.pi * np.cumsum(f0_contour) / FS_ACOUSTIC + rng.uniform(0.0, 6.28)
    voiced_src = np.zeros(N_ACOUSTIC, dtype=np.float64)
    for h in range(1, 10):
        if h * f0_base > 1350.0:
            break
        voiced_src += (1.0 / (h ** 0.85)) * np.sin(h * phi + rng.uniform(0.0, 6.28))
    # Two vocal formants via resonant peaking bandpass filters
    f1 = rng.uniform(260.0, 560.0)
    f2 = rng.uniform(620.0, 960.0)
    sos_v1 = signal.butter(2, [max(80.0, f1 - 95.0), min(1400.0, f1 + 95.0)],
                           btype="bandpass", fs=FS_ACOUSTIC, output="sos")
    sos_v2 = signal.butter(2, [max(200.0, f2 - 120.0), min(1500.0, f2 + 120.0)],
                           btype="bandpass", fs=FS_ACOUSTIC, output="sos")
    voiced = signal.sosfiltfilt(sos_v1, voiced_src) + 0.65 * signal.sosfiltfilt(sos_v2, voiced_src)
    voiced /= np.sqrt(np.mean(voiced ** 2)) + 1e-12

    v_ratio = rng.uniform(*spec.voiced_ratio_range)
    u = np.sqrt(v_ratio) * voiced + np.sqrt(1.0 - v_ratio) * friction
    u /= np.sqrt(np.mean(u ** 2)) + 1e-12

    level = rng.uniform(*spec.ambient_level_range)
    return level * E * u


def _generate_multipath_contaminant(
    rng: np.random.Generator, spec: RegimeSpec, n0: np.ndarray, alpha: float
) -> np.ndarray:
    """Time-varying direct gain + weaker reflections at fixed integer delays <= 12 samples."""
    f_lo, f_hi = spec.mod_freq_range
    assert f_hi < 12.0

    # Direct gain varying smoothly around unity
    swing = rng.uniform(*spec.direct_swing_range)
    h0_base = rng.uniform(0.92, 1.08)
    h0 = h0_base + swing * _smooth_bandlimited_curve(rng, N_ACOUSTIC, FS_ACOUSTIC, f_lo, f_hi, n_components=3)

    # Choose M distinct integer delays in 1..max_delay_samples (<= 12, i.e. <= 3 ms)
    n_refl = int(rng.integers(spec.n_reflections_range[0], spec.n_reflections_range[1] + 1))
    delays = sorted(rng.choice(np.arange(1, spec.max_delay_samples + 1), size=n_refl, replace=False).tolist())

    refl_gains = []
    for _ in delays:
        amp = rng.uniform(*spec.refl_amp_range)
        pol = rng.choice([-1.0, 1.0])
        mean_g = pol * amp * rng.uniform(0.45, 0.90)
        mod_g = amp * rng.uniform(0.25, 0.65) * _smooth_bandlimited_curve(
            rng, N_ACOUSTIC, FS_ACOUSTIC, f_lo, f_hi, n_components=3
        )
        refl_gains.append(mean_g + mod_g)

    # Enforce passive BIBO stability margin: alpha * (max|h0| + sum max|hm|) <= 0.68
    total_refl = sum(float(np.max(np.abs(hm))) for hm in refl_gains)
    max_h0 = float(np.max(np.abs(h0)))
    budget = 0.68 / max(alpha, 1e-6)
    if max_h0 + total_refl > budget and total_refl > 1e-9:
        scale_r = max(0.25, (budget - max_h0) / total_refl)
        refl_gains = [hm * scale_r for hm in refl_gains]

    contam = h0 * n0
    for d, hm in zip(delays, refl_gains):
        shifted = np.zeros_like(n0)
        shifted[d:] = n0[:-d]
        contam += hm * shifted
    return contam


def _generate_scope(rng: np.random.Generator, spec: RegimeSpec, g: float) -> np.ndarray:
    """Earlier stethoscope breath at the same site: independent timing & distinct spectral response."""
    bg_scope = _generate_background(rng, spec)

    # Apply distinct stethoscope acoustic spectral response (bell/diaphragm resonance + spectral tilt)
    tilt_db = rng.uniform(*spec.scope_tilt_db_range) * rng.choice([-1.0, 1.0])
    f_res = rng.uniform(160.0, 460.0)
    q_res = rng.uniform(1.0, 2.8)
    freqs = np.fft.rfftfreq(N_ACOUSTIC, d=1.0 / FS_ACOUSTIC)
    # Smooth frequency response: tilt across [60, 1000] Hz + gentle diaphragm peak
    log_f = np.log2(np.clip(freqs, 60.0, 1200.0) / 250.0)
    tilt_gain = 10.0 ** ((tilt_db * (log_f / 4.0)) / 20.0)
    res_gain = 1.0 + 0.55 * np.exp(-0.5 * ((freqs - f_res) / (f_res / (2.0 * q_res))) ** 2)
    H = tilt_gain * res_gain
    spec_fft = np.fft.rfft(bg_scope) * H
    shaped = np.fft.irfft(spec_fft, n=N_ACOUSTIC)
    shaped /= np.sqrt(np.mean(shaped ** 2)) + 1e-12
    # Different overall relative device sensitivity (~0.65 to 1.55) while sharing common gain g
    dev_sens = rng.uniform(0.65, 1.55)
    scope = g * (dev_sens * shaped + rng.uniform(0.002, 0.006) * rng.standard_normal(N_ACOUSTIC))
    return scope.astype(np.float32)


def _generate_hf_noise(rng: np.random.Generator, rms: float) -> np.ndarray:
    """High-frequency microphone noise on 48 kHz grid strictly above 2500 Hz."""
    raw = rng.standard_normal(N_PHONE)
    hf = signal.sosfilt(_SOS_HF_48K, raw)
    hf /= np.sqrt(np.mean(hf ** 2)) + 1e-12
    return rms * hf


_SOS_HF_48K = signal.butter(8, 2500.0, btype="highpass", fs=FS_PHONE, output="sos")


def generate_clip(regime_idx: int, clip_idx: int) -> dict:
    """Generate one deterministic paired recording and ground-truth latent arrays."""
    spec = REGIMES[regime_idx]
    seed = np.random.SeedSequence([MASTER_SEED, regime_idx, clip_idx])
    rng = np.random.default_rng(seed)

    has_wheeze, has_crackle = spec.event_pattern[clip_idx]
    g = float(rng.uniform(*spec.gain_range))
    alpha = float(rng.uniform(*spec.alpha_range))
    assert 0.01 <= g <= 0.05
    assert 0.0 < alpha < (1.0 / 3.0)

    b = _generate_background(rng, spec)
    W = _generate_wheeze(rng, spec) if has_wheeze else np.zeros(N_ACOUSTIC, dtype=np.float64)
    C = _generate_crackles(rng, spec) if has_crackle else np.zeros(N_ACOUSTIC, dtype=np.float64)
    s0 = b + W + C

    E = _generate_ambient_envelope(rng)
    n0 = _generate_ambient_mixture(rng, spec, E)
    c_amb = _generate_multipath_contaminant(rng, spec, n0, alpha)

    # Small unshared contact disturbance (colored low/mid contact rustle) + sensor noise
    unshared_rms = float(rng.uniform(*spec.unshared_rms_range))
    sos_u = signal.butter(3, [40.0, 450.0], btype="bandpass", fs=FS_ACOUSTIC, output="sos")
    u_raw = signal.sosfiltfilt(sos_u, rng.standard_normal(N_ACOUSTIC))
    u_raw /= np.sqrt(np.mean(u_raw ** 2)) + 1e-12
    d_unshared = g * unshared_rms * u_raw

    sens_rms = float(rng.uniform(*spec.sensor_rms_range))
    eps0 = g * sens_rms * rng.standard_normal(N_ACOUSTIC)
    eps1 = g * sens_rms * rng.standard_normal(N_ACOUSTIC)

    x0_4k = g * (s0 + c_amb) + d_unshared + eps0
    x1_4k = g * (n0 + alpha * s0) + eps1

    # Interpolate to 48 kHz using library defaults of scipy.signal.resample_poly(up=12, down=1)
    # Batch all 4 signals along axis=-1 (identical per-row output to individual calls)
    stacked_4k = np.stack([x0_4k, x1_4k, g * s0, g * b], axis=0)
    stacked_48k = signal.resample_poly(stacked_4k, 12, 1, axis=-1)
    x0_48k = stacked_48k[0]
    x1_48k = stacked_48k[1]
    clean_phone_48k = stacked_48k[2].astype(np.float32)
    clean_bg_48k = stacked_48k[3].astype(np.float32)

    hf_rms = float(rng.uniform(*spec.hf_noise_rms_range))
    x0_48k = x0_48k + _generate_hf_noise(rng, g * hf_rms)
    x1_48k = x1_48k + _generate_hf_noise(rng, g * hf_rms)

    phone = np.stack([x0_48k, x1_48k], axis=0).astype(np.float32)
    scope = _generate_scope(rng, spec, g)

    return {
        "regime_idx": regime_idx,
        "regime_name": spec.name,
        "clip_idx": clip_idx,
        "phone": phone,
        "scope": scope,
        "clean_phone_48k": clean_phone_48k,
        "clean_bg_48k": clean_bg_48k,
        "W": W,
        "C": C,
        "E": E,
        "has_wheeze": has_wheeze,
        "has_crackle": has_crackle,
        "g": g,
        "alpha": alpha,
    }


def generate_boundary_clip() -> dict:
    """Pure-quiet, zero-event, minimum-gain boundary clip for robustness testing."""
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 999, 0]))
    spec = REGIMES[0]
    g = 0.01
    alpha = 0.12
    b = _generate_background(rng, spec)
    W = np.zeros(N_ACOUSTIC, dtype=np.float64)
    C = np.zeros(N_ACOUSTIC, dtype=np.float64)
    E = np.zeros(N_ACOUSTIC, dtype=np.float64)
    eps0 = g * 0.002 * rng.standard_normal(N_ACOUSTIC)
    eps1 = g * 0.002 * rng.standard_normal(N_ACOUSTIC)
    x0_48k = signal.resample_poly(g * b + eps0, 12, 1)
    x1_48k = signal.resample_poly(g * alpha * b + eps1, 12, 1)
    phone = np.stack([x0_48k, x1_48k], axis=0).astype(np.float32)
    clean_phone_48k = signal.resample_poly(g * b, 12, 1).astype(np.float32)
    clean_bg_48k = clean_phone_48k.copy()
    scope = _generate_scope(rng, spec, g)
    return {
        "regime_idx": -1,
        "regime_name": "boundary_pure_quiet_min_gain",
        "clip_idx": 0,
        "phone": phone,
        "scope": scope,
        "clean_phone_48k": clean_phone_48k,
        "clean_bg_48k": clean_bg_48k,
        "W": W,
        "C": C,
        "E": E,
        "has_wheeze": False,
        "has_crackle": False,
        "g": g,
        "alpha": alpha,
    }
