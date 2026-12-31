"""Independent synthetic neurophysiology phantom generator for 12 hidden regimes.

Strictly adheres to CONTRACT.md signal, spatial, spike, confounder, and acquisition
specifications. Uses deterministic fixed RNG seeds and invokes /workspace/frontend.py.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import frontend  # noqa: E402

FS = 2000.0
N_RAW = 768
N_CLIP = 512


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    group: str  # "standard" or "stress"
    family: str
    seed: int
    n_target: int
    # Packet parameters
    amp_range: Tuple[float, float]
    freq_range: Tuple[float, float]
    sigma_ms_range: Tuple[float, float]
    chirp_hz_range: Tuple[float, float]  # frequency change across +/- sigma (central part)
    # Spatial dipole: [1.0, -rho1, rho2]
    rho1_mean: float
    rho1_std: float
    rho2_max: float
    # Common-mode / widespread spatial vector [1.0, w1, w2]
    w_common: Tuple[float, float, float]
    # Background nuisance levels
    indep_band_uv: float
    cm_band_uv: float
    colored_uv: float
    colored_beta: float
    drift_uv: float
    line_freq: float
    line_harm_uv: float
    nonstat_mod: float
    # Spike parameters
    spike_amp_range: Tuple[float, float]
    spike_sigma_ms_range: Tuple[float, float]
    bg_deflect_prob: float
    # Coexisting confounder probabilities on genuine rows
    coexist_widespread_prob: float
    coexist_shift_prob: float
    # Artifact mixture weights: (A1_widespread, A2a_spike_ring, A2b_contact_pop, A3_decay_ring, A4_broadband, A5_line_burst)
    artifact_weights: Tuple[float, float, float, float, float, float]
    # Extra flags
    a3_weak_dipole_prob: float = 0.0
    a4_dipole_prob: float = 0.25


REGIMES: List[RegimeSpec] = [
    # --- 6 STANDARD REGIMES ---
    RegimeSpec(
        name="std_01_canonical_ripple",
        group="standard",
        family="canonical_and_chirp_regimes",
        seed=20260711,
        n_target=640,
        amp_range=(9.0, 24.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.0),
        chirp_hz_range=(10.0, 36.0),
        rho1_mean=0.40,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.95, 0.90),
        indep_band_uv=0.75,
        cm_band_uv=1.10,
        colored_uv=18.0,
        colored_beta=2.30,
        drift_uv=24.0,
        line_freq=50.0,
        line_harm_uv=1.2,
        nonstat_mod=0.30,
        spike_amp_range=(50.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.35,
        coexist_widespread_prob=0.08,
        coexist_shift_prob=0.05,
        artifact_weights=(0.24, 0.22, 0.16, 0.16, 0.12, 0.10),
    ),
    RegimeSpec(
        name="std_02_fast_ripple_chirp",
        group="standard",
        family="canonical_and_chirp_regimes",
        seed=20260712,
        n_target=640,
        amp_range=(9.0, 24.0),
        freq_range=(220.0, 445.0),
        sigma_ms_range=(8.5, 20.5),
        chirp_hz_range=(20.0, 52.0),
        rho1_mean=0.45,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.88, 0.78),
        indep_band_uv=0.75,
        cm_band_uv=1.20,
        colored_uv=20.0,
        colored_beta=2.25,
        drift_uv=26.0,
        line_freq=60.0,
        line_harm_uv=1.4,
        nonstat_mod=0.35,
        spike_amp_range=(48.0, 118.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.35,
        coexist_widespread_prob=0.10,
        coexist_shift_prob=0.06,
        artifact_weights=(0.26, 0.18, 0.14, 0.20, 0.14, 0.08),
    ),
    RegimeSpec(
        name="std_03_spike_rich_zone",
        group="standard",
        family="spike_confounded_regimes",
        seed=20260713,
        n_target=640,
        amp_range=(9.5, 24.0),
        freq_range=(110.0, 435.0),
        sigma_ms_range=(9.0, 21.0),
        chirp_hz_range=(10.0, 38.0),
        rho1_mean=0.40,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.92, 0.85),
        indep_band_uv=0.75,
        cm_band_uv=1.10,
        colored_uv=22.0,
        colored_beta=2.35,
        drift_uv=28.0,
        line_freq=50.0,
        line_harm_uv=1.2,
        nonstat_mod=0.30,
        spike_amp_range=(55.0, 130.0),
        spike_sigma_ms_range=(2.8, 4.8),
        bg_deflect_prob=0.40,
        coexist_widespread_prob=0.06,
        coexist_shift_prob=0.06,
        artifact_weights=(0.16, 0.38, 0.16, 0.14, 0.10, 0.06),
    ),
    RegimeSpec(
        name="std_04_widespread_pickup",
        group="standard",
        family="spatial_widespread_regimes",
        seed=20260714,
        n_target=640,
        amp_range=(9.5, 24.0),
        freq_range=(105.0, 435.0),
        sigma_ms_range=(9.0, 21.5),
        chirp_hz_range=(12.0, 38.0),
        rho1_mean=0.44,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 1.12, 1.20),
        indep_band_uv=0.75,
        cm_band_uv=1.70,
        colored_uv=22.0,
        colored_beta=2.25,
        drift_uv=30.0,
        line_freq=60.0,
        line_harm_uv=1.8,
        nonstat_mod=0.35,
        spike_amp_range=(48.0, 118.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.45,
        coexist_widespread_prob=0.15,
        coexist_shift_prob=0.05,
        artifact_weights=(0.45, 0.14, 0.10, 0.12, 0.09, 0.10),
    ),
    RegimeSpec(
        name="std_05_ringing_transients",
        group="standard",
        family="ringing_and_timing_regimes",
        seed=20260715,
        n_target=640,
        amp_range=(9.0, 24.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(8.5, 21.5),
        chirp_hz_range=(12.0, 40.0),
        rho1_mean=0.38,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.90, 0.82),
        indep_band_uv=0.75,
        cm_band_uv=1.15,
        colored_uv=18.0,
        colored_beta=2.30,
        drift_uv=24.0,
        line_freq=50.0,
        line_harm_uv=1.3,
        nonstat_mod=0.35,
        spike_amp_range=(48.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.35,
        coexist_widespread_prob=0.08,
        coexist_shift_prob=0.14,
        artifact_weights=(0.14, 0.14, 0.26, 0.30, 0.10, 0.06),
    ),
    RegimeSpec(
        name="std_06_line_and_broadband",
        group="standard",
        family="line_harmonic_and_noise_regimes",
        seed=20260716,
        n_target=960,
        amp_range=(9.5, 24.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.5),
        chirp_hz_range=(10.0, 38.0),
        rho1_mean=0.42,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.93, 0.88),
        indep_band_uv=0.80,
        cm_band_uv=1.25,
        colored_uv=22.0,
        colored_beta=2.35,
        drift_uv=40.0,
        line_freq=50.0,
        line_harm_uv=2.8,
        nonstat_mod=0.40,
        spike_amp_range=(50.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.40,
        coexist_widespread_prob=0.08,
        coexist_shift_prob=0.06,
        artifact_weights=(0.16, 0.14, 0.12, 0.12, 0.24, 0.22),
    ),
    # --- 6 STRESS REGIMES ---
    RegimeSpec(
        name="str_01_low_snr_nonstationary",
        group="stress",
        family="low_snr_and_weak_dipole_regimes",
        seed=20260721,
        n_target=640,
        amp_range=(7.0, 15.5),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.0),
        chirp_hz_range=(12.0, 42.0),
        rho1_mean=0.36,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.92, 0.86),
        indep_band_uv=1.05,
        cm_band_uv=1.55,
        colored_uv=24.0,
        colored_beta=2.25,
        drift_uv=32.0,
        line_freq=60.0,
        line_harm_uv=1.8,
        nonstat_mod=0.55,
        spike_amp_range=(42.0, 108.0),
        spike_sigma_ms_range=(2.8, 5.2),
        bg_deflect_prob=0.45,
        coexist_widespread_prob=0.10,
        coexist_shift_prob=0.10,
        artifact_weights=(0.22, 0.20, 0.14, 0.18, 0.18, 0.08),
    ),
    RegimeSpec(
        name="str_02_coexisting_widespread",
        group="stress",
        family="spatial_widespread_regimes",
        seed=20260722,
        n_target=640,
        amp_range=(8.5, 22.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.5),
        chirp_hz_range=(12.0, 42.0),
        rho1_mean=0.42,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.82, 0.68),
        indep_band_uv=0.85,
        cm_band_uv=2.20,
        colored_uv=26.0,
        colored_beta=2.25,
        drift_uv=35.0,
        line_freq=50.0,
        line_harm_uv=2.0,
        nonstat_mod=0.40,
        spike_amp_range=(48.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.55,
        coexist_widespread_prob=0.45,
        coexist_shift_prob=0.12,
        artifact_weights=(0.48, 0.14, 0.08, 0.12, 0.08, 0.10),
    ),
    RegimeSpec(
        name="str_03_heavy_spike_confound",
        group="stress",
        family="spike_confounded_regimes",
        seed=20260723,
        n_target=640,
        amp_range=(8.5, 22.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.0),
        chirp_hz_range=(12.0, 42.0),
        rho1_mean=0.42,
        rho1_std=0.06,
        rho2_max=0.08,
        w_common=(1.0, 1.06, 1.12),
        indep_band_uv=0.85,
        cm_band_uv=1.40,
        colored_uv=26.0,
        colored_beta=2.30,
        drift_uv=36.0,
        line_freq=60.0,
        line_harm_uv=1.6,
        nonstat_mod=0.40,
        spike_amp_range=(55.0, 140.0),
        spike_sigma_ms_range=(2.4, 4.4),
        bg_deflect_prob=0.65,
        coexist_widespread_prob=0.10,
        coexist_shift_prob=0.12,
        artifact_weights=(0.14, 0.42, 0.16, 0.14, 0.08, 0.06),
    ),
    RegimeSpec(
        name="str_04_strong_line_harmonics",
        group="stress",
        family="line_harmonic_and_noise_regimes",
        seed=20260724,
        n_target=640,
        amp_range=(8.5, 22.0),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(9.0, 21.5),
        chirp_hz_range=(12.0, 42.0),
        rho1_mean=0.42,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 1.10, 1.18),
        indep_band_uv=0.85,
        cm_band_uv=1.50,
        colored_uv=24.0,
        colored_beta=2.30,
        drift_uv=48.0,
        line_freq=60.0,
        line_harm_uv=4.5,
        nonstat_mod=0.45,
        spike_amp_range=(48.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.45,
        coexist_widespread_prob=0.12,
        coexist_shift_prob=0.08,
        artifact_weights=(0.18, 0.14, 0.10, 0.14, 0.14, 0.30),
    ),
    RegimeSpec(
        name="str_05_extreme_chirp_timing",
        group="stress",
        family="ringing_and_timing_regimes",
        seed=20260725,
        n_target=640,
        amp_range=(8.5, 23.0),
        freq_range=(105.0, 445.0),
        sigma_ms_range=(8.2, 22.0),
        chirp_hz_range=(24.0, 58.0),
        rho1_mean=0.38,
        rho1_std=0.06,
        rho2_max=0.08,
        w_common=(1.0, 0.86, 0.74),
        indep_band_uv=0.85,
        cm_band_uv=1.45,
        colored_uv=22.0,
        colored_beta=2.25,
        drift_uv=32.0,
        line_freq=50.0,
        line_harm_uv=1.8,
        nonstat_mod=0.45,
        spike_amp_range=(48.0, 120.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.45,
        coexist_widespread_prob=0.15,
        coexist_shift_prob=0.40,
        artifact_weights=(0.18, 0.16, 0.22, 0.28, 0.10, 0.06),
        a3_weak_dipole_prob=0.20,
    ),
    RegimeSpec(
        name="str_06_weak_dipole_large_batch",
        group="stress",
        family="low_snr_and_weak_dipole_regimes",
        seed=20260726,
        n_target=1280,
        amp_range=(8.0, 20.5),
        freq_range=(105.0, 440.0),
        sigma_ms_range=(8.5, 22.0),
        chirp_hz_range=(14.0, 46.0),
        rho1_mean=0.28,
        rho1_std=0.05,
        rho2_max=0.08,
        w_common=(1.0, 0.94, 0.88),
        indep_band_uv=0.95,
        cm_band_uv=1.60,
        colored_uv=24.0,
        colored_beta=2.30,
        drift_uv=35.0,
        line_freq=50.0,
        line_harm_uv=2.0,
        nonstat_mod=0.50,
        spike_amp_range=(45.0, 118.0),
        spike_sigma_ms_range=(2.8, 5.0),
        bg_deflect_prob=0.50,
        coexist_widespread_prob=0.18,
        coexist_shift_prob=0.14,
        artifact_weights=(0.24, 0.18, 0.16, 0.20, 0.14, 0.08),
        a3_weak_dipole_prob=0.15,
        a4_dipole_prob=0.30,
    ),
]


_BROADBAND_SOS = butter(4, [60.0, 650.0], btype="bandpass", fs=FS, output="sos")


def _colored_noise(rng: np.random.Generator, n: int, ch: int, length: int, beta: float) -> np.ndarray:
    z = rng.normal(size=(n, ch, length))
    freqs = np.fft.rfftfreq(length, d=1.0 / FS)
    scale = np.zeros_like(freqs)
    mask = freqs > 0.0
    scale[mask] = 1.0 / (np.maximum(freqs[mask], 2.0) ** (beta / 2.0))
    Z = np.fft.rfft(z, axis=-1) * scale[None, None, :]
    x = np.fft.irfft(Z, n=length, axis=-1)
    std = np.std(x, axis=-1, keepdims=True)
    return x / np.maximum(std, 1e-8)


def _make_background(rng: np.random.Generator, n: int, spec: RegimeSpec) -> np.ndarray:
    t = np.arange(N_RAW, dtype=np.float64) / FS
    w = np.asarray(spec.w_common, dtype=np.float64)  # (3,)

    # 1) Colored neural background (spatially shared + per-channel independent)
    col_shared = _colored_noise(rng, n, 1, N_RAW, spec.colored_beta) * w[None, :, None]
    col_indep = _colored_noise(rng, n, 3, N_RAW, spec.colored_beta)
    col_mix = rng.uniform(0.55, 0.80, size=(n, 1, 1))
    bg = spec.colored_uv * (col_mix * col_shared + np.sqrt(1.0 - col_mix**2) * col_indep)

    # 2) Slow drift (0.5 - 3.5 Hz)
    f_drift = rng.uniform(0.5, 3.5, size=(n, 3, 1))
    p_drift = rng.uniform(0.0, 2.0 * np.pi, size=(n, 3, 1))
    a_drift = rng.uniform(0.4, 1.2, size=(n, 3, 1)) * spec.drift_uv
    bg += a_drift * np.sin(2.0 * np.pi * f_drift * t[None, None, :] + p_drift)

    # 3) Nonstationary broadband noise (calibrated so ~80-500 Hz fraction ~ sqrt(0.42))
    # White noise std s_w has [80, 500] Hz RMS = s_w * sqrt(420/1000) = 0.648 * s_w
    band_factor = 1.0 / np.sqrt(0.42)
    f_mod = rng.uniform(1.5, 5.5, size=(n, 1, 1))
    p_mod = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1, 1))
    env = 1.0 + spec.nonstat_mod * np.sin(2.0 * np.pi * f_mod * t[None, None, :] + p_mod)
    env = np.maximum(env, 0.45)

    wn_indep = rng.normal(size=(n, 3, N_RAW)) * (spec.indep_band_uv * band_factor) * env
    wn_cm = rng.normal(size=(n, 1, N_RAW)) * (spec.cm_band_uv * band_factor) * env
    # Small per-record spatial jitter on common-mode weights
    w_jit = w[None, :, None] * rng.uniform(0.94, 1.06, size=(n, 3, 1))
    w_jit[:, 0, :] = 1.0
    bg += wn_indep + wn_cm * w_jit

    # 4) Stationary line noise + harmonics (50 or 60 Hz, k=1..6)
    line_sig = np.zeros((n, 3, N_RAW), dtype=np.float64)
    w_line = w[None, :, None] * rng.uniform(0.95, 1.05, size=(n, 3, 1))
    w_line[:, 0, :] = 1.0
    for k in range(1, 7):
        fk = spec.line_freq * k
        if fk >= 480.0:
            continue
        decay = 1.0 if k == 1 else (0.75 ** (k - 2))
        ak = rng.uniform(0.45, 1.35, size=(n, 1, 1)) * spec.line_harm_uv * decay
        if k == 1:
            ak *= 2.5
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1, 1))
        ph_jit = rng.normal(0.0, 0.04, size=(n, 3, 1))
        line_sig += ak * w_line * np.cos(2.0 * np.pi * fk * t[None, None, :] + ph + ph_jit)
    bg += line_sig
    return bg


def _sample_dipole(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    rho1 = float(np.clip(rng.normal(spec.rho1_mean, spec.rho1_std), 0.14, 0.72))
    r2_lim = min(spec.rho2_max, 0.35 * rho1)
    rho2 = float(rng.uniform(-r2_lim, r2_lim))
    return np.array([1.0, -rho1, rho2], dtype=np.float64)


def _make_chirp_packet(
    c: int,
    sigma_s: float,
    amp: float,
    f0: float,
    alpha: float,
    phi0: float,
) -> np.ndarray:
    j = np.arange(N_RAW, dtype=np.float64)
    dt = (j - float(c)) / FS
    env = amp * np.exp(-0.5 * ((j - float(c)) / sigma_s) ** 2)
    phase = phi0 + 2.0 * np.pi * (f0 * dt + 0.5 * alpha * dt * dt)
    return env * np.cos(phase)


def _make_biphasic_spike(
    rng: np.random.Generator,
    t_peak: float,
    amp: float,
    sigma_main_ms: float,
    pol: float,
) -> np.ndarray:
    j = np.arange(N_RAW, dtype=np.float64)
    s_main = sigma_main_ms * 1e-3 * FS
    main = pol * amp * np.exp(-0.5 * ((j - t_peak) / s_main) ** 2)
    # Slower opposite component (after-going wave, occasionally pre-going)
    direction = 1.0 if rng.random() < 0.85 else -1.0
    delay_s = direction * rng.uniform(14.0, 30.0) * 1e-3 * FS
    s_slow = rng.uniform(14.0, 28.0) * 1e-3 * FS
    slow_ratio = rng.uniform(0.28, 0.55)
    slow = -pol * slow_ratio * amp * np.exp(-0.5 * ((j - (t_peak + delay_s)) / s_slow) ** 2)
    return main + slow


def _generate_genuine_pool(
    rng: np.random.Generator, n_pool: int, spec: RegimeSpec
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw768, packet_ch0_768, centers_768, sigmas_s, spike_labels."""
    raw = _make_background(rng, n_pool, spec)
    packets = np.zeros((n_pool, N_RAW), dtype=np.float64)
    centers = np.zeros(n_pool, dtype=np.int64)
    sigmas_s = np.zeros(n_pool, dtype=np.float64)
    spike_labels = np.zeros(n_pool, dtype=np.int64)

    w_base = np.asarray(spec.w_common, dtype=np.float64)
    j_arr = np.arange(N_RAW, dtype=np.float64)

    for i in range(n_pool):
        # Packet parameters strictly within CONTRACT.md
        c = int(rng.integers(324, 445))
        sigma_ms = float(rng.uniform(*spec.sigma_ms_range))
        sigma_s = sigma_ms * 1e-3 * FS
        amp = float(rng.uniform(*spec.amp_range))
        f0 = float(rng.uniform(*spec.freq_range))

        # Chirp frequency change across central part (+/- sigma)
        df_mag = float(rng.uniform(*spec.chirp_hz_range))
        df_sign = 1.0 if rng.random() < 0.5 else -1.0
        # Clamp sweep so instantaneous freq over +/- 2*sigma stays inside [88, 475] Hz
        max_half_span = min(f0 - 88.0, 475.0 - f0)
        df_central = float(np.clip(df_sign * df_mag, -max_half_span, max_half_span))
        alpha = df_central / (2.0 * sigma_ms * 1e-3)
        phi0 = float(rng.uniform(0.0, 2.0 * np.pi))

        u = _make_chirp_packet(c, sigma_s, amp, f0, alpha, phi0)
        g = _sample_dipole(rng, spec)
        raw[i] += g[:, None] * u[None, :]
        packets[i] = u
        centers[i] = c
        sigmas_s[i] = sigma_s

        # Associated spike (~50% of genuine packets)
        has_spike = (i % 2 == 0)
        spike_labels[i] = 1 if has_spike else 0
        if has_spike:
            delta_s = float(rng.uniform(-21.0, 21.0))  # within 10.5 ms < 12 ms
            t_spk = float(c) + delta_s
            s_amp = float(rng.uniform(*spec.spike_amp_range))
            s_sig = float(rng.uniform(*spec.spike_sigma_ms_range))
            pol = 1.0 if rng.random() < 0.5 else -1.0
            spk = _make_biphasic_spike(rng, t_spk, s_amp, s_sig, pol)
            # Similar focal spatial pattern
            g_spk = np.array(
                [
                    1.0,
                    -float(np.clip(-g[1] + rng.normal(0.0, 0.04), 0.14, 0.75)),
                    float(np.clip(g[2] + rng.normal(0.0, 0.03), -0.14, 0.14)),
                ],
                dtype=np.float64,
            )
            raw[i] += g_spk[:, None] * spk[None, :]
        else:
            # Background deflections without a spike label
            if rng.random() < spec.bg_deflect_prob:
                kind = int(rng.integers(0, 3))
                pol = 1.0 if rng.random() < 0.5 else -1.0
                if kind == 0:
                    # Widespread non-focal sharp deflection near packet center
                    t_d = float(c) + float(rng.uniform(-25.0, 25.0))
                    d_amp = float(rng.uniform(45.0, 120.0))
                    d_sig = float(rng.uniform(3.0, 7.5))
                    deflect = _make_biphasic_spike(rng, t_d, d_amp, d_sig, pol)
                    w_d = w_base * rng.uniform(0.85, 1.15, size=3)
                    w_d[0] = 1.0
                    raw[i] += w_d[:, None] * deflect[None, :]
                elif kind == 1:
                    # Off-center focal deflection far from packet center (45-110 ms away)
                    side = 1.0 if rng.random() < 0.5 else -1.0
                    t_d = float(np.clip(c + side * rng.uniform(90.0, 220.0), 40.0, 728.0))
                    d_amp = float(rng.uniform(45.0, 115.0))
                    d_sig = float(rng.uniform(3.0, 6.0))
                    deflect = _make_biphasic_spike(rng, t_d, d_amp, d_sig, pol)
                    raw[i] += g[:, None] * deflect[None, :]
                else:
                    # Slow smooth focal wave (NOT a sharp few-ms spike)
                    t_d = float(c) + float(rng.uniform(-35.0, 35.0))
                    d_amp = float(rng.uniform(35.0, 80.0))
                    d_sig = float(rng.uniform(25.0, 45.0)) * 1e-3 * FS
                    raw[i] += g[:, None] * (pol * d_amp * np.exp(-0.5 * ((j_arr - t_d) / d_sig) ** 2))[None, :]

        # Coexisting spatially widespread burst (overlapping or adjacent)
        if rng.random() < spec.coexist_widespread_prob:
            cw_c = int(np.clip(c + rng.integers(-90, 91), 220, 548))
            cw_sig = float(rng.uniform(10.0, 24.0)) * 1e-3 * FS
            cw_amp = float(rng.uniform(8.0, 20.0))
            cw_f0 = float(rng.uniform(105.0, 440.0))
            cw_phi = float(rng.uniform(0.0, 2.0 * np.pi))
            cw_sig_vec = _make_chirp_packet(cw_c, cw_sig, cw_amp, cw_f0, 0.0, cw_phi)
            w_cw = w_base * rng.uniform(0.92, 1.08, size=3)
            w_cw[0] = 1.0
            raw[i] += w_cw[:, None] * cw_sig_vec[None, :]

        # Coexisting off-center trigger-pulling transient/burst to shift packet center
        if rng.random() < spec.coexist_shift_prob:
            side = 1 if (c < 384) else -1
            sh_c = int(np.clip(c + side * rng.integers(24, 58), 290, 478))
            sh_sig = float(rng.uniform(12.0, 22.0)) * 1e-3 * FS
            sh_amp = float(rng.uniform(8.0, 15.0))
            sh_f0 = float(rng.uniform(110.0, 430.0))
            sh_phi = float(rng.uniform(0.0, 2.0 * np.pi))
            sh_burst = _make_chirp_packet(sh_c, sh_sig, sh_amp, sh_f0, 0.0, sh_phi)
            w_sh = w_base * rng.uniform(0.92, 1.08, size=3)
            w_sh[0] = 1.0
            raw[i] += w_sh[:, None] * sh_burst[None, :]

    return raw, packets, centers, sigmas_s, spike_labels


def _generate_artifact_pool(
    rng: np.random.Generator, n_pool: int, spec: RegimeSpec
) -> np.ndarray:
    raw = _make_background(rng, n_pool, spec)
    w_base = np.asarray(spec.w_common, dtype=np.float64)
    j_arr = np.arange(N_RAW, dtype=np.float64)

    weights = np.asarray(spec.artifact_weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    kinds = rng.choice(6, size=n_pool, p=weights)

    for i in range(n_pool):
        kind = int(kinds[i])
        c = int(rng.integers(320, 449))

        if kind == 0:
            # A1: Spatially widespread oscillatory burst (positive polarity across contacts)
            sigma_s = float(rng.uniform(*spec.sigma_ms_range)) * 1e-3 * FS
            amp = float(rng.uniform(max(spec.amp_range[0], 9.0), spec.amp_range[1] + 4.0))
            f0 = float(rng.uniform(105.0, 445.0))
            df_mag = float(rng.uniform(5.0, 45.0))
            df_sign = 1.0 if rng.random() < 0.5 else -1.0
            max_span = min(f0 - 88.0, 475.0 - f0)
            alpha = float(np.clip(df_sign * df_mag, -max_span, max_span)) / (2.0 * sigma_s / FS)
            phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
            u = _make_chirp_packet(c, sigma_s, amp, f0, alpha, phi0)
            w_a1 = np.array(
                [
                    1.0,
                    float(np.clip(w_base[1] * rng.uniform(0.70, 1.20), 0.45, 1.35)),
                    float(np.clip(w_base[2] * rng.uniform(0.65, 1.25), 0.35, 1.40)),
                ],
                dtype=np.float64,
            )
            raw[i] += w_a1[:, None] * u[None, :]
            # Optionally also add a spike (both groups can contain spikes)
            if rng.random() < 0.35:
                pol = 1.0 if rng.random() < 0.5 else -1.0
                spk = _make_biphasic_spike(
                    rng,
                    float(c) + float(rng.uniform(-20.0, 20.0)),
                    float(rng.uniform(45.0, 115.0)),
                    float(rng.uniform(2.8, 5.5)),
                    pol,
                )
                g_sp = _sample_dipole(rng, spec) if rng.random() < 0.4 else w_a1
                raw[i] += g_sp[:, None] * spk[None, :]

        elif kind == 1:
            # A2a: Sharp focal epileptic spike causing 80-500 Hz filter ringing (no oscillation)
            pol = 1.0 if rng.random() < 0.5 else -1.0
            s_amp = float(rng.uniform(105.0, 220.0))
            s_sig = float(rng.uniform(0.75, 1.65))  # sharp enough to trigger 80-500 Hz ringing
            spk = _make_biphasic_spike(rng, float(c), s_amp, s_sig, pol)
            g = _sample_dipole(rng, spec)
            raw[i] += g[:, None] * spk[None, :]

        elif kind == 2:
            # A2b: Contact pop / abrupt step-recovery transient on contact 0
            pol = 1.0 if rng.random() < 0.5 else -1.0
            amp = float(rng.uniform(65.0, 185.0))
            tau_r = float(rng.uniform(0.25, 1.0)) * 1e-3 * FS
            tau_d = float(rng.uniform(8.0, 32.0)) * 1e-3 * FS
            dt = np.maximum(j_arr - float(c), 0.0)
            mask = j_arr >= float(c)
            pop = np.zeros(N_RAW, dtype=np.float64)
            pop[mask] = pol * amp * (1.0 - np.exp(-dt[mask] / tau_r)) * np.exp(-dt[mask] / tau_d)
            w_pop = np.array([1.0, float(rng.uniform(-0.06, 0.08)), float(rng.uniform(-0.05, 0.05))], dtype=np.float64)
            raw[i] += w_pop[:, None] * pop[None, :]

        elif kind == 3:
            # A3: Decaying oscillatory interference / contact ringing (abrupt onset + exponential decay)
            amp = float(rng.uniform(14.0, 34.0))
            f0 = float(rng.uniform(105.0, 440.0))
            phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
            tau_r = float(rng.uniform(0.3, 1.2)) * 1e-3 * FS
            tau_d = float(rng.uniform(11.0, 30.0)) * 1e-3 * FS
            t0 = float(c - int(rng.integers(5, 25)))
            dt = np.maximum(j_arr - t0, 0.0)
            mask = j_arr >= t0
            ring = np.zeros(N_RAW, dtype=np.float64)
            ring[mask] = (
                amp
                * (1.0 - np.exp(-dt[mask] / tau_r))
                * np.exp(-dt[mask] / tau_d)
                * np.cos(2.0 * np.pi * f0 * (dt[mask] / FS) + phi0)
            )
            if rng.random() < spec.a3_weak_dipole_prob:
                # Weak negative crosstalk (still asymmetric abrupt-onset exponential decay!)
                w_r = np.array([1.0, -float(rng.uniform(0.12, 0.24)), float(rng.uniform(-0.05, 0.05))], dtype=np.float64)
            elif rng.random() < 0.65:
                # Single-contact electrode ringing
                w_r = np.array([1.0, float(rng.uniform(-0.04, 0.06)), float(rng.uniform(-0.04, 0.04))], dtype=np.float64)
            else:
                # Mild positive crosstalk
                w_r = np.array([1.0, float(rng.uniform(0.15, 0.45)), float(rng.uniform(0.05, 0.25))], dtype=np.float64)
            raw[i] += w_r[:, None] * ring[None, :]

        elif kind == 4:
            # A4: Nonstationary localized broadband noise burst (flat spectrum in 60-650 Hz)
            sigma_s = float(rng.uniform(10.0, 26.0)) * 1e-3 * FS
            rms_amp = float(rng.uniform(9.5, 20.0))
            wn = sosfiltfilt(_BROADBAND_SOS, rng.normal(size=N_RAW))
            wn = wn / max(float(np.std(wn)), 1e-8)
            burst = rms_amp * np.exp(-0.5 * ((j_arr - float(c)) / sigma_s) ** 2) * wn
            r = rng.random()
            if r < spec.a4_dipole_prob:
                w_b = _sample_dipole(rng, spec)
            elif r < spec.a4_dipole_prob + 0.35:
                w_b = np.array([1.0, float(rng.uniform(-0.05, 0.06)), float(rng.uniform(-0.05, 0.05))], dtype=np.float64)
            else:
                w_b = w_base * rng.uniform(0.85, 1.15, size=3)
                w_b[0] = 1.0
            raw[i] += w_b[:, None] * burst[None, :]

        else:
            # A5: Amplitude-modulated line-harmonic pickup burst
            sigma_s = float(rng.uniform(14.0, 36.0)) * 1e-3 * FS
            env = np.exp(-0.5 * ((j_arr - float(c)) / sigma_s) ** 2)
            harm_idxs = rng.choice([2, 3, 4, 5, 6], size=int(rng.integers(2, 5)), replace=False)
            sig = np.zeros(N_RAW, dtype=np.float64)
            t = j_arr / FS
            for hk in harm_idxs:
                fk = spec.line_freq * float(hk)
                if fk < 470.0:
                    sig += float(rng.uniform(5.0, 12.0)) * np.cos(2.0 * np.pi * fk * t + float(rng.uniform(0, 2 * np.pi)))
            w_l = w_base * rng.uniform(0.82, 1.18, size=3)
            w_l[0] = 1.0
            raw[i] += w_l[:, None] * (env * sig)[None, :]

    return raw


def generate_regime(spec: RegimeSpec) -> Dict[str, np.ndarray]:
    """Generate one complete regime batch via frontend.acquire with exact ground truth."""
    rng = np.random.default_rng(spec.seed)
    n_half = spec.n_target // 2

    # Oversample pools so we get exact target retained counts obeying CONTRACT.md
    gen_raw_list: List[np.ndarray] = []
    gen_pkt_list: List[np.ndarray] = []
    gen_c_list: List[int] = []
    gen_sig_list: List[float] = []
    gen_spk_list: List[int] = []

    needed_g = n_half
    while len(gen_raw_list) < needed_g:
        chunk = max(256, int((needed_g - len(gen_raw_list)) * 1.45))
        raw_p, pkt_p, c_p, sig_p, spk_p = _generate_genuine_pool(rng, chunk, spec)
        _, _, idx, off = frontend.acquire(raw_p)
        for k in range(len(idx)):
            ii = int(idx[k])
            oo = int(off[k])
            c_clip = int(c_p[ii]) - oo
            if abs(c_clip - 256) > 125:
                continue
            L = int(np.rint(c_clip - 2.0 * sig_p[ii]))
            R = int(np.rint(c_clip + 2.0 * sig_p[ii]))
            if not (0 <= L < R <= N_CLIP and 20 <= (R - L) <= 300):
                continue
            gen_raw_list.append(raw_p[ii])
            gen_pkt_list.append(pkt_p[ii])
            gen_c_list.append(int(c_p[ii]))
            gen_sig_list.append(float(sig_p[ii]))
            gen_spk_list.append(int(spk_p[ii]))
            if len(gen_raw_list) >= needed_g:
                break

    art_raw_list: List[np.ndarray] = []
    needed_a = spec.n_target - n_half
    while len(art_raw_list) < needed_a:
        chunk = max(256, int((needed_a - len(art_raw_list)) * 1.65))
        raw_a = _generate_artifact_pool(rng, chunk, spec)
        _, _, idx, _ = frontend.acquire(raw_a)
        for k in range(len(idx)):
            art_raw_list.append(raw_a[int(idx[k])])
            if len(art_raw_list) >= needed_a:
                break

    # Combine & shuffle deterministically in acquisition order
    raw768 = np.stack(gen_raw_list + art_raw_list, axis=0)
    is_gen_all = np.concatenate([np.ones(needed_g, dtype=np.int64), np.zeros(needed_a, dtype=np.int64)])
    pkt768_all = np.concatenate(
        [np.stack(gen_pkt_list, axis=0), np.zeros((needed_a, N_RAW), dtype=np.float64)], axis=0
    )
    c768_all = np.concatenate([np.asarray(gen_c_list, dtype=np.int64), np.zeros(needed_a, dtype=np.int64)])
    sig_all = np.concatenate([np.asarray(gen_sig_list, dtype=np.float64), np.zeros(needed_a, dtype=np.float64)])
    spk_all = np.concatenate([np.asarray(gen_spk_list, dtype=np.int64), np.zeros(needed_a, dtype=np.int64)])

    perm = rng.permutation(len(raw768))
    raw768 = raw768[perm]
    is_gen_all = is_gen_all[perm]
    pkt768_all = pkt768_all[perm]
    c768_all = c768_all[perm]
    sig_all = sig_all[perm]
    spk_all = spk_all[perm]

    # Run the exact fixed frontend.acquire on the assembled batch
    raw_clip, band_clip, idx, off = frontend.acquire(raw768)
    assert len(idx) == len(raw768), f"Expected all pre-verified rows retained in {spec.name}"
    assert np.array_equal(idx, np.arange(len(raw768))), "Acquisition order mismatch"

    n = len(idx)
    is_gen = is_gen_all[idx].astype(bool)
    spk = spk_all[idx].astype(np.float64)
    u = np.zeros((n, N_CLIP), dtype=np.float64)
    L_arr = np.zeros(n, dtype=np.int64)
    R_arr = np.zeros(n, dtype=np.int64)

    for i in range(n):
        if is_gen[i]:
            oo = int(off[i])
            u[i] = pkt768_all[i, oo : oo + N_CLIP]
            c_clip = int(c768_all[i]) - oo
            L_arr[i] = int(np.rint(c_clip - 2.0 * sig_all[i]))
            R_arr[i] = int(np.rint(c_clip + 2.0 * sig_all[i]))
            assert abs(c_clip - 256) <= 125
            assert 0 <= L_arr[i] < R_arr[i] <= N_CLIP
            assert 20 <= (R_arr[i] - L_arr[i]) <= 300
            assert np.linalg.norm(u[i]) > 0.0

    return {
        "raw": np.ascontiguousarray(raw_clip, dtype=np.float64),
        "band": np.ascontiguousarray(band_clip, dtype=np.float64),
        "is_genuine": is_gen,
        "spike": spk,
        "L": L_arr,
        "R": R_arr,
        "u": u,
    }


def generate_edge_cases(seed: int = 20260799) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 4 adversarial valid boundary/edge-case clips (N=4) for stability testing."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_CLIP, dtype=np.float64)
    raw = np.zeros((4, 3, N_CLIP), dtype=np.float64)
    # Row 0: ultra-weak HFO + tiny noise
    u0 = 1.5 * np.exp(-0.5 * ((t - 256.0) / 24.0) ** 2) * np.cos(2.0 * np.pi * 210.0 * (t - 256.0) / FS)
    raw[0, 0] = u0 + rng.normal(0.0, 0.2, size=N_CLIP)
    raw[0, 1] = -0.4 * u0 + rng.normal(0.0, 0.2, size=N_CLIP)
    raw[0, 2] = rng.normal(0.0, 0.2, size=N_CLIP)
    # Row 1: huge 220 uV spike transient
    raw[1, 0] = 220.0 * np.exp(-0.5 * ((t - 256.0) / 3.0) ** 2) + rng.normal(0.0, 1.0, size=N_CLIP)
    raw[1, 1] = -90.0 * np.exp(-0.5 * ((t - 256.0) / 3.0) ** 2) + rng.normal(0.0, 1.0, size=N_CLIP)
    raw[1, 2] = rng.normal(0.0, 1.0, size=N_CLIP)
    # Row 2: near-flat signal (tiny numerical noise, tests division-by-zero protection)
    raw[2] = rng.normal(0.0, 1e-9, size=(3, N_CLIP))
    # Row 3: high-amplitude off-center packet near edge (c=140)
    u3 = 25.0 * np.exp(-0.5 * ((t - 140.0) / 35.0) ** 2) * np.cos(2.0 * np.pi * 380.0 * (t - 140.0) / FS)
    raw[3, 0] = u3 + rng.normal(0.0, 1.0, size=N_CLIP)
    raw[3, 1] = -0.5 * u3 + rng.normal(0.0, 1.0, size=N_CLIP)
    raw[3, 2] = 0.05 * u3 + rng.normal(0.0, 1.0, size=N_CLIP)

    from utils_filter import construct_filter, filter_data

    sos = construct_filter(80, 500, 0.5, 50, 35, 2000)
    x = np.pad(raw, ((0, 0), (0, 0), (128, 128)), mode="reflect")
    band = filter_data(x, sos)[:, :, 128:-128]
    return np.ascontiguousarray(raw, dtype=np.float64), np.ascontiguousarray(band, dtype=np.float64)
