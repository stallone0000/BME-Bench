"""Independent hidden 12-regime synthetic PSG + switched-bank interference generator.

Strictly follows /workspace/CONTRACT.md:
- 5 channels (C4 EEG, C3 EEG, left EOG, chin EMG, nasal airflow), fs = 100 Hz, L = 3000 samples (30 s).
- Each clean channel centered by its 30 s median and divided by its population std over 3000 samples.
- Two banks per epoch: bank 0 observes 3 channels per 300-sample patch, bank 1 observes the 2 complementary
  channels; each bank observes every channel in at least 2 patches in scored data.
- Both monitors feed separate 12-tap responses into each receiving bank.
  Signed lead couplings and time-varying gain scale the combined response.
  A latent floating return couples separately to each bank and lead.
- Independent white sensor noise with std in [0.04, 0.10] on observed entries; masked entries strictly 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


FS = 100.0
EPOCH_LEN = 3000
NUM_CHANNELS = 5
NUM_PATCHES = 10
PATCH_LEN = 300
MIN_LAG = -3
MAX_LAG = 8
NUM_LAGS = MAX_LAG - MIN_LAG + 1  # 12


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: str
    family: str
    name: str
    seed: int
    stage_probs: Tuple[float, ...]  # (W, N1, N2, N3, REM, Arousal)
    apnea_prob: float
    boundary_burst_prob: float
    noise_range: Tuple[float, float]
    pickup_range: Tuple[float, float]
    fir_mode: str
    witness_mode: str
    gain_mode: str
    mask_mode: str
    witness_corr: float = 0.0
    asymmetric_banks: bool = False


REGIMES: List[RegimeSpec] = [
    # Family 1: Baseline & Multi-State Physiology
    RegimeSpec(
        regime_id="R01",
        family="F1_multistate_baseline",
        name="multistate_smooth_drift",
        seed=388928317,
        stage_probs=(0.15, 0.15, 0.25, 0.15, 0.15, 0.15),
        apnea_prob=0.25,
        boundary_burst_prob=0.40,
        noise_range=(0.042, 0.058),
        pickup_range=(0.60, 1.65),
        fir_mode="multilobe_mixed",
        witness_mode="broadband_colored",
        gain_mode="smooth_slow",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R02",
        family="F1_multistate_baseline",
        name="high_pickup_asymmetric_banks",
        seed=388928418,
        stage_probs=(0.15, 0.15, 0.25, 0.15, 0.15, 0.15),
        apnea_prob=0.30,
        boundary_burst_prob=0.50,
        noise_range=(0.045, 0.062),
        pickup_range=(1.25, 2.65),
        fir_mode="multilobe_mixed",
        witness_mode="broadband_colored",
        gain_mode="smooth_medium",
        mask_mode="balanced",
        asymmetric_banks=True,
    ),
    # Family 2: Rapid Contact & Non-Stationary Sensitivity
    RegimeSpec(
        regime_id="R03",
        family="F2_nonstationary_contact",
        name="rapid_contact_steps",
        seed=388928519,
        stage_probs=(0.15, 0.10, 0.25, 0.15, 0.20, 0.15),
        apnea_prob=0.30,
        boundary_burst_prob=0.50,
        noise_range=(0.045, 0.062),
        pickup_range=(0.75, 2.05),
        fir_mode="multilobe_mixed",
        witness_mode="broadband_colored",
        gain_mode="rapid_steps",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R04",
        family="F2_nonstationary_contact",
        name="fast_drift_08hz_surge",
        seed=388928620,
        stage_probs=(0.15, 0.15, 0.20, 0.15, 0.20, 0.15),
        apnea_prob=0.25,
        boundary_burst_prob=0.50,
        noise_range=(0.045, 0.064),
        pickup_range=(0.75, 2.10),
        fir_mode="multilobe_mixed",
        witness_mode="pulsatile_colored",
        gain_mode="fast_08hz_surge",
        mask_mode="balanced",
        asymmetric_banks=True,
    ),
    # Family 3: In-Band Spectral Overlap & Tones
    RegimeSpec(
        regime_id="R05",
        family="F3_inband_spectral_overlap",
        name="colored_inband_neural_overlap",
        seed=388928721,
        stage_probs=(0.15, 0.10, 0.35, 0.25, 0.10, 0.05),
        apnea_prob=0.20,
        boundary_burst_prob=0.55,
        noise_range=(0.045, 0.062),
        pickup_range=(0.70, 2.00),
        fir_mode="multilobe_mixed",
        witness_mode="inband_neural_heavy",
        gain_mode="smooth_and_step",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R06",
        family="F3_inband_spectral_overlap",
        name="inband_chin_and_tones",
        seed=388928822,
        stage_probs=(0.25, 0.10, 0.15, 0.05, 0.25, 0.20),
        apnea_prob=0.25,
        boundary_burst_prob=0.65,
        noise_range=(0.045, 0.062),
        pickup_range=(0.75, 2.05),
        fir_mode="multilobe_mixed",
        witness_mode="inband_chin_tones",
        gain_mode="smooth_and_step",
        mask_mode="balanced",
    ),
    # Family 4: Non-Causal & Multi-Lobe Transfer Paths
    RegimeSpec(
        regime_id="R07",
        family="F4_noncausal_multilobe_fir",
        name="negative_lag_multilobe_fir",
        seed=388928923,
        stage_probs=(0.15, 0.15, 0.25, 0.15, 0.15, 0.15),
        apnea_prob=0.25,
        boundary_burst_prob=0.45,
        noise_range=(0.045, 0.062),
        pickup_range=(0.80, 2.20),
        fir_mode="negative_dominant",
        witness_mode="broadband_colored",
        gain_mode="smooth_medium",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R08",
        family="F4_noncausal_multilobe_fir",
        name="ringing_fir_pulsatile_transients",
        seed=388929024,
        stage_probs=(0.15, 0.10, 0.25, 0.15, 0.20, 0.15),
        apnea_prob=0.30,
        boundary_burst_prob=0.55,
        noise_range=(0.045, 0.064),
        pickup_range=(0.75, 2.05),
        fir_mode="long_ringing",
        witness_mode="pulsatile_transients",
        gain_mode="smooth_and_step",
        mask_mode="balanced",
    ),
    # Family 5: Clinical Apnea/Hypopnea & Burst Preservation
    RegimeSpec(
        regime_id="R09",
        family="F5_clinical_apnea_bursts",
        name="apnea_hypopnea_lowfreq_pickup",
        seed=388929125,
        stage_probs=(0.05, 0.10, 0.20, 0.10, 0.25, 0.30),
        apnea_prob=0.85,
        boundary_burst_prob=0.60,
        noise_range=(0.044, 0.062),
        pickup_range=(0.70, 1.95),
        fir_mode="multilobe_mixed",
        witness_mode="lowfreq_flow_overlap",
        gain_mode="smooth_and_step",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R10",
        family="F5_clinical_apnea_bursts",
        name="arousal_bursts_boundary_crossing",
        seed=388929226,
        stage_probs=(0.20, 0.05, 0.15, 0.05, 0.20, 0.35),
        apnea_prob=0.55,
        boundary_burst_prob=0.90,
        noise_range=(0.045, 0.064),
        pickup_range=(0.75, 2.05),
        fir_mode="multilobe_mixed",
        witness_mode="pulsatile_transients",
        gain_mode="rapid_steps",
        mask_mode="balanced",
    ),
    # Family 6: Noise Ceiling & Switching/Correlation Stress
    RegimeSpec(
        regime_id="R11",
        family="F6_noise_switching_stress",
        name="high_sensor_noise_ceiling",
        seed=388929327,
        stage_probs=(0.15, 0.15, 0.25, 0.15, 0.15, 0.15),
        apnea_prob=0.35,
        boundary_burst_prob=0.45,
        noise_range=(0.072, 0.098),
        pickup_range=(0.70, 1.90),
        fir_mode="multilobe_mixed",
        witness_mode="broadband_colored",
        gain_mode="smooth_and_step",
        mask_mode="balanced",
    ),
    RegimeSpec(
        regime_id="R12",
        family="F6_noise_switching_stress",
        name="skewed_switching_correlated_witness",
        seed=388929428,
        stage_probs=(0.15, 0.10, 0.20, 0.15, 0.20, 0.20),
        apnea_prob=0.45,
        boundary_burst_prob=0.60,
        noise_range=(0.048, 0.068),
        pickup_range=(0.80, 2.25),
        fir_mode="negative_dominant",
        witness_mode="inband_chin_tones",
        gain_mode="fast_08hz_surge",
        mask_mode="skewed_min_support",
        witness_corr=0.60,
        asymmetric_banks=True,
    ),
]


def _band_noise_fft(
    rng: np.random.Generator,
    n: int,
    f_lo: float,
    f_hi: float,
    slope: float = 0.0,
    order: float = 4.0,
) -> np.ndarray:
    """Generate smooth band-shaped Gaussian signal via rFFT with smooth cosine/Butterworth roll-off."""
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    spec = rng.standard_normal(freqs.shape[0]) + 1j * rng.standard_normal(freqs.shape[0])
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] = spec[-1].real

    f_safe = np.maximum(freqs, 1e-4)
    # Smooth high-pass and low-pass magnitude response (Butterworth-like)
    hp = 1.0 / np.sqrt(1.0 + (f_lo / f_safe) ** (2.0 * order)) if f_lo > 0 else np.ones_like(freqs)
    lp = 1.0 / np.sqrt(1.0 + (f_safe / f_hi) ** (2.0 * order)) if f_hi < FS / 2 else np.ones_like(freqs)
    shape = hp * lp * (f_safe ** slope)
    shape[0] = 0.0
    # Ensure clean roll-off near 39.5 Hz so DCT-240 truncation stays realistic
    if f_hi <= 38.5:
        cutoff_guard = 1.0 / np.sqrt(1.0 + (f_safe / 38.8) ** 24.0)
        shape = shape * cutoff_guard
    sig = np.fft.irfft(spec * shape, n=n)
    std = np.std(sig)
    return sig / std if std > 1e-12 else sig


def _add_gaussian_burst(
    t: np.ndarray,
    center: float,
    sigma_s: float,
    freq_hz: float,
    phase: float,
    amp: float,
    chirp: float = 0.0,
) -> np.ndarray:
    dt = t - center
    env = np.exp(-0.5 * (dt / sigma_s) ** 2)
    return amp * env * np.cos(2.0 * np.pi * (freq_hz * dt + 0.5 * chirp * dt * dt) + phase)


def _normalize_clean_channel(x: np.ndarray) -> np.ndarray:
    """Center by 30 s median and divide by population std over 3000 samples."""
    x = x - np.median(x)
    std = np.std(x)  # ddof=0 population std
    if std < 1e-8:
        raise RuntimeError("Degenerate clean channel variance")
    return x / std


def _generate_clean_epoch(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    """Generate clean 5-channel 30s PSG epoch (5, 3000) float64."""
    t = np.arange(EPOCH_LEN, dtype=np.float64) / FS
    stage = int(rng.choice(6, p=spec.stage_probs))
    # 0=W, 1=N1, 2=N2, 3=N3, 4=REM, 5=Arousal/Transition

    # --- Cortical EEG (Ch 0: C4, Ch 1: C3) ---
    # Shared + private background across 0.5-30 Hz
    if stage == 0:  # Wake
        delta_s, theta_s, alpha_s, beta_s = 0.35, 0.45, 1.30, 0.65
    elif stage == 1:  # N1
        delta_s, theta_s, alpha_s, beta_s = 0.60, 1.15, 0.55, 0.35
    elif stage == 2:  # N2
        delta_s, theta_s, alpha_s, beta_s = 0.85, 0.90, 0.35, 0.35
    elif stage == 3:  # N3
        delta_s, theta_s, alpha_s, beta_s = 1.90, 0.55, 0.20, 0.20
    elif stage == 4:  # REM
        delta_s, theta_s, alpha_s, beta_s = 0.45, 0.95, 0.45, 0.65
    else:  # Arousal / Transition
        delta_s, theta_s, alpha_s, beta_s = 0.80, 0.80, 0.70, 0.95

    shared_delta = delta_s * _band_noise_fft(rng, EPOCH_LEN, 0.5, 3.8, slope=-0.3)
    shared_theta = theta_s * _band_noise_fft(rng, EPOCH_LEN, 4.0, 8.0, slope=-0.2)
    shared_alpha = alpha_s * _band_noise_fft(rng, EPOCH_LEN, 8.2, 12.2, slope=0.0)
    shared_beta = beta_s * _band_noise_fft(rng, EPOCH_LEN, 13.0, 29.0, slope=-0.25)

    # Smooth amplitude modulation of alpha / arousal across epoch
    alpha_mod = 0.6 + 0.4 * np.sin(2.0 * np.pi * rng.uniform(0.05, 0.22) * t + rng.uniform(0, 2 * np.pi))
    shared_eeg = shared_delta + shared_theta + alpha_mod * shared_alpha + shared_beta

    priv0 = 0.55 * _band_noise_fft(rng, EPOCH_LEN, 0.6, 28.0, slope=-0.4)
    priv1 = 0.55 * _band_noise_fft(rng, EPOCH_LEN, 0.6, 28.0, slope=-0.4)

    eeg0 = 0.82 * shared_eeg + priv0
    eeg1 = 0.82 * shared_eeg + priv1

    # Helper to choose burst centers (often near patch boundaries 3, 6, ..., 27 s)
    def pick_center() -> float:
        if rng.random() < spec.boundary_burst_prob:
            edge = float(rng.integers(1, NUM_PATCHES)) * 3.0
            return float(np.clip(edge + rng.uniform(-0.45, 0.45), 1.0, 29.0))
        return float(rng.uniform(1.2, 28.8))

    # Sleep spindles (11.5 - 15.5 Hz) in N2, N1, N3, Arousal
    n_spindles = int(rng.integers(2, 6)) if stage in (2, 5) else int(rng.integers(0, 2))
    for _ in range(n_spindles):
        c = pick_center()
        f_sp = rng.uniform(11.5, 15.5)
        sig_s = rng.uniform(0.22, 0.55)
        amp = rng.uniform(0.9, 1.8)
        ph = rng.uniform(0, 2 * np.pi)
        sp = _add_gaussian_burst(t, c, sig_s, f_sp, ph, amp, chirp=rng.uniform(-0.4, 0.4))
        w0 = rng.uniform(0.6, 1.1)
        w1 = rng.uniform(0.6, 1.1)
        eeg0 += w0 * sp
        eeg1 += w1 * sp

    # K-complexes (sharp biphasic 0.7-1.6 Hz) in N2 / N3 / Arousal
    if stage in (2, 3, 5) and rng.random() < 0.75:
        for _ in range(int(rng.integers(1, 3))):
            c = pick_center()
            dt = t - c
            kc = rng.uniform(1.6, 2.8) * (-dt / 0.22) * np.exp(-0.5 * (dt / 0.22) ** 2)
            sign = rng.choice([-1.0, 1.0])
            eeg0 += sign * kc
            eeg1 += sign * rng.uniform(0.8, 1.1) * kc

    # Arousal fast cortical burst (12-28 Hz) crossing patch boundaries
    arousal_center = None
    if stage == 5 or (stage in (0, 2, 4) and rng.random() < 0.25):
        arousal_center = pick_center()
        ar_env = np.exp(-0.5 * ((t - arousal_center) / rng.uniform(0.9, 2.2)) ** 2)
        ar_sig = rng.uniform(1.0, 1.9) * ar_env * _band_noise_fft(rng, EPOCH_LEN, 10.0, 27.5, slope=-0.2)
        eeg0 += ar_sig
        eeg1 += rng.uniform(0.75, 1.15) * ar_sig

    # Keep scalp EEG realistically contained in 0.5-30 Hz (avoid artificial Butterworth tail >30 Hz)
    freqs = np.fft.rfftfreq(EPOCH_LEN, d=1.0 / FS)
    f_safe = np.maximum(freqs, 1e-4)
    eeg_lp = 1.0 / np.sqrt(1.0 + (f_safe / 29.0) ** 20.0)
    eeg0 = np.fft.irfft(np.fft.rfft(eeg0) * eeg_lp, n=EPOCH_LEN)
    eeg1 = np.fft.irfft(np.fft.rfft(eeg1) * eeg_lp, n=EPOCH_LEN)

    # --- Left EOG (Ch 2): Ocular excursions (<4 Hz) + cortical pickup ---
    eog_ocular = 0.35 * _band_noise_fft(rng, EPOCH_LEN, 0.15, 3.2, slope=-0.5)
    if stage == 1:  # Slow rolling eye movements (0.2-0.6 Hz)
        f_sem = rng.uniform(0.20, 0.55)
        eog_ocular += rng.uniform(1.1, 1.8) * np.sin(2.0 * np.pi * f_sem * t + rng.uniform(0, 2 * np.pi))
    elif stage in (0, 4, 5):  # Blinks / rapid eye movements (<3.8 Hz sharp deflections)
        n_rems = int(rng.integers(3, 9))
        for _ in range(n_rems):
            c = pick_center()
            width = rng.uniform(0.14, 0.42)
            amp = rng.uniform(1.3, 2.8) * rng.choice([-1.0, 1.0])
            dt = t - c
            if rng.random() < 0.5:
                # Blink-like monophasic/asymmetric pulse
                pulse = np.exp(-0.5 * (dt / width) ** 2) - 0.35 * np.exp(-0.5 * ((dt - 1.4 * width) / (1.3 * width)) ** 2)
            else:
                # Saccadic biphasic excursion
                pulse = np.tanh(dt / (0.4 * width)) * np.exp(-0.5 * (dt / (2.0 * width)) ** 2)
            eog_ocular += amp * pulse
    else:  # N2/N3 occasional slow eye drift
        eog_ocular += 0.5 * _band_noise_fft(rng, EPOCH_LEN, 0.15, 1.5, slope=-0.4)

    # Cortical pickup on EOG (mainly frontal/left slow-wave, theta, alpha & spindle activity)
    cortical_leak = rng.uniform(0.20, 0.42)
    eog_cort_lp = 1.0 / np.sqrt(1.0 + (f_safe / 16.0) ** 12.0)
    cort_for_eog = np.fft.irfft(np.fft.rfft(0.35 * eeg0 + 0.65 * eeg1) * eog_cort_lp, n=EPOCH_LEN)
    eog = eog_ocular + cortical_leak * cort_for_eog

    # --- Chin EMG (Ch 3): 16-38 Hz with changing tone and phasic bursts ---
    emg_carrier = _band_noise_fft(rng, EPOCH_LEN, 16.5, 34.5, slope=0.0, order=6.0)
    if stage == 0:
        base_tone = rng.uniform(0.65, 1.15)
    elif stage in (1, 2):
        base_tone = rng.uniform(0.35, 0.70)
    elif stage == 3:
        base_tone = rng.uniform(0.25, 0.50)
    elif stage == 4:  # REM atonia with sharp twitches
        base_tone = rng.uniform(0.12, 0.28)
    else:  # Arousal
        base_tone = rng.uniform(0.25, 0.55)

    # Slow tonic variation
    tone_env = base_tone * np.exp(0.35 * _band_noise_fft(rng, EPOCH_LEN, 0.04, 0.30))
    tone_env = np.clip(tone_env, 0.08, 2.5)

    # Phasic bursts (often crossing patch boundaries)
    n_bursts = int(rng.integers(2, 6)) if stage in (0, 4, 5) else int(rng.integers(1, 3))
    for b_idx in range(n_bursts):
        c = arousal_center if (b_idx == 0 and arousal_center is not None) else pick_center()
        width = rng.uniform(0.20, 1.10)
        amp = rng.uniform(1.0, 2.8) if stage in (4, 5) else rng.uniform(0.7, 1.9)
        tone_env += amp * np.exp(-0.5 * ((t - c) / width) ** 2)

    chin_raw = tone_env * emg_carrier
    # Keep post-modulation burst sidebands cleanly inside 16-38 Hz (avoid artificial leakage <14 Hz or >39 Hz)
    chin_hp = 1.0 / np.sqrt(1.0 + (15.8 / f_safe) ** 24.0)
    chin_lp = 1.0 / np.sqrt(1.0 + (f_safe / 36.8) ** 24.0)
    chin = np.fft.irfft(np.fft.rfft(chin_raw) * (chin_hp * chin_lp), n=EPOCH_LEN)

    # --- Nasal Airflow (Ch 4): 0.15-0.40 Hz + harmonics + small <=3 Hz fluctuations + apnea/recovery ---
    f_resp_base = rng.uniform(0.18, 0.36)
    f_drift = 0.035 * _band_noise_fft(rng, EPOCH_LEN, 0.02, 0.12)
    inst_freq = np.clip(f_resp_base + f_drift, 0.14, 0.42)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / FS + rng.uniform(0, 2 * np.pi)

    # Asymmetric inspiration/expiration (positive inspiration half-cycle distinct from negative -> polarity matters)
    h2 = rng.uniform(0.12, 0.32)
    h3 = rng.uniform(0.04, 0.14)
    ph2 = rng.uniform(-0.5, 0.5)
    ph3 = rng.uniform(-0.6, 0.6)
    flow_wave = np.sin(phase) + h2 * np.cos(2.0 * phase + ph2) + h3 * np.sin(3.0 * phase + ph3)
    # Slight inspiration flattening / asymmetry
    flow_wave = flow_wave + 0.12 * np.maximum(flow_wave, 0.0) ** 1.3 - 0.06 * np.maximum(-flow_wave, 0.0)

    # Small fluctuations up to ~3 Hz
    micro_fluct = rng.uniform(0.05, 0.14) * _band_noise_fft(rng, EPOCH_LEN, 0.5, 2.8, slope=-0.3)

    # Envelope: optional sustained apnea/hypopnea attenuation & recovery
    flow_env = 1.0 + 0.12 * _band_noise_fft(rng, EPOCH_LEN, 0.03, 0.12)
    flow_env = np.clip(flow_env, 0.72, 1.30)

    if rng.random() < spec.apnea_prob:
        # Place a sustained low-flow attenuation spanning 2-4 patches (6-13 s) plus recovery hyperpnea
        dur = rng.uniform(7.0, 12.5)
        start_s = rng.uniform(1.5, max(2.0, 24.5 - dur))
        end_s = start_s + dur
        depth = rng.uniform(0.04, 0.16)
        # Smooth logistic transitions (crossing patch edges naturally)
        rise = 1.0 / (1.0 + np.exp(-(t - start_s) / 0.35))
        fall = 1.0 / (1.0 + np.exp(-(t - end_s) / 0.35))
        dip_win = rise * (1.0 - fall)
        rec_win = np.exp(-0.5 * ((t - (end_s + 2.2)) / 2.0) ** 2)
        flow_env = flow_env * (1.0 - (1.0 - depth) * dip_win) + rng.uniform(0.35, 0.75) * rec_win

    flow = flow_env * (flow_wave + micro_fluct)

    X = np.stack([eeg0, eeg1, eog, chin, flow], axis=0)
    for c in range(NUM_CHANNELS):
        X[c] = _normalize_clean_channel(X[c])
    return X


def _generate_masks_epoch(rng: np.random.Generator, mask_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (5, 3000) binary masks M0, M1: bank 0 sees 3 ch/patch, bank 1 sees 2, each ch >= 2 patches/bank."""
    for _ in range(200):
        patch_m0 = np.zeros((NUM_CHANNELS, NUM_PATCHES), dtype=np.float64)
        if mask_mode == "skewed_min_support":
            # Force 1-2 channels to have minimal support (exactly 2 patches on bank 1 or bank 0)
            # and cluster patches to stress boundary/switching invariance
            counts0 = np.array([8, 8, 6, 5, 3], dtype=int)
            rng.shuffle(counts0)
            # Assign patches while keeping every column sum == 3
            col_rem = np.full(NUM_PATCHES, 3, dtype=int)
            ok = True
            order_ch = np.argsort(-counts0)
            for c in order_ch:
                k = counts0[c]
                avail = np.where(col_rem > 0)[0]
                if len(avail) < k:
                    ok = False
                    break
                # Prioritize columns with higher remaining capacity + random tie-break
                scores = col_rem[avail] + rng.uniform(0.0, 0.85, size=len(avail))
                chosen = avail[np.argsort(-scores)[:k]]
                patch_m0[c, chosen] = 1.0
                col_rem[chosen] -= 1
            if not ok or not np.all(col_rem == 0):
                continue
        else:
            for p in range(NUM_PATCHES):
                chosen = rng.choice(NUM_CHANNELS, size=3, replace=False)
                patch_m0[chosen, p] = 1.0

        counts = patch_m0.sum(axis=1)
        if np.all(counts >= 2) and np.all(counts <= NUM_PATCHES - 2):
            m0 = np.repeat(patch_m0, PATCH_LEN, axis=1)
            m1 = 1.0 - m0
            return m0, m1
    raise RuntimeError("Failed to sample valid bank masks")


def _generate_witness_trace(rng: np.random.Generator, witness_mode: str) -> np.ndarray:
    """Generate unit-std continuous interference monitor trace w(t) of length 3000."""
    t = np.arange(EPOCH_LEN, dtype=np.float64) / FS
    # Always include a broadband electrical component so FIR is identifiable
    broad = _band_noise_fft(rng, EPOCH_LEN, 0.2, 48.0, slope=0.0, order=2.0)

    if witness_mode == "broadband_colored":
        colored = _band_noise_fft(rng, EPOCH_LEN, 0.3, 25.0, slope=-0.55, order=3.0)
        w = rng.uniform(0.60, 0.90) * broad + rng.uniform(0.55, 0.95) * colored
    elif witness_mode == "inband_neural_heavy":
        # Strong power inside EEG delta/alpha/spindle & EOG <4 Hz + broadband electrical noise
        delta_col = _band_noise_fft(rng, EPOCH_LEN, 0.4, 4.0, slope=-0.3)
        alpha_sp = _band_noise_fft(rng, EPOCH_LEN, 7.5, 16.0, slope=0.0)
        w = 0.72 * broad + rng.uniform(0.75, 1.15) * delta_col + rng.uniform(0.65, 1.05) * alpha_sp
    elif witness_mode == "inband_chin_tones":
        # Heavy 16-38 Hz coloration + narrowband tones + broadband electrical noise
        chin_col = _band_noise_fft(rng, EPOCH_LEN, 15.0, 38.0, slope=0.0)
        tones = np.zeros(EPOCH_LEN, dtype=np.float64)
        for _ in range(int(rng.integers(2, 4))):
            f_tone = rng.uniform(1.5, 36.0)
            tones += rng.uniform(0.30, 0.65) * np.sin(2.0 * np.pi * f_tone * t + rng.uniform(0, 2 * np.pi))
        w = 0.70 * broad + rng.uniform(0.75, 1.15) * chin_col + tones
    elif witness_mode == "lowfreq_flow_overlap":
        # Strong 0.15-2.0 Hz coloration directly overlapping respiratory rhythm + broadband noise
        lf = _band_noise_fft(rng, EPOCH_LEN, 0.14, 1.8, slope=-0.45)
        sway = rng.uniform(0.35, 0.75) * np.sin(2.0 * np.pi * rng.uniform(0.18, 0.45) * t + rng.uniform(0, 2 * np.pi))
        w = 0.72 * broad + rng.uniform(0.80, 1.20) * lf + sway
    elif witness_mode == "pulsatile_colored":
        # Periodic pulsatile motion (0.9-1.4 Hz + harmonics) + colored broadband
        f_pulse = rng.uniform(0.85, 1.35)
        ph = rng.uniform(0, 2 * np.pi)
        pulse = np.zeros(EPOCH_LEN, dtype=np.float64)
        for h in range(1, 5):
            pulse += (0.7 ** (h - 1)) * np.sin(2.0 * np.pi * h * f_pulse * t + h * ph + rng.uniform(-0.3, 0.3))
        colored = _band_noise_fft(rng, EPOCH_LEN, 0.5, 30.0, slope=-0.4)
        w = 0.65 * broad + 0.60 * colored + rng.uniform(0.55, 0.95) * pulse
    elif witness_mode == "pulsatile_transients":
        # Pulsatile + sharp damped transients (often crossing patch boundaries) + broadband noise
        f_pulse = rng.uniform(0.9, 1.3)
        pulse = np.sin(2.0 * np.pi * f_pulse * t + rng.uniform(0, 2 * np.pi)) + 0.5 * np.sin(
            4.0 * np.pi * f_pulse * t + rng.uniform(0, 2 * np.pi)
        )
        trans = np.zeros(EPOCH_LEN, dtype=np.float64)
        for _ in range(int(rng.integers(3, 6))):
            c = rng.uniform(1.0, 29.0)
            dt = t - c
            tau = rng.uniform(0.06, 0.18)
            f_tr = rng.uniform(4.0, 24.0)
            amp = rng.uniform(1.6, 3.2) * rng.choice([-1.0, 1.0])
            mask_pos = dt >= 0
            trans[mask_pos] += amp * np.exp(-dt[mask_pos] / tau) * np.cos(2.0 * np.pi * f_tr * dt[mask_pos])
        w = 0.68 * broad + 0.55 * pulse + 0.50 * trans
    else:
        raise ValueError(f"Unknown witness_mode: {witness_mode}")

    w = w - np.mean(w)
    std = np.std(w)
    return w / std if std > 1e-12 else w


def _generate_fir(rng: np.random.Generator, fir_mode: str) -> np.ndarray:
    """Generate 12-tap FIR impulse response h[0..11] corresponding to lags -3..+8."""
    h = np.zeros(NUM_LAGS, dtype=np.float64)
    # Index k corresponds to lag d = k + MIN_LAG = k - 3
    if fir_mode == "multilobe_mixed":
        # 3-5 distinct lobes across [-3, +8] including at least one negative or zero lag
        n_lobes = int(rng.integers(3, 6))
        pos = rng.choice(NUM_LAGS, size=n_lobes, replace=False)
        amps = rng.uniform(0.35, 1.0, size=n_lobes) * rng.choice([-1.0, 1.0], size=n_lobes)
        h[pos] = amps
        # Small background taps
        h += rng.normal(0.0, 0.08, size=NUM_LAGS)
    elif fir_mode == "negative_dominant":
        # Strong energy at negative lags (-3, -2, -1) plus delayed positive echo (+4..+8)
        neg_idx = rng.choice([0, 1, 2], size=2, replace=False)
        h[neg_idx] = rng.uniform(0.7, 1.2, size=2) * rng.choice([-1.0, 1.0], size=2)
        pos_idx = rng.choice([7, 8, 9, 10, 11], size=2, replace=False)
        h[pos_idx] = rng.uniform(0.4, 0.9, size=2) * rng.choice([-1.0, 1.0], size=2)
        mid_idx = int(rng.choice([3, 4, 5, 6]))
        h[mid_idx] = rng.uniform(0.25, 0.6) * rng.choice([-1.0, 1.0])
        h += rng.normal(0.0, 0.06, size=NUM_LAGS)
    elif fir_mode == "long_ringing":
        # Oscillatory ringing spanning full [-3..+8]
        d = np.arange(MIN_LAG, MAX_LAG + 1, dtype=np.float64)
        d0 = rng.uniform(-1.5, 2.0)
        freq = rng.uniform(0.18, 0.42)
        decay = rng.uniform(2.5, 5.5)
        h = np.exp(-np.abs(d - d0) / decay) * np.cos(2.0 * np.pi * freq * (d - d0) + rng.uniform(0, 2 * np.pi))
        # Ensure non-trivial endpoints
        h[0] += rng.uniform(0.18, 0.35) * rng.choice([-1.0, 1.0])
        h[-1] += rng.uniform(0.18, 0.35) * rng.choice([-1.0, 1.0])
    else:
        raise ValueError(f"Unknown fir_mode: {fir_mode}")

    norm = np.linalg.norm(h)
    return h / norm if norm > 1e-12 else h


def _apply_fir(w: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply FIR h[k] for lag d = k + MIN_LAG: u[t] = sum_d h[d] * w[t - d], zero outside epoch."""
    n = w.shape[0]
    u = np.zeros(n, dtype=np.float64)
    for k, coeff in enumerate(h):
        if coeff == 0.0:
            continue
        d = k + MIN_LAG
        if d == 0:
            u += coeff * w
        elif d > 0:
            u[d:] += coeff * w[:-d]
        else:
            u[:d] += coeff * w[-d:]
    return u


def _generate_gain(rng: np.random.Generator, gain_mode: str) -> np.ndarray:
    """Generate bank-common positive sensitivity g(t) near unity on average."""
    t = np.arange(EPOCH_LEN, dtype=np.float64) / FS
    if gain_mode == "smooth_slow":
        # Substantial smooth variation below 0.35 Hz
        raw = _band_noise_fft(rng, EPOCH_LEN, 0.03, 0.35, slope=-0.2, order=4.0)
        g = np.exp(rng.uniform(0.22, 0.38) * raw)
    elif gain_mode == "smooth_medium":
        raw = _band_noise_fft(rng, EPOCH_LEN, 0.04, 0.55, slope=-0.1, order=4.0)
        g = np.exp(rng.uniform(0.26, 0.44) * raw)
    elif gain_mode == "rapid_steps":
        # Smooth baseline + 1-2 rapid contact steps (transition 10-28 samples, crossing or inside patches)
        raw = _band_noise_fft(rng, EPOCH_LEN, 0.03, 0.35, slope=-0.2, order=4.0)
        log_g = rng.uniform(0.14, 0.24) * raw
        n_steps = int(rng.integers(1, 3))
        step_times = np.sort(rng.uniform(3.0, 27.0, size=n_steps))
        for st in step_times:
            tau = rng.uniform(0.10, 0.28)
            jump = rng.uniform(0.32, 0.58) * rng.choice([-1.0, 1.0])
            log_g += jump / (1.0 + np.exp(-(t - st) / tau))
        log_g -= np.mean(log_g)
        g = np.exp(np.clip(log_g, -0.85, 0.85))
    elif gain_mode == "fast_08hz_surge":
        # Smooth modulation up to 0.75 Hz + contact dip/surge
        raw = _band_noise_fft(rng, EPOCH_LEN, 0.12, 0.74, slope=0.0, order=5.0)
        log_g = rng.uniform(0.24, 0.38) * raw
        c = rng.uniform(4.0, 26.0)
        w_s = rng.uniform(1.4, 3.0)
        amp = rng.uniform(0.35, 0.62) * rng.choice([-1.0, 1.0])
        log_g += amp * np.exp(-0.5 * ((t - c) / w_s) ** 2)
        log_g -= np.mean(log_g)
        g = np.exp(np.clip(log_g, -0.85, 0.85))
    elif gain_mode == "smooth_and_step":
        raw = _band_noise_fft(rng, EPOCH_LEN, 0.04, 0.45, slope=-0.1, order=4.0)
        log_g = rng.uniform(0.18, 0.30) * raw
        if rng.random() < 0.55:
            st = rng.uniform(4.0, 26.0)
            tau = rng.uniform(0.12, 0.30)
            jump = rng.uniform(0.28, 0.52) * rng.choice([-1.0, 1.0])
            log_g += jump / (1.0 + np.exp(-(t - st) / tau))
        log_g -= np.mean(log_g)
        g = np.exp(np.clip(log_g, -0.85, 0.85))
    else:
        raise ValueError(f"Unknown gain_mode: {gain_mode}")

    # Normalize positive sensitivity to have mean near unity (0.95..1.05) and strictly positive
    g = np.clip(g, 0.22, 2.50)
    g = g / np.mean(g) * rng.uniform(0.95, 1.05)
    return g


def _floating_return(rng, spec, masks):
    """Pre-switch common disturbance with input-dependent common-mode rejection."""
    bands = [(0.2, 3.), (5., 16.), (16., 36.), (1., 30.)]
    idx = int(spec.regime_id[1:]) - 1
    band = bands[idx % 4] if rng.random() < .75 else bands[rng.integers(4)]
    colored = _band_noise_fft(rng, EPOCH_LEN, *band)
    t = np.arange(EPOCH_LEN) / FS
    # Motion and return-contact changes include brief high-variance intervals.
    env = np.exp(.32 * _band_noise_fft(rng, EPOCH_LEN, .04, .65))
    for _ in range(rng.integers(2, 6)):
        dt = t - rng.uniform(0, 30)
        env += rng.uniform(.6, 2.6) * np.exp(-.5 * (dt / rng.uniform(.09, 1.2))**2)
    v = env * (rng.standard_normal(EPOCH_LEN) + rng.uniform(.25, .85) * colored)
    v *= rng.uniform(.17, .38) / np.sqrt(np.mean(v*v))
    loads = rng.choice([-1., 1.], (2, 5)) * rng.uniform(.65, 1.4, (2, 5))
    return (loads[:, :, None] * masks).sum(axis=0) * v


def generate_regime_batch(
    spec: RegimeSpec,
    batch_size: int = 120,
    return_truth_params: bool = False,
) -> Dict[str, object]:
    """Generate a full hidden verification batch for one regime."""
    rng = np.random.default_rng(spec.seed)

    X_arr = np.zeros((batch_size, NUM_CHANNELS, EPOCH_LEN), dtype=np.float32)
    x_arr = np.zeros((2 * batch_size, NUM_CHANNELS, EPOCH_LEN), dtype=np.float32)
    m_arr = np.zeros((2 * batch_size, NUM_CHANNELS, EPOCH_LEN), dtype=np.float32)
    w_arr = np.zeros((2 * batch_size, EPOCH_LEN), dtype=np.float32)

    pickup_arr = np.zeros((2 * batch_size, NUM_CHANNELS, EPOCH_LEN), dtype=np.float32) if return_truth_params else None

    for b in range(batch_size):
        X = _generate_clean_epoch(rng, spec)
        m0, m1 = _generate_masks_epoch(rng, spec.mask_mode)

        w0 = _generate_witness_trace(rng, spec.witness_mode)
        w1_ind = _generate_witness_trace(rng, spec.witness_mode)
        if spec.witness_corr > 0.0:
            rho = spec.witness_corr
            w1 = rho * w0 + math.sqrt(max(1.0 - rho * rho, 1e-6)) * w1_ind
            w1 = (w1 - np.mean(w1)) / np.std(w1)
        else:
            w1 = w1_ind

        h0 = _generate_fir(rng, spec.fir_mode)
        h1 = _generate_fir(rng, spec.fir_mode)
        u0 = _apply_fir(w0, h0)
        u1 = _apply_fir(w1, h1)
        # Feedthrough from the other monitor has a separate impulse response.
        for u, other in [(u0, w1), (u1, w0)]:
            cross = _apply_fir(other, _generate_fir(rng, spec.fir_mode))
            u += rng.uniform(.18, .58) * np.std(u) / np.std(cross) * cross
        # Scale u_a to unit RMS so |beta_{a,c}| equals unmodulated pickup RMS
        u0 = u0 / max(np.sqrt(np.mean(u0 * u0)), 1e-8)
        u1 = u1 / max(np.sqrt(np.mean(u1 * u1)), 1e-8)

        g0 = _generate_gain(rng, spec.gain_mode)
        g1 = _generate_gain(rng, spec.gain_mode)

        lo_p, hi_p = spec.pickup_range
        beta0 = rng.uniform(lo_p, hi_p, size=NUM_CHANNELS) * rng.choice([-1.0, 1.0], size=NUM_CHANNELS)
        if spec.asymmetric_banks:
            beta1 = rng.uniform(lo_p, hi_p, size=NUM_CHANNELS) * (-np.sign(beta0))
        else:
            beta1 = rng.uniform(lo_p, hi_p, size=NUM_CHANNELS) * rng.choice([-1.0, 1.0], size=NUM_CHANNELS)

        sigma = rng.uniform(spec.noise_range[0], spec.noise_range[1])
        eps0 = rng.normal(0.0, sigma, size=(NUM_CHANNELS, EPOCH_LEN))
        eps1 = rng.normal(0.0, sigma, size=(NUM_CHANNELS, EPOCH_LEN))

        p0 = beta0[:, None] * (g0 * u0)[None, :]
        p1 = beta1[:, None] * (g1 * u1)[None, :]

        common = _floating_return(rng, spec, np.stack((m0, m1)))
        p0 += common
        p1 += common
        obs0 = (X + p0 + eps0) * m0
        obs1 = (X + p1 + eps1) * m1

        X_arr[b] = X.astype(np.float32)
        x_arr[2 * b] = obs0.astype(np.float32)
        x_arr[2 * b + 1] = obs1.astype(np.float32)
        m_arr[2 * b] = m0.astype(np.float32)
        m_arr[2 * b + 1] = m1.astype(np.float32)
        w_arr[2 * b] = w0.astype(np.float32)
        w_arr[2 * b + 1] = w1.astype(np.float32)

        if return_truth_params and pickup_arr is not None:
            pickup_arr[2 * b] = (p0 * m0).astype(np.float32)
            pickup_arr[2 * b + 1] = (p1 * m1).astype(np.float32)

    out: Dict[str, object] = {
        "X": torch.from_numpy(X_arr),
        "x": torch.from_numpy(x_arr),
        "mask": torch.from_numpy(m_arr),
        "witness": torch.from_numpy(w_arr),
    }
    if return_truth_params and pickup_arr is not None:
        out["pickup"] = torch.from_numpy(pickup_arr)
    return out
