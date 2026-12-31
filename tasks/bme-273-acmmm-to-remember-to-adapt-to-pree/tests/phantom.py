"""Independent optical phantom generator strictly following CONTRACT.md.

Generates deterministic probe streams (A, B) and 12 hidden clinical/optical
regimes (24 independent streams x 12 calibration/measurement pairs = 3,456
scored pairs total).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


N_FRAMES = 300
FS = 30.0
N_REGIONS = 10
N_SKIN = 8
N_CHANNELS = 3
DIM = N_REGIONS * N_CHANNELS
TIME = np.arange(N_FRAMES, dtype=np.float64) / FS


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    n_setups_choices: Tuple[int, ...]
    switch_mode: str
    drift_cal_to_meas: Tuple[float, float]
    drift_visit_to_visit: Tuple[float, float]
    light_rms: Tuple[float, float]
    motion_rms: Tuple[float, float]
    light_dropout_prob: float
    motion_dropout_prob: float
    hr_range: Tuple[float, float]
    h2_range: Tuple[float, float]
    h3_range: Tuple[float, float]
    resp_depth: Tuple[float, float]
    local_count_choices: Tuple[int, ...]
    local_meas_rms: Tuple[float, float]
    pers_later_excursions: Tuple[int, int]
    tile_count_range: Tuple[int, int]
    tile_mag_range: Tuple[float, float]
    noise_sigma_low: Tuple[float, float]
    noise_sigma_high: Tuple[float, float]
    noise_high_prob: float
    noise_corr_abs: Tuple[float, float]
    rgb_r_range: Tuple[float, float]
    rgb_b_range: Tuple[float, float]
    skin_het_range: Tuple[float, float]
    inband_interf_weight: float
    bursty_motion: bool


REGIME_SPECS: Tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_single_setup_drift",
        description="Single persistent optical setup with continual scene-wide transfer drift",
        n_setups_choices=(1,),
        switch_mode="single",
        drift_cal_to_meas=(0.016, 0.030),
        drift_visit_to_visit=(0.025, 0.048),
        light_rms=(2.4, 3.5),
        motion_rms=(2.0, 2.9),
        light_dropout_prob=0.10,
        motion_dropout_prob=0.10,
        hr_range=(48.0, 148.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 6),
        tile_mag_range=(18.0, 40.0),
        noise_sigma_low=(0.30, 0.72),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.15,
        noise_corr_abs=(0.50, 0.82),
        rgb_r_range=(0.32, 0.48),
        rgb_b_range=(0.19, 0.33),
        skin_het_range=(0.70, 1.30),
        inband_interf_weight=0.50,
        bursty_motion=False,
    ),
    RegimeSpec(
        name="R02_abrupt_return_2setups",
        description="Two distinct optical setups alternating and returning abruptly",
        n_setups_choices=(2,),
        switch_mode="abrupt_2",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.018, 0.036),
        light_rms=(2.3, 3.5),
        motion_rms=(1.9, 2.9),
        light_dropout_prob=0.25,
        motion_dropout_prob=0.25,
        hr_range=(46.0, 150.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 42.0),
        noise_sigma_low=(0.30, 0.75),
        noise_sigma_high=(0.95, 1.30),
        noise_high_prob=0.18,
        noise_corr_abs=(0.52, 0.85),
        rgb_r_range=(0.30, 0.50),
        rgb_b_range=(0.18, 0.36),
        skin_het_range=(0.65, 1.35),
        inband_interf_weight=0.52,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R03_three_setups_cycling",
        description="Three optical setups cycling and returning with persistent state recall",
        n_setups_choices=(3,),
        switch_mode="abrupt_3",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.016, 0.032),
        light_rms=(2.3, 3.5),
        motion_rms=(1.9, 2.9),
        light_dropout_prob=0.28,
        motion_dropout_prob=0.28,
        hr_range=(45.0, 152.0),
        h2_range=(0.18, 0.35),
        h3_range=(0.05, 0.14),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 42.0),
        noise_sigma_low=(0.30, 0.75),
        noise_sigma_high=(0.95, 1.28),
        noise_high_prob=0.18,
        noise_corr_abs=(0.52, 0.85),
        rgb_r_range=(0.28, 0.52),
        rgb_b_range=(0.17, 0.37),
        skin_het_range=(0.62, 1.38),
        inband_interf_weight=0.50,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R04_silent_light_dropout",
        description="Frequent illumination mode silence in calibration returning at full strength",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.025),
        drift_visit_to_visit=(0.015, 0.028),
        light_rms=(2.6, 3.6),
        motion_rms=(1.8, 2.8),
        light_dropout_prob=0.58,
        motion_dropout_prob=0.15,
        hr_range=(46.0, 150.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.25),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.2),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 6),
        tile_mag_range=(18.0, 41.0),
        noise_sigma_low=(0.30, 0.72),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.15,
        noise_corr_abs=(0.50, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.58,
        bursty_motion=False,
    ),
    RegimeSpec(
        name="R05_silent_motion_dropout",
        description="Frequent scene-wide tracking dropout in calibration returning bursty in measurement",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.025),
        drift_visit_to_visit=(0.015, 0.028),
        light_rms=(2.2, 3.4),
        motion_rms=(2.2, 3.0),
        light_dropout_prob=0.15,
        motion_dropout_prob=0.58,
        hr_range=(46.0, 150.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.25),
        local_count_choices=(5, 6, 7),
        local_meas_rms=(5.0, 9.0),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 6),
        tile_mag_range=(18.0, 41.0),
        noise_sigma_low=(0.30, 0.72),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.15,
        noise_corr_abs=(0.50, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.58,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R06_heavy_local_tracking",
        description="Six to seven affected skin patches with high measurement local RMS and minimal persistent spikes",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.025),
        drift_visit_to_visit=(0.016, 0.030),
        light_rms=(2.2, 3.4),
        motion_rms=(1.9, 2.8),
        light_dropout_prob=0.20,
        motion_dropout_prob=0.20,
        hr_range=(46.0, 150.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.26),
        local_count_choices=(6, 7),
        local_meas_rms=(6.5, 10.0),
        pers_later_excursions=(2, 3),
        tile_count_range=(4, 7),
        tile_mag_range=(19.0, 42.0),
        noise_sigma_low=(0.28, 0.70),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.15,
        noise_corr_abs=(0.52, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.70, 1.30),
        inband_interf_weight=0.55,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R07_dense_preview_tile_errors",
        description="Dense isotropic preview tile errors across all 10 regions with cross-region coincidences",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.016, 0.032),
        light_rms=(2.3, 3.5),
        motion_rms=(1.9, 2.9),
        light_dropout_prob=0.20,
        motion_dropout_prob=0.20,
        hr_range=(46.0, 152.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(5.0, 9.0),
        pers_later_excursions=(2, 4),
        tile_count_range=(6, 8),
        tile_mag_range=(24.0, 43.0),
        noise_sigma_low=(0.30, 0.74),
        noise_sigma_high=(0.95, 1.28),
        noise_high_prob=0.18,
        noise_corr_abs=(0.50, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.55,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R08_correlated_hetero_noise",
        description="Strongly correlated RGB detector noise and large cross-region variance heterogeneity",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.016, 0.030),
        light_rms=(2.2, 3.4),
        motion_rms=(1.8, 2.8),
        light_dropout_prob=0.18,
        motion_dropout_prob=0.18,
        hr_range=(46.0, 150.0),
        h2_range=(0.18, 0.34),
        h3_range=(0.05, 0.13),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 42.0),
        noise_sigma_low=(0.24, 0.65),
        noise_sigma_high=(1.05, 1.50),
        noise_high_prob=0.35,
        noise_corr_abs=(0.76, 0.92),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.35),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.50,
        bursty_motion=False,
    ),
    RegimeSpec(
        name="R09_band_edge_low_hr",
        description="Low band-edge bradycardic perfusion (40-56 bpm) with strong harmonics and overlapping interferers",
        n_setups_choices=(1, 2),
        switch_mode="mixed",
        drift_cal_to_meas=(0.011, 0.020),
        drift_visit_to_visit=(0.014, 0.026),
        light_rms=(2.2, 3.4),
        motion_rms=(1.9, 2.8),
        light_dropout_prob=0.18,
        motion_dropout_prob=0.18,
        hr_range=(42.5, 56.0),
        h2_range=(0.24, 0.35),
        h3_range=(0.08, 0.14),
        resp_depth=(0.10, 0.20),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.2),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 41.0),
        noise_sigma_low=(0.28, 0.72),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.16,
        noise_corr_abs=(0.50, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.60,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R10_band_edge_high_hr",
        description="High band-edge tachycardic perfusion (142-159 bpm) with mid-band interference and setup switches",
        n_setups_choices=(2,),
        switch_mode="abrupt_2",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.016, 0.030),
        light_rms=(2.3, 3.5),
        motion_rms=(1.9, 2.9),
        light_dropout_prob=0.22,
        motion_dropout_prob=0.22,
        hr_range=(142.0, 159.0),
        h2_range=(0.18, 0.33),
        h3_range=(0.05, 0.13),
        resp_depth=(0.14, 0.28),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 41.0),
        noise_sigma_low=(0.28, 0.72),
        noise_sigma_high=(0.95, 1.25),
        noise_high_prob=0.16,
        noise_corr_abs=(0.50, 0.84),
        rgb_r_range=(0.31, 0.49),
        rgb_b_range=(0.18, 0.34),
        skin_het_range=(0.68, 1.32),
        inband_interf_weight=0.65,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R11_heterogeneous_camera_optics",
        description="Wide camera RGB sensitivity shifts and strong regional skin heterogeneity",
        n_setups_choices=(2, 3),
        switch_mode="mixed",
        drift_cal_to_meas=(0.014, 0.026),
        drift_visit_to_visit=(0.016, 0.030),
        light_rms=(2.4, 3.5),
        motion_rms=(1.9, 2.9),
        light_dropout_prob=0.22,
        motion_dropout_prob=0.22,
        hr_range=(45.0, 154.0),
        h2_range=(0.18, 0.35),
        h3_range=(0.05, 0.14),
        resp_depth=(0.12, 0.26),
        local_count_choices=(4, 5, 6),
        local_meas_rms=(4.5, 8.5),
        pers_later_excursions=(2, 4),
        tile_count_range=(3, 7),
        tile_mag_range=(18.0, 42.0),
        noise_sigma_low=(0.28, 0.72),
        noise_sigma_high=(0.95, 1.28),
        noise_high_prob=0.18,
        noise_corr_abs=(0.52, 0.85),
        rgb_r_range=(0.24, 0.58),
        rgb_b_range=(0.14, 0.44),
        skin_het_range=(0.45, 1.60),
        inband_interf_weight=0.55,
        bursty_motion=True,
    ),
    RegimeSpec(
        name="R12_combined_nonstationary_stress",
        description="Combined multi-setup returns, calibration dropouts, heavy local tracking, dense tile errors and correlated noise",
        n_setups_choices=(2, 3),
        switch_mode="mixed",
        drift_cal_to_meas=(0.015, 0.028),
        drift_visit_to_visit=(0.018, 0.035),
        light_rms=(2.4, 3.6),
        motion_rms=(2.0, 3.0),
        light_dropout_prob=0.35,
        motion_dropout_prob=0.35,
        hr_range=(42.0, 158.0),
        h2_range=(0.18, 0.35),
        h3_range=(0.05, 0.14),
        resp_depth=(0.12, 0.28),
        local_count_choices=(5, 6, 7),
        local_meas_rms=(5.5, 9.5),
        pers_later_excursions=(2, 3),
        tile_count_range=(5, 8),
        tile_mag_range=(21.0, 43.0),
        noise_sigma_low=(0.26, 0.68),
        noise_sigma_high=(1.00, 1.38),
        noise_high_prob=0.25,
        noise_corr_abs=(0.65, 0.90),
        rgb_r_range=(0.26, 0.56),
        rgb_b_range=(0.15, 0.42),
        skin_het_range=(0.55, 1.48),
        inband_interf_weight=0.62,
        bursty_motion=True,
    ),
)


def _center(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0, keepdims=True)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(size=dim)
    n = np.linalg.norm(v)
    while n < 1e-8:
        v = rng.normal(size=dim)
        n = np.linalg.norm(v)
    return v / n


def _sample_perfusion(rng: np.random.Generator, spec: RegimeSpec) -> np.ndarray:
    f0 = rng.uniform(spec.hr_range[0], spec.hr_range[1])
    slope = rng.uniform(-0.45, 0.45)  # bpm per second
    w_amp = rng.uniform(0.4, 2.2)
    w_freq = rng.uniform(0.06, 0.20)
    w_phase = rng.uniform(0.0, 2.0 * math.pi)
    f_bpm = f0 + slope * (TIME - 5.0) + w_amp * np.sin(2.0 * math.pi * w_freq * TIME + w_phase)
    f_bpm = np.clip(f_bpm, 40.0, 160.0)
    phase0 = rng.uniform(0.0, 2.0 * math.pi)
    phase = phase0 + 2.0 * math.pi * np.cumsum(f_bpm / 60.0) / FS

    f_resp = rng.uniform(0.14, 0.36)
    m_resp = rng.uniform(spec.resp_depth[0], spec.resp_depth[1])
    psi_resp = rng.uniform(0.0, 2.0 * math.pi)
    env = 1.0 + m_resp * np.sin(2.0 * math.pi * f_resp * TIME + psi_resp)

    h2 = rng.uniform(spec.h2_range[0], spec.h2_range[1])
    h3 = rng.uniform(spec.h3_range[0], spec.h3_range[1])
    phi2 = rng.uniform(-0.8, 0.8)
    phi3 = rng.uniform(-1.0, 1.0)

    raw = env * (
        np.cos(phase)
        + h2 * np.cos(2.0 * phase + phi2)
        + h3 * np.cos(3.0 * phase + phi3)
    )
    raw = raw - raw.mean()
    rms = math.sqrt(float(np.mean(raw * raw)))
    return raw / max(rms, 1e-12)


def _sample_temporal_interference(
    rng: np.random.Generator,
    target_rms: float,
    inband_weight: float,
    bursty: bool,
) -> np.ndarray:
    # Slow drift (0.04 - 0.45 Hz)
    slow = np.zeros(N_FRAMES, dtype=np.float64)
    for _ in range(2):
        f = rng.uniform(0.04, 0.45)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        slow += rng.uniform(0.4, 1.0) * np.sin(2.0 * math.pi * f * TIME + ph)
    slow += rng.uniform(-0.3, 0.3) * (TIME - 5.0) / 5.0

    # Oscillations near/inside heart band + harmonics (0.55 - 2.85 Hz)
    osc = np.zeros(N_FRAMES, dtype=np.float64)
    n_osc = int(rng.integers(2, 4))
    for _ in range(n_osc):
        f = rng.uniform(0.55, 2.85)
        df = rng.uniform(-0.04, 0.04)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        inst_ph = ph + 2.0 * math.pi * (f * TIME + 0.5 * df * (TIME ** 2) / 10.0)
        amp = rng.uniform(0.4, 1.0)
        osc += amp * (np.sin(inst_ph) + rng.uniform(0.1, 0.35) * np.sin(2.0 * inst_ph + 0.5))

    # Broadband jitter: smooth / band-limited stochastic jitter (mostly < 6.5 Hz)
    # plus mild high-frequency tail so detector white noise remains identifiable > 8.5 Hz.
    freqs = np.fft.rfftfreq(N_FRAMES, d=1.0 / FS)
    spec_j = rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs))
    spec_j[0] = 0.0
    rolloff = 1.0 / (1.0 + (freqs / 2.2) ** 3)
    # Keep a small broadband tail up to ~6.5 Hz, strongly rolled off above 8 Hz
    rolloff *= np.exp(-np.maximum(freqs - 5.5, 0.0) ** 2 / (2.0 * 1.1 ** 2))
    jitter = np.fft.irfft(spec_j * rolloff, n=N_FRAMES)

    def _norm(z: np.ndarray) -> np.ndarray:
        z = z - z.mean()
        return z / max(math.sqrt(float(np.mean(z * z))), 1e-12)

    w_slow = rng.uniform(0.35, 0.65)
    w_osc = inband_weight * rng.uniform(0.70, 1.15)
    w_jit = rng.uniform(0.18, 0.35)
    sig = w_slow * _norm(slow) + w_osc * _norm(osc) + w_jit * _norm(jitter)

    if bursty:
        env = np.full(N_FRAMES, rng.uniform(0.25, 0.55), dtype=np.float64)
        n_bursts = int(rng.integers(2, 5))
        for _ in range(n_bursts):
            center = rng.uniform(0.6, 9.4)
            width = rng.uniform(0.35, 1.15)
            height = rng.uniform(0.8, 1.8)
            env += height * np.exp(-0.5 * ((TIME - center) / width) ** 2)
        sig = sig * env

    sig = sig - sig.mean()
    rms = math.sqrt(float(np.mean(sig * sig)))
    return sig * (target_rms / max(rms, 1e-12))


def _sample_region_cov(rng: np.random.Generator, spec: RegimeSpec) -> Tuple[np.ndarray, np.ndarray]:
    if rng.random() < spec.noise_high_prob:
        sigmas = rng.uniform(spec.noise_sigma_high[0], spec.noise_sigma_high[1], size=3)
    else:
        sigmas = rng.uniform(spec.noise_sigma_low[0], spec.noise_sigma_low[1], size=3)
    # Mild channel-level heterogeneity inside the region
    sigmas = sigmas * rng.uniform(0.80, 1.20, size=3)

    # Strong positive or negative correlations within the region
    for _ in range(40):
        rho = rng.uniform(spec.noise_corr_abs[0], spec.noise_corr_abs[1], size=3)
        signs = rng.choice([-1.0, 1.0], size=3)
        r01, r02, r12 = rho[0] * signs[0], rho[1] * signs[1], rho[2] * signs[2]
        # Ensure product sign doesn't trivially violate PSD too often
        corr = np.array(
            [
                [1.0, r01, r02],
                [r01, 1.0, r12],
                [r02, r12, 1.0],
            ],
            dtype=np.float64,
        )
        eigvals = np.linalg.eigvalsh(corr)
        if eigvals[0] >= 0.06:
            break
    else:
        # Guaranteed SPD fallback with strong correlation
        r = rng.uniform(spec.noise_corr_abs[0], min(0.88, spec.noise_corr_abs[1]))
        s0 = float(rng.choice([-1.0, 1.0]))
        s1 = float(rng.choice([-1.0, 1.0]))
        corr = np.array(
            [
                [1.0, s0 * r, s0 * s1 * (r * r * 0.9)],
                [s0 * r, 1.0, s1 * r],
                [s0 * s1 * (r * r * 0.9), s1 * r, 1.0],
            ],
            dtype=np.float64,
        )
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.06)
        corr = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)

    cov = np.outer(sigmas, sigmas) * corr
    chol = np.linalg.cholesky(cov)
    return cov, chol


class OpticalSetup:
    """State of one optical setup inside a stream."""

    def __init__(
        self,
        rng: np.random.Generator,
        spec: RegimeSpec,
        setup_idx: int,
        existing_setups: List["OpticalSetup"],
    ) -> None:
        self.setup_idx = setup_idx
        self.visit_count = 0

        # Sample perfusion sensitivity a: nonnegative, zero on references, mean skin green == 1
        for _ in range(50):
            a = np.zeros((N_REGIONS, N_CHANNELS), dtype=np.float64)
            r_base = rng.uniform(spec.rgb_r_range[0], spec.rgb_r_range[1])
            b_base = rng.uniform(spec.rgb_b_range[0], spec.rgb_b_range[1])
            angles = 2.0 * math.pi * np.arange(N_SKIN) / N_SKIN
            ph_sp = rng.uniform(0.0, 2.0 * math.pi)
            g_prof = (
                1.0
                + 0.22 * np.cos(angles + ph_sp)
                + rng.uniform(-0.25, 0.25, size=N_SKIN)
            )
            g_prof = np.clip(
                g_prof * rng.uniform(spec.skin_het_range[0], spec.skin_het_range[1], size=N_SKIN),
                0.25,
                2.0,
            )
            r_prof = g_prof * r_base * rng.uniform(0.82, 1.18, size=N_SKIN)
            b_prof = g_prof * b_base * rng.uniform(0.82, 1.18, size=N_SKIN)
            a[:N_SKIN, 0] = np.clip(r_prof, 0.04, None)
            a[:N_SKIN, 1] = np.clip(g_prof, 0.15, None)
            a[:N_SKIN, 2] = np.clip(b_prof, 0.03, None)
            a[:N_SKIN, :] /= a[:N_SKIN, 1].mean()
            a_flat = a.reshape(DIM)
            # Ensure genuinely distinct a from previous setups in same stream
            ok = True
            for prev in existing_setups:
                cos_a = float(np.dot(a_flat, prev.a_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(prev.a_flat)))
                if cos_a > 0.965:
                    ok = False
                    break
            if ok:
                break

        self.a = a
        self.a_flat = a.reshape(DIM)

        # Sample 10 per-region noise covariances
        covs = []
        chols = []
        for _r in range(N_REGIONS):
            c, ch = _sample_region_cov(rng, spec)
            covs.append(c)
            chols.append(ch)
        self.noise_covs = covs
        self.noise_chols = chols

        # Sample 4 scene-wide spatial RGB patterns: L1 (brightness), L2 (chromatic), M1, M2 (tracking)
        for _ in range(80):
            # L1: shared brightness, positive across skin and references
            l1 = np.zeros((N_REGIONS, N_CHANNELS), dtype=np.float64)
            color_bright = rng.uniform(0.75, 1.25, size=3)
            reg_gain = rng.uniform(0.65, 1.35, size=N_REGIONS)
            reg_gain[8:] = rng.uniform(0.90, 1.55, size=2)
            l1 = reg_gain[:, None] * color_bright[None, :] * rng.uniform(0.88, 1.12, size=(N_REGIONS, 3))
            l1_f = l1.reshape(DIM)
            l1_f = l1_f / np.linalg.norm(l1_f) * rng.uniform(3.25, 3.75)

            # L2: chromatic illumination variation across skin and references
            chroma = np.array([rng.uniform(0.7, 1.2), rng.uniform(-0.35, 0.35), -rng.uniform(0.6, 1.2)])
            if rng.random() < 0.5:
                chroma = -chroma
            reg_c = rng.uniform(0.65, 1.35, size=N_REGIONS)
            reg_c[8:] = rng.uniform(0.95, 1.55, size=2)
            l2 = reg_c[:, None] * chroma[None, :] + rng.normal(0.0, 0.14, size=(N_REGIONS, 3))
            l2_f = l2.reshape(DIM)
            l2_f = l2_f / np.linalg.norm(l2_f) * rng.uniform(3.25, 3.75)

            # M1, M2: signed spatial tracking patterns with weaker coupling to references
            angles = 2.0 * math.pi * np.arange(N_SKIN) / N_SKIN
            ph1 = rng.uniform(0.0, 2.0 * math.pi)
            ph2 = ph1 + math.pi / 2.0 + rng.uniform(-0.4, 0.4)
            m_vecs = []
            for k, ph in enumerate((ph1, ph2)):
                m = np.zeros((N_REGIONS, N_CHANNELS), dtype=np.float64)
                sp = np.cos((k + 1) * angles + ph) + rng.normal(0.0, 0.35, size=N_SKIN)
                col = rng.normal(size=3)
                col = col / max(np.linalg.norm(col), 1e-6)
                m[:N_SKIN, :] = sp[:, None] * col[None, :] + rng.normal(0.0, 0.25, size=(N_SKIN, 3))
                # Weaker coupling to reference surfaces
                m[8:, :] = rng.normal(0.0, 0.14, size=(2, 3))
                mf = m.reshape(DIM)
                mf = mf / np.linalg.norm(mf) * rng.uniform(3.25, 3.75)
                m_vecs.append(mf)

            U = np.column_stack([l1_f, l2_f, m_vecs[0], m_vecs[1]])
            Un = U / np.linalg.norm(U, axis=0, keepdims=True)
            An = self.a_flat / np.linalg.norm(self.a_flat)
            M_all = np.column_stack([An, Un])
            svals = np.linalg.svd(M_all, compute_uv=False)
            if svals[-1] < 0.38:
                continue

            # Ensure distinct scene-wide subspace from previous setups
            ok_sub = True
            for prev in existing_setups:
                Q1, _ = np.linalg.qr(Un)
                Q2, _ = np.linalg.qr(prev.U_nominal)
                # Principal angles check
                sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
                if float(np.mean(sv)) > 0.82:
                    ok_sub = False
                    break
            if ok_sub:
                break

        self.U_cur = U.copy()  # (30, 4): columns [L1, L2, M1, M2]
        self.U_nominal = U / np.linalg.norm(U, axis=0, keepdims=True)
        self.u_norms = np.linalg.norm(U, axis=0)
        # Gentle persistent drift directions per setup
        self.drift_dirs = np.column_stack([_unit_vec(rng, DIM) for _ in range(4)])

        # 2 persistent local tracking patches and their unit RGB directions
        used_pairs = {tuple(sorted(prev.pers_patches)) for prev in existing_setups}
        for _ in range(40):
            pp = sorted(rng.choice(N_SKIN, size=2, replace=False).tolist())
            if tuple(pp) not in used_pairs:
                break
        self.pers_patches: List[int] = pp
        self.pers_dirs: Dict[int, np.ndarray] = {
            r: _unit_vec(rng, N_CHANNELS) for r in self.pers_patches
        }

    def drift_transfers(self, rng: np.random.Generator, frac_range: Tuple[float, float]) -> np.ndarray:
        """Advance each of the 4 scene-wide transfers by a small fraction of norm."""
        out = self.U_cur.copy()
        for k in range(4):
            frac = rng.uniform(frac_range[0], frac_range[1])
            delta_dir = _unit_vec(rng, DIM)
            # Keep weaker reference coupling for tracking modes (k >= 2)
            if k >= 2:
                delta_dir_r = delta_dir.reshape(N_REGIONS, N_CHANNELS)
                delta_dir_r[8:, :] *= 0.20
                delta_dir = delta_dir_r.reshape(DIM)
                delta_dir = delta_dir / max(np.linalg.norm(delta_dir), 1e-12)
            u_new = out[:, k] + (frac * self.u_norms[k]) * delta_dir
            # Keep norm gently anchored near nominal ~3.5
            u_new = u_new * (self.u_norms[k] / max(np.linalg.norm(u_new), 1e-12))
            out[:, k] = u_new
        self.U_cur = out
        return out.copy()


def _build_schedule(rng: np.random.Generator, spec: RegimeSpec) -> Tuple[int, List[int]]:
    n_setups = int(rng.choice(spec.n_setups_choices))
    if n_setups == 1:
        return 1, [0] * 12

    if n_setups == 2:
        if spec.switch_mode == "abrupt_2":
            patterns = [
                [0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1],
                [0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
                [0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0],
            ]
            sched = list(patterns[int(rng.integers(len(patterns)))])
        else:
            # Ensure both setups appear early and revisit abruptly
            sched = [0, 1]
            for _ in range(10):
                sched.append(int(rng.integers(2)))
            if sched.count(0) < 4:
                sched[4] = 0
                sched[8] = 0
            if sched.count(1) < 4:
                sched[5] = 1
                sched[9] = 1
        return 2, sched

    # n_setups == 3
    patterns3 = [
        [0, 1, 2, 0, 2, 1, 0, 1, 2, 1, 0, 2],
        [0, 0, 1, 2, 0, 1, 2, 2, 0, 1, 0, 2],
        [0, 1, 0, 2, 1, 2, 0, 1, 2, 0, 2, 1],
    ]
    sched = list(patterns3[int(rng.integers(len(patterns3)))])
    return 3, sched


def _sample_noise(rng: np.random.Generator, setup: OpticalSetup) -> np.ndarray:
    E = np.empty((N_FRAMES, N_REGIONS, N_CHANNELS), dtype=np.float64)
    for r in range(N_REGIONS):
        z = rng.normal(size=(N_FRAMES, N_CHANNELS))
        E[:, r, :] = z @ setup.noise_chols[r].T
    return _center(E.reshape(N_FRAMES, DIM))


@dataclass
class PairData:
    cal_video: np.ndarray  # (300, 10, 3) float64
    a_flat: np.ndarray  # (30,) float64
    p_meas: np.ndarray  # (300,) float64
    L_meas: np.ndarray  # (300, 30) float64 (centered)
    M_meas: np.ndarray  # (300, 30) float64 (centered, global + local)
    E_meas: np.ndarray  # (300, 30) float64 (centered)
    # Oracle diagnostic metadata (NEVER exposed to worker!)
    U_cal: np.ndarray  # (30, 4)
    local_dirs_cal: Dict[int, np.ndarray]
    noise_covs: List[np.ndarray]
    setup_idx: int
    visit_idx: int


def generate_stream(rng: np.random.Generator, spec: RegimeSpec) -> List[PairData]:
    n_setups, schedule = _build_schedule(rng, spec)
    setups: List[OpticalSetup] = []
    for s_idx in range(n_setups):
        setups.append(OpticalSetup(rng, spec, s_idx, setups))

    pairs: List[PairData] = []
    for step_idx, s_idx in enumerate(schedule):
        setup = setups[s_idx]
        visit = setup.visit_count

        # Scene-wide transfers for calibration exposure
        if visit == 0:
            U_cal = setup.U_cur.copy()
        else:
            U_cal = setup.drift_transfers(rng, spec.drift_visit_to_visit)

        # Scene-wide transfers for measurement exposure (small drift between exposures)
        U_meas = setup.drift_transfers(rng, spec.drift_cal_to_meas)

        # Perfusion waveforms (independent across calibration and measurement)
        p_cal = _sample_perfusion(rng, spec)
        p_meas = _sample_perfusion(rng, spec)

        # Scene-wide temporal signals (calibration & measurement)
        s_cal = np.zeros((N_FRAMES, 4), dtype=np.float64)
        s_meas = np.zeros((N_FRAMES, 4), dtype=np.float64)

        for k in range(2):  # Illumination L1, L2
            rms_m = rng.uniform(spec.light_rms[0], spec.light_rms[1])
            s_meas[:, k] = _sample_temporal_interference(
                rng, rms_m, spec.inband_interf_weight, bursty=False
            )
            if visit > 0 and rng.random() < spec.light_dropout_prob:
                rms_c = rng.uniform(0.02, 0.12)
            else:
                rms_c = rng.uniform(spec.light_rms[0], spec.light_rms[1])
            s_cal[:, k] = _sample_temporal_interference(
                rng, rms_c, spec.inband_interf_weight, bursty=False
            )

        for k in range(2, 4):  # Scene-wide tracking M1, M2
            rms_m = rng.uniform(spec.motion_rms[0], spec.motion_rms[1])
            s_meas[:, k] = _sample_temporal_interference(
                rng, rms_m, spec.inband_interf_weight, bursty=spec.bursty_motion
            )
            if visit > 0 and rng.random() < spec.motion_dropout_prob:
                rms_c = rng.uniform(0.02, 0.12)
            else:
                rms_c = rng.uniform(spec.motion_rms[0], spec.motion_rms[1])
            s_cal[:, k] = _sample_temporal_interference(
                rng, rms_c, spec.inband_interf_weight, bursty=spec.bursty_motion
            )

        L_cal = s_cal[:, :2] @ U_cal[:, :2].T
        M_cal_global = s_cal[:, 2:] @ U_cal[:, 2:].T
        L_meas = _center(s_meas[:, :2] @ U_meas[:, :2].T)
        M_meas_global = _center(s_meas[:, 2:] @ U_meas[:, 2:].T)

        # Local tracking errors (4 to 7 affected skin patches: 2 persistent + fresh)
        k_loc = int(rng.choice(spec.local_count_choices))
        other_skin = [r for r in range(N_SKIN) if r not in setup.pers_patches]
        fresh_patches = rng.choice(other_skin, size=k_loc - 2, replace=False).tolist()
        active_local_patches = list(setup.pers_patches) + fresh_patches

        local_dirs_cal: Dict[int, np.ndarray] = {}
        local_frames_by_region: Dict[int, set] = {}
        M_cal_local = np.zeros((N_FRAMES, N_REGIONS, N_CHANNELS), dtype=np.float64)
        M_meas_local = np.zeros((N_FRAMES, N_REGIONS, N_CHANNELS), dtype=np.float64)

        for r in active_local_patches:
            if r in setup.pers_dirs:
                e_cal = setup.pers_dirs[r].copy()
                if visit == 0:
                    n_exc = int(rng.integers(12, 21))
                else:
                    n_exc = int(rng.integers(spec.pers_later_excursions[0], spec.pers_later_excursions[1] + 1))
            else:
                e_cal = _unit_vec(rng, N_CHANNELS)
                n_exc = int(rng.integers(12, 21))

            local_dirs_cal[r] = e_cal
            exc_frames = rng.choice(N_FRAMES, size=n_exc, replace=False)
            local_frames_by_region[r] = set(exc_frames.tolist())
            signs = rng.choice([-1.0, 1.0], size=n_exc)
            mags = rng.uniform(19.0, 41.0, size=n_exc)
            M_cal_local[exc_frames, r, :] += (signs * mags)[:, None] * e_cal[None, :]

            # Measurement sustained burst-modulated interference
            e_meas = e_cal + rng.normal(0.0, 0.009, size=N_CHANNELS)
            loc_rms = rng.uniform(spec.local_meas_rms[0], spec.local_meas_rms[1])
            disp_meas = _sample_temporal_interference(
                rng, loc_rms, inband_weight=0.58, bursty=True
            )
            M_meas_local[:, r, :] += disp_meas[:, None] * e_meas[None, :]

        # Preview tile errors D (calibration only, all 10 regions, disjoint from local frames per region)
        D_cal = np.zeros((N_FRAMES, N_REGIONS, N_CHANNELS), dtype=np.float64)
        for r in range(N_REGIONS):
            n_tile = int(rng.integers(spec.tile_count_range[0], spec.tile_count_range[1] + 1))
            forbidden = local_frames_by_region.get(r, set())
            avail = np.array([t for t in range(N_FRAMES) if t not in forbidden], dtype=np.int64)
            tile_frames = rng.choice(avail, size=n_tile, replace=False)
            for tf in tile_frames:
                direction = _unit_vec(rng, N_CHANNELS)
                mag = rng.uniform(spec.tile_mag_range[0], spec.tile_mag_range[1])
                D_cal[tf, r, :] += mag * direction

        # Detector noise E (independent across exposures)
        E_cal = _sample_noise(rng, setup)
        E_meas = _sample_noise(rng, setup)

        M_cal = M_cal_global + M_cal_local.reshape(N_FRAMES, DIM)
        M_meas = _center(M_meas_global + M_meas_local.reshape(N_FRAMES, DIM))

        X_cal = _center(
            p_cal[:, None] * setup.a_flat[None, :]
            + L_cal
            + M_cal
            + E_cal
            + D_cal.reshape(N_FRAMES, DIM)
        ).reshape(N_FRAMES, N_REGIONS, N_CHANNELS)

        pairs.append(
            PairData(
                cal_video=X_cal,
                a_flat=setup.a_flat.copy(),
                p_meas=p_meas,
                L_meas=L_meas,
                M_meas=M_meas,
                E_meas=E_meas,
                U_cal=U_cal.copy(),
                local_dirs_cal=local_dirs_cal,
                noise_covs=[c.copy() for c in setup.noise_covs],
                setup_idx=s_idx,
                visit_idx=visit,
            )
        )
        setup.visit_count += 1

    return pairs


def generate_probe_streams(seed: int = 20260711) -> Tuple[List[PairData], List[PairData]]:
    """Two independent probe streams A and B for A -> B -> A replay determinism check."""
    rng_a = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 1009)
    stream_a = generate_stream(rng_a, REGIME_SPECS[1])
    stream_b = generate_stream(rng_b, REGIME_SPECS[11])
    return stream_a, stream_b


def iter_scored_streams(
    base_seed: int = 20260901, streams_per_regime: int = 24
):
    """Yield (regime_idx, regime_spec, stream_idx, pairs) deterministically."""
    for r_idx, spec in enumerate(REGIME_SPECS):
        for s_idx in range(streams_per_regime):
            seed = base_seed + r_idx * 10000 + s_idx * 97 + 13
            rng = np.random.default_rng(seed)
            yield r_idx, spec, s_idx, generate_stream(rng, spec)
