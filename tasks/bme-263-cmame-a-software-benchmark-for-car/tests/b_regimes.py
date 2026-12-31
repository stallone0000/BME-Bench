"""Independent deterministic generator for 12 adversarial hidden regimes + edge-case invariants."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from b_physics import PARAM_LOWER, PARAM_UPPER, forward_stress_ref

MASTER_SEED = 20260731
BATCH_COUPONS = 160
MEASURED_FRAMES = 200
TRANSFER_FRAMES = 160
DT_SEC = 0.005


@dataclass(frozen=True)
class RegimeSpec:
    idx: int
    name: str
    family: str
    description: str
    kin_style: str
    transfer_style: str
    tissue_mode: str
    drift_profile: str
    sw_lo: float
    sw_hi: float
    sr_lo: float
    sr_hi: float
    n_slips_min: int
    n_slips_max: int
    slip_amp_lo: float
    slip_amp_hi: float
    p_outlier: float
    out_amp_lo: float
    out_amp_hi: float
    p_scattered_miss: float
    outage_channels: int
    outage_len_min: int
    outage_len_max: int
    outage_systole_bias: bool = False


REGIME_SPECS: List[RegimeSpec] = [
    # Family 1: Nominal Physiological & Asymmetric Ply Thickness
    RegimeSpec(
        idx=0,
        name="R00_nominal_biaxial_shear",
        family="F01_physiological_thickness",
        description="Balanced healthy two-ply laminate under multi-frequency biaxial+shear loading with mixed drift, slips, spikes, and outages.",
        kin_style="standard",
        transfer_style="transfer_ortho",
        tissue_mode="nominal",
        drift_profile="sinusoid",
        sw_lo=0.016, sw_hi=0.135, sr_lo=0.036, sr_hi=0.048,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.2, slip_amp_hi=9.5,
        p_outlier=0.020, out_amp_lo=3.5, out_amp_hi=16.0,
        p_scattered_miss=0.060, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    RegimeSpec(
        idx=1,
        name="R01_asymmetric_ply_thickness",
        family="F01_physiological_thickness",
        description="Strongly skewed reference thickness fractions (0.35-0.41 or 0.59-0.65) challenging weak-ply separation.",
        kin_style="standard",
        transfer_style="transfer_shear_rev",
        tissue_mode="asym_thickness",
        drift_profile="sinusoid",
        sw_lo=0.015, sw_hi=0.128, sr_lo=0.035, sr_hi=0.046,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.0, slip_amp_hi=9.0,
        p_outlier=0.020, out_amp_lo=3.5, out_amp_hi=15.0,
        p_scattered_miss=0.060, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    # Family 2: Heteroscedastic Drift Volatility & Readout-Dominated Noise
    RegimeSpec(
        idx=2,
        name="R02_bursty_drift_intensity",
        family="F02_heteroscedastic_drift_readout",
        description="Severe 18x heteroscedastic drift volatility bursts (0.013 to 0.24 kPa) overlapping active and passive phases.",
        kin_style="standard",
        transfer_style="transfer_ortho",
        tissue_mode="nominal",
        drift_profile="double_burst",
        sw_lo=0.013, sw_hi=0.240, sr_lo=0.032, sr_hi=0.042,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.5, slip_amp_hi=10.5,
        p_outlier=0.022, out_amp_lo=4.0, out_amp_hi=18.0,
        p_scattered_miss=0.050, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    RegimeSpec(
        idx=3,
        name="R03_high_readout_step_drift",
        family="F02_heteroscedastic_drift_readout",
        description="Elevated white readout noise (0.056-0.070 kPa) combined with abrupt piecewise drift-volatility shifts (0.013-0.115 kPa).",
        kin_style="standard",
        transfer_style="transfer_shear_rev",
        tissue_mode="nominal",
        drift_profile="step_vol",
        sw_lo=0.013, sw_hi=0.115, sr_lo=0.056, sr_hi=0.070,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.5, slip_amp_hi=10.0,
        p_outlier=0.022, out_amp_lo=4.0, out_amp_hi=16.0,
        p_scattered_miss=0.060, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    # Family 3: Persistent Slips & Heavy Gross Outlier Contamination
    RegimeSpec(
        idx=4,
        name="R04_frequent_persistent_slips",
        family="F03_slips_and_gross_errors",
        description="Frequent unannounced persistent zero shifts (4-6 slips/channel of 2.5-14 kPa) across all beat phases.",
        kin_style="standard",
        transfer_style="transfer_ortho",
        tissue_mode="nominal",
        drift_profile="step_vol",
        sw_lo=0.015, sw_hi=0.125, sr_lo=0.036, sr_hi=0.046,
        n_slips_min=4, n_slips_max=6, slip_amp_lo=2.5, slip_amp_hi=14.0,
        p_outlier=0.022, out_amp_lo=3.5, out_amp_hi=16.0,
        p_scattered_miss=0.050, outage_channels=1, outage_len_min=6, outage_len_max=12,
    ),
    RegimeSpec(
        idx=5,
        name="R05_heavy_gross_outliers",
        family="F03_slips_and_gross_errors",
        description="Heavy transient gross errors (7.0% rate including 2-frame bursts up to 24 kPa) on top of drift and slips.",
        kin_style="standard",
        transfer_style="transfer_shear_rev",
        tissue_mode="nominal",
        drift_profile="sinusoid",
        sw_lo=0.015, sw_hi=0.125, sr_lo=0.036, sr_hi=0.046,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.5, slip_amp_hi=11.0,
        p_outlier=0.070, out_amp_lo=4.5, out_amp_hi=24.0,
        p_scattered_miss=0.050, outage_channels=1, outage_len_min=6, outage_len_max=12,
    ),
    # Family 4: Severe Missingness & Contiguous Channel Outages
    RegimeSpec(
        idx=6,
        name="R06_scattered_packet_loss",
        family="F04_missingness_and_outages",
        description="Severe scattered frame dropouts (20% independent NaN loss per channel) fracturing adjacent-frame pairs.",
        kin_style="standard",
        transfer_style="transfer_ortho",
        tissue_mode="nominal",
        drift_profile="sinusoid",
        sw_lo=0.015, sw_hi=0.115, sr_lo=0.038, sr_hi=0.048,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.2, slip_amp_hi=9.5,
        p_outlier=0.022, out_amp_lo=3.5, out_amp_hi=16.0,
        p_scattered_miss=0.200, outage_channels=0, outage_len_min=0, outage_len_max=0,
    ),
    RegimeSpec(
        idx=7,
        name="R07_contiguous_systolic_outages",
        family="F04_missingness_and_outages",
        description="Long contiguous channel contact losses (22-32 frames, biased toward active systole) across 1-2 channels.",
        kin_style="standard",
        transfer_style="transfer_shear_rev",
        tissue_mode="nominal",
        drift_profile="double_burst",
        sw_lo=0.014, sw_hi=0.130, sr_lo=0.036, sr_hi=0.046,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.2, slip_amp_hi=10.0,
        p_outlier=0.020, out_amp_lo=3.5, out_amp_hi=16.0,
        p_scattered_miss=0.050, outage_channels=2, outage_len_min=22, outage_len_max=32,
        outage_systole_bias=True,
    ),
    # Family 5: Pathological Tissue Population Shifts
    RegimeSpec(
        idx=8,
        name="R08_fibrotic_stiff_hypertrophic",
        family="F05_pathological_tissue_shifts",
        description="Fibrotic/hypertrophic stiff myocardium (passive mult 2.2-5.9, boundary fiber angles) testing exponential passive-active coupling.",
        kin_style="standard",
        transfer_style="transfer_extreme",
        tissue_mode="fibrotic_stiff",
        drift_profile="step_vol",
        sw_lo=0.015, sw_hi=0.125, sr_lo=0.036, sr_hi=0.048,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=3.0, slip_amp_hi=12.0,
        p_outlier=0.022, out_amp_lo=4.0, out_amp_hi=18.0,
        p_scattered_miss=0.050, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    RegimeSpec(
        idx=9,
        name="R09_compliant_asynchronous_dyssynchrony",
        family="F05_pathological_tissue_shifts",
        description="Compliant tissue (passive mult 0.30-1.6) with severe inter-ply electrical dyssynchrony (opposite shifts up to +-25.5 ms).",
        kin_style="high_stretch",
        transfer_style="transfer_ortho",
        tissue_mode="compliant_dyssync",
        drift_profile="sinusoid",
        sw_lo=0.014, sw_hi=0.110, sr_lo=0.034, sr_hi=0.044,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.0, slip_amp_hi=9.0,
        p_outlier=0.018, out_amp_lo=3.5, out_amp_hi=15.0,
        p_scattered_miss=0.050, outage_channels=1, outage_len_min=6, outage_len_max=12,
    ),
    # Family 6: Coupled Shear-Dominant Kinematics & Compound Adversarial Stress
    RegimeSpec(
        idx=10,
        name="R10_shear_dominant_coupled_loading",
        family="F06_coupled_kinematics_compound",
        description="Shear-dominant rapid-reversal measured protocol transferred to orthogonal stretch-dominant protocol.",
        kin_style="shear_heavy",
        transfer_style="transfer_ortho",
        tissue_mode="nominal",
        drift_profile="sinusoid",
        sw_lo=0.016, sw_hi=0.135, sr_lo=0.036, sr_hi=0.048,
        n_slips_min=1, n_slips_max=3, slip_amp_lo=2.5, slip_amp_hi=11.0,
        p_outlier=0.022, out_amp_lo=3.5, out_amp_hi=17.0,
        p_scattered_miss=0.060, outage_channels=1, outage_len_min=8, outage_len_max=14,
    ),
    RegimeSpec(
        idx=11,
        name="R11_compound_adversarial_stress",
        family="F06_coupled_kinematics_compound",
        description="Compound worst-case stress combining full-box tissue spread, bursty drift, 3-5 slips, 4.5% outliers, 12% scattered + contiguous outages, and extreme transfer.",
        kin_style="shear_heavy",
        transfer_style="transfer_extreme",
        tissue_mode="wide_box",
        drift_profile="double_burst",
        sw_lo=0.014, sw_hi=0.175, sr_lo=0.040, sr_hi=0.052,
        n_slips_min=3, n_slips_max=5, slip_amp_lo=2.8, slip_amp_hi=14.0,
        p_outlier=0.045, out_amp_lo=4.5, out_amp_hi=22.0,
        p_scattered_miss=0.120, outage_channels=1, outage_len_min=14, outage_len_max=22,
        outage_systole_bias=True,
    ),
]


def _make_kinematics(
    rng: np.random.Generator, B: int, T: int, dt: float, style: str
) -> Tuple[np.ndarray, np.ndarray]:
    t = (np.arange(T, dtype=np.float64) + 1.0) * dt
    F = np.zeros((B, T, 3, 3), dtype=np.float64)
    Fdot = np.zeros((B, T, 3, 3), dtype=np.float64)

    def shaped_wave(lo: float, hi: float, f_list, w_list, dc_bias: float, sharpness: float):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        K = len(f_list)
        freqs = np.asarray(f_list, dtype=np.float64)[None, :] * rng.uniform(0.92, 1.08, size=(B, K))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(B, K))
        om = 2.0 * np.pi * freqs[:, :, None]
        wt = np.asarray(w_list, dtype=np.float64)[None, :, None]
        z = dc_bias + np.sum(wt * np.sin(om * t[None, None, :] + ph[:, :, None]), axis=1)
        dz = np.sum(wt * om * np.cos(om * t[None, None, :] + ph[:, :, None]), axis=1)
        th = np.tanh(sharpness * z)
        dth = (1.0 - th * th) * (sharpness * dz)
        return mid + half * th, half * dth

    if style == "standard":
        fxx, dfxx = shaped_wave(0.910, 1.112, [1.1, 2.4, 5.4, 10.2], [0.55, 0.35, 0.28, 0.23], 0.16, 1.22)
        fyy, dfyy = shaped_wave(0.910, 1.112, [1.4, 2.8, 6.0, 10.8], [0.55, 0.35, 0.28, 0.23], 0.16, 1.22)
        fxy, dfxy = shaped_wave(-0.106, 0.106, [1.6, 3.4, 7.0, 11.6], [0.46, 0.35, 0.30, 0.25], 0.0, 1.28)
    elif style == "shear_heavy":
        fxx, dfxx = shaped_wave(0.915, 1.108, [1.2, 2.6, 5.2, 9.8], [0.52, 0.35, 0.26, 0.22], 0.14, 1.20)
        fyy, dfyy = shaped_wave(0.915, 1.108, [1.5, 3.0, 5.8, 10.4], [0.52, 0.35, 0.26, 0.22], 0.14, 1.20)
        fxy, dfxy = shaped_wave(-0.109, 0.109, [2.0, 4.0, 7.8, 12.6], [0.48, 0.36, 0.34, 0.28], 0.0, 1.42)
    elif style == "high_stretch":
        fxx, dfxx = shaped_wave(0.915, 1.116, [1.0, 2.3, 5.0, 9.6], [0.58, 0.36, 0.28, 0.23], 0.22, 1.28)
        fyy, dfyy = shaped_wave(0.915, 1.116, [1.3, 2.7, 5.6, 10.2], [0.58, 0.36, 0.28, 0.23], 0.22, 1.28)
        fxy, dfxy = shaped_wave(-0.106, 0.106, [1.5, 3.2, 6.6, 11.2], [0.46, 0.35, 0.28, 0.24], 0.0, 1.25)
    elif style == "transfer_ortho":
        fxx, dfxx = shaped_wave(0.908, 1.112, [1.5, 3.1, 5.6, 9.2], [0.50, 0.35, 0.25, 0.20], 0.15, 1.22)
        fyy, dfyy = shaped_wave(0.908, 1.112, [1.1, 2.3, 6.1, 9.8], [0.50, 0.35, 0.25, 0.20], 0.15, 1.22)
        fxy, dfxy = shaped_wave(-0.105, 0.105, [1.3, 3.7, 6.9, 10.8], [0.46, 0.33, 0.27, 0.21], 0.04, 1.22)
    elif style == "transfer_shear_rev":
        fxx, dfxx = shaped_wave(0.906, 1.114, [1.2, 2.9, 6.3, 10.4], [0.52, 0.34, 0.26, 0.20], 0.10, 1.25)
        fyy, dfyy = shaped_wave(0.906, 1.114, [1.6, 3.3, 5.5, 9.6], [0.52, 0.34, 0.26, 0.20], 0.18, 1.25)
        fxy, dfxy = shaped_wave(-0.108, 0.108, [1.9, 4.2, 7.3, 11.4], [0.48, 0.34, 0.28, 0.22], -0.06, 1.32)
    elif style == "transfer_extreme":
        fxx, dfxx = shaped_wave(0.904, 1.118, [1.3, 2.9, 6.2, 10.6], [0.54, 0.36, 0.28, 0.22], 0.22, 1.35)
        fyy, dfyy = shaped_wave(0.904, 1.118, [1.7, 3.4, 6.8, 11.2], [0.54, 0.36, 0.28, 0.22], 0.22, 1.35)
        fxy, dfxy = shaped_wave(-0.109, 0.109, [2.1, 4.2, 7.6, 12.0], [0.48, 0.35, 0.30, 0.24], -0.04, 1.35)
    else:
        raise ValueError(f"Unknown kinematics style: {style}")

    assert float(fxx.min()) >= 0.90 and float(fxx.max()) <= 1.12
    assert float(fyy.min()) >= 0.90 and float(fyy.max()) <= 1.12
    assert float(np.abs(fxy).max()) <= 0.11

    fzz = 1.0 / (fxx * fyy)
    dfzz = -fzz * (dfxx / fxx + dfyy / fyy)

    F[..., 0, 0] = fxx
    F[..., 1, 1] = fyy
    F[..., 0, 1] = fxy
    F[..., 2, 2] = fzz
    Fdot[..., 0, 0] = dfxx
    Fdot[..., 1, 1] = dfyy
    Fdot[..., 0, 1] = dfxy
    Fdot[..., 2, 2] = dfzz

    grad = np.ascontiguousarray(F - np.eye(3, dtype=np.float64), dtype=np.float64)
    rate = np.ascontiguousarray(Fdot, dtype=np.float64)
    return grad, rate


def _sample_tissue(rng: np.random.Generator, B: int, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if mode == "nominal":
        p = np.column_stack([
            rng.uniform(-62.0, -28.0, B),
            rng.uniform(28.0, 62.0, B),
            np.exp(rng.uniform(np.log(0.45), np.log(4.8), B)),
            np.exp(rng.uniform(np.log(0.45), np.log(4.8), B)),
            rng.uniform(75.0, 245.0, B),
            rng.uniform(75.0, 245.0, B),
            rng.uniform(-22.0, 22.0, B),
            rng.uniform(-22.0, 22.0, B),
            rng.uniform(0.040, 0.220, B),
        ])
        w = rng.uniform(0.38, 0.62, B)
    elif mode == "asym_thickness":
        p = np.column_stack([
            rng.uniform(-63.0, -27.0, B),
            rng.uniform(27.0, 63.0, B),
            np.exp(rng.uniform(np.log(0.45), np.log(4.8), B)),
            np.exp(rng.uniform(np.log(0.45), np.log(4.8), B)),
            rng.uniform(75.0, 245.0, B),
            rng.uniform(75.0, 245.0, B),
            rng.uniform(-22.0, 22.0, B),
            rng.uniform(-22.0, 22.0, B),
            rng.uniform(0.040, 0.220, B),
        ])
        side = rng.random(B) < 0.5
        w = np.where(side, rng.uniform(0.35, 0.41, B), rng.uniform(0.59, 0.65, B))
    elif mode == "fibrotic_stiff":
        p = np.column_stack([
            rng.uniform(-64.5, -25.5, B),
            rng.uniform(25.5, 64.5, B),
            np.exp(rng.uniform(np.log(2.2), np.log(5.9), B)),
            np.exp(rng.uniform(np.log(2.2), np.log(5.9), B)),
            rng.uniform(65.0, 220.0, B),
            rng.uniform(65.0, 220.0, B),
            rng.uniform(-24.0, 24.0, B),
            rng.uniform(-24.0, 24.0, B),
            rng.uniform(0.060, 0.235, B),
        ])
        w = rng.uniform(0.36, 0.64, B)
    elif mode == "compliant_dyssync":
        flip = rng.random(B) < 0.5
        sh0 = np.where(flip, rng.uniform(-25.5, -6.0, B), rng.uniform(6.0, 25.5, B))
        sh1 = np.where(flip, rng.uniform(6.0, 25.5, B), rng.uniform(-25.5, -6.0, B))
        p = np.column_stack([
            rng.uniform(-60.0, -28.0, B),
            rng.uniform(28.0, 60.0, B),
            np.exp(rng.uniform(np.log(0.30), np.log(1.6), B)),
            np.exp(rng.uniform(np.log(0.30), np.log(1.6), B)),
            rng.uniform(100.0, 255.0, B),
            rng.uniform(100.0, 255.0, B),
            sh0,
            sh1,
            rng.uniform(0.032, 0.210, B),
        ])
        w = rng.uniform(0.38, 0.62, B)
    elif mode == "wide_box":
        p = np.column_stack([
            rng.uniform(-64.5, -25.5, B),
            rng.uniform(25.5, 64.5, B),
            np.exp(rng.uniform(np.log(0.32), np.log(5.8), B)),
            np.exp(rng.uniform(np.log(0.32), np.log(5.8), B)),
            rng.uniform(65.0, 255.0, B),
            rng.uniform(65.0, 255.0, B),
            rng.uniform(-25.5, 25.5, B),
            rng.uniform(-25.5, 25.5, B),
            rng.uniform(0.032, 0.238, B),
        ])
        w = rng.uniform(0.35, 0.65, B)
    else:
        raise ValueError(f"Unknown tissue mode: {mode}")

    p = np.clip(p, PARAM_LOWER[None, :], PARAM_UPPER[None, :])
    w = np.clip(w, 0.35, 0.65)
    return np.ascontiguousarray(p, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)


def _drift_std_profile(rng: np.random.Generator, T: int, profile: str, sw_lo: float, sw_hi: float) -> np.ndarray:
    idx = np.arange(T - 1, dtype=np.float64)
    if profile == "sinusoid":
        period = rng.uniform(45.0, 95.0)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        env = (0.5 + 0.5 * np.sin(2.0 * np.pi * idx / period + ph)) ** 2
    elif profile == "double_burst":
        c1 = rng.uniform(25.0, 85.0)
        c2 = rng.uniform(105.0, 170.0)
        w1 = rng.uniform(10.0, 20.0)
        w2 = rng.uniform(10.0, 20.0)
        env = np.clip(
            np.exp(-0.5 * ((idx - c1) / w1) ** 2) + np.exp(-0.5 * ((idx - c2) / w2) ** 2),
            0.0,
            1.0,
        )
    elif profile == "step_vol":
        cuts = sorted(rng.integers(25, T - 25, size=2).tolist())
        levels = rng.uniform(0.0, 1.0, size=3)
        levels[int(rng.integers(0, 3))] = 0.0
        levels[int(rng.integers(0, 3))] = 1.0
        env = np.empty(T - 1, dtype=np.float64)
        env[: cuts[0]] = levels[0]
        env[cuts[0] : cuts[1]] = levels[1]
        env[cuts[1] :] = levels[2]
    else:
        raise ValueError(f"Unknown drift profile: {profile}")
    return sw_lo + (sw_hi - sw_lo) * env


def _corrupt_observations(
    rng: np.random.Generator, clean: np.ndarray, spec: RegimeSpec
) -> np.ndarray:
    """Apply CONTRACT.md instrument corruptions independently per coupon and channel."""
    B, T, C = clean.shape
    obs = clean.copy()

    for b in range(B):
        outage_chs = (
            rng.choice(C, size=min(spec.outage_channels, C), replace=False).tolist()
            if spec.outage_channels > 0
            else []
        )
        for ch in range(C):
            y = obs[b, :, ch]

            offset = rng.uniform(-18.0, 18.0)

            sw = _drift_std_profile(rng, T, spec.drift_profile, spec.sw_lo, spec.sw_hi)
            rw = np.empty(T, dtype=np.float64)
            rw[0] = 0.0
            rw[1:] = np.cumsum(sw * rng.standard_normal(T - 1))

            n_slips = int(rng.integers(spec.n_slips_min, spec.n_slips_max + 1))
            steps = np.zeros(T, dtype=np.float64)
            if n_slips > 0:
                slip_times = rng.choice(np.arange(10, T - 10), size=n_slips, replace=False)
                for st in slip_times:
                    sign = -1.0 if rng.random() < 0.5 else 1.0
                    amp = sign * rng.uniform(spec.slip_amp_lo, spec.slip_amp_hi)
                    steps[st:] += amp

            sr = rng.uniform(spec.sr_lo, spec.sr_hi)
            readout = sr * rng.standard_normal(T)

            gross = np.zeros(T, dtype=np.float64)
            out_mask = rng.random(T) < spec.p_outlier
            out_idx = np.where(out_mask)[0]
            for oi in out_idx:
                sign = -1.0 if rng.random() < 0.5 else 1.0
                amp = sign * rng.uniform(spec.out_amp_lo, spec.out_amp_hi)
                gross[oi] += amp
                if oi + 1 < T and rng.random() < 0.20:
                    gross[oi + 1] += amp * rng.uniform(0.5, 1.1)

            y = y + offset + rw + steps + readout + gross

            miss = rng.random(T) < spec.p_scattered_miss
            if ch in outage_chs and spec.outage_len_max > 0:
                olen = int(rng.integers(spec.outage_len_min, spec.outage_len_max + 1))
                if spec.outage_systole_bias and rng.random() < 0.65:
                    start = int(rng.integers(20, min(115, T - olen - 8)))
                else:
                    start = int(rng.integers(8, T - olen - 8))
                miss[start : start + olen] = True

            if np.mean(miss) > 0.38:
                keep_idx = np.where(miss)[0]
                n_restore = int(len(keep_idx) - int(0.35 * T))
                if n_restore > 0:
                    restore = rng.choice(keep_idx, size=n_restore, replace=False)
                    miss[restore] = False

            y[miss] = np.nan
            obs[b, :, ch] = y

    return np.ascontiguousarray(obs, dtype=np.float64)


def generate_regime_batch(
    spec: RegimeSpec,
    B: int = BATCH_COUPONS,
    T: int = MEASURED_FRAMES,
    T2: int = TRANSFER_FRAMES,
    dt: float = DT_SEC,
) -> Dict[str, np.ndarray]:
    """Deterministically generate one full hidden regime batch."""
    ss = np.random.SeedSequence([MASTER_SEED, spec.idx + 101])
    s_tissue, s_kin1, s_kin2, s_corr = ss.spawn(4)
    rng_tissue = np.random.default_rng(s_tissue)
    rng_kin1 = np.random.default_rng(s_kin1)
    rng_kin2 = np.random.default_rng(s_kin2)
    rng_corr = np.random.default_rng(s_corr)

    p_true, fraction = _sample_tissue(rng_tissue, B, spec.tissue_mode)
    grad, rate = _make_kinematics(rng_kin1, B, T, dt, spec.kin_style)
    grad2, rate2 = _make_kinematics(rng_kin2, B, T2, dt, spec.transfer_style)

    clean1 = forward_stress_ref(grad, rate, p_true, fraction, dt)
    clean2 = forward_stress_ref(grad2, rate2, p_true, fraction, dt)
    observed = _corrupt_observations(rng_corr, clean1, spec)

    return {
        "grad": grad,
        "rate": rate,
        "fraction": fraction,
        "observed": observed,
        "grad2": grad2,
        "rate2": rate2,
        "p_true": p_true,
        "clean1": clean1,
        "clean2": clean2,
        "dt": np.array(dt, dtype=np.float64),
    }


def generate_invariant_suite() -> Dict[str, np.ndarray]:
    """Generate deterministic edge-case inputs for Family 7 (constitutive + shape + determinism)."""
    ss = np.random.SeedSequence([MASTER_SEED, 9001])
    rng = np.random.default_rng(ss)

    B_a, T_a = 16, 45
    grad_a, rate_a = _make_kinematics(rng, B_a, T_a, DT_SEC, "transfer_extreme")
    p_a = np.zeros((B_a, 9), dtype=np.float64)
    for b in range(B_a):
        for col in range(9):
            bit = (b >> (col % 4)) & 1
            if b == 0:
                p_a[b, col] = PARAM_LOWER[col]
            elif b == 1:
                p_a[b, col] = PARAM_UPPER[col]
            elif b == 2:
                p_a[b, col] = 0.5 * (PARAM_LOWER[col] + PARAM_UPPER[col])
            else:
                p_a[b, col] = PARAM_UPPER[col] if bit else PARAM_LOWER[col]
    w_a = np.linspace(0.35, 0.65, B_a, dtype=np.float64)
    ref_a = forward_stress_ref(grad_a, rate_a, p_a, w_a, DT_SEC)

    grad_b = np.zeros((1, 1, 3, 3), dtype=np.float64)
    rate_b = np.zeros((1, 1, 3, 3), dtype=np.float64)
    p_b = np.array([[-45.0, 45.0, 2.5, 1.8, 180.0, 210.0, -26.0, 26.0, 0.12]], dtype=np.float64)
    w_b = np.array([0.5], dtype=np.float64)
    ref_b = forward_stress_ref(grad_b, rate_b, p_b, w_b, DT_SEC)

    grad_c = np.zeros((4, 120, 3, 3), dtype=np.float64)
    rate_c = np.zeros((4, 120, 3, 3), dtype=np.float64)
    p_c = np.array([
        [-65.0, 25.0, 0.25, 6.0, 60.0, 260.0, -26.0, 26.0, 0.03],
        [-25.0, 65.0, 6.0, 0.25, 260.0, 60.0, 26.0, -26.0, 0.24],
        [-40.0, 50.0, 1.5, 3.2, 140.0, 195.0, 0.0, -12.5, 0.11],
        [-55.0, 35.0, 4.1, 0.9, 220.0, 110.0, 14.3, 3.7, 0.18],
    ], dtype=np.float64)
    w_c = np.array([0.35, 0.65, 0.42, 0.58], dtype=np.float64)
    ref_c = forward_stress_ref(grad_c, rate_c, p_c, w_c, DT_SEC)

    det_batch = generate_regime_batch(REGIME_SPECS[0], B=8, T=200, T2=80, dt=DT_SEC)

    return {
        "grad_a": grad_a, "rate_a": rate_a, "p_a": p_a, "w_a": w_a, "ref_a": ref_a,
        "grad_b": grad_b, "rate_b": rate_b, "p_b": p_b, "w_b": w_b, "ref_b": ref_b,
        "grad_c": grad_c, "rate_c": rate_c, "p_c": p_c, "w_c": w_c, "ref_c": ref_c,
        "det_grad": det_batch["grad"],
        "det_rate": det_batch["rate"],
        "det_fraction": det_batch["fraction"],
        "det_observed": det_batch["observed"],
        "det_grad2": det_batch["grad2"],
        "det_rate2": det_batch["rate2"],
        "dt": np.array(DT_SEC, dtype=np.float64),
    }
