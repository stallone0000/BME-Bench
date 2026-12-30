"""Independent hidden synthetic scalp EEG workload & two-radio measurement simulator.

Strictly implements the measurement model, burst erasure law, persistent state
dynamics, packetization, damage, circular buffer shift, and five-metric scoring
from CONTRACT.md without referencing any candidate code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import convolve1d
import torch

N_CH = 19
N_T = 800
FS = 200.0
BLOCK_T = 200
N_BLOCKS = 4
TILE_T = 50
N_TILES = 16
N_EPOCHS = 12

# Standard 10-20 channel order:
# 0:Fp1, 1:Fp2, 2:F3, 3:F4, 4:C3, 5:C4, 6:P3, 7:P4, 8:O1, 9:O2,
# 10:F7, 11:F8, 12:T3, 13:T4, 14:T5, 15:T6, 16:Fz, 17:Cz, 18:Pz
SCALP_XY = np.array([
    [-0.31,  0.95],  # Fp1
    [ 0.31,  0.95],  # Fp2
    [-0.39,  0.56],  # F3
    [ 0.39,  0.56],  # F4
    [-0.50,  0.00],  # C3
    [ 0.50,  0.00],  # C4
    [-0.39, -0.56],  # P3
    [ 0.39, -0.56],  # P4
    [-0.31, -0.95],  # O1
    [ 0.31, -0.95],  # O2
    [-0.81,  0.59],  # F7
    [ 0.81,  0.59],  # F8
    [-1.00,  0.00],  # T3
    [ 1.00,  0.00],  # T4
    [-0.81, -0.59],  # T5
    [ 0.81, -0.59],  # T6
    [ 0.00,  0.55],  # Fz
    [ 0.00,  0.00],  # Cz
    [ 0.00, -0.55],  # Pz
], dtype=np.float64)

BIPOLAR_CHAINS = (
    (0, 10, 12, 14, 8),
    (1, 11, 13, 15, 9),
    (0, 2, 4, 6, 8),
    (1, 3, 5, 7, 9),
    (16, 17, 18),
)
BIPOLAR_PAIRS = tuple(
    (chain[k], chain[k + 1])
    for chain in BIPOLAR_CHAINS
    for k in range(len(chain) - 1)
)
assert len(BIPOLAR_PAIRS) == 18

DIVISORS_800 = tuple(d for d in range(1, N_T) if N_T % d == 0)

SMOOTH_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
HP_WORDS_PER_SCALE = (4, 8, 12)
HP_PKTS_PER_SCALE = (1, 2, 3)


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    family_id: str
    widths: Tuple[int, int, int]
    d_range: Tuple[float, float]
    a_range: Tuple[float, float]
    seed: int


REGIMES: Tuple[RegimeSpec, ...] = (
    RegimeSpec("36,40,32", "regime_36_40_32_balanced", (36, 40, 32), (-0.135, 0.135), (0.0, 0.120), 2026071101),
    RegimeSpec("40,40,44", "regime_40_40_44_high_skew", (40, 40, 44), (-0.200, 0.200), (0.0, 0.085), 2026071102),
    RegimeSpec("32,36,40", "regime_32_36_40_high_loading_low_bw", (32, 36, 40), (-0.090, 0.090), (0.0, 0.175), 2026071103),
    RegimeSpec("40,32,36", "regime_40_32_36_mid_scale_bottleneck", (40, 32, 36), (-0.165, 0.165), (0.0, 0.145), 2026071104),
)

DETERMINISM_REGIME = RegimeSpec(
    "36,40,32", "determinism_and_state_isolation", (36, 40, 32), (-0.135, 0.135), (0.0, 0.120), 2026071099
)

METRIC_NAMES = ("voltage", "bipolar_slope", "rhythm", "local_peak", "representation")

CEILINGS: Dict[str, Dict[str, float]] = {
    "36,40,32": {"voltage": 138.0, "bipolar_slope": 107.5, "rhythm": 52.5, "local_peak": 401.0, "representation": 41.8},
    "40,40,44": {"voltage": 139.0, "bipolar_slope": 108.0, "rhythm": 52.6, "local_peak": 404.0, "representation": 42.1},
    "32,36,40": {"voltage": 145.0, "bipolar_slope": 113.0, "rhythm": 54.8, "local_peak": 422.0, "representation": 43.3},
    "40,32,36": {"voltage": 140.0, "bipolar_slope": 109.0, "rhythm": 53.2, "local_peak": 408.0, "representation": 42.5},
    "pooled": {"voltage": 137.0, "bipolar_slope": 106.5, "rhythm": 51.9, "local_peak": 398.0, "representation": 41.3},
    "worst_period": {"voltage": 156.0, "bipolar_slope": 122.0, "rhythm": 59.3, "local_peak": 456.0, "representation": 46.5},
}


def _spatial_weights(center_xy: np.ndarray, sigma: float) -> np.ndarray:
    d2 = np.sum((SCALP_XY - center_xy[None, :]) ** 2, axis=1)
    return np.exp(-0.5 * d2 / (sigma * sigma))


def _colored_noise(rng: np.random.Generator, n_series: int, n_t: int, exponent: float,
                   f_lo: float = 0.5, f_hi: float = 75.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_t, d=1.0 / FS)
    amp = np.zeros_like(freqs)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    amp[mask] = (freqs[mask] ** (-0.5 * exponent))
    re = rng.standard_normal((n_series, len(freqs)))
    im = rng.standard_normal((n_series, len(freqs)))
    spec = (re + 1j * im) * amp[None, :]
    spec[:, 0] = 0.0
    spec[:, -1] = spec[:, -1].real
    out = np.fft.irfft(spec, n=n_t, axis=-1)
    std = np.std(out, axis=-1, keepdims=True)
    return out / np.maximum(std, 1e-8)


def _period_profile(period_idx: int, rec_variant: int) -> Dict[str, float]:
    """Distinct clinical/physiological source mixes across the 3 four-epoch periods."""
    # Rotate profiles per recording so each recording has distinct transition patterns.
    p = (period_idx + rec_variant) % 3
    if p == 0:
        # Wakeful eyes-closed / resting: strong posterior alpha, eye blinks, mild beta, diffuse drift
        return {
            "bg": 1.00, "drift": 0.45, "delta": 0.45, "theta": 0.40,
            "alpha": 1.15, "beta": 0.42, "gamma": 0.22,
            "spindle": 0.20, "transient": 0.35, "blink": 1.10,
            "emg": 0.22, "step": 0.20, "sensor": 0.24,
        }
    elif p == 1:
        # Drowsy / N2-like + epileptiform: stronger delta/theta, central spindles, focal sharp-slow transients, electrode steps
        return {
            "bg": 1.05, "drift": 0.55, "delta": 0.95, "theta": 0.85,
            "alpha": 0.48, "beta": 0.35, "gamma": 0.18,
            "spindle": 0.95, "transient": 0.90, "blink": 0.35,
            "emg": 0.25, "step": 0.55, "sensor": 0.26,
        }
    else:
        # Active / artifact-heavy: elevated beta/gamma, intermittent EMG muscle bursts, focal transients & blinks
        return {
            "bg": 0.95, "drift": 0.40, "delta": 0.50, "theta": 0.55,
            "alpha": 0.65, "beta": 0.85, "gamma": 0.58,
            "spindle": 0.30, "transient": 0.70, "blink": 0.75,
            "emg": 0.85, "step": 0.45, "sensor": 0.30,
        }


def generate_clean_recording(rng: np.random.Generator, n_epochs: int, rec_variant: int) -> np.ndarray:
    """Generate [n_epochs, 1, 19, 800] float32 clean EEG strictly matching CONTRACT.md."""
    # Precompute spatial maps for anatomical topographies
    dist_mat = np.sqrt(np.sum((SCALP_XY[:, None, :] - SCALP_XY[None, :, :]) ** 2, axis=-1))
    bg_mix = np.exp(-0.5 * (dist_mat / 0.65) ** 2)
    bg_mix /= np.linalg.norm(bg_mix, axis=1, keepdims=True)

    # Topography templates
    w_posterior = _spatial_weights(np.array([0.0, -0.80]), 0.62)
    w_frontal = _spatial_weights(np.array([0.0, 0.72]), 0.65)
    w_central = _spatial_weights(np.array([0.0, 0.0]), 0.55)
    w_blink = np.exp(-0.5 * ((SCALP_XY[:, 1] - 0.95) / 0.42) ** 2) * np.exp(-0.5 * (SCALP_XY[:, 0] / 0.65) ** 2)
    w_emg_left = _spatial_weights(np.array([-0.92, 0.15]), 0.45)
    w_emg_right = _spatial_weights(np.array([0.92, 0.15]), 0.45)

    # Latent rhythm base frequencies & phases (continuous recording time)
    f_delta = rng.uniform(1.2, 3.0)
    f_theta = rng.uniform(4.5, 7.0)
    f_alpha = rng.uniform(9.0, 11.8)
    f_beta = rng.uniform(16.0, 24.5)
    f_gamma = rng.uniform(35.0, 58.0)

    ph_delta = rng.uniform(0, 2 * np.pi, size=3)
    ph_theta = rng.uniform(0, 2 * np.pi, size=3)
    ph_alpha = rng.uniform(0, 2 * np.pi, size=3)
    ph_beta = rng.uniform(0, 2 * np.pi, size=3)
    ph_gamma = rng.uniform(0, 2 * np.pi, size=3)

    # Random smooth spatial dipole patterns for background & rhythms
    def rand_spatial(n_comp: int, sigma: float = 0.75) -> np.ndarray:
        mats = []
        for _ in range(n_comp):
            c = rng.uniform(-0.9, 0.9, size=2)
            sign = rng.choice([-1.0, 1.0])
            w = sign * _spatial_weights(c, sigma)
            w += 0.25 * rng.standard_normal(N_CH)
            mats.append(w / (np.linalg.norm(w) + 1e-8))
        return np.stack(mats, axis=0)  # [n_comp, 19]

    sp_delta = rand_spatial(3, 0.80)
    sp_theta = rand_spatial(3, 0.70)
    sp_alpha = np.vstack([
        w_posterior / np.linalg.norm(w_posterior),
        rand_spatial(2, 0.65),
    ])
    sp_beta = np.vstack([
        w_central / np.linalg.norm(w_central),
        rand_spatial(2, 0.60),
    ])
    sp_gamma = rand_spatial(3, 0.50)

    epochs = np.empty((n_epochs, 1, N_CH, N_T), dtype=np.float32)

    for e in range(n_epochs):
        period = e // 4
        prof = _period_profile(period, rec_variant)
        t_local = np.arange(N_T, dtype=np.float64) / FS
        t_rec = (N_T * e + np.arange(N_T, dtype=np.float64)) / FS

        # 1. Spatially distributed colored background + diffuse drift
        beta_exp = rng.uniform(0.8, 1.45)
        lat_bg = _colored_noise(rng, 7, N_T, beta_exp, 0.5, 75.0)
        mix_bg = rand_spatial(7, 0.72)  # [7, 19]
        sig = prof["bg"] * (mix_bg.T @ lat_bg)  # [19, 800]

        # Diffuse slow drift (0.5..1.5 Hz)
        f_drift = rng.uniform(0.55, 1.35)
        drift_wave = np.sin(2.0 * np.pi * f_drift * t_rec + rng.uniform(0, 2 * np.pi))
        drift_wave += 0.5 * np.sin(2.0 * np.pi * (f_drift * 1.6) * t_rec + rng.uniform(0, 2 * np.pi))
        drift_spatial = 0.65 + 0.35 * rng.standard_normal(N_CH)
        sig += prof["drift"] * 0.45 * drift_spatial[:, None] * drift_wave[None, :]

        # 2. Modulated delta, theta, alpha, beta, gamma rhythms
        def add_rhythm(weight: float, f0: float, df: float, phases: np.ndarray, sp: np.ndarray):
            nonlocal sig
            for k in range(sp.shape[0]):
                fk = f0 + (k - 1) * df + rng.uniform(-0.15, 0.15)
                fm_freq = rng.uniform(0.15, 0.55)
                am_freq = rng.uniform(0.20, 0.85)
                env = 0.65 + 0.35 * np.sin(2.0 * np.pi * am_freq * t_rec + rng.uniform(0, 2 * np.pi))
                phase_mod = 0.35 * np.sin(2.0 * np.pi * fm_freq * t_rec + rng.uniform(0, 2 * np.pi))
                wave = env * np.sin(2.0 * np.pi * fk * t_rec + phases[k] + phase_mod)
                sig += (weight * 0.55 / math.sqrt(sp.shape[0])) * sp[k][:, None] * wave[None, :]

        add_rhythm(prof["delta"], f_delta, 0.45, ph_delta, sp_delta)
        add_rhythm(prof["theta"], f_theta, 0.65, ph_theta, sp_theta)
        add_rhythm(prof["alpha"], f_alpha, 0.55, ph_alpha, sp_alpha)
        add_rhythm(prof["beta"], f_beta, 2.20, ph_beta, sp_beta)
        add_rhythm(prof["gamma"], f_gamma, 5.50, ph_gamma, sp_gamma)

        # Shared coherent alpha/theta component (exercises active reference R in 7..14 Hz!)
        f_coh = rng.uniform(8.2, 12.8)
        coh_env = 0.70 + 0.30 * np.sin(2.0 * np.pi * rng.uniform(0.25, 0.70) * t_rec + rng.uniform(0, 2 * np.pi))
        coh_wave = coh_env * np.sin(2.0 * np.pi * f_coh * t_rec + rng.uniform(0, 2 * np.pi))
        coh_sp = 0.55 + 0.45 * w_posterior
        sig += (0.55 * prof["alpha"] + 0.25) * coh_sp[:, None] * coh_wave[None, :]

        # 3. Central spindle bursts (11.5..15.0 Hz)
        n_spindles = int(rng.integers(1, 4))
        for _ in range(n_spindles):
            t0 = rng.uniform(0.35, 3.65)
            dur = rng.uniform(0.18, 0.42)
            f_sp = rng.uniform(11.5, 14.8)
            env = np.exp(-0.5 * ((t_local - t0) / dur) ** 2)
            burst = env * np.sin(2.0 * np.pi * f_sp * (t_local - t0) + rng.uniform(0, 2 * np.pi))
            c_xy = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.20, 0.25)])
            sp_w = _spatial_weights(c_xy, 0.52)
            sig += prof["spindle"] * rng.uniform(0.6, 1.15) * sp_w[:, None] * burst[None, :]

        # 4. Focal sharp and slow transients (spike-wave complexes)
        n_trans = int(rng.integers(1, 4))
        for _ in range(n_trans):
            t0 = rng.uniform(0.30, 3.55)
            w_sharp = rng.uniform(0.018, 0.040)
            w_slow = rng.uniform(0.09, 0.18)
            pol = rng.choice([-1.0, 1.0])
            sharp = np.exp(-0.5 * ((t_local - t0) / w_sharp) ** 2)
            slow = -0.60 * np.exp(-0.5 * ((t_local - (t0 + 2.2 * w_sharp + 0.04)) / w_slow) ** 2)
            wave = pol * (sharp + slow)
            focal_ch = int(rng.integers(0, N_CH))
            sp_w = _spatial_weights(SCALP_XY[focal_ch], rng.uniform(0.32, 0.55))
            sig += prof["transient"] * rng.uniform(0.75, 1.45) * sp_w[:, None] * wave[None, :]

        # 5. Eye blinks (frontal deflections)
        n_blinks = int(rng.integers(1, 3)) if prof["blink"] > 0.5 else int(rng.integers(0, 2))
        for _ in range(n_blinks):
            t0 = rng.uniform(0.30, 3.60)
            w_b = rng.uniform(0.075, 0.155)
            dt = (t_local - t0) / w_b
            blink = np.exp(-0.5 * dt * dt) * (1.0 - 0.25 * np.tanh(dt))
            sig += prof["blink"] * rng.uniform(0.85, 1.65) * w_blink[:, None] * blink[None, :]

        # 6. Intermittent muscle (EMG) activity (25..72 Hz on temporal/frontal leads)
        n_emg = int(rng.integers(1, 3))
        for _ in range(n_emg):
            t0 = rng.uniform(0.35, 3.55)
            dur = rng.uniform(0.18, 0.55)
            env = np.exp(-0.5 * ((t_local - t0) / dur) ** 2)
            emg_raw = _colored_noise(rng, 2, N_T, 0.0, 26.0, 72.0)
            side_w = w_emg_left if rng.random() < 0.5 else w_emg_right
            sig += prof["emg"] * rng.uniform(0.45, 0.95) * side_w[:, None] * (env * emg_raw[0])[None, :]

        # 7. Electrode steps (abrupt impedance jump + decay on 1..2 leads)
        if rng.random() < min(0.85, 0.35 + prof["step"]):
            n_steps = int(rng.integers(1, 3))
            step_chs = rng.choice(N_CH, size=n_steps, replace=False)
            for sc in step_chs:
                t0 = rng.uniform(0.40, 3.50)
                tau = rng.uniform(0.25, 0.90)
                step_sig = np.where(t_local >= t0, np.exp(-(t_local - t0) / tau), 0.0)
                pol = rng.choice([-1.0, 1.0])
                sig[sc] += prof["step"] * pol * rng.uniform(0.55, 1.10) * step_sig

        # 8. Independent colored sensor noise
        sensor = _colored_noise(rng, N_CH, N_T, 0.30, 0.5, 75.0)
        sig += prof["sensor"] * sensor

        # Strict 0.5..75 Hz band-limitation (bins 2..300 inclusive of 800-pt rFFT)
        spec = np.fft.rfft(sig, axis=-1)
        spec[:, :2] = 0.0
        spec[:, 301:] = 0.0
        sig = np.fft.irfft(spec, n=N_T, axis=-1)

        # Center and divide by population standard deviation over all 800 samples per lead
        sig -= np.mean(sig, axis=-1, keepdims=True)
        std = np.sqrt(np.mean(sig * sig, axis=-1, keepdims=True))
        sig = sig / std

        # Safeguard against extreme outlier peaks near the 12.0 contract bound
        max_abs = float(np.max(np.abs(sig)))
        if max_abs > 10.5:
            # Smoothly blend with band-limited background if an unlikely pileup exceeded 10.5
            extra = _colored_noise(rng, N_CH, N_T, 1.0, 0.5, 75.0)
            spec_e = np.fft.rfft(extra, axis=-1)
            spec_e[:, :2] = 0.0
            spec_e[:, 301:] = 0.0
            extra = np.fft.irfft(spec_e, n=N_T, axis=-1)
            sig = 0.75 * sig + 0.66 * extra
            sig -= np.mean(sig, axis=-1, keepdims=True)
            sig /= np.sqrt(np.mean(sig * sig, axis=-1, keepdims=True))
            assert float(np.max(np.abs(sig))) <= 10.5

        x_f32 = sig.astype(np.float32)
        epochs[e, 0] = x_f32

    return epochs


def _validate_lead_mask(mask_1d: np.ndarray) -> bool:
    """Validate all CONTRACT.md mask invariants for one lead's 800 boolean flags."""
    if mask_1d.shape != (N_T,):
        return False
    # Exactly 20 NaNs in each 50-sample tile
    tile_counts = mask_1d.reshape(N_TILES, TILE_T).sum(axis=1)
    if not np.all(tile_counts == 20):
        return False
    # Maximal consecutive runs (bursts)
    idx = 0
    while idx < N_T:
        if mask_1d[idx]:
            start = idx
            while idx < N_T and mask_1d[idx]:
                idx += 1
            end = idx  # exclusive
            length = end - start
            crosses_50 = (start // TILE_T) != ((end - 1) // TILE_T)
            if length < 3:
                return False
            if crosses_50:
                if length > 10:
                    return False
            else:
                if length > 8:
                    return False
        else:
            idx += 1
    # Non-periodic: no lead's 800 flags consist of >=2 identical copies of a shorter pattern
    for d in DIVISORS_800:
        pat = mask_1d[:d]
        if np.array_equal(mask_1d, np.tile(pat, N_T // d)):
            return False
    return True


def _sample_tile_mask(rng: np.random.Generator, geom: int) -> np.ndarray:
    """Draw one 50-sample tile mask with exactly 20 True (NaN) entries from geometry 0..3."""
    tile = np.zeros(TILE_T, dtype=bool)
    if geom == 0:
        base = (4, 4, 4, 4, 4) if rng.integers(0, 2) == 0 else (3, 4, 4, 4, 5)
        bursts = rng.permutation(base)
        gaps = 1 + rng.multinomial(24, [1.0 / 6.0] * 6)
        pos = int(gaps[0])
        for b_len, g_next in zip(bursts, gaps[1:]):
            tile[pos:pos + int(b_len)] = True
            pos += int(b_len) + int(g_next)
    elif geom == 1:
        base = (5, 5, 5, 5) if rng.integers(0, 2) == 0 else (4, 5, 5, 6)
        bursts = rng.permutation(base)
        gaps = 1 + rng.multinomial(25, [1.0 / 5.0] * 5)
        pos = int(gaps[0])
        for b_len, g_next in zip(bursts, gaps[1:]):
            tile[pos:pos + int(b_len)] = True
            pos += int(b_len) + int(g_next)
    elif geom == 2:
        bursts = rng.permutation((6, 7, 7))
        gaps = 1 + rng.multinomial(26, [1.0 / 4.0] * 4)
        pos = int(gaps[0])
        for b_len, g_next in zip(bursts, gaps[1:]):
            tile[pos:pos + int(b_len)] = True
            pos += int(b_len) + int(g_next)
    elif geom == 3:
        e_left = int(rng.integers(3, 5))
        e_right = int(rng.integers(3, 5))
        rem = 20 - e_left - e_right
        pairs = [(b1, rem - b1) for b1 in range(5, 9) if 5 <= rem - b1 <= 8]
        b1, b2 = pairs[int(rng.integers(0, len(pairs)))]
        gaps = 1 + rng.multinomial(27, [1.0 / 3.0] * 3)
        pos = 0
        tile[pos:pos + e_left] = True
        pos += e_left + int(gaps[0])
        tile[pos:pos + b1] = True
        pos += b1 + int(gaps[1])
        tile[pos:pos + b2] = True
        pos += b2 + int(gaps[2])
        tile[pos:pos + e_right] = True
        pos += e_right
        assert pos == TILE_T
    else:
        raise ValueError(f"Unknown geometry {geom}")
    assert int(tile.sum()) == 20
    return tile


def generate_epoch_mask(rng: np.random.Generator) -> np.ndarray:
    """Generate [1, 19, 800] boolean NaN mask matching CONTRACT.md exact burst & sharing law."""
    mask = np.zeros((N_CH, N_T), dtype=bool)
    for c in range(N_CH):
        while True:
            geom = int(rng.integers(0, 4))
            tiles = [_sample_tile_mask(rng, geom) for _ in range(N_TILES)]
            lead_mask = np.concatenate(tiles, axis=0)
            if _validate_lead_mask(lead_mask):
                mask[c] = lead_mask
                break

    # Multi-lead sharing in 4 distinct uniformly sampled intervals
    shared_intervals = rng.choice(N_TILES, size=4, replace=False)
    for j in shared_intervals:
        m = int(rng.integers(2, 6))  # uniform in 2..5
        leads = rng.choice(N_CH, size=m, replace=False)
        src = int(leads[0])
        s0, s1 = int(j) * TILE_T, (int(j) + 1) * TILE_T
        src_tile = mask[src, s0:s1].copy()
        for dst in leads[1:]:
            cand = mask[int(dst)].copy()
            cand[s0:s1] = src_tile
            if _validate_lead_mask(cand):
                mask[int(dst)] = cand

    for c in range(N_CH):
        assert _validate_lead_mask(mask[c])
    return mask[None, :, :]


def _hp_slot_map(b: int) -> List[Tuple[int, int, int]]:
    """Map logical high-precision slot 0..10 in block b to (scale_g, patch_j, word_start)."""
    slots: List[Tuple[int, int, int]] = []
    # g=0: 4 patches per block, 1 HP packet (words 0:4) per patch
    for pj in range(4 * b, 4 * b + 4):
        slots.append((0, pj, 0))
    # g=1: 2 patches per block, 2 HP packets (0:4, 4:8) per patch
    for pj in range(2 * b, 2 * b + 2):
        slots.append((1, pj, 0))
        slots.append((1, pj, 4))
    # g=2: 1 patch per block, 3 HP packets (0:4, 4:8, 8:12)
    slots.append((2, b, 0))
    slots.append((2, b, 4))
    slots.append((2, b, 8))
    assert len(slots) == 11
    return slots


def _bandpass_800(x: np.ndarray, bin_lo: int, bin_hi: int) -> np.ndarray:
    spec = np.fft.rfft(x, axis=-1)
    spec[..., :bin_lo] = 0.0
    spec[..., bin_hi + 1:] = 0.0
    return np.fft.irfft(spec, n=N_T, axis=-1)


@dataclass
class EpochPackage:
    epoch_idx: int
    x_clean: np.ndarray  # [1, 19, 800] float32
    mask: np.ndarray     # [1, 19, 800] bool (True = NaN)
    received: np.ndarray # [1, 19, 800] float32 with NaNs
    indices: Tuple[np.ndarray, np.ndarray, np.ndarray]
    side: Tuple[np.ndarray, np.ndarray, np.ndarray]
    sigma: Tuple[np.ndarray, np.ndarray, np.ndarray]


def simulate_recording(
    regime: RegimeSpec,
    pristine_instrument: torch.nn.Module,
    n_epochs: int = N_EPOCHS,
    rec_variant: int = 0,
) -> List[EpochPackage]:
    """Generate a complete recording of n_epochs with exact persistent states H and G."""
    rng = np.random.default_rng(regime.seed)
    clean_epochs = generate_clean_recording(rng, n_epochs, rec_variant)

    H = np.zeros((1, N_CH, N_T), dtype=np.float64)
    G = np.zeros((N_CH, N_BLOCKS), dtype=np.float64)
    d_prev = np.zeros((N_CH, N_BLOCKS), dtype=np.float64)
    a_prev = np.zeros((N_CH, N_BLOCKS), dtype=np.float64)

    d_lo, d_hi = regime.d_range
    a_lo, a_hi = regime.a_range
    widths = regime.widths

    packages: List[EpochPackage] = []

    for e in range(n_epochs):
        x_clean = clean_epochs[e]  # [1, 19, 800] float32
        x_f64 = x_clean.astype(np.float64)

        # Burst erasure mask
        mask = generate_epoch_mask(rng)
        received = x_clean.copy()
        received[mask] = np.nan

        # Acquisition scalars d and a
        d_fresh = rng.uniform(d_lo, d_hi, size=(N_CH, N_BLOCKS))
        a_fresh = rng.uniform(a_lo, a_hi, size=(N_CH, N_BLOCKS))
        if e in (0, 4, 8):
            d_cur = d_fresh
            a_cur = a_fresh
        else:
            reset_lead = rng.random(N_CH) < 0.18
            d_cur = np.where(reset_lead[:, None], d_fresh, 0.70 * d_prev + 0.30 * d_fresh)
            a_cur = np.where(reset_lead[:, None], a_fresh, 0.70 * a_prev + 0.30 * a_fresh)
        d_prev = d_cur
        a_prev = a_cur

        # Step 1: Smooth X per 200-sample block with [1,4,6,4,1]/16, reflect endpoint repetition
        x_blk = x_f64[0].reshape(N_CH, N_BLOCKS, BLOCK_T)
        U = convolve1d(x_blk, SMOOTH_KERNEL, axis=-1, mode="reflect")

        # Step 2: Timing skew d & contact loading a with endpoint repetition
        U_left = np.concatenate([U[:, :, :1], U[:, :, :-1]], axis=-1)
        U_right = np.concatenate([U[:, :, 1:], U[:, :, -1:]], axis=-1)
        V = (
            U
            + d_cur[:, :, None] * (U_right - U_left) / 2.0
            + a_cur[:, :, None] * (U_right + U_left - 2.0 * U - 0.45 * U)
        )

        # Step 3: Shared active reference R (200-pt rFFT bins 7..14 inclusive)
        mean_V = np.mean(V, axis=0)  # [4, 200]
        spec_C = np.fft.rfft(mean_V, axis=-1)
        spec_C[:, :7] = 0.0
        spec_C[:, 15:] = 0.0
        C = np.fft.irfft(spec_C, n=BLOCK_T, axis=-1)
        R = 0.68 * np.tanh(C / 0.8)  # [4, 200]

        # Step 4: Cancellation, persistent states H, G, and asinh compressor
        H_blk = H[0].reshape(N_CH, N_BLOCKS, BLOCK_T)
        W = V - (0.90 + a_cur[:, :, None]) * R[None, :, :] - H_blk
        q = 0.55 + G  # [19, 4]
        F_blk = np.arcsinh(q[:, :, None] * W) / q[:, :, None]
        F = np.ascontiguousarray(F_blk.reshape(1, N_CH, N_T).astype(np.float32))

        # Step 5: State updates AFTER transmission
        x_diff = x_f64 - np.mean(x_f64, axis=1, keepdims=True)
        P_val = _bandpass_800(x_diff, 16, 64)
        H = 0.62 * H + 0.19 * P_val
        G = 0.70 * G + 0.30 * np.mean((V * V) / (1.0 + V * V), axis=-1)

        # Step 6: Noiseless multi-scale features via untouched frozen patch_embed
        with torch.no_grad():
            z_list = pristine_instrument.patch_embed(torch.from_numpy(F))

        # Transmission: indices, sigma, base Gaussian noise
        indices_list: List[np.ndarray] = []
        sigma_list: List[np.ndarray] = []
        side_list: List[np.ndarray] = []

        for g in range(3):
            K_g = widths[g]
            hp_pkts = HP_PKTS_PER_SCALE[g]
            n_pkts = K_g // 4
            assert K_g % 4 == 0

            idx_g = rng.permutation(64)[:K_g].astype(np.int64)
            pkt_sig = np.empty(n_pkts, dtype=np.float64)
            pkt_sig[:hp_pkts] = rng.uniform(5e-6, 8e-6, size=hp_pkts)
            pkt_sig[hp_pkts:] = rng.uniform(0.004, 0.007, size=n_pkts - hp_pkts)
            sig_g = np.repeat(pkt_sig, 4).astype(np.float64)

            feat_g = z_list[g].detach().cpu().numpy()[..., idx_g].astype(np.float64)
            noisy_g = (feat_g + rng.normal(0.0, sig_g[None, None, None, :], size=feat_g.shape)).astype(np.float32)

            indices_list.append(idx_g)
            sigma_list.append(sig_g)
            side_list.append(noisy_g)

        # Packet damage
        p_lp_dmg = float(rng.uniform(0.10, 0.20))

        # High-precision damage: exactly 2 of 11 packets per lead & block
        for c in range(N_CH):
            for b in range(N_BLOCKS):
                slots = _hp_slot_map(b)
                dmg_slots = rng.choice(11, size=2, replace=False)
                for u in dmg_slots:
                    g, pj, w0 = slots[int(u)]
                    cur = side_list[g][0, c, pj, w0:w0 + 4].astype(np.float64)
                    cur = cur + rng.normal(0.0, 0.22, size=4)
                    side_list[g][0, c, pj, w0:w0 + 4] = cur.astype(np.float32)

        # Low-precision damage: independent Bernoulli(p_lp_dmg) per 4-word packet
        for g in range(3):
            hp_pkts = HP_PKTS_PER_SCALE[g]
            n_pkts = widths[g] // 4
            n_patches = side_list[g].shape[2]
            dmg_flags = rng.random((N_CH, n_patches, n_pkts - hp_pkts)) < p_lp_dmg
            coords = np.argwhere(dmg_flags)
            for c, pj, rel_p in coords:
                w0 = (hp_pkts + int(rel_p)) * 4
                cur = side_list[g][0, int(c), int(pj), w0:w0 + 4].astype(np.float64)
                cur = cur + rng.normal(0.0, 0.22, size=4)
                side_list[g][0, int(c), int(pj), w0:w0 + 4] = cur.astype(np.float32)

        # Circular buffer shift on the 11 high-precision packets per lead & block
        for c in range(N_CH):
            for b in range(N_BLOCKS):
                slots = _hp_slot_map(b)
                s = int(rng.integers(0, 11))
                logical_pkts = [
                    side_list[g][0, c, pj, w0:w0 + 4].copy()
                    for (g, pj, w0) in slots
                ]
                for i in range(11):
                    dst_slot = (i + s) % 11
                    g_dst, pj_dst, w0_dst = slots[dst_slot]
                    side_list[g_dst][0, c, pj_dst, w0_dst:w0_dst + 4] = logical_pkts[i]

        packages.append(
            EpochPackage(
                epoch_idx=e,
                x_clean=x_clean,
                mask=mask,
                received=received,
                indices=(indices_list[0], indices_list[1], indices_list[2]),
                side=(
                    np.ascontiguousarray(side_list[0]),
                    np.ascontiguousarray(side_list[1]),
                    np.ascontiguousarray(side_list[2]),
                ),
                sigma=(sigma_list[0], sigma_list[1], sigma_list[2]),
            )
        )

    return packages


def score_epoch(
    x_clean: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    pristine_instrument: torch.nn.Module,
) -> Dict[str, float]:
    """Compute all five CONTRACT.md fidelity errors (in raw units; multiply by 1e6 for millionths)."""
    D = y_pred.astype(np.float64) - x_clean.astype(np.float64)  # [1, 19, 800]

    # 1. Voltage: mean abs D on missing M only
    voltage = float(np.mean(np.abs(D[mask])))

    # 2. Bipolar slope across 18 adjacent longitudinal pairs, t=0..798
    D2 = D[0]  # [19, 800]
    bipolar_vals = []
    for u, v in BIPOLAR_PAIRS:
        B = D2[u] - D2[v]
        bipolar_vals.append(np.abs(B[1:] - B[:-1]))
    bipolar_slope = float(np.mean(np.stack(bipolar_vals, axis=0)))

    # 3. Rhythm: 8..30 Hz component of D (bins 32..120 inclusive)
    D_rhy = _bandpass_800(D, 32, 120)
    rhythm = float(np.mean(np.abs(D_rhy)))

    # 4. Local peak: mean over leads and 16 aligned 50-sample tiles of max abs D
    local_peak = float(np.mean(np.max(np.abs(D2).reshape(N_CH, N_TILES, TILE_T), axis=-1)))

    # 5. Representation: full frozen Instrument(800) codes weighted by X's scale weights
    x_t = torch.from_numpy(np.ascontiguousarray(x_clean.astype(np.float32)))
    y_t = torch.from_numpy(np.ascontiguousarray(y_pred.astype(np.float32)))
    with torch.no_grad():
        codes_x, weights_x = pristine_instrument(x_t)
        codes_y, _ = pristine_instrument(y_t)
    w = weights_x[0].detach().cpu().numpy().astype(np.float64)
    rep = 0.0
    for g in range(3):
        cx = codes_x[g].detach().cpu().numpy().astype(np.float64)
        cy = codes_y[g].detach().cpu().numpy().astype(np.float64)
        rep += float(w[g]) * float(np.mean(np.abs(cy - cx)))

    return {
        "voltage": voltage,
        "bipolar_slope": bipolar_slope,
        "rhythm": rhythm,
        "local_peak": local_peak,
        "representation": rep,
    }
