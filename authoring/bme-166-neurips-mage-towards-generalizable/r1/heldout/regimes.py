"""Independent hidden clinical/physical EEG workload generator for blind verification."""
from __future__ import annotations

import numpy as np
import torch

N_CHANNELS = 19
N_SAMPLES = 800
FS = 200.0
SCALES = (50, 100, 200)
HI_WORDS = (4, 8, 12)
DAMAGE_STD = 0.22

T_GRID = np.arange(N_SAMPLES, dtype=np.float64) / FS
FREQS = np.arange(N_SAMPLES // 2 + 1, dtype=np.float64) * (FS / N_SAMPLES)
BAND_MASK = (FREQS >= 0.5) & (FREQS <= 75.0)

# Approximate normalized 2D scalp coordinates for standard 10-20 leads:
# Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz
CH_POS = np.array([
    [-0.31,  0.95], [ 0.31,  0.95],
    [-0.45,  0.48], [ 0.45,  0.48],
    [-0.55,  0.00], [ 0.55,  0.00],
    [-0.45, -0.48], [ 0.45, -0.48],
    [-0.31, -0.95], [ 0.31, -0.95],
    [-0.81,  0.59], [ 0.81,  0.59],
    [-1.00,  0.00], [ 1.00,  0.00],
    [-0.81, -0.59], [ 0.81, -0.59],
    [ 0.00,  0.50], [ 0.00,  0.00], [ 0.00, -0.50],
], dtype=np.float64)

# 12 workloads across 6 distinct clinical/physical EEG families
# (id, family, description, sigma_hi, p_dam, burst_style)
REGIME_SPECS = [
    ("R01", "F1_epileptiform", "focal_interictal_spikes", 5.0e-6, 0.18, "burst_4_6"),
    ("R02", "F1_epileptiform", "generalized_spike_wave", 6.1e-6, 0.14, "straddle_6_10"),
    ("R03", "F2_rhythms",      "alpha_beta_chirp_spindle", 5.5e-6, 0.12, "three_6_8"),
    ("R04", "F2_rhythms",      "theta_gamma_pac_mu_erd", 6.9e-6, 0.19, "five_4"),
    ("R05", "F3_sleep_icu",    "k_complex_slow_wave", 5.8e-6, 0.15, "straddle_6_10"),
    ("R06", "F3_sleep_icu",    "burst_suppression_icu", 6.4e-6, 0.17, "three_6_8"),
    ("R07", "F4_spectral",     "high_beta_gamma_active", 5.1e-6, 0.20, "five_4"),
    ("R08", "F4_spectral",     "steep_slowing_anesthesia", 7.4e-6, 0.11, "three_6_8"),
    ("R09", "F5_artifacts",    "ocular_blink_alpha", 6.0e-6, 0.16, "burst_4_6"),
    ("R10", "F5_artifacts",    "electrode_pop_het_snr", 5.3e-6, 0.10, "five_4"),
    ("R11", "F6_adversarial",  "boundary_straddle_unsort", 6.6e-6, 0.18, "straddle_6_10"),
    ("R12", "F6_adversarial",  "coincident_homologous", 5.6e-6, 0.13, "burst_4_6"),
]


def _make_lead_field(rng: np.random.Generator, centers, widths, signs=None) -> np.ndarray:
    n_src = len(centers)
    L = np.zeros((N_CHANNELS, n_src), dtype=np.float64)
    for k in range(n_src):
        c = np.asarray(centers[k], dtype=np.float64)
        d2 = np.sum((CH_POS - c[None, :]) ** 2, axis=1)
        topo = np.exp(-d2 / (2.0 * widths[k] ** 2))
        if signs is not None and signs[k] == "dipole":
            theta = rng.uniform(0.0, 2.0 * np.pi)
            proj = (CH_POS[:, 0] - c[0]) * np.cos(theta) + (CH_POS[:, 1] - c[1]) * np.sin(theta)
            topo = topo * (0.4 + 1.2 * proj)
        topo += 0.08 * rng.standard_normal(N_CHANNELS)
        L[:, k] = topo / (np.linalg.norm(topo) + 1e-12)
    return L


def _colored_noise(rng: np.random.Generator, shape, exp_alpha: float) -> np.ndarray:
    spec = np.zeros(shape[:-1] + (N_SAMPLES // 2 + 1,), dtype=np.complex128)
    amp = np.zeros_like(FREQS)
    amp[BAND_MASK] = FREQS[BAND_MASK] ** (-exp_alpha)
    n_bins = int(BAND_MASK.sum())
    re = rng.standard_normal(shape[:-1] + (n_bins,))
    im = rng.standard_normal(shape[:-1] + (n_bins,))
    spec[..., BAND_MASK] = amp[BAND_MASK] * (re + 1j * im)
    x = np.fft.irfft(spec, n=N_SAMPLES, axis=-1)
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / (np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + 1e-12)
    return x


def _bandlimit_and_standardize(x: np.ndarray) -> np.ndarray:
    spec = np.fft.rfft(x.astype(np.float64), n=N_SAMPLES, axis=-1)
    spec[..., ~BAND_MASK] = 0.0
    clean = np.fft.irfft(spec, n=N_SAMPLES, axis=-1)
    clean = clean - clean.mean(axis=-1, keepdims=True)
    std = np.sqrt(np.mean(clean ** 2, axis=-1, keepdims=True))
    clean = clean / np.maximum(std, 1e-12)
    return np.ascontiguousarray(clean.astype(np.float32))


def smooth_second_stream(x: np.ndarray) -> np.ndarray:
    """Blockwise centered filter, reflecting with endpoint repetition."""
    B, C, T = x.shape
    if T != N_SAMPLES:
        raise ValueError(f"Expected T={N_SAMPLES}, got {T}")
    xb = x.astype(np.float64).reshape(B, C, 4, 200)
    padded = np.concatenate(
        [xb[..., 1:2], xb[..., 0:1], xb, xb[..., 199:200], xb[..., 198:199]],
        axis=-1,
    )
    f64 = (
        1.0 * padded[..., 0:200]
        + 4.0 * padded[..., 1:201]
        + 6.0 * padded[..., 2:202]
        + 4.0 * padded[..., 3:203]
        + 1.0 * padded[..., 4:204]
    ) / 16.0
    return np.ascontiguousarray(f64.reshape(B, C, N_SAMPLES))


def _make_burst_mask_1d(rng: np.random.Generator, style: str) -> np.ndarray:
    """Return bool mask [800] with exactly 20 True in every [50j, 50j+50)."""
    mask = np.zeros(N_SAMPLES, dtype=bool)
    if style == "burst_4_6":
        choices = ([5, 5, 5, 5], [4, 6, 4, 6], [4, 5, 5, 6])
        for j in range(16):
            lens = list(choices[int(rng.integers(0, len(choices)))])
            rng.shuffle(lens)
            gaps = rng.multinomial(27, [0.25, 0.25, 0.25, 0.25])
            pos = int(gaps[0])
            for bi, bl in enumerate(lens):
                mask[50 * j + pos : 50 * j + pos + bl] = True
                pos += bl + (int(gaps[bi + 1]) + 1 if bi < 3 else 0)
    elif style == "straddle_6_10":
        for j in range(16):
            ll = int(rng.integers(3, 6))
            lr = int(rng.integers(3, 6))
            rem = 20 - ll - lr
            l1 = rem // 2
            l2 = rem - l1
            mask[50 * j : 50 * j + ll] = True
            mask[50 * j + (50 - lr) : 50 * j + 50] = True
            avail = 50 - ll - lr - l1 - l2 - 3
            g = rng.multinomial(avail, [1.0 / 3.0] * 3)
            s1 = ll + 1 + int(g[0])
            s2 = s1 + l1 + 1 + int(g[1])
            mask[50 * j + s1 : 50 * j + s1 + l1] = True
            mask[50 * j + s2 : 50 * j + s2 + l2] = True
    elif style == "three_6_8":
        choices = ([6, 7, 7], [5, 7, 8], [6, 6, 8])
        for j in range(16):
            lens = list(choices[int(rng.integers(0, len(choices)))])
            rng.shuffle(lens)
            g = rng.multinomial(28, [0.25, 0.25, 0.25, 0.25])
            pos = int(g[0])
            for bi, bl in enumerate(lens):
                mask[50 * j + pos : 50 * j + pos + bl] = True
                pos += bl + (int(g[bi + 1]) + 1 if bi < 2 else 0)
    elif style == "five_4":
        choices = ([4, 4, 4, 4, 4], [3, 4, 4, 4, 5], [3, 3, 4, 5, 5])
        for j in range(16):
            lens = list(choices[int(rng.integers(0, len(choices)))])
            rng.shuffle(lens)
            g = rng.multinomial(26, [0.2, 0.2, 0.2, 0.2, 0.2])
            pos = int(g[0])
            for bi, bl in enumerate(lens):
                mask[50 * j + pos : 50 * j + pos + bl] = True
                pos += bl + (int(g[bi + 1]) + 1 if bi < 4 else 0)
    else:
        raise ValueError(f"Unknown burst style: {style}")

    if not np.all(mask.reshape(16, 50).sum(axis=1) == 20):
        raise RuntimeError("Burst mask invariant violated")
    return mask


def generate_clean_eeg(rid: str, seed: int, batch_size: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.zeros((batch_size, N_CHANNELS, N_SAMPLES), dtype=np.float64)
    t = T_GRID

    for b in range(batch_size):
        if rid == "R01":
            L = _make_lead_field(
                rng,
                [[-0.9, 0.2], [0.85, 0.3], [0.0, -0.7], [-0.4, 0.5], [0.4, -0.4]],
                [0.45, 0.45, 0.65, 0.70, 0.70],
                ["dipole", "dipole", None, None, None],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.35) * 0.85
            for k in (0, 1):
                for _ in range(int(rng.integers(3, 6))):
                    tc = rng.uniform(0.25, 3.75)
                    w = rng.uniform(0.014, 0.028)
                    amp = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.5)
                    src[k] += amp * np.exp(-0.5 * ((t - tc) / w) ** 2)
                    src[k] += -0.45 * amp * np.exp(-0.5 * ((t - (tc + 0.11)) / 0.085) ** 2)
            f0 = rng.uniform(8.5, 11.5)
            am = 0.65 + 0.35 * np.sin(2 * np.pi * 0.4 * t + rng.uniform(0, 2 * np.pi))
            src[2] += 0.9 * am * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.10 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.15)
        elif rid == "R02":
            L = _make_lead_field(
                rng, [[0.0, 0.45], [-0.35, 0.5], [0.35, 0.5], [0.0, -0.5]], [0.85, 0.7, 0.7, 0.8]
            )
            src = _colored_noise(rng, (4, N_SAMPLES), 1.45) * 0.70
            f_sw = rng.uniform(2.7, 3.4)
            env = np.clip(0.3 + 0.9 * np.sin(np.pi * t / 4.0) ** 1.5, 0.2, 1.2)
            sw = np.zeros(N_SAMPLES, dtype=np.float64)
            period = 1.0 / f_sw
            t_cur = rng.uniform(0.1, period)
            while t_cur < 3.9:
                sw += 2.3 * np.exp(-0.5 * ((t - t_cur) / 0.022) ** 2)
                sw -= 1.3 * np.exp(-0.5 * ((t - (t_cur + 0.11)) / 0.07) ** 2)
                t_cur += period * rng.uniform(0.95, 1.05)
            src[0] += env * sw
            src[1] += 0.6 * env * np.sin(2 * np.pi * f_sw * t + rng.uniform(0, 2 * np.pi))
            src[2] += 0.5 * np.sin(2 * np.pi * rng.uniform(14.0, 22.0) * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R03":
            L = _make_lead_field(
                rng,
                [[0.0, -0.85], [-0.4, -0.7], [0.4, -0.7], [0.0, 0.1], [0.0, 0.65]],
                [0.6, 0.55, 0.55, 0.65, 0.65],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.40) * 0.65
            f_a = rng.uniform(8.5, 10.5)
            df_a = rng.uniform(-1.2, 1.5)
            ph = 2 * np.pi * (f_a * t + 0.5 * df_a * (t ** 2) / 4.0) + rng.uniform(0, 2 * np.pi)
            am = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(0.3, 0.9) * t + rng.uniform(0, 2 * np.pi))
            src[0] += 1.4 * am * np.sin(ph)
            src[1] += 1.0 * am * np.sin(ph + 0.35)
            src[2] += 1.0 * am * np.sin(ph - 0.35)
            for _ in range(2):
                tc = rng.uniform(0.6, 3.4)
                f_sp = rng.uniform(12.0, 14.8)
                src[3] += 1.5 * np.exp(-0.5 * ((t - tc) / 0.32) ** 2) * np.sin(2 * np.pi * f_sp * t + rng.uniform(0, 2 * np.pi))
            f_b = rng.uniform(18.0, 26.0)
            src[4] += 0.75 * (0.6 + 0.4 * np.cos(2 * np.pi * 0.7 * t)) * np.sin(2 * np.pi * f_b * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.08 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R04":
            L = _make_lead_field(
                rng,
                [[0.0, 0.45], [-0.55, 0.0], [0.55, 0.0], [-0.3, -0.7], [0.3, -0.7]],
                [0.65, 0.5, 0.5, 0.65, 0.65],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.35) * 0.70
            f_th = rng.uniform(5.0, 7.0)
            th = np.sin(2 * np.pi * f_th * t + rng.uniform(0, 2 * np.pi))
            f_gm = rng.uniform(36.0, 52.0)
            pac = 0.55 * (0.5 * (1.0 + th)) ** 2 * np.sin(2 * np.pi * f_gm * t + rng.uniform(0, 2 * np.pi))
            src[0] += 1.1 * th + pac
            erd = 1.0 - 0.75 * np.exp(-0.5 * ((t - rng.uniform(1.3, 2.7)) / 0.45) ** 2)
            f_mu = rng.uniform(9.2, 11.2)
            ph_mu = 2 * np.pi * (f_mu * t + 0.3 * np.sin(2 * np.pi * 0.3 * t)) + rng.uniform(0, 2 * np.pi)
            src[1] += 1.1 * erd * (np.sin(ph_mu) + 0.35 * np.sin(2 * ph_mu + 0.5))
            src[2] += 1.0 * (1.1 - 0.5 * erd) * (np.sin(ph_mu + 1.0) + 0.3 * np.sin(2 * ph_mu))
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R05":
            L = _make_lead_field(
                rng,
                [[0.0, 0.25], [0.0, 0.0], [0.0, -0.4], [-0.5, 0.3], [0.5, 0.3]],
                [0.75, 0.6, 0.7, 0.7, 0.7],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.60) * 0.85
            for _ in range(2):
                tc = rng.uniform(0.7, 3.2)
                src[0] += -2.7 * np.exp(-0.5 * ((t - tc) / 0.075) ** 2) + 1.9 * np.exp(-0.5 * ((t - (tc + 0.22)) / 0.16) ** 2)
                src[1] += 0.9 * np.exp(-0.5 * ((t - (tc + 0.45)) / 0.28) ** 2) * np.sin(2 * np.pi * 13.2 * t + rng.uniform(0, 2 * np.pi))
            tv = rng.uniform(0.5, 3.5)
            src[1] += -2.1 * np.exp(-0.5 * ((t - tv) / 0.035) ** 2)
            sig = L @ src + 0.08 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.3)
        elif rid == "R06":
            L = _make_lead_field(
                rng,
                [[0.0, 0.0], [-0.5, 0.4], [0.5, 0.4], [-0.5, -0.5], [0.5, -0.5]],
                [0.8, 0.65, 0.65, 0.65, 0.65],
            )
            bg = _colored_noise(rng, (5, N_SAMPLES), 1.40) * 0.25
            env = np.full(N_SAMPLES, 0.12, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                tc = rng.uniform(0.7, 3.3)
                w = rng.uniform(0.28, 0.55)
                env += 1.6 * np.exp(-0.5 * ((t - tc) / w) ** 4)
            burst_sig = _colored_noise(rng, (5, N_SAMPLES), 1.25)
            for k in range(5):
                f_b = rng.uniform(6.0, 22.0)
                burst_sig[k] += 0.7 * np.sin(2 * np.pi * f_b * t + rng.uniform(0, 2 * np.pi))
            src = bg + env[None, :] * burst_sig
            sig = L @ src + 0.06 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R07":
            L = _make_lead_field(
                rng,
                [[-0.9, 0.1], [0.9, 0.1], [0.0, 0.5], [0.0, -0.6], [-0.4, -0.2], [0.4, -0.2]],
                [0.5, 0.5, 0.65, 0.65, 0.6, 0.6],
            )
            src = _colored_noise(rng, (6, N_SAMPLES), 1.30) * 0.85
            for k in (0, 1, 2):
                fg1 = rng.uniform(24.0, 38.0)
                fg2 = rng.uniform(42.0, 64.0)
                e1 = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 1.3) * t + rng.uniform(0, 2 * np.pi))
                src[k] += 0.55 * e1 * np.sin(2 * np.pi * fg1 * t + rng.uniform(0, 2 * np.pi))
                src[k] += 0.35 * (1.0 - 0.5 * e1) * np.sin(2 * np.pi * fg2 * t + rng.uniform(0, 2 * np.pi))
            src[3] += 0.85 * np.sin(2 * np.pi * rng.uniform(9.0, 11.5) * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R08":
            L = _make_lead_field(
                rng, [[0.0, 0.65], [-0.4, 0.55], [0.4, 0.55], [0.0, -0.35]], [0.8, 0.7, 0.7, 0.85]
            )
            src = _colored_noise(rng, (4, N_SAMPLES), 1.85)
            f_fa = rng.uniform(9.5, 12.0)
            src[0] += 0.9 * (0.7 + 0.3 * np.sin(2 * np.pi * 0.35 * t)) * np.sin(2 * np.pi * f_fa * t + rng.uniform(0, 2 * np.pi))
            src[3] += 0.8 * np.sin(2 * np.pi * rng.uniform(1.0, 2.5) * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.06 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.5)
        elif rid == "R09":
            L = _make_lead_field(
                rng,
                [[-0.25, 0.95], [0.25, 0.95], [0.0, -0.85], [-0.6, 0.0], [0.6, 0.0]],
                [0.55, 0.55, 0.65, 0.65, 0.65],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.40) * 0.75
            for _ in range(int(rng.integers(2, 4))):
                tc = rng.uniform(0.4, 3.6)
                dt = t - tc
                blink = np.where(dt >= 0.0, np.exp(-0.5 * (dt / 0.095) ** 2), np.exp(-0.5 * (dt / 0.045) ** 2))
                amp = rng.uniform(2.4, 3.8)
                src[0] += amp * blink
                src[1] += amp * rng.uniform(0.85, 1.15) * blink
            fa = rng.uniform(8.8, 11.2)
            src[2] += 1.2 * (0.6 + 0.4 * np.cos(2 * np.pi * 0.5 * t)) * np.sin(2 * np.pi * fa * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R10":
            L = _make_lead_field(
                rng,
                [[0.0, 0.4], [0.0, -0.5], [-0.6, 0.0], [0.6, 0.0], [0.0, 0.0]],
                [0.7, 0.7, 0.65, 0.65, 0.75],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.45) * 0.85
            for k, f0 in enumerate((6.5, 10.2, 16.0, 11.0, 21.0)):
                src[k] += 0.7 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
            sig = L @ src
            noise = _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
            noisy_chs = set(int(c) for c in rng.choice(N_CHANNELS, 3, replace=False))
            for c in range(N_CHANNELS):
                sig[c] += (0.35 if c in noisy_chs else 0.08) * noise[c]
            for c in list(noisy_chs)[:2]:
                tc = rng.uniform(0.5, 3.5)
                dt = np.maximum(0.0, t - tc)
                sig[c] += (t >= tc) * rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.0) * np.exp(-dt / 0.14) * np.cos(2 * np.pi * 4.0 * dt)
        elif rid == "R11":
            L = _make_lead_field(
                rng,
                [[-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [0.0, 0.0]],
                [0.6, 0.6, 0.6, 0.6, 0.7],
            )
            src = _colored_noise(rng, (5, N_SAMPLES), 1.45) * 0.80
            for k in range(5):
                f0 = rng.uniform(3.0, 24.0)
                df = rng.uniform(-1.5, 1.5)
                src[k] += 0.8 * np.sin(2 * np.pi * (f0 * t + 0.5 * df * (t ** 2) / 4.0) + rng.uniform(0, 2 * np.pi))
                tc = rng.uniform(0.3, 3.7)
                src[k] += rng.choice([-1.0, 1.0]) * 1.8 * np.exp(-0.5 * ((t - tc) / 0.03) ** 2)
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        elif rid == "R12":
            L = _make_lead_field(
                rng,
                [[-0.7, 0.3], [0.7, 0.3], [-0.4, -0.7], [0.4, -0.7], [0.0, 0.2], [0.0, -0.2]],
                [0.55, 0.55, 0.6, 0.6, 0.7, 0.7],
                ["dipole", "dipole", None, None, None, None],
            )
            src = _colored_noise(rng, (6, N_SAMPLES), 1.40) * 0.80
            for k in range(6):
                f0 = rng.uniform(4.0, 26.0)
                am = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.3, 1.1) * t + rng.uniform(0, 2 * np.pi))
                src[k] += 0.75 * am * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
            for k in (0, 1, 4):
                for _ in range(2):
                    tc = rng.uniform(0.3, 3.7)
                    src[k] += rng.choice([-1.0, 1.0]) * 2.0 * np.exp(-0.5 * ((t - tc) / 0.025) ** 2)
            sig = L @ src + 0.09 * _colored_noise(rng, (N_CHANNELS, N_SAMPLES), 1.2)
        else:
            raise ValueError(f"Unknown regime id: {rid}")
        X[b] = sig

    return _bandlimit_and_standardize(X)


def build_epoch(ref_patch_embed, spec, template, drift, layout, batch_size=1):
    """Build complete (X, received, indices, side, sigma) strictly following CONTRACT.md."""
    rid, family, desc, Ks, sigma_hi, p_dam, bstyle, seed = spec
    X = generate_clean_eeg(rid, seed, batch_size=batch_size)
    rng = np.random.default_rng(seed + 1009)

    # 1. Erasure mask: 20 NaNs per 50-sample interval per lead
    mask = np.zeros((batch_size, N_CHANNELS, N_SAMPLES), dtype=bool)
    if rid == "R12":
        # Coincident homologous dropouts across left/right pairs (0/1, 2/3, 4/5, 6/7, 8/9, 10/11, 12/13, 14/15)
        for b in range(batch_size):
            for c_even in range(0, 16, 2):
                m_pair = _make_burst_mask_1d(rng, bstyle)
                mask[b, c_even] = m_pair
                mask[b, c_even + 1] = m_pair
            for c in (16, 17, 18):
                mask[b, c] = _make_burst_mask_1d(rng, bstyle)
    else:
        for b in range(batch_size):
            for c in range(N_CHANNELS):
                mask[b, c] = _make_burst_mask_1d(rng, bstyle)

    received = X.copy()
    received[mask] = np.nan
    received = np.ascontiguousarray(received, dtype=np.float32)

    # 2. Second stream: blockwise 5-tap filter in float64 -> float32 -> frozen patch_embed
    u = smooth_second_stream(X).reshape(19,4,200)
    pad = np.pad(u, ((0,0),(0,0),(1,1)), mode="edge")
    velocity = (pad[:,:,2:] - pad[:,:,:-2]) / 2
    curvature = pad[:,:,2:] + pad[:,:,:-2] - 2*u
    skew, load = drift[...,None]
    analog = u + skew*velocity + load*(curvature - 0.45*u)
    F_arr = np.ascontiguousarray((analog.reshape(X.shape) - template).astype(np.float32))
    with torch.no_grad():
        z_full = ref_patch_embed(torch.from_numpy(F_arr))

    # 3. Feature indices & per-packet sigmas
    indices = tuple(
        np.ascontiguousarray(layout.permutation(64)[:K].astype(np.int64))
        for K in Ks
    )

    hi_scale_factors = [
        [1.00],
        [0.97, 1.03],
        [0.96, 1.00, 1.04],
    ]
    sigma_list = []
    for g, K in enumerate(Ks):
        sig = np.empty(K, dtype=np.float64)
        n_hi_pkts = HI_WORDS[g] // 4
        for pk in range(n_hi_pkts):
            val = float(np.clip(sigma_hi * hi_scale_factors[g][pk], 5.0e-6, 8.0e-6))
            if g == 0 and pk == 0:
                val = float(sigma_hi)
            sig[4 * pk : 4 * pk + 4] = val
        for pk in range(n_hi_pkts, K // 4):
            val = float(rng.uniform(0.004, 0.007))
            sig[4 * pk : 4 * pk + 4] = val
        sigma_list.append(np.ascontiguousarray(sig, dtype=np.float64))
    sigma = tuple(sigma_list)

    # 4. Add baseline Gaussian noise -> float32 storage
    side_list = []
    for g in range(3):
        clean_sel = z_full[g].detach().cpu().numpy()[..., indices[g]].astype(np.float64)
        noise = rng.normal(0.0, sigma[g][None, None, None, :], size=clean_sel.shape)
        noisy = (clean_sel + noise).astype(np.float32)
        side_list.append(np.ascontiguousarray(noisy, dtype=np.float32))

    # 5. Packet damage:
    #    - High precision: per (b, c, 1-sec block), exactly 2 of 11 packets damaged uniformly without replacement.
    #    - Low precision: each 4-word packet independently damaged with probability p_dam.
    #    - Add N(0, 0.22^2) to all 4 words of damaged packet and store in float32.
    for b in range(batch_size):
        for c in range(N_CHANNELS):
            for blk in range(4):
                # 11 high-precision packets in this 1-sec block:
                # 0..3: scale 0, patches 4*blk..4*blk+3, pkt 0
                # 4..7: scale 1, patches 2*blk..2*blk+1, pkts 0..1
                # 8..10: scale 2, patch blk, pkts 0..2
                bad_hi = rng.choice(11, size=2, replace=False)
                for pid in bad_hi:
                    pid = int(pid)
                    if pid < 4:
                        g, j, pk = 0, 4 * blk + pid, 0
                    elif pid < 8:
                        rel = pid - 4
                        g, j, pk = 1, 2 * blk + (rel // 2), rel % 2
                    else:
                        g, j, pk = 2, blk, pid - 8
                    err = rng.normal(0.0, DAMAGE_STD, size=4)
                    cur = side_list[g][b, c, j, 4 * pk : 4 * pk + 4].astype(np.float64)
                    side_list[g][b, c, j, 4 * pk : 4 * pk + 4] = (cur + err).astype(np.float32)

    for g, K in enumerate(Ks):
        n_hi_pkts = HI_WORDS[g] // 4
        n_lo_pkts = (K // 4) - n_hi_pkts
        if n_lo_pkts <= 0:
            continue
        N_g = N_SAMPLES // SCALES[g]
        dam_mask = rng.random((batch_size, N_CHANNELS, N_g, n_lo_pkts)) < p_dam
        idxs = np.argwhere(dam_mask)
        for b, c, j, rpk in idxs:
            pk = n_hi_pkts + int(rpk)
            err = rng.normal(0.0, DAMAGE_STD, size=4)
            cur = side_list[g][b, c, j, 4 * pk : 4 * pk + 4].astype(np.float64)
            side_list[g][b, c, j, 4 * pk : 4 * pk + 4] = (cur + err).astype(np.float32)

    side = tuple(np.ascontiguousarray(a, dtype=np.float32) for a in side_list)
    return {
        "rid": rid,
        "family": family,
        "desc": desc,
        "X": X,
        "received": received,
        "indices": indices,
        "side": side,
        "sigma": sigma,
    }


# Four streams, each cycling three cap workloads under a distinct drive profile.
PROFILES = [
    ((0, 1, 10), (36, 40, 32), .135, .120),
    ((2, 3, 6), (40, 40, 44), .200, .085),
    ((4, 5, 7), (32, 36, 40), .090, .175),
    ((8, 9, 11), (40, 32, 36), .165, .145),
]
EPOCHS = 12
SEED = 3601676141


def stream(inst, profile, seed=SEED):
    types, widths, skew, load = PROFILES[profile]
    rng = np.random.default_rng([seed,profile])
    layout = np.random.default_rng([5298, profile])
    template = np.zeros((1,19,800))
    drift = None
    for e in range(EPOCHS):
        rid, family, desc, noise, p, style = REGIME_SPECS[types[e%3]]
        epoch_seed = int(rng.integers(2**32))
        spec = (rid, family, desc, widths, noise, p, style, epoch_seed)
        # Re-seat the cap intermittently, with independent contact changes within runs.
        fresh = rng.uniform([-skew,0],[skew,load],size=(19,4,2)).transpose(2,0,1)
        if e%4 == 0:
            drift = fresh
        else:
            drift = np.where(rng.random((19,1)) < .18, fresh, .7*drift + .3*fresh)
        epoch = build_epoch(inst.patch_embed, spec, template, drift, layout)
        x = epoch['X'].astype(np.float64)
        avg = x.mean(axis=1,keepdims=True)
        m = np.fft.rfft(x-avg,axis=-1)
        m[...,:16] = 0
        m[...,65:] = 0
        template = .62*template + .19*np.fft.irfft(m,n=800,axis=-1)
        yield epoch
