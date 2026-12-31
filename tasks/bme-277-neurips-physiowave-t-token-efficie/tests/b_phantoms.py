"""Independent 12-regime split-clock scalp EEG phantom generator."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: str
    name: str
    channels: int
    rate: int
    n_sources: int
    local_rms: float
    noise_std: float
    miss_rate: float
    fault_rate: float
    miss_persist: float
    fault_persist: float
    delay_mode: str
    signal_mode: str
    fault_weights: tuple  # (drift, step, pop, line, muscle, rhythm, noise, atten)
    fault_amp_range: tuple  # (lo, hi) target RMS range for additive faults


REGIMES = (
    RegimeSpec(
        regime_id="R01",
        name="resting_alpha_beta_baseline",
        channels=24, rate=256, n_sources=5,
        local_rms=0.105, noise_std=0.155,
        miss_rate=0.25, fault_rate=0.13,
        miss_persist=0.45, fault_persist=0.35,
        delay_mode="uniform",
        signal_mode="resting_alpha_beta",
        fault_weights=(0.14, 0.14, 0.14, 0.14, 0.12, 0.10, 0.12, 0.10),
        fault_amp_range=(0.55, 2.2),
    ),
    RegimeSpec(
        regime_id="R02",
        name="sleep_spindles_and_transients",
        channels=32, rate=256, n_sources=6,
        local_rms=0.115, noise_std=0.165,
        miss_rate=0.26, fault_rate=0.15,
        miss_persist=0.50, fault_persist=0.40,
        delay_mode="uniform",
        signal_mode="sleep_spindles",
        fault_weights=(0.15, 0.16, 0.18, 0.10, 0.12, 0.09, 0.10, 0.10),
        fault_amp_range=(0.60, 2.5),
    ),
    RegimeSpec(
        regime_id="R03",
        name="high_rate_beta_low_gamma",
        channels=24, rate=512, n_sources=6,
        local_rms=0.100, noise_std=0.160,
        miss_rate=0.25, fault_rate=0.14,
        miss_persist=0.45, fault_persist=0.35,
        delay_mode="uniform",
        signal_mode="beta_low_gamma",
        fault_weights=(0.12, 0.12, 0.14, 0.16, 0.16, 0.10, 0.10, 0.10),
        fault_amp_range=(0.55, 2.4),
    ),
    RegimeSpec(
        regime_id="R04",
        name="heavy_persistent_packet_loss",
        channels=32, rate=256, n_sources=5,
        local_rms=0.095, noise_std=0.150,
        miss_rate=0.35, fault_rate=0.12,
        miss_persist=0.72, fault_persist=0.35,
        delay_mode="mixed_zero",
        signal_mode="resting_alpha_beta",
        fault_weights=(0.14, 0.14, 0.14, 0.12, 0.12, 0.12, 0.12, 0.10),
        fault_amp_range=(0.60, 2.3),
    ),
    RegimeSpec(
        regime_id="R05",
        name="severe_contact_fault_storm",
        channels=32, rate=512, n_sources=6,
        local_rms=0.105, noise_std=0.160,
        miss_rate=0.23, fault_rate=0.22,
        miss_persist=0.40, fault_persist=0.65,
        delay_mode="uniform",
        signal_mode="beta_low_gamma",
        fault_weights=(0.14, 0.15, 0.15, 0.12, 0.14, 0.10, 0.10, 0.10),
        fault_amp_range=(0.65, 2.8),
    ),
    RegimeSpec(
        regime_id="R06",
        name="moderate_borderline_faults",
        channels=24, rate=512, n_sources=5,
        local_rms=0.090, noise_std=0.145,
        miss_rate=0.24, fault_rate=0.16,
        miss_persist=0.45, fault_persist=0.45,
        delay_mode="half_sample",
        signal_mode="resting_alpha_beta",
        fault_weights=(0.18, 0.12, 0.10, 0.16, 0.12, 0.14, 0.10, 0.08),
        fault_amp_range=(0.32, 1.8),
    ),
    RegimeSpec(
        regime_id="R07",
        name="line_pickup_and_rhythmic_interference",
        channels=24, rate=256, n_sources=6,
        local_rms=0.105, noise_std=0.160,
        miss_rate=0.24, fault_rate=0.17,
        miss_persist=0.45, fault_persist=0.55,
        delay_mode="uniform",
        signal_mode="sleep_spindles",
        fault_weights=(0.06, 0.06, 0.06, 0.34, 0.08, 0.30, 0.05, 0.05),
        fault_amp_range=(0.55, 2.4),
    ),
    RegimeSpec(
        regime_id="R08",
        name="impulsive_pops_steps_muscle",
        channels=32, rate=256, n_sources=7,
        local_rms=0.110, noise_std=0.165,
        miss_rate=0.24, fault_rate=0.17,
        miss_persist=0.45, fault_persist=0.40,
        delay_mode="clustered",
        signal_mode="beta_low_gamma",
        fault_weights=(0.05, 0.28, 0.30, 0.05, 0.24, 0.03, 0.03, 0.02),
        fault_amp_range=(0.75, 2.9),
    ),
    RegimeSpec(
        regime_id="R09",
        name="severe_attenuation_and_drift",
        channels=32, rate=512, n_sources=7,
        local_rms=0.105, noise_std=0.160,
        miss_rate=0.24, fault_rate=0.16,
        miss_persist=0.45, fault_persist=0.55,
        delay_mode="uniform",
        signal_mode="resting_alpha_beta",
        fault_weights=(0.30, 0.14, 0.05, 0.05, 0.04, 0.04, 0.04, 0.34),
        fault_amp_range=(0.60, 2.4),
    ),
    RegimeSpec(
        regime_id="R10",
        name="extreme_boundary_delays",
        channels=24, rate=512, n_sources=5,
        local_rms=0.100, noise_std=0.155,
        miss_rate=0.29, fault_rate=0.14,
        miss_persist=0.55, fault_persist=0.40,
        delay_mode="boundary",
        signal_mode="beta_low_gamma",
        fault_weights=(0.14, 0.14, 0.14, 0.12, 0.14, 0.10, 0.12, 0.10),
        fault_amp_range=(0.60, 2.5),
    ),
    RegimeSpec(
        regime_id="R11",
        name="high_local_activity_low_snr",
        channels=32, rate=256, n_sources=6,
        local_rms=0.142, noise_std=0.200,
        miss_rate=0.24, fault_rate=0.14,
        miss_persist=0.45, fault_persist=0.40,
        delay_mode="uniform",
        signal_mode="sleep_spindles",
        fault_weights=(0.14, 0.14, 0.14, 0.14, 0.12, 0.10, 0.12, 0.10),
        fault_amp_range=(0.70, 2.6),
    ),
    RegimeSpec(
        regime_id="R12",
        name="nonstationary_bursts_half_sample",
        channels=24, rate=512, n_sources=6,
        local_rms=0.105, noise_std=0.155,
        miss_rate=0.25, fault_rate=0.15,
        miss_persist=0.50, fault_persist=0.45,
        delay_mode="half_sample",
        signal_mode="nonstationary_bursts",
        fault_weights=(0.13, 0.14, 0.14, 0.13, 0.13, 0.11, 0.11, 0.11),
        fault_amp_range=(0.60, 2.5),
    ),
)

FAULT_TYPES = ("drift", "step", "pop", "line", "muscle", "rhythm", "noise", "atten")


def _build_leadfield(rng: np.random.Generator, C: int, K: int) -> np.ndarray:
    """Generate a physically grounded, well-conditioned spherical scalp leadfield [C, K]."""
    C_sync = (2 * C) // 3
    # Fibonacci upper hemisphere for C scalp electrodes
    idx = np.arange(C, dtype=np.float64) + 0.5
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    z = 0.08 + 0.90 * (1.0 - idx / C)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = 2.0 * np.pi * idx / golden
    elec_base = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=-1)

    for _ in range(200):
        # Small subject-specific anatomical jitter on hemisphere
        jitter = rng.normal(0.0, 0.04, size=elec_base.shape)
        elec = elec_base + jitter
        elec[:, 2] = np.clip(elec[:, 2], 0.05, 1.0)
        elec /= np.linalg.norm(elec, axis=-1, keepdims=True)

        # K distributed cortical dipole patches on inner sphere r=0.62
        s_idx = np.arange(K, dtype=np.float64) + 0.5
        sz = 0.20 + 0.68 * (1.0 - s_idx / K)
        sr = np.sqrt(np.maximum(0.0, 1.0 - sz * sz))
        sphi = 2.0 * np.pi * s_idx / golden + rng.uniform(0.0, 2.0 * np.pi)
        src = 0.62 * np.stack([sr * np.cos(sphi), sr * np.sin(sphi), sz], axis=-1)
        src += rng.normal(0.0, 0.04, size=src.shape)

        # Dipole orientations (mix of radial and tangential cortical columns)
        orient = src / np.linalg.norm(src, axis=-1, keepdims=True)
        orient += rng.normal(0.0, 0.45, size=orient.shape)
        orient /= np.linalg.norm(orient, axis=-1, keepdims=True)

        # Leadfield via dipole potential in homogeneous sphere approximation
        diff = elec[:, None, :] - src[None, :, :]  # [C, K, 3]
        dist2 = np.sum(diff * diff, axis=-1) + 0.24  # regularized distance^2
        dot = np.sum(diff * orient[None, :, :], axis=-1)
        W = dot / (dist2 ** 1.35)
        # Average-reference centering
        W = W - 0.85 * W.mean(axis=0, keepdims=True)
        # Mild spectral floor so leadfield subspace is physically well-conditioned
        u, s_vals, vt = np.linalg.svd(W, full_matrices=False)
        s_target = np.linspace(1.35, 0.72, K) * rng.uniform(0.92, 1.08, size=K)
        W = (u * s_target[None, :]) @ vt
        # Normalize columns to unit RMS
        W = W / np.sqrt(np.mean(W * W, axis=0, keepdims=True) + 1e-12)

        # Random row permutation (row order has no anatomical meaning across sessions)
        perm = rng.permutation(C)
        W = W[perm]

        # Ensure W and W_sync are well-conditioned and no channel is near-silent
        row_norms = np.linalg.norm(W, axis=1) / np.sqrt(K)
        if row_norms.min() < 0.55 or row_norms.max() > 1.65:
            continue
        cond_all = np.linalg.cond(W)
        cond_sync = np.linalg.cond(W[:C_sync])
        if cond_all <= 3.5 and cond_sync <= 5.0:
            return W

    raise RuntimeError("Failed to generate well-conditioned leadfield")


def _colored_bandlimited_noise(
    rng: np.random.Generator,
    shape: tuple,
    rate: int,
    f_lo: float,
    f_hi: float,
    f_taper: float,
    beta: float,
) -> np.ndarray:
    """Generate colored 1/f^(beta/2) signal smoothly band-limited below f_taper."""
    T = shape[-1]
    freqs = np.fft.rfftfreq(T, d=1.0 / rate)
    spec = rng.normal(size=shape[:-1] + (freqs.size,)) + 1j * rng.normal(
        size=shape[:-1] + (freqs.size,)
    )
    spec[..., 0] = 0.0
    if T % 2 == 0:
        spec[..., -1] = 0.0

    # Smooth low-frequency roll-in and high-frequency cosine roll-off
    amp = np.zeros_like(freqs)
    mask = (freqs >= f_lo) & (freqs <= f_taper)
    amp[mask] = (freqs[mask] + 1.5) ** (-0.5 * beta)
    # High-pass soft ramp below f_lo + 0.5
    lo_ramp = (freqs >= f_lo) & (freqs < f_lo + 0.75)
    amp[lo_ramp] *= 0.5 * (1.0 - np.cos(np.pi * (freqs[lo_ramp] - f_lo) / 0.75))
    # Low-pass cosine taper between f_hi and f_taper
    hi_ramp = (freqs > f_hi) & (freqs <= f_taper)
    amp[hi_ramp] *= 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_ramp] - f_hi) / (f_taper - f_hi)))

    sig = np.fft.irfft(spec * amp, n=T, axis=-1)
    rms = np.sqrt(np.mean(sig * sig, axis=-1, keepdims=True) + 1e-12)
    return sig / rms


def _generate_sources(
    rng: np.random.Generator, B: int, K: int, T: int, rate: int, mode: str
) -> np.ndarray:
    """Generate K time-varying physiological scalp generators [B, K, T]."""
    t = np.arange(T, dtype=np.float64) / rate
    Z = np.zeros((B, K, T), dtype=np.float64)

    # Colored EEG background (< 40 Hz, physiological 1/f^beta rolloff)
    beta = 1.55 if mode != "beta_low_gamma" else 1.25
    bg = _colored_bandlimited_noise(rng, (B, K, T), rate, 0.5, 24.0, 34.0, beta=beta)
    Z += 0.65 * bg

    for b in range(B):
        for k in range(K):
            # Smooth amplitude envelope (slow modulation 0.25-1.1 Hz)
            f_env = rng.uniform(0.25, 1.1)
            ph_env = rng.uniform(0.0, 2.0 * np.pi)
            env = 0.72 + 0.42 * np.sin(2.0 * np.pi * f_env * t + ph_env)

            # Primary oscillatory band per source
            if mode == "resting_alpha_beta":
                f1 = rng.uniform(7.5, 12.5) if (k % 2 == 0) else rng.uniform(13.0, 22.0)
                f2 = rng.uniform(16.0, 26.0)
                w1, w2 = 0.62, 0.30
            elif mode == "sleep_spindles":
                f1 = rng.uniform(1.5, 5.5) if (k % 3 == 0) else rng.uniform(8.0, 14.0)
                f2 = rng.uniform(14.0, 24.0)
                w1, w2 = 0.58, 0.30
            elif mode == "beta_low_gamma":
                f1 = rng.uniform(12.0, 22.0)
                f2 = rng.uniform(22.0, 31.0)
                w1, w2 = 0.58, 0.36
            else:  # nonstationary_bursts
                f1 = rng.uniform(7.0, 15.0)
                f2 = rng.uniform(16.0, 26.0)
                w1, w2 = 0.56, 0.34

            # Gentle FM wobble so rhythms are quasi-periodic, not pure sinusoids
            fm1 = 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.3, 0.9) * t + rng.uniform(0, 6.28))
            fm2 = 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.4, 1.1) * t + rng.uniform(0, 6.28))
            osc1 = env * np.sin(2.0 * np.pi * f1 * t + fm1 + rng.uniform(0, 6.28))
            osc2 = (0.65 + 0.45 * np.cos(2.0 * np.pi * rng.uniform(0.3, 1.0) * t + rng.uniform(0, 6.28))) * np.sin(
                2.0 * np.pi * f2 * t + fm2 + rng.uniform(0, 6.28)
            )
            Z[b, k] += w1 * osc1 + w2 * osc2

            # Transient spindle-like bursts (11-16 Hz or 12-23 Hz)
            n_spindles = 2 if mode in ("sleep_spindles", "nonstationary_bursts") else 1
            for _ in range(n_spindles):
                t0 = rng.uniform(0.35, 3.65)
                width = rng.uniform(0.16, 0.34)
                f_sp = rng.uniform(11.0, 16.0) if mode == "sleep_spindles" else rng.uniform(11.5, 22.0)
                amp_sp = rng.uniform(0.75, 1.40) if mode in ("sleep_spindles", "nonstationary_bursts") else rng.uniform(0.45, 0.90)
                sp = amp_sp * np.exp(-0.5 * ((t - t0) / width) ** 2) * np.sin(
                    2.0 * np.pi * f_sp * (t - t0) + rng.uniform(0, 6.28)
                )
                Z[b, k] += sp

            # K-complex-like biphasic wave in sleep mode
            if mode == "sleep_spindles" and rng.random() < 0.45:
                t0 = rng.uniform(0.5, 3.5)
                w_kc = rng.uniform(0.12, 0.22)
                dt = (t - t0) / w_kc
                kc = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.2) * dt * np.exp(-0.5 * dt * dt)
                Z[b, k] += kc

            # Nonstationary state envelope shift
            if mode == "nonstationary_bursts":
                t_step = rng.uniform(0.8, 3.2)
                slope = rng.choice([-1.0, 1.0]) * 5.0
                gate = 0.60 + 0.75 / (1.0 + np.exp(-slope * (t - t_step)))
                Z[b, k] *= gate

    # Normalize each generator across session to unit RMS
    Z /= np.sqrt(np.mean(Z * Z, axis=(0, 2), keepdims=True) + 1e-12)
    return Z


def _generate_local_activity(
    rng: np.random.Generator, B: int, C: int, T: int, rate: int, local_rms: float
) -> np.ndarray:
    """Generate independent electrode-specific physiological activity (< 40 Hz)."""
    t = np.arange(T, dtype=np.float64) / rate
    L_sig = _colored_bandlimited_noise(rng, (B, C, T), rate, 0.75, 18.0, 28.0, beta=1.55)
    # Add occasional brief local rhythmic/spindle transients (< 24 Hz)
    for b in range(B):
        for c in range(C):
            if rng.random() < 0.5:
                t0 = rng.uniform(0.3, 3.7)
                w = rng.uniform(0.16, 0.36)
                f_loc = rng.uniform(6.5, 22.0)
                L_sig[b, c] += rng.uniform(0.35, 0.80) * np.exp(-0.5 * ((t - t0) / w) ** 2) * np.sin(
                    2.0 * np.pi * f_loc * (t - t0) + rng.uniform(0, 6.28)
                )
    # Scale to exact session RMS = local_rms
    cur_rms = np.sqrt(np.mean(L_sig * L_sig))
    L_sig *= local_rms / (cur_rms + 1e-12)
    return L_sig


def _apply_delay_linear(Y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply clamped linear interpolation Y_del[b,c,n] = Y[b,c, clip(n - h[b,c], 0, T-1)]."""
    B, C, T = Y.shape
    n = np.arange(T, dtype=np.float64)
    Y_del = np.empty_like(Y, dtype=np.float64)
    for b in range(B):
        for c in range(C):
            hv = float(h[b, c])
            if hv == 0.0:
                Y_del[b, c] = Y[b, c]
            else:
                pos = np.clip(n - hv, 0.0, float(T - 1))
                i0 = np.floor(pos).astype(np.int64)
                i1 = np.minimum(i0 + 1, T - 1)
                w = pos - i0
                Y_del[b, c] = (1.0 - w) * Y[b, c, i0] + w * Y[b, c, i1]
    return Y_del


def _draw_delays(
    rng: np.random.Generator, B: int, C: int, D: int, mode: str
) -> np.ndarray:
    """Draw real clock delays h in [-D, D]; exact 0 on b<12 and c<floor(2C/3)."""
    C_sync = (2 * C) // 3
    h = np.zeros((B, C), dtype=np.float64)
    n_async_b = B - 12
    n_async_c = C - C_sync

    if mode == "uniform":
        vals = rng.uniform(-D, D, size=(n_async_b, n_async_c))
        # Include a few exact zero draws
        zero_mask = rng.random(size=vals.shape) < 0.06
        vals[zero_mask] = 0.0
    elif mode == "mixed_zero":
        vals = rng.uniform(-D, D, size=(n_async_b, n_async_c))
        zero_mask = rng.random(size=vals.shape) < 0.22
        vals[zero_mask] = 0.0
    elif mode == "boundary":
        signs = rng.choice([-1.0, 1.0], size=(n_async_b, n_async_c))
        mags = rng.uniform(0.65 * D, float(D), size=(n_async_b, n_async_c))
        vals = signs * mags
        # Include exact ±D and exact 0 draws
        r = rng.random(size=vals.shape)
        vals[r < 0.08] = 0.0
        vals[(r >= 0.08) & (r < 0.16)] = float(D)
        vals[(r >= 0.16) & (r < 0.24)] = -float(D)
    elif mode == "half_sample":
        # Heavy concentration on fractional half-sample offsets to defeat integer-lag solvers
        ints = rng.integers(-D, D, size=(n_async_b, n_async_c)).astype(np.float64)
        frac = rng.uniform(0.25, 0.75, size=(n_async_b, n_async_c))
        vals = np.clip(ints + frac, -float(D), float(D))
        vals[rng.random(size=vals.shape) < 0.05] = 0.0
    elif mode == "clustered":
        # Two sub-clocks with per-electrode small jitter
        vals = np.zeros((n_async_b, n_async_c), dtype=np.float64)
        half = n_async_c // 2
        for ib in range(n_async_b):
            c1 = rng.uniform(-0.85 * D, 0.85 * D)
            c2 = rng.uniform(-0.85 * D, 0.85 * D)
            vals[ib, :half] = np.clip(c1 + rng.normal(0.0, 0.7, size=half), -D, D)
            vals[ib, half:] = np.clip(c2 + rng.normal(0.0, 0.7, size=n_async_c - half), -D, D)
            if rng.random() < 0.1:
                vals[ib, rng.integers(0, n_async_c)] = 0.0
    else:
        raise ValueError(f"Unknown delay_mode {mode}")

    h[12:, C_sync:] = vals
    return h


def _generate_masks(
    rng: np.random.Generator,
    B: int,
    C: int,
    K: int,
    miss_rate: float,
    fault_rate: float,
    miss_persist: float,
    fault_persist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate persistent disjoint M and F masks [B, C, 8] obeying CONTRACT.md & observability."""
    C_sync = (2 * C) // 3
    lo_m = int(np.ceil(0.20 * C))
    hi_m = int(np.floor(0.40 * C))
    min_clean_sync = min(C_sync - 2, K + 2)

    # First draw Markov-persistent missing mask M [B, C, 8]
    M = np.zeros((B, C, 8), dtype=bool)
    p11 = miss_persist
    p01 = miss_rate * (1.0 - p11) / max(1e-6, 1.0 - miss_rate)
    p01 = float(np.clip(p01, 0.02, 0.8))
    for b in range(B):
        for c in range(C):
            state = rng.random() < miss_rate
            for p in range(8):
                M[b, c, p] = state
                if state:
                    state = rng.random() < p11
                else:
                    state = rng.random() < p01

    # Enforce per-(b, p) missing row count strictly within [20%, 40%] of C
    # AND at least min_clean_sync + 1 non-missing sync rows at every (b, p)
    for b in range(B):
        for p in range(8):
            cnt = int(M[b, :, p].sum())
            if cnt < lo_m:
                avail = np.flatnonzero(~M[b, :, p])
                # Prefer async rows if sync rows are getting tight
                rng.shuffle(avail)
                need = lo_m - cnt
                for c in avail:
                    if need <= 0:
                        break
                    if c < C_sync and int((~M[b, :C_sync, p]).sum()) <= min_clean_sync + 1:
                        continue
                    M[b, c, p] = True
                    need -= 1
            elif cnt > hi_m:
                cur = np.flatnonzero(M[b, :, p])
                rng.shuffle(cur)
                M[b, cur[: cnt - hi_m], p] = False

            # Guarantee enough non-missing sync rows
            non_m_sync = int((~M[b, :C_sync, p]).sum())
            if non_m_sync < min_clean_sync + 1:
                m_sync = np.flatnonzero(M[b, :C_sync, p])
                rng.shuffle(m_sync)
                fix = (min_clean_sync + 1) - non_m_sync
                to_unmask = m_sync[:fix]
                M[b, to_unmask, p] = False
                # Compensate on async rows if total missing dropped below lo_m
                cnt = int(M[b, :, p].sum())
                if cnt < lo_m:
                    avail_a = C_sync + np.flatnonzero(~M[b, C_sync:, p])
                    rng.shuffle(avail_a)
                    M[b, avail_a[: lo_m - cnt], p] = True

    # Draw Markov-persistent fault mask F [B, C, 8] disjoint from M
    F = np.zeros((B, C, 8), dtype=bool)
    f_cond = fault_rate / max(0.25, 1.0 - miss_rate)
    fp11 = fault_persist
    fp01 = f_cond * (1.0 - fp11) / max(1e-6, 1.0 - f_cond)
    fp01 = float(np.clip(fp01, 0.01, 0.75))
    for b in range(B):
        for c in range(C):
            state = rng.random() < f_cond
            for p in range(8):
                if not M[b, c, p]:
                    F[b, c, p] = state
                if state:
                    state = rng.random() < fp11
                else:
                    state = rng.random() < fp01

    # Enforce observability on sync rows (at least min_clean_sync good sync rows per (b, p))
    for b in range(B):
        for p in range(8):
            good_sync = int((~M[b, :C_sync, p] & ~F[b, :C_sync, p]).sum())
            if good_sync < min_clean_sync:
                f_sync = np.flatnonzero(F[b, :C_sync, p])
                rng.shuffle(f_sync)
                F[b, f_sync[: min_clean_sync - good_sync], p] = False

    # Enforce observability on eligible async rows (b>=12, c>=C_sync, >=4 received -> >=2 good)
    for b in range(12, B):
        for c in range(C_sync, C):
            n_recv = int((~M[b, c]).sum())
            if n_recv >= 4:
                n_good = int((~M[b, c] & ~F[b, c]).sum())
                if n_good < 2:
                    f_p = np.flatnonzero(F[b, c])
                    rng.shuffle(f_p)
                    F[b, c, f_p[: 2 - n_good]] = False

    # Ensure global fault fraction lies cleanly within [0.105, 0.245]
    total = B * C * 8
    cur_f = int(F.sum())
    lo_f = int(np.ceil(0.105 * total))
    hi_f = int(np.floor(0.245 * total))
    if cur_f < lo_f:
        # Add faults on packets that preserve observability
        cand = []
        for b in range(B):
            for c in range(C):
                for p in range(8):
                    if not M[b, c, p] and not F[b, c, p]:
                        cand.append((b, c, p))
        rng.shuffle(cand)
        for b, c, p in cand:
            if cur_f >= lo_f:
                break
            if c < C_sync and int((~M[b, :C_sync, p] & ~F[b, :C_sync, p]).sum()) <= min_clean_sync:
                continue
            if b >= 12 and c >= C_sync and int((~M[b, c]).sum()) >= 4 and int((~M[b, c] & ~F[b, c]).sum()) <= 2:
                continue
            F[b, c, p] = True
            cur_f += 1
    elif cur_f > hi_f:
        f_idx = np.argwhere(F)
        rng.shuffle(f_idx)
        for b, c, p in f_idx[: cur_f - hi_f]:
            F[b, c, p] = False

    assert not np.any(M & F)
    return M, F


def _make_fault_patch(
    rng: np.random.Generator,
    ftype: str,
    y_del_patch: np.ndarray,
    rate: int,
    amp_lo: float,
    amp_hi: float,
) -> np.ndarray:
    """Synthesize one artifact vector A of length L on the received clock."""
    L = y_del_patch.size
    t = np.arange(L, dtype=np.float64) / rate

    if ftype == "atten":
        y_rms = float(np.sqrt(np.mean(y_del_patch * y_del_patch)))
        if y_rms >= 0.45:
            g = rng.uniform(0.02, 0.24)
            A = (g - 1.0) * y_del_patch
            a_rms = float(np.sqrt(np.mean(A * A)))
            if 0.25 <= a_rms <= 3.0:
                return A
        # Fallback if patch clean amplitude is too small for severe attenuation
        ftype = "drift"

    # Log-uniform draw in [amp_lo, amp_hi] for realistic dynamic range
    target_rms = float(np.exp(rng.uniform(np.log(amp_lo), np.log(amp_hi))))
    target_rms = float(np.clip(target_rms, 0.26, 2.95))

    if ftype == "drift":
        s = np.linspace(-1.0, 1.0, L)
        c0 = rng.uniform(-1.0, 1.0)
        c1 = rng.uniform(-1.5, 1.5)
        c2 = rng.uniform(-0.8, 0.8)
        f_d = rng.uniform(0.2, 1.1)
        A = c0 + c1 * s + c2 * (s * s - 0.33) + 0.6 * np.sin(2.0 * np.pi * f_d * t + rng.uniform(0, 6.28))
    elif ftype == "step":
        k0 = int(rng.integers(L // 10, (9 * L) // 10))
        sign = rng.choice([-1.0, 1.0])
        tau = rng.uniform(0.18, 0.90)
        A = np.zeros(L, dtype=np.float64)
        dt = np.arange(L - k0, dtype=np.float64) / rate
        A[k0:] = sign * np.exp(-dt / tau)
    elif ftype == "pop":
        A = np.zeros(L, dtype=np.float64)
        n_pops = int(rng.integers(1, 3))
        for _ in range(n_pops):
            k0 = int(rng.integers(4, L - 8))
            sign = rng.choice([-1.0, 1.0])
            w = rng.uniform(0.002, 0.010)
            tau = rng.uniform(0.015, 0.060)
            dt = (np.arange(L, dtype=np.float64) - k0) / rate
            spike = np.exp(-0.5 * (dt / w) ** 2)
            tail = np.where(dt >= 0.0, 0.35 * np.exp(-dt / tau), 0.0)
            A += sign * (spike - 0.35 * tail)
    elif ftype == "line":
        f0 = float(rng.choice([50.0, 60.0]))
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        A = np.sin(2.0 * np.pi * f0 * t + ph1)
        if 2.0 * f0 < 0.48 * rate and rng.random() < 0.6:
            A += rng.uniform(0.15, 0.45) * np.sin(2.0 * np.pi * 2.0 * f0 * t + rng.uniform(0, 6.28))
        if 3.0 * f0 < 0.48 * rate and rng.random() < 0.35:
            A += rng.uniform(0.10, 0.30) * np.sin(2.0 * np.pi * 3.0 * f0 * t + rng.uniform(0, 6.28))
    elif ftype == "muscle":
        raw = rng.normal(size=L)
        freqs = np.fft.rfftfreq(L, d=1.0 / rate)
        spec = np.fft.rfft(raw)
        f_hi = min(115.0, 0.47 * rate)
        bp = (freqs >= 24.0) & (freqs <= f_hi)
        A = np.fft.irfft(spec * bp, n=L)
        # Modulate with burst envelope
        t0 = rng.uniform(0.1, 0.4)
        bw = rng.uniform(0.08, 0.22)
        env = 0.25 + np.exp(-0.5 * ((t - t0) / bw) ** 2)
        A *= env
    elif ftype == "rhythm":
        f_r = rng.uniform(5.0, 28.0)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        env = 0.7 + 0.3 * np.sin(2.0 * np.pi * rng.uniform(1.0, 3.0) * t + rng.uniform(0, 6.28))
        A = env * np.sin(2.0 * np.pi * f_r * t + ph)
        if rng.random() < 0.45:
            A += 0.4 * np.sin(2.0 * np.pi * rng.uniform(8.0, 32.0) * t + rng.uniform(0, 6.28))
    elif ftype == "noise":
        A = rng.normal(size=L)
    else:
        raise ValueError(f"Unknown fault type {ftype}")

    rms = float(np.sqrt(np.mean(A * A) + 1e-12))
    A = A * (target_rms / rms)
    return A


def generate_session(spec: RegimeSpec, seed: int, B: int = 32) -> dict:
    """Generate one deterministic session matching CONTRACT.md."""
    rng = np.random.default_rng(seed)
    C = spec.channels
    f = spec.rate
    T = 4 * f
    L = f // 2
    D = f // 24
    K = spec.n_sources

    W = _build_leadfield(rng, C, K)
    Z = _generate_sources(rng, B, K, T, f, spec.signal_mode)
    G_sig = np.einsum("ck,bkt->bct", W, Z)
    # Normalize volume-conducted component to exact nominal RMS = 1.0
    g_rms = float(np.sqrt(np.mean(G_sig * G_sig)))
    G_sig /= g_rms
    W_scaled = W / g_rms

    L_sig = _generate_local_activity(rng, B, C, T, f, spec.local_rms)
    Y_f64 = G_sig + L_sig
    # Safety check: clean EEG stays well inside [-10, 10]
    peak = float(np.max(np.abs(Y_f64)))
    if peak > 8.5:
        scale = 8.0 / peak
        G_sig *= scale
        L_sig *= scale
        Y_f64 = G_sig + L_sig
    local_rms_actual = float(np.sqrt(np.mean(L_sig * L_sig)))
    Y = Y_f64.astype(np.float32)

    h = _draw_delays(rng, B, C, D, spec.delay_mode)
    Y_del = _apply_delay_linear(Y.astype(np.float64), h)

    M, F = _generate_masks(
        rng, B, C, K,
        spec.miss_rate, spec.fault_rate,
        spec.miss_persist, spec.fault_persist,
    )
    G = ~(M | F)

    # Apply hidden contact faults on received clock
    A_all = np.zeros((B, C, 8, L), dtype=np.float64)
    Q = np.ones((B, C, 8), dtype=np.float64)
    Q[M] = 0.0

    weights = np.array(spec.fault_weights, dtype=np.float64)
    weights /= weights.sum()
    Y_del_p = Y_del.reshape(B, C, 8, L).copy()

    for b in range(B):
        for c in range(C):
            run_ftype = None
            for p in range(8):
                if not F[b, c, p]:
                    run_ftype = None
                    continue
                if run_ftype is None or rng.random() < 0.35:
                    run_ftype = FAULT_TYPES[int(rng.choice(len(FAULT_TYPES), p=weights))]
                A_p = _make_fault_patch(
                    rng, run_ftype, Y_del_p[b, c, p], f,
                    spec.fault_amp_range[0], spec.fault_amp_range[1],
                )
                A_all[b, c, p] = A_p
                a_rms = float(np.sqrt(np.mean(A_p * A_p)))
                Q[b, c, p] = 1.0 / (1.0 + (a_rms / 0.55) ** 2)

    noise = rng.normal(0.0, spec.noise_std, size=(B, C, 8, L))
    x_p = Y_del_p + A_all + noise
    x_p[M] = 0.0
    x = x_p.reshape(B, C, T).astype(np.float32)
    # Guarantee bit-exact zeros on M after float32 cast
    x.reshape(B, C, 8, L)[M] = 0.0

    return {
        "regime_id": spec.regime_id,
        "regime_name": spec.name,
        "seed": seed,
        "B": B,
        "C": C,
        "f": f,
        "D": D,
        "K": K,
        "sigma": spec.noise_std,
        "local_rms": local_rms_actual,
        "x": x,
        "missing": M.copy(),
        "Y": Y,
        "G_sig": G_sig.astype(np.float32),
        "L_sig": L_sig.astype(np.float32),
        "W": W_scaled,
        "F": F,
        "G": G,
        "h": h,
        "Q": Q,
    }


def generate_boundary_session(seed: int = 99001) -> dict:
    """Boundary/edge session with sparse async rows (0,1,2,3 received), h=0, h=+-D."""
    spec = REGIMES[0]
    sess = generate_session(spec, seed=seed, B=32)
    M = sess["missing"].copy()
    F = sess["F"].copy()
    h = sess["h"].copy()
    C = sess["C"]
    C_sync = (2 * C) // 3
    D = sess["D"]
    L = sess["f"] // 2

    # Inject extreme sparse async rows on b=12..15 (0, 1, 2, 3 received packets)
    M[12, C_sync, :] = True        # 0 received packets
    M[13, C_sync, :] = True
    M[13, C_sync, 0] = False       # 1 received packet
    M[14, C_sync, :] = True
    M[14, C_sync, [1, 5]] = False  # 2 received packets
    M[15, C_sync, :] = True
    M[15, C_sync, [0, 3, 7]] = False  # 3 received packets
    F[M] = False

    # Inject exact boundary delays
    h[16, C_sync] = 0.0
    h[17, C_sync] = float(D)
    h[18, C_sync] = -float(D)

    # Recompute x consistently with updated M and h
    Y_del = _apply_delay_linear(sess["Y"].astype(np.float64), h)
    rng = np.random.default_rng(seed + 777)
    x_p = Y_del.reshape(32, C, 8, L) + rng.normal(0.0, sess["sigma"], size=(32, C, 8, L))
    x_p[M] = 0.0
    x = x_p.reshape(32, C, 8 * L).astype(np.float32)
    x.reshape(32, C, 8, L)[M] = 0.0

    sess["x"] = x
    sess["missing"] = M
    sess["F"] = F
    sess["G"] = ~(M | F)
    sess["h"] = h
    return sess


def get_scored_sessions() -> list[tuple[RegimeSpec, list[int]]]:
    """Return the 12 regimes with 2 independent fixed subject seeds each (24 sessions)."""
    base = 731900
    out = []
    for idx, spec in enumerate(REGIMES):
        s1 = base + idx * 101 + 17
        s2 = base + idx * 101 + 59
        out.append((spec, [s1, s2]))
    return out
