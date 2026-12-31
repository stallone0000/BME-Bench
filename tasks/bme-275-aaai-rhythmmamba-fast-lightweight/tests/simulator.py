"""Independent 12-regime optical pulse & artifact physics simulator strictly from CONTRACT.md."""
from __future__ import annotations
import numpy as np

T = 720
FS = 30.0
TIME = np.arange(T, dtype=np.float64) / FS
CLIPS_PER_REGIME = 56
MASTER_SALT = 0x5B3E2751

REGIMES = [
    "nominal_mixed",
    "green_lamp_inband_tracker",
    "drifting_lamp_transfer",
    "inband_motion_crossing",
    "motion_colour_drift_nonlinear",
    "rapid_hr_acceleration",
    "brady_tachy_extremes",
    "complex_morphology_amplitude_shift",
    "multi_cell_occlusions",
    "low_snr_dark_skin_weak_pulse",
    "coupled_lamp_motion_occlusion",
    "coupled_nonstationary_full_stress",
]


def _band_process(
    rng: np.random.Generator,
    n: int,
    f_low: float,
    f_high: float,
    power_exp: float = 0.0,
) -> np.ndarray:
    """Zero-mean unit-std smooth band-limited Gaussian process without wrap artifacts."""
    n2 = 2 * n
    freqs = np.fft.rfftfreq(n2, d=1.0 / FS)
    spec = (rng.normal(size=freqs.shape) + 1j * rng.normal(size=freqs.shape))
    spec[0] = 0.0
    mask = np.zeros_like(freqs)
    in_band = (freqs >= f_low) & (freqs <= f_high)
    mask[in_band] = 1.0
    # Smooth cosine roll-off at band edges
    bw = max(0.05, 0.12 * (f_high - f_low))
    lo_edge = (freqs >= max(0.0, f_low - bw)) & (freqs < f_low)
    hi_edge = (freqs > f_high) & (freqs <= f_high + bw)
    if np.any(lo_edge):
        mask[lo_edge] = 0.5 * (1.0 + np.cos(np.pi * (f_low - freqs[lo_edge]) / bw))
    if np.any(hi_edge):
        mask[hi_edge] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_edge] - f_high) / bw))
    weight = mask * np.where(freqs > 0, (np.maximum(freqs, 0.05)) ** (-power_exp), 0.0)
    sig = np.fft.irfft(spec * weight, n=n2)
    seg = sig[n // 2 : n // 2 + n].copy()
    seg -= seg.mean()
    s = seg.std()
    return seg / s if s > 1e-12 else seg


def _slow_curve(rng: np.random.Generator, f_max: float = 0.07) -> np.ndarray:
    """Smooth zero-mean slow temporal curve normalized to max(|x|) <= 1."""
    raw = _band_process(rng, T, 0.015, f_max, power_exp=0.5)
    # Add gentle linear trend
    lin = np.linspace(-1.0, 1.0, T) * rng.uniform(-0.8, 0.8)
    y = 0.65 * raw / max(np.max(np.abs(raw)), 1e-6) + 0.35 * lin
    y -= y.mean()
    m = np.max(np.abs(y))
    return y / m if m > 1e-12 else y


def _soft_clamp(x: np.ndarray, lo: float, hi: float, margin: float = 1.5) -> np.ndarray:
    mid_lo = lo + margin
    mid_hi = hi - margin
    y = x.copy()
    below = y < mid_lo
    if np.any(below):
        y[below] = mid_lo - margin * np.tanh((mid_lo - y[below]) / margin)
    above = y > mid_hi
    if np.any(above):
        y[above] = mid_hi + margin * np.tanh((y[above] - mid_hi) / margin)
    return np.clip(y, lo, hi)


def _generate_hr(rng: np.random.Generator, regime: str, clip_idx: int) -> tuple[np.ndarray, float]:
    """Generate instantaneous fundamental rate in [47, 148] bpm."""
    f_rsa = rng.uniform(0.16, 0.34)
    phi_rsa = rng.uniform(0.0, 2.0 * np.pi)
    rsa_fm = 0.02 * np.sin(2.0 * np.pi * rng.uniform(0.03, 0.07) * TIME + rng.uniform(0, 2 * np.pi))
    rsa_phase = 2.0 * np.pi * (f_rsa * TIME + np.cumsum(rsa_fm) / FS)
    mayer = _band_process(rng, T, 0.035, 0.11, power_exp=0.4)

    if regime == "brady_tachy_extremes":
        if clip_idx % 2 == 0:
            hr0 = rng.uniform(50.5, 62.0)
            a_rsa = rng.uniform(1.5, 3.8)
            a_mayer = rng.uniform(1.0, 2.8)
            accel = rng.uniform(-4.0, 5.0) * np.tanh((TIME - rng.uniform(7.0, 17.0)) / rng.uniform(2.5, 4.5))
        else:
            hr0 = rng.uniform(118.0, 140.0)
            a_rsa = rng.uniform(1.8, 4.5)
            a_mayer = rng.uniform(1.2, 3.5)
            accel = rng.uniform(-7.0, 6.0) * np.tanh((TIME - rng.uniform(7.0, 17.0)) / rng.uniform(2.5, 4.5))
    elif regime == "rapid_hr_acceleration":
        pattern = clip_idx % 3
        a_rsa = rng.uniform(3.0, 6.8)
        a_mayer = rng.uniform(2.0, 4.5)
        if pattern == 0:
            # Steep monotonic ramp / sigmoid acceleration or deceleration
            delta = rng.choice([-1.0, 1.0]) * rng.uniform(32.0, 52.0)
            hr0 = rng.uniform(72.0, 108.0)
            t_mid = rng.uniform(7.5, 16.5)
            tau = rng.uniform(1.3, 2.8)
            accel = 0.5 * delta * np.tanh((TIME - t_mid) / tau)
        elif pattern == 1:
            # Transient surge and recovery (Gaussian bump)
            sign = rng.choice([-1.0, 1.0])
            amp = rng.uniform(26.0, 44.0)
            hr0 = rng.uniform(60.0, 90.0) if sign > 0 else rng.uniform(98.0, 130.0)
            t_mid = rng.uniform(8.0, 16.0)
            sigma_t = rng.uniform(1.7, 3.0)
            accel = sign * amp * np.exp(-0.5 * ((TIME - t_mid) / sigma_t) ** 2)
        else:
            # Double shift (accelerate then decelerate)
            hr0 = rng.uniform(74.0, 106.0)
            d1 = rng.choice([-1.0, 1.0]) * rng.uniform(24.0, 38.0)
            d2 = -d1 * rng.uniform(0.75, 1.1)
            t1 = rng.uniform(5.5, 9.5)
            t2 = rng.uniform(14.5, 18.5)
            tau = rng.uniform(1.3, 2.2)
            accel = 0.5 * d1 * np.tanh((TIME - t1) / tau) + 0.5 * d2 * np.tanh((TIME - t2) / tau)
    elif regime == "coupled_nonstationary_full_stress":
        hr0 = rng.uniform(66.0, 114.0)
        a_rsa = rng.uniform(2.5, 5.8)
        a_mayer = rng.uniform(1.8, 4.0)
        delta = rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 38.0)
        t_mid = rng.uniform(8.0, 16.0)
        tau = rng.uniform(1.7, 3.2)
        accel = 0.5 * delta * np.tanh((TIME - t_mid) / tau)
    else:
        hr0 = rng.uniform(56.0, 116.0)
        a_rsa = rng.uniform(1.5, 4.5)
        a_mayer = rng.uniform(1.0, 3.2)
        delta = rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 14.0)
        t_mid = rng.uniform(7.0, 17.0)
        tau = rng.uniform(2.8, 5.0)
        accel = 0.5 * delta * np.tanh((TIME - t_mid) / tau)

    hr = hr0 + a_rsa * np.sin(rsa_phase + phi_rsa) + a_mayer * mayer + accel
    hr = _soft_clamp(hr, 47.2, 147.8, margin=1.5)
    return hr, f_rsa


def _generate_pulse_waveform(
    rng: np.random.Generator,
    hr: np.ndarray,
    f_rsa: float,
    regime: str,
) -> np.ndarray:
    """Integrate phase per CONTRACT.md and synthesize signed blood volume waveform."""
    dphi = 0.5 * (hr[:-1] + hr[1:]) / 1800.0
    phi0 = rng.uniform(0.0, 1.0)
    phi = np.empty(T, dtype=np.float64)
    phi[0] = phi0
    phi[1:] = phi0 + np.cumsum(dphi)

    if regime in ("complex_morphology_amplitude_shift", "coupled_nonstationary_full_stress"):
        env_mod = rng.uniform(0.14, 0.28) * np.sin(2.0 * np.pi * f_rsa * TIME + rng.uniform(0, 2 * np.pi))
        env_slow = rng.uniform(0.16, 0.30) * _slow_curve(rng, 0.06)
        env = np.clip(1.0 + env_mod + env_slow, 0.48, 1.60)
        h2_0 = rng.uniform(0.24, 0.40)
        h3_0 = rng.uniform(0.08, 0.16)
        h2 = np.clip(h2_0 + rng.uniform(0.05, 0.10) * _slow_curve(rng, 0.06), 0.10, 0.46)
        h3 = np.clip(h3_0 + rng.uniform(0.02, 0.06) * _slow_curve(rng, 0.06), 0.03, 0.20)
    else:
        env_mod = rng.uniform(0.05, 0.14) * np.sin(2.0 * np.pi * f_rsa * TIME + rng.uniform(0, 2 * np.pi))
        env_slow = rng.uniform(0.05, 0.14) * _slow_curve(rng, 0.05)
        env = np.clip(1.0 + env_mod + env_slow, 0.65, 1.40)
        h2_0 = rng.uniform(0.16, 0.32)
        h3_0 = rng.uniform(0.04, 0.11)
        h2 = np.clip(h2_0 + rng.uniform(0.02, 0.05) * _slow_curve(rng, 0.05), 0.08, 0.38)
        h3 = np.clip(h3_0 + rng.uniform(0.01, 0.03) * _slow_curve(rng, 0.05), 0.02, 0.15)

    psi2 = rng.uniform(0.0, 2.0 * np.pi)
    psi3 = rng.uniform(0.0, 2.0 * np.pi)
    wave = env * (
        np.cos(2.0 * np.pi * phi)
        + h2 * np.cos(4.0 * np.pi * phi + psi2)
        + h3 * np.cos(6.0 * np.pi * phi + psi3)
    )
    wave -= wave.mean()
    wave /= wave.std()
    return wave


def _window_envelope(t0: float, dur: float, ramp: float = 0.8) -> np.ndarray:
    """Smooth raised-cosine temporal window in [0, 1]."""
    w = np.zeros(T, dtype=np.float64)
    t1 = t0 + dur
    ramp = min(ramp, 0.45 * dur)
    up = (TIME >= t0) & (TIME < t0 + ramp)
    mid = (TIME >= t0 + ramp) & (TIME <= t1 - ramp)
    dn = (TIME > t1 - ramp) & (TIME <= t1)
    if ramp > 0:
        w[up] = 0.5 * (1.0 - np.cos(np.pi * (TIME[up] - t0) / ramp))
        w[dn] = 0.5 * (1.0 - np.cos(np.pi * (t1 - TIME[dn]) / ramp))
    w[mid] = 1.0
    return w


def _generate_illumination(
    rng: np.random.Generator,
    hr: np.ndarray,
    regime: str,
) -> np.ndarray:
    """Generate log-illumination field of shape (T, 6, 4, 3) across strips and skin."""
    y = (np.arange(6, dtype=np.float64) - 2.5) / 2.5  # [-1, 1]
    x = (np.arange(4, dtype=np.float64) - 1.5) / 1.5  # [-1, 1]
    Y, X = np.meshgrid(y, x, indexing="ij")  # (6, 4)
    skin_mask = np.zeros((6, 4), dtype=np.float64)
    skin_mask[1:5, :] = 1.0

    # Regime-dependent amplitudes and drift
    if regime == "green_lamp_inband_tracker":
        amp_b, amp_t, amp_g = rng.uniform(0.010, 0.024), rng.uniform(0.008, 0.018), rng.uniform(0.007, 0.014)
        track_amp = rng.uniform(0.009, 0.017)
        grad_scale, drift_scale = 0.22, 0.10
    elif regime == "drifting_lamp_transfer":
        amp_b, amp_t, amp_g = rng.uniform(0.014, 0.032), rng.uniform(0.010, 0.024), rng.uniform(0.007, 0.014)
        track_amp = rng.uniform(0.005, 0.011)
        grad_scale, drift_scale = 0.34, 0.24
    elif regime in ("coupled_lamp_motion_occlusion", "coupled_nonstationary_full_stress"):
        amp_b, amp_t, amp_g = rng.uniform(0.010, 0.022), rng.uniform(0.008, 0.018), rng.uniform(0.005, 0.011)
        track_amp = rng.uniform(0.005, 0.011)
        grad_scale, drift_scale = 0.25, 0.18 if regime == "coupled_nonstationary_full_stress" else 0.12
    else:
        amp_b, amp_t, amp_g = rng.uniform(0.006, 0.016), rng.uniform(0.005, 0.013), rng.uniform(0.0025, 0.0065)
        track_amp = rng.uniform(0.000, 0.004)
        grad_scale, drift_scale = 0.16, 0.08

    # Mode 1: common brightness
    u_bright = amp_b * (
        0.65 * _band_process(rng, T, 0.06, 6.5, power_exp=0.5)
        + 0.35 * np.cos(2.0 * np.pi * rng.uniform(0.7, 3.8) * TIME + rng.uniform(0, 2 * np.pi))
    )
    c_bright = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    # Mode 2: red vs blue tint
    u_tint = amp_t * (
        0.65 * _band_process(rng, T, 0.06, 5.5, power_exp=0.5)
        + 0.35 * np.cos(2.0 * np.pi * rng.uniform(0.6, 3.5) * TIME + rng.uniform(0, 2 * np.pi))
    )
    c_tint = np.array([1.0, rng.uniform(-0.07, 0.07), -1.0], dtype=np.float64)

    # Mode 3: green-biased lamp modulation (broadband + periodic + optional pulse-band tracker)
    f_per1 = rng.uniform(0.85, 2.8)
    f_per2 = rng.uniform(2.0, 5.5)
    u_green = amp_g * (
        0.55 * _band_process(rng, T, 0.15, 7.0, power_exp=0.35)
        + 0.30 * np.cos(2.0 * np.pi * f_per1 * TIME + rng.uniform(0, 2 * np.pi))
        + 0.15 * np.cos(2.0 * np.pi * f_per2 * TIME + rng.uniform(0, 2 * np.pi))
    )
    if track_amp > 1e-6:
        # Optical disturbance following/crossing the pulse band for several beats
        dur = rng.uniform(6.0, 13.5)
        t0 = rng.uniform(2.0, 22.0 - dur)
        win = _window_envelope(t0, dur, ramp=0.9)
        df_start = rng.uniform(-0.18, 0.18)
        df_end = rng.uniform(-0.18, 0.18)
        df = np.linspace(df_start, df_end, T) + rng.uniform(-0.04, 0.04) * np.sin(2.0 * np.pi * 0.15 * TIME)
        f_dist = np.clip(hr / 60.0 + df, 0.55, 3.2)
        dphi_d = 0.5 * (f_dist[:-1] + f_dist[1:]) / FS
        phi_d = np.empty(T, dtype=np.float64)
        phi_d[0] = rng.uniform(0.0, 1.0)
        phi_d[1:] = phi_d[0] + np.cumsum(dphi_d)
        h2_d = rng.uniform(0.10, 0.28)
        u_green = u_green + track_amp * win * (
            np.cos(2.0 * np.pi * phi_d) + h2_d * np.cos(4.0 * np.pi * phi_d + rng.uniform(0, 2 * np.pi))
        )
    c_green = np.array([rng.uniform(0.12, 0.34), 1.0, rng.uniform(0.12, 0.34)], dtype=np.float64)

    log_L = np.zeros((T, 6, 4, 3), dtype=np.float64)
    for u_mode, c_mode in ((u_bright, c_bright), (u_tint, c_tint), (u_green, c_green)):
        gy = rng.uniform(-grad_scale, grad_scale)
        gx = rng.uniform(-grad_scale, grad_scale)
        gxy = rng.uniform(-0.4 * grad_scale, 0.4 * grad_scale)
        gy2 = rng.uniform(-0.25 * grad_scale, 0.25 * grad_scale)
        spatial = np.clip(1.0 + gy * Y + gx * X + gxy * X * Y + gy2 * (Y ** 2 - 0.5), 0.55, 1.55)
        # Slow drift in skin-to-reference transfer
        drift_t = drift_scale * _slow_curve(rng, 0.055)
        drift_spatial = skin_mask * (1.0 + rng.uniform(-0.25, 0.25) * Y + rng.uniform(-0.25, 0.25) * X)
        # shape (T, 6, 4)
        gain_t = spatial[None, :, :] * (1.0 + drift_t[:, None, None] * drift_spatial[None, :, :])
        log_L += (u_mode[:, None, None] * gain_t)[..., None] * c_mode[None, None, None, :]

    return log_L


def _generate_motion(
    rng: np.random.Generator,
    hr: np.ndarray,
    regime: str,
) -> np.ndarray:
    """Generate log-motion field of shape (T, 4, 4, 3) on skin rows 1..4 ONLY."""
    if regime == "inband_motion_crossing":
        amp_sh, amp_loc = rng.uniform(0.016, 0.032), rng.uniform(0.008, 0.018)
        cross_amp = rng.uniform(0.012, 0.024)
        alpha_spread, drift_amp, q_nl = 0.34, 0.10, 0.35
    elif regime == "motion_colour_drift_nonlinear":
        amp_sh, amp_loc = rng.uniform(0.015, 0.028), rng.uniform(0.006, 0.014)
        cross_amp = rng.uniform(0.006, 0.014)
        alpha_spread, drift_amp, q_nl = 0.28, 0.24, 0.90
    elif regime in ("coupled_lamp_motion_occlusion", "coupled_nonstationary_full_stress"):
        amp_sh, amp_loc = rng.uniform(0.012, 0.024), rng.uniform(0.006, 0.013)
        cross_amp = rng.uniform(0.006, 0.014)
        alpha_spread = 0.28
        drift_amp = 0.20 if regime == "coupled_nonstationary_full_stress" else 0.12
        q_nl = 0.70 if regime == "coupled_nonstationary_full_stress" else 0.45
    else:
        amp_sh, amp_loc = rng.uniform(0.007, 0.016), rng.uniform(0.003, 0.008)
        cross_amp = rng.uniform(0.000, 0.006)
        alpha_spread, drift_amp, q_nl = 0.22, 0.08, 0.35

    # Shared rigid head motion
    m_shared = amp_sh * _band_process(rng, T, 0.12, 5.5, power_exp=0.55)
    if cross_amp > 1e-6:
        # Periodic/chirp motion crossing pulse fundamental or 2nd harmonic
        harm = rng.choice([1.0, 2.0], p=[0.65, 0.35])
        f_cross = np.clip(harm * (hr / 60.0) + np.linspace(rng.uniform(-0.35, -0.10), rng.uniform(0.10, 0.35), T), 0.5, 5.8)
        dphi_m = 0.5 * (f_cross[:-1] + f_cross[1:]) / FS
        phi_m = np.empty(T, dtype=np.float64)
        phi_m[0] = rng.uniform(0.0, 1.0)
        phi_m[1:] = phi_m[0] + np.cumsum(dphi_m)
        m_shared = m_shared + cross_amp * np.cos(2.0 * np.pi * phi_m)

    # Spatial weighting of shared motion across (4, 4) skin cells
    ys = (np.arange(4, dtype=np.float64) - 1.5) / 1.5
    xs = (np.arange(4, dtype=np.float64) - 1.5) / 1.5
    YS, XS = np.meshgrid(ys, xs, indexing="ij")
    w_sh = np.clip(1.0 + rng.uniform(-0.25, 0.25) * YS + rng.uniform(-0.25, 0.25) * XS + rng.normal(0, 0.08, (4, 4)), 0.55, 1.45)

    # Local non-rigid motion (4 regional modes + fine tile perturbation)
    m_local = np.zeros((T, 4, 4), dtype=np.float64)
    for qr in range(2):
        for qc in range(2):
            sig_q = amp_loc * _band_process(rng, T, 0.15, 5.0, power_exp=0.5)
            w_sub = rng.uniform(0.7, 1.3, size=(2, 2))
            m_local[:, 2 * qr : 2 * qr + 2, 2 * qc : 2 * qc + 2] += sig_q[:, None, None] * w_sub[None, :, :]

    m_b = m_shared[:, None, None] * w_sh[None, :, :] + m_local
    # Coupled R-vs-B balance genuinely changes together with brightness (bounded away from zero)
    rho_rb = rng.choice([-1.0, 1.0]) * rng.uniform(0.40, 0.72)
    m_rb_aux = 0.10 * amp_sh * _band_process(rng, T, 0.12, 4.5, power_exp=0.6)
    m_rb = rho_rb * m_b + m_rb_aux[:, None, None] * np.clip(1.0 + 0.15 * XS[None, :, :], 0.7, 1.3)

    # Tile-dependent green coupling + slow colour drift
    alpha0 = rng.uniform(-alpha_spread, alpha_spread, size=(4, 4))
    beta0 = rng.uniform(-0.24, 0.24, size=(4, 4))
    drift_a = _slow_curve(rng, 0.055)
    drift_b = _slow_curve(rng, 0.055)
    alpha_t = np.clip(
        alpha0[None, :, :] + drift_amp * drift_a[:, None, None] * rng.uniform(0.5, 1.2, size=(1, 4, 4)),
        -0.42,
        0.42,
    )
    beta_t = np.clip(
        beta0[None, :, :] + 0.7 * drift_amp * drift_b[:, None, None] * rng.uniform(0.5, 1.2, size=(1, 4, 4)),
        -0.36,
        0.36,
    )

    # Weaker nonlinear contribution (specular / curved Lambertian shading)
    m2 = m_b ** 2
    m2 -= m2.mean(axis=0, keepdims=True)
    q_vec = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.5, 1.1) * rng.choice([-1.0, 1.0]), rng.uniform(-0.3, 0.3)])

    log_M = np.empty((T, 4, 4, 3), dtype=np.float64)
    log_M[..., 0] = m_b + m_rb + q_nl * q_vec[0] * m2
    log_M[..., 1] = (1.0 + alpha_t) * m_b + beta_t * m_rb + q_nl * q_vec[1] * m2
    log_M[..., 2] = m_b - m_rb + q_nl * q_vec[2] * m2
    return log_M


def _apply_occlusions(
    rng: np.random.Generator,
    lin_skin: np.ndarray,
    regime: str,
) -> np.ndarray:
    """Apply short local occlusions spoiling multiple cells simultaneously on skin (T, 4, 4, 3)."""
    if regime == "multi_cell_occlusions":
        n_events = int(rng.integers(2, 5))
    elif regime == "coupled_lamp_motion_occlusion":
        n_events = int(rng.integers(1, 3))
    elif regime in ("nominal_mixed", "coupled_nonstationary_full_stress"):
        n_events = 1 if rng.random() < 0.45 else 0
    else:
        n_events = 1 if rng.random() < 0.25 else 0

    if n_events == 0:
        return lin_skin

    out = lin_skin.copy()
    occupied_count = np.zeros(T, dtype=np.int32)
    for _ in range(n_events):
        dur_frames = int(rng.integers(24, 88))
        t0_frame = int(rng.integers(35, T - dur_frames - 35))
        # Ensure at least 2 quadrants (>= 8 cells) remain clean at every frame
        if np.max(occupied_count[t0_frame : t0_frame + dur_frames]) >= 5:
            continue
        pattern = rng.choice(["quadrant", "partial_quad", "cross_quad"])
        cells: list[tuple[int, int]] = []
        if pattern == "quadrant":
            qr, qc = int(rng.integers(0, 2)), int(rng.integers(0, 2))
            cells = [(2 * qr + dr, 2 * qc + dc) for dr in range(2) for dc in range(2)]
        elif pattern == "partial_quad":
            qr, qc = int(rng.integers(0, 2)), int(rng.integers(0, 2))
            k = int(rng.integers(2, 4))
            all_c = [(2 * qr + dr, 2 * qc + dc) for dr in range(2) for dc in range(2)]
            idx = rng.choice(len(all_c), size=k, replace=False)
            cells = [all_c[i] for i in idx]
        else:
            r0 = int(rng.integers(0, 3))
            c0 = int(rng.integers(0, 3))
            k = int(rng.integers(2, 5))
            all_c = [(r0 + dr, c0 + dc) for dr in range(2) for dc in range(2)]
            idx = rng.choice(len(all_c), size=k, replace=False)
            cells = [all_c[i] for i in idx]

        occupied_count[t0_frame : t0_frame + dur_frames] += len(cells)
        win = _window_envelope(t0_frame / FS, dur_frames / FS, ramp=rng.uniform(0.12, 0.28))
        occ_peak = rng.uniform(0.40, 0.90)
        occ_w = (occ_peak * win)[:, None]  # (T, 1)
        # Occluder color (dark shadow/hair or brighter hand/object)
        if rng.random() < 0.7:
            occ_rgb = rng.uniform(0.04, 0.14, size=(1, 3))
        else:
            occ_rgb = rng.uniform(0.55, 0.88, size=(1, 3))
        occ_ripple = 1.0 + 0.06 * _band_process(rng, T, 0.5, 4.5, power_exp=0.4)[:, None]
        occ_sig = np.clip(occ_rgb * occ_ripple, 0.035, 0.95)
        for r, c in cells:
            out[:, r, c, :] = (1.0 - occ_w) * out[:, r, c, :] + occ_w * occ_sig
    return out


def generate_clip(regime_idx: int, clip_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Deterministically generate one hidden recording strictly adhering to CONTRACT.md."""
    regime = REGIMES[regime_idx]
    seed = (MASTER_SALT ^ ((regime_idx + 1) * 1000003) ^ ((clip_idx + 1) * 9176)) & 0xFFFFFFFF
    rng = np.random.Generator(np.random.PCG64(seed))

    hr, f_rsa = _generate_hr(rng, regime, clip_idx)
    true_wave = _generate_pulse_waveform(rng, hr, f_rsa, regime)

    # Base reflectance (6, 4, 3)
    R_base = np.empty((6, 4, 3), dtype=np.float64)
    if regime == "low_snr_dark_skin_weak_pulse":
        g_skin = rng.uniform(0.10, 0.22)
        r_skin = g_skin * rng.uniform(1.20, 1.48)
        b_skin = g_skin * rng.uniform(0.55, 0.80)
        alpha_G = rng.uniform(0.0019, 0.0029)
        sigma_read = rng.uniform(3.2e-4, 5.5e-4)
        k_shot = rng.uniform(1.4e-6, 2.8e-6)
    else:
        g_skin = rng.uniform(0.22, 0.48)
        r_skin = g_skin * rng.uniform(1.16, 1.42)
        b_skin = g_skin * rng.uniform(0.62, 0.86)
        alpha_G = rng.uniform(0.0028, 0.0052)
        sigma_read = rng.uniform(1.6e-4, 3.4e-4)
        k_shot = rng.uniform(4.5e-7, 1.4e-6)

    skin_rgb0 = np.clip(np.array([r_skin, g_skin, b_skin]), 0.07, 0.76)
    skin_shade = np.clip(1.0 + rng.normal(0.0, 0.07, size=(4, 4, 1)), 0.78, 1.22)
    R_base[1:5, :, :] = np.clip(skin_rgb0[None, None, :] * skin_shade, 0.06, 0.80)

    # Reference strips (rows 0 and 5): diffuse nonpulsatile
    ref_level = rng.uniform(0.36, 0.70)
    ref_tint = np.array([rng.uniform(0.95, 1.05), 1.0, rng.uniform(0.95, 1.05)])
    for r_strip in (0, 5):
        strip_shade = np.clip(1.0 + rng.normal(0.0, 0.05, size=(4, 1)), 0.85, 1.15)
        R_base[r_strip, :, :] = np.clip(ref_level * ref_tint[None, :] * strip_shade, 0.20, 0.82)

    # Pulsatile optical depth on skin (positive volume decreases reflected light)
    ys = (np.arange(4, dtype=np.float64) - 1.5) / 1.5
    xs = (np.arange(4, dtype=np.float64) - 1.5) / 1.5
    YS, XS = np.meshgrid(ys, xs, indexing="ij")
    s_tile = np.clip(1.08 - 0.14 * (YS ** 2 + XS ** 2) + rng.normal(0.0, 0.14, size=(4, 4)), 0.55, 1.45)
    s_tile /= s_tile.mean()
    p_R = rng.uniform(0.12, 0.32)
    p_B = rng.uniform(0.12, 0.32)
    p_vec = np.empty((4, 4, 3), dtype=np.float64)
    p_vec[..., 0] = np.clip(p_R + rng.normal(0.0, 0.012, size=(4, 4)), 0.10, 0.35)
    p_vec[..., 1] = 1.0
    p_vec[..., 2] = np.clip(p_B + rng.normal(0.0, 0.012, size=(4, 4)), 0.10, 0.35)

    log_pulse_skin = -alpha_G * (s_tile[..., None] * p_vec)[None, :, :, :] * true_wave[:, None, None, None]

    # Illumination (all 6 rows) & Motion (skin rows 1..4 only)
    log_L = _generate_illumination(rng, hr, regime)
    log_M_skin = _generate_motion(rng, hr, regime)

    log_I = np.log(R_base)[None, :, :, :] + log_L
    log_I[:, 1:5, :, :] += log_pulse_skin + log_M_skin

    lin_I = np.exp(log_I)
    lin_I[:, 1:5, :, :] = _apply_occlusions(rng, lin_I[:, 1:5, :, :], regime)

    # Signal-dependent sensor noise on both skin and strips, clipping to [0.035, 0.99], 14-bit rounding (ties to even)
    sigma = np.sqrt(sigma_read ** 2 + k_shot * np.clip(lin_I, 0.035, 1.0))
    lin_noisy = lin_I + rng.normal(0.0, sigma)
    lin_clipped = np.clip(lin_noisy, 0.035, 0.99)
    raw_rgb = np.rint(lin_clipped * 16383.0) / 16383.0
    raw_rgb = np.ascontiguousarray(raw_rgb, dtype=np.float64)

    meta = {
        "regime": regime,
        "regime_idx": regime_idx,
        "clip_idx": clip_idx,
        "hr_min": float(hr.min()),
        "hr_max": float(hr.max()),
        "alpha_G": float(alpha_G),
    }
    return raw_rgb, true_wave, hr, meta


def generate_boundary_probes() -> list[tuple[str, np.ndarray]]:
    """Generate in-domain boundary stress probes for integration & numerical safety checks."""
    probes: list[tuple[str, np.ndarray]] = []
    # Probe 1: Near-saturation bright + near-dark clipping extremes with valid pulse at 47.0 bpm
    rng1 = np.random.Generator(np.random.PCG64(0xB001))
    hr1 = np.full(T, 47.0, dtype=np.float64)
    phi1 = np.cumsum(np.r_[0.0, 0.5 * (hr1[:-1] + hr1[1:]) / 1800.0])
    b1 = np.cos(2.0 * np.pi * phi1) + 0.22 * np.cos(4.0 * np.pi * phi1 + 0.7)
    raw1 = np.full((T, 6, 4, 3), 0.94, dtype=np.float64)
    raw1[:, 1:3, :, :] = 0.048
    raw1[:, 1:5, :, 1] *= np.exp(-0.004 * b1[:, None, None])
    raw1 += rng1.normal(0.0, 2e-4, size=raw1.shape)
    raw1 = np.rint(np.clip(raw1, 0.035, 0.99) * 16383.0) / 16383.0
    probes.append(("boundary_low_hr_47_clip_edges", np.ascontiguousarray(raw1, dtype=np.float64)))

    # Probe 2: Upper HR boundary 148.0 bpm with strong occlusion step
    rng2 = np.random.Generator(np.random.PCG64(0xB002))
    hr2 = np.full(T, 148.0, dtype=np.float64)
    phi2 = np.cumsum(np.r_[0.0, 0.5 * (hr2[:-1] + hr2[1:]) / 1800.0])
    b2 = np.cos(2.0 * np.pi * phi2) + 0.25 * np.cos(4.0 * np.pi * phi2 + 1.2) + 0.1 * np.cos(6.0 * np.pi * phi2)
    raw2 = np.full((T, 6, 4, 3), 0.45, dtype=np.float64)
    raw2[:, 1:5, :, 0] *= np.exp(-0.001 * b2[:, None, None])
    raw2[:, 1:5, :, 1] *= np.exp(-0.0045 * b2[:, None, None])
    raw2[:, 1:5, :, 2] *= np.exp(-0.001 * b2[:, None, None])
    raw2[200:260, 1:3, 0:2, :] = 0.035
    raw2 += rng2.normal(0.0, 3e-4, size=raw2.shape)
    raw2 = np.rint(np.clip(raw2, 0.035, 0.99) * 16383.0) / 16383.0
    probes.append(("boundary_high_hr_148_step_occ", np.ascontiguousarray(raw2, dtype=np.float64)))

    return probes
