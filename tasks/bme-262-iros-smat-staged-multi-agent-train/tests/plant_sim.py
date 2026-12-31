"""Independent biomechanical hip-exoskeleton plant simulator & adversarial trial suite.

Strictly derived from /workspace/CONTRACT.md.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

DT = 0.02
TWO_PI = 2.0 * np.pi
FULL_TICKS = 1300
SHORT_TICKS = 420
PILOT_START = 120
ACTIVE_START = 300
SCORE_START = 315


class StrideHarmonics:
    """Centered first six Fourier harmonics of hips.txt (periodic on phase in [0, 1))."""

    def __init__(self, hips_path: str):
        raw = np.loadtxt(hips_path, dtype=np.float64)
        if raw.shape != (100, 2):
            raise ValueError(f"Unexpected hips.txt shape: {raw.shape}")
        n = raw.shape[0]
        fft = np.fft.rfft(raw, axis=0) / n
        # m = 1..6 (m=0 omitted -> centered)
        self.m = np.arange(1, 7, dtype=np.float64)[:, None]  # (6, 1)
        self.a = 2.0 * fft[1:7].real  # (6, 2)
        self.b = -2.0 * fft[1:7].imag  # (6, 2)

    def eval_and_deriv(self, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate H(phi) and dH/dphi for phi shape (T, 2) in cycles."""
        # ang shape (T, 6, 2)
        ang = TWO_PI * self.m[None, :, :] * phi[:, None, :]
        c = np.cos(ang)
        s = np.sin(ang)
        a = self.a[None, :, :]
        b = self.b[None, :, :]
        h_val = np.sum(a * c + b * s, axis=1)
        dh_dphi = np.sum((TWO_PI * self.m[None, :, :]) * (-a * s + b * c), axis=1)
        return h_val, dh_dphi


def _half_cos_step(t: np.ndarray, t0: float, dur: float) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth C^1 0->1 half-cosine step on [t0, t0+dur], returning (val, dval/dt)."""
    s = np.clip((t - t0) / dur, 0.0, 1.0)
    val = 0.5 * (1.0 - np.cos(np.pi * s))
    inside = (t > t0) & (t < t0 + dur)
    dval = np.where(inside, 0.5 * (np.pi / dur) * np.sin(np.pi * s), 0.0)
    return val, dval


def _half_cos_step_integral(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    """Exact integral from 0 to t of _half_cos_step(tau, t0, dur) dtau (assuming t0 >= 0)."""
    out = np.zeros_like(t)
    mid = (t > t0) & (t < t0 + dur)
    after = t >= t0 + dur
    s = np.clip((t - t0) / dur, 0.0, 1.0)
    out = np.where(mid, dur * (0.5 * s - np.sin(np.pi * s) / TWO_PI), out)
    out = np.where(after, 0.5 * dur + (t - (t0 + dur)), out)
    return out


def _build_cadence_and_phase(
    t: np.ndarray,
    phi0: float,
    f0: float,
    ramps: List[Tuple[float, float, float]],
    sines: List[Tuple[float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact cadence f(t) [cycles/s] and its analytic integral phi(t) [cycles]."""
    f = np.full_like(t, f0)
    phi = phi0 + f0 * t
    for t0, dur, df in ramps:
        step, _ = _half_cos_step(t, t0, dur)
        f = f + df * step
        phi = phi + df * _half_cos_step_integral(t, t0, dur)
    for amp, freq, phase in sines:
        w = TWO_PI * freq
        f = f + amp * np.sin(w * t + phase)
        phi = phi - (amp / w) * (np.cos(w * t + phase) - np.cos(phase))
    return f, phi


def _build_smooth_series(
    t: np.ndarray,
    base: float,
    steps: List[Tuple[float, float, float]],
    sines: List[Tuple[float, float, float]] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    val = np.full_like(t, base)
    dval = np.zeros_like(t)
    for t0, dur, delta in steps:
        st, dst = _half_cos_step(t, t0, dur)
        val = val + delta * st
        dval = dval + delta * dst
    for amp, freq, phase in sines:
        w = TWO_PI * freq
        val = val + amp * np.sin(w * t + phase)
        dval = dval + amp * w * np.cos(w * t + phase)
    return val, dval


@dataclass
class TrialSpec:
    trial_id: str
    regime: str
    n_ticks: int
    d: int
    g: float
    active_limit: int
    # Unloaded anatomical motion (T, 2)
    q_u: np.ndarray
    w_u: np.ndarray
    # Plant dynamics
    inertia: np.ndarray      # (2,)
    stiffness: np.ndarray    # (2,)
    beta: np.ndarray         # (T, 2)
    # Encoder & strap
    enc_scale: np.ndarray    # (2,)
    enc_offset: np.ndarray   # (2,)
    enc_slip: np.ndarray     # (T, 2)
    enc_mig: np.ndarray      # (T, 2)
    rho: np.ndarray          # (2,)
    compliance: np.ndarray   # (T, 2)
    enc_noise_q: np.ndarray  # (T, 2)
    enc_noise_w: np.ndarray  # (T, 2)
    enc_glitch_q: np.ndarray # (T, 2)
    enc_glitch_w: np.ndarray # (T, 2)
    enc_missing: np.ndarray  # (T, 2) bool
    # IMU
    imu_gain_q: np.ndarray   # (2,)
    imu_gain_w: np.ndarray   # (2,)
    imu_bias_q: np.ndarray   # (2,)
    imu_bias_w: np.ndarray   # (2,)
    imu_noise_q: np.ndarray  # (T, 2)
    imu_noise_w: np.ndarray  # (T, 2)
    imu_burst_q: np.ndarray  # (T, 2)
    imu_burst_w: np.ndarray  # (T, 2)
    imu_missing: np.ndarray  # (T, 2) bool
    # Effort & EMG
    h: np.ndarray            # (T, 2)
    unload_L: np.ndarray     # (2,)
    emg_rest: np.ndarray     # (2,)
    emg_gain: np.ndarray     # (2,)
    emg_leak: np.ndarray     # (2,)
    emg_noise: np.ndarray    # (T, 2)
    emg_artifact: np.ndarray # (T, 2)
    emg_missing: np.ndarray  # (T, 2) bool
    # Diagnostic metadata for envelope audit
    meta: Dict


def validate_trial_envelope(tr: TrialSpec) -> None:
    """Assert trial strictly respects every parameter envelope in CONTRACT.md."""
    T = tr.n_ticks
    assert tr.d in (2, 3)
    assert 0.5 <= tr.g <= 0.7
    assert tr.active_limit in (10, 15)
    assert np.all((tr.inertia >= 1.3) & (tr.inertia <= 2.3))
    assert np.all((tr.stiffness >= 170.0) & (tr.stiffness <= 220.0))
    assert np.all((tr.beta >= 0.18) & (tr.beta <= 0.46))
    assert np.all((tr.enc_scale >= 0.94) & (tr.enc_scale <= 1.09))
    assert np.all(np.abs(tr.enc_offset) <= 0.07)
    assert np.all(np.abs(tr.enc_slip) <= 0.014 + 1e-12)
    assert np.all(np.abs(tr.enc_mig) <= 0.055 + 1e-12)
    assert np.all(tr.enc_mig[:ACTIVE_START] == 0.0)
    assert np.all((tr.rho >= 0.3) & (tr.rho <= 0.7))
    assert np.all((tr.imu_gain_q >= 0.90) & (tr.imu_gain_q <= 1.10))
    assert np.all((tr.imu_gain_w >= 0.90) & (tr.imu_gain_w <= 1.10))
    assert np.all(np.abs(tr.imu_bias_q) <= 0.09)
    assert np.all(np.abs(tr.imu_bias_w) <= 0.20)
    assert np.all(tr.h[:ACTIVE_START] == 1.0)
    assert np.all((tr.h >= 0.34 - 1e-12) & (tr.h <= 1.0 + 1e-12))
    assert np.all((tr.unload_L >= 0.22) & (tr.unload_L <= 0.50))
    assert np.all((tr.emg_rest >= 0.01) & (tr.emg_rest <= 0.16))
    assert np.all((tr.emg_gain >= 0.72) & (tr.emg_gain <= 1.36))
    assert np.all((tr.emg_leak >= 0.02) & (tr.emg_leak <= 0.19))
    # Zero artifacts/dropouts during calibration k <= 299
    assert not np.any(tr.enc_missing[:ACTIVE_START])
    assert not np.any(tr.imu_missing[:ACTIVE_START])
    assert not np.any(tr.emg_missing[:ACTIVE_START])
    assert np.all(tr.enc_glitch_q[:ACTIVE_START] == 0.0)
    assert np.all(tr.enc_glitch_w[:ACTIVE_START] == 0.0)
    assert np.all(tr.imu_burst_q[:ACTIVE_START] == 0.0)
    assert np.all(tr.imu_burst_w[:ACTIVE_START] == 0.0)
    assert np.all(tr.emg_artifact[:ACTIVE_START] == 0.0)
    assert tr.q_u.shape == (T, 2) and tr.w_u.shape == (T, 2)
    assert np.all(np.isfinite(tr.q_u)) and np.all(np.isfinite(tr.w_u))


def _place_events(
    rng: np.random.Generator,
    n_ticks: int,
    count: int,
    dur_range: Tuple[int, int],
    k_min: int = 304,
    k_max_pad: int = 12,
    bilateral_prob: float = 0.25,
) -> List[Tuple[int, int, List[int]]]:
    events = []
    hi = max(k_min + 1, n_ticks - k_max_pad)
    for _ in range(count):
        dur = int(rng.integers(dur_range[0], dur_range[1] + 1))
        k0 = int(rng.integers(k_min, max(k_min + 1, hi - dur)))
        if rng.random() < bilateral_prob:
            sides = [0, 1]
        else:
            sides = [int(rng.integers(0, 2))]
        events.append((k0, dur, sides))
    return events


def _make_plateau_steps(
    rng: np.random.Generator,
    n_transitions: int,
    t_start: float,
    t_end: float,
    dur_range: Tuple[float, float],
    level_range: Tuple[float, float],
    start_val: float,
) -> List[Tuple[float, float, float]]:
    if n_transitions <= 0:
        return []
    span = t_end - t_start
    slot = span / n_transitions
    cur = start_val
    steps = []
    for i in range(n_transitions):
        dur = float(rng.uniform(dur_range[0], dur_range[1]))
        lo = t_start + i * slot + 0.10 * slot
        hi = max(lo + 0.05, t_start + (i + 1) * slot - dur - 0.10 * slot)
        t0 = float(rng.uniform(lo, hi))
        if i % 2 == 0:
            nxt = float(rng.uniform(level_range[0], min(level_range[1], level_range[0] + 0.45 * (level_range[1] - level_range[0]))))
        else:
            nxt = float(rng.uniform(max(level_range[0], level_range[1] - 0.40 * (level_range[1] - level_range[0])), level_range[1]))
        steps.append((t0, dur, nxt - cur))
        cur = nxt
    return steps


def _generate_trial(
    harmonics: StrideHarmonics,
    trial_id: str,
    regime: str,
    seed: int,
    cfg: Dict,
    n_ticks: int = FULL_TICKS,
) -> TrialSpec:
    rng = np.random.default_rng(seed)
    t = np.arange(n_ticks, dtype=np.float64) * DT
    t_end = t[-1]

    # --- Cadence & phase ---
    phi0 = float(rng.uniform(0.0, 1.0))
    f_lo, f_hi = cfg["cadence_range"]
    f0 = float(rng.uniform(f_lo + 0.15 * (f_hi - f_lo), f_hi - 0.15 * (f_hi - f_lo)))
    ramps = []
    cur_f = f0
    n_ramps = cfg["n_cadence_ramps"]
    if n_ramps > 0:
        slot = (t_end - 3.0) / n_ramps
        for i in range(n_ramps):
            t0 = float(rng.uniform(2.0 + i * slot, 2.0 + (i + 0.45) * slot))
            dur = float(rng.uniform(1.6, 3.2))
            target = float(rng.uniform(f_lo + 0.04, f_hi - 0.04))
            # Encourage trend reversals
            if i > 0 and (target - cur_f) * (ramps[-1][2]) > 0:
                target = f_lo + f_hi - target
            ramps.append((t0, dur, target - cur_f))
            cur_f = target
    cad_osc_amp = float(rng.uniform(*cfg["cadence_osc"]))
    cad_osc_freq = float(rng.uniform(0.08, 0.22))
    cad_osc_ph = float(rng.uniform(0.0, TWO_PI))
    sines = [(cad_osc_amp, cad_osc_freq, cad_osc_ph)] if cad_osc_amp > 0 else []
    f_t, phi_shared = _build_cadence_and_phase(t, phi0, f0, ramps, sines)
    # Clamp-safe rescale if oscillations slightly overshoot [0.655, 1.315]
    if f_t.min() < 0.655 or f_t.max() > 1.315:
        sines = [(cad_osc_amp * 0.4, cad_osc_freq, cad_osc_ph)]
        ramps = [(t0, dur, df * 0.75) for (t0, dur, df) in ramps]
        f_t, phi_shared = _build_cadence_and_phase(t, phi0, np.clip(f0, 0.75, 1.20), ramps, sines)
    assert 0.65 <= f_t.min() and f_t.max() <= 1.32, f"cadence out of range: {f_t.min()}..{f_t.max()}"

    # --- Per-side amplitude, neutral, interlimb phase, posture ---
    neutral = rng.uniform(0.102, 0.168, size=2)
    amp_t = np.zeros((n_ticks, 2))
    damp_t = np.zeros((n_ticks, 2))
    dphi_t = np.zeros((n_ticks, 2))
    ddphi_t = np.zeros((n_ticks, 2))
    posture_t = np.zeros((n_ticks, 2))
    dposture_t = np.zeros((n_ticks, 2))

    for side in range(2):
        amp0 = float(rng.uniform(0.78, 0.98))
        a_mod = float(rng.uniform(0.02, 0.06))
        a_freq = float(rng.uniform(0.05, 0.14))
        a_ph = float(rng.uniform(0.0, TWO_PI))
        amp_steps = []
        if n_ticks > ACTIVE_START:
            delta_a = float(rng.uniform(-0.05, 0.05))
            if 0.72 <= amp0 + delta_a - a_mod and amp0 + delta_a + a_mod <= 1.03:
                amp_steps.append((float(rng.uniform(7.5, 18.0)), float(rng.uniform(1.8, 3.6)), delta_a))
        amp_t[:, side], damp_t[:, side] = _build_smooth_series(t, amp0, amp_steps, [(a_mod, a_freq, a_ph)])

        # Interlimb relative phase offset (several hundredths of a radian of stride phase -> / 2pi cycles)
        ip_rad = float(rng.uniform(*cfg["interlimb_phase_rad"]))
        if ip_rad > 0:
            sign = 1.0 if side == 0 else -1.0
            ip_cyc = sign * ip_rad / TWO_PI
            ip_steps = [(float(rng.uniform(7.0, 17.0)), float(rng.uniform(2.0, 4.0)), ip_cyc)]
            ip_sines = [(0.35 * ip_cyc, float(rng.uniform(0.06, 0.15)), float(rng.uniform(0.0, TWO_PI)))]
            dphi_t[:, side], ddphi_t[:, side] = _build_smooth_series(t, 0.0, ip_steps, ip_sines)

        # Post-optical posture shift (k >= 300 -> t >= 6.0 s), max ±0.067 rad, dur 0.64-1.13 s
        p_lo, p_hi = cfg["posture_mag"]
        p_steps = []
        cur_p = 0.0
        n_p = cfg["n_posture"]
        if n_p > 0 and n_ticks > ACTIVE_START:
            slot = (t_end - 7.5) / n_p
            for j in range(n_p):
                dur = float(rng.uniform(0.64, 1.13))
                t0 = float(rng.uniform(6.4 + j * slot, max(6.5 + j * slot, 6.4 + (j + 0.5) * slot)))
                sgn = float(rng.choice([-1.0, 1.0]))
                if j > 0 and cur_p != 0:
                    sgn = -np.sign(cur_p)
                tgt = sgn * float(rng.uniform(p_lo, p_hi))
                tgt = float(np.clip(tgt, -0.066, 0.066))
                p_steps.append((t0, dur, tgt - cur_p))
                cur_p = tgt
        posture_t[:, side], dposture_t[:, side] = _build_smooth_series(t, 0.0, p_steps)

    phi_sides = phi_shared[:, None] + dphi_t
    f_sides = f_t[:, None] + ddphi_t
    H_val, dH_dphi = harmonics.eval_and_deriv(phi_sides)
    q_u = neutral[None, :] + posture_t + amp_t * H_val
    w_u = dposture_t + damp_t * H_val + amp_t * dH_dphi * f_sides

    # --- Plant dynamics ---
    inertia = rng.uniform(*cfg["inertia_range"], size=2)
    stiffness = rng.uniform(*cfg["stiffness_range"], size=2)
    beta = np.zeros((n_ticks, 2))
    for side in range(2):
        b_lo, b_hi = cfg["beta_range"]
        b0 = float(rng.uniform(b_lo + 0.04, b_hi - 0.04))
        b_amp = float(min(0.05, b0 - 0.185, 0.455 - b0))
        b_val, _ = _build_smooth_series(t, b0, [], [(b_amp, float(rng.uniform(0.04, 0.10)), float(rng.uniform(0.0, TWO_PI)))])
        beta[:, side] = np.clip(b_val, 0.18, 0.46)

    # --- Motor params ---
    d = int(rng.choice(cfg["d_choices"]))
    g = float(rng.uniform(*cfg["g_range"]))
    active_limit = int(rng.choice(cfg["limit_choices"]))

    # --- Encoders & strap compliance ---
    enc_scale = rng.uniform(0.942, 1.088, size=2)
    enc_offset = rng.uniform(-0.068, 0.068, size=2)
    rho = rng.uniform(*cfg["rho_range"], size=2)
    comp0 = rng.uniform(*cfg["comp_range"], size=2)

    enc_slip = np.zeros((n_ticks, 2))
    enc_mig = np.zeros((n_ticks, 2))
    compliance = np.zeros((n_ticks, 2))
    for side in range(2):
        slip_end = float(rng.choice([-1.0, 1.0]) * rng.uniform(*cfg["slip_mag"]))
        # Slow smooth slip starting at 0, staying within ±0.014
        enc_slip[:, side] = slip_end * (t / max(t_end, 1.0))

        # Cuff migration after optical loss (t >= 6.0 s), transitions 0.06-0.18 s, |mig| <= 0.055
        m_lo, m_hi = cfg["mig_mag"]
        m_steps = []
        cur_m = 0.0
        n_m = cfg["n_mig"]
        if n_m > 0 and n_ticks > ACTIVE_START:
            slot = (t_end - 7.0) / n_m
            for j in range(n_m):
                dur = float(rng.uniform(0.06, 0.18))
                t0 = float(rng.uniform(6.4 + j * slot, max(6.5 + j * slot, 6.4 + (j + 0.55) * slot)))
                sgn = float(rng.choice([-1.0, 1.0]))
                if j > 0 and cur_m != 0:
                    sgn = -np.sign(cur_m)
                tgt = float(np.clip(sgn * rng.uniform(m_lo, m_hi), -0.054, 0.054))
                m_steps.append((t0, dur, tgt - cur_m))
                cur_m = tgt
        enc_mig[:, side], _ = _build_smooth_series(t, 0.0, m_steps)

        # Compliance drift (up to ±40% after optical loss) + re-seating (0.69..1.31 over 0.10-0.30 s)
        dr_lo, dr_hi = cfg["comp_drift"]
        drift_delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(dr_lo, dr_hi))
        drift_steps = [(6.2, max(8.0, t_end - 7.5), drift_delta)] if n_ticks > ACTIVE_START else []
        drift_f, _ = _build_smooth_series(t, 1.0, drift_steps)
        drift_f = np.clip(drift_f, 0.60, 1.40)

        rs_steps = []
        cur_rs = 1.0
        n_rs = cfg["n_reseat"]
        if n_rs > 0 and n_ticks > ACTIVE_START:
            slot = (t_end - 8.0) / n_rs
            for j in range(n_rs):
                dur = float(rng.uniform(0.10, 0.30))
                t0 = float(rng.uniform(7.0 + j * slot, max(7.1 + j * slot, 7.0 + (j + 0.5) * slot)))
                r_lo, r_hi = cfg["reseat_range"]
                if rng.random() < 0.5:
                    tgt = float(rng.uniform(r_lo, 0.88))
                else:
                    tgt = float(rng.uniform(1.12, r_hi))
                tgt = float(np.clip(tgt, 0.695, 1.305))
                rs_steps.append((t0, dur, tgt - cur_rs))
                cur_rs = tgt
        reseat_f, _ = _build_smooth_series(t, 1.0, rs_steps)
        compliance[:, side] = comp0[side] * drift_f * reseat_f

    sig_eq = float(rng.uniform(*cfg["enc_sig_q"]))
    sig_ew = float(rng.uniform(*cfg["enc_sig_w"]))
    enc_noise_q = rng.normal(0.0, sig_eq, size=(n_ticks, 2))
    enc_noise_w = rng.normal(0.0, sig_ew, size=(n_ticks, 2))

    # --- IMU ---
    imu_gain_q = rng.uniform(0.902, 1.098, size=2)
    imu_gain_w = rng.uniform(0.902, 1.098, size=2)
    imu_bias_q = rng.uniform(-0.088, 0.088, size=2)
    imu_bias_w = rng.uniform(-0.195, 0.195, size=2)
    imu_noise_q = rng.normal(0.0, 0.015, size=(n_ticks, 2))
    imu_noise_w = rng.normal(0.0, 0.112, size=(n_ticks, 2))

    # --- Effort h & EMG ---
    h = np.ones((n_ticks, 2), dtype=np.float64)
    h_lo, h_hi = cfg["h_range"]
    n_h = cfg["n_h_trans"]
    if n_h > 0 and n_ticks > ACTIVE_START:
        if cfg["h_mode"] == "alternating":
            # Unilateral / alternating dips on R and L
            for side in range(2):
                offset = 0.0 if side == 0 else 2.2
                steps = _make_plateau_steps(
                    rng, n_h, 6.5 + offset, t_end - 1.2, (0.36, 0.82), (h_lo, h_hi), 1.0
                )
                h[:, side], _ = _build_smooth_series(t, 1.0, steps)
        elif cfg["h_mode"] == "bilateral":
            steps = _make_plateau_steps(rng, n_h, 6.5, t_end - 1.2, (0.36, 0.82), (h_lo, h_hi), 1.0)
            hv, _ = _build_smooth_series(t, 1.0, steps)
            h[:, 0] = hv
            h[:, 1] = hv
        else:
            # Mixed: one shared transition + independent transitions
            for side in range(2):
                steps = _make_plateau_steps(
                    rng, n_h, 6.5 + 0.8 * side, t_end - 1.2, (0.36, 0.82), (h_lo, h_hi), 1.0
                )
                h[:, side], _ = _build_smooth_series(t, 1.0, steps)
    h = np.clip(h, 0.34, 1.0)
    h[:ACTIVE_START, :] = 1.0

    unload_L = rng.uniform(*cfg["L_range"], size=2)
    emg_rest = rng.uniform(0.012, 0.158, size=2)
    emg_gain = rng.uniform(0.73, 1.35, size=2)
    emg_leak = rng.uniform(*cfg["leak_range"], size=2)
    emg_noise = rng.normal(0.0, 0.041, size=(n_ticks, 2))

    # --- Post-pilot artifacts & dropouts (k >= 300) ---
    enc_glitch_q = np.zeros((n_ticks, 2))
    enc_glitch_w = np.zeros((n_ticks, 2))
    enc_missing = np.zeros((n_ticks, 2), dtype=bool)
    imu_burst_q = np.zeros((n_ticks, 2))
    imu_burst_w = np.zeros((n_ticks, 2))
    imu_missing = np.zeros((n_ticks, 2), dtype=bool)
    emg_artifact = np.zeros((n_ticks, 2))
    emg_missing = np.zeros((n_ticks, 2), dtype=bool)

    if n_ticks > ACTIVE_START:
        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_enc_glitch"], (1, 4), bilateral_prob=0.3):
            for s in sides:
                dq = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.020, 0.049))
                dw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.58))
                enc_glitch_q[k0 : k0 + dur, s] += dq
                enc_glitch_w[k0 : k0 + dur, s] += dw

        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_enc_drop"], (2, 6), bilateral_prob=0.35):
            for s in sides:
                enc_missing[k0 : k0 + dur, s] = True

        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_imu_burst"], (2, 6), bilateral_prob=0.35):
            for s in sides:
                sgn = float(rng.choice([-1.0, 1.0]))
                dq = sgn * float(rng.uniform(0.042, 0.074))
                dw = sgn * float(rng.uniform(0.45, 0.77))
                imu_burst_q[k0 : k0 + dur, s] += dq
                imu_burst_w[k0 : k0 + dur, s] += dw

        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_imu_drop"], (5, 13), bilateral_prob=0.25):
            for s in sides:
                imu_missing[k0 : k0 + dur, s] = True

        # Avoid extreme prolonged simultaneous double-blindness (>4 ticks on same side)
        both_miss = enc_missing & imu_missing
        for s in range(2):
            run = 0
            for k in range(ACTIVE_START, n_ticks):
                if both_miss[k, s]:
                    run += 1
                    if run > 3:
                        imu_missing[k, s] = False
                else:
                    run = 0

        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_emg_art"], (2, 5), bilateral_prob=0.2):
            for s in sides:
                de = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.16, 0.345))
                emg_artifact[k0 : k0 + dur, s] += de

        for k0, dur, sides in _place_events(rng, n_ticks, cfg["n_emg_drop"], (5, 13), bilateral_prob=0.15):
            for s in sides:
                emg_missing[k0 : k0 + dur, s] = True

    tr = TrialSpec(
        trial_id=trial_id,
        regime=regime,
        n_ticks=n_ticks,
        d=d,
        g=g,
        active_limit=active_limit,
        q_u=q_u,
        w_u=w_u,
        inertia=inertia,
        stiffness=stiffness,
        beta=beta,
        enc_scale=enc_scale,
        enc_offset=enc_offset,
        enc_slip=enc_slip,
        enc_mig=enc_mig,
        rho=rho,
        compliance=compliance,
        enc_noise_q=enc_noise_q,
        enc_noise_w=enc_noise_w,
        enc_glitch_q=enc_glitch_q,
        enc_glitch_w=enc_glitch_w,
        enc_missing=enc_missing,
        imu_gain_q=imu_gain_q,
        imu_gain_w=imu_gain_w,
        imu_bias_q=imu_bias_q,
        imu_bias_w=imu_bias_w,
        imu_noise_q=imu_noise_q,
        imu_noise_w=imu_noise_w,
        imu_burst_q=imu_burst_q,
        imu_burst_w=imu_burst_w,
        imu_missing=imu_missing,
        h=h,
        unload_L=unload_L,
        emg_rest=emg_rest,
        emg_gain=emg_gain,
        emg_leak=emg_leak,
        emg_noise=emg_noise,
        emg_artifact=emg_artifact,
        emg_missing=emg_missing,
        meta={"seed": seed, "f_min": float(f_t.min()), "f_max": float(f_t.max())},
    )
    validate_trial_envelope(tr)
    return tr


REGIME_CONFIGS: List[Tuple[str, Dict]] = [
    (
        "regime_0_nominal_mixed",
        {
            "cadence_range": (0.80, 1.14),
            "n_cadence_ramps": 2,
            "cadence_osc": (0.02, 0.045),
            "interlimb_phase_rad": (0.015, 0.035),
            "posture_mag": (0.022, 0.042),
            "n_posture": 1,
            "inertia_range": (1.45, 2.05),
            "stiffness_range": (178.0, 212.0),
            "beta_range": (0.20, 0.38),
            "d_choices": [2, 3],
            "g_range": (0.54, 0.68),
            "limit_choices": [10, 15],
            "rho_range": (0.35, 0.65),
            "comp_range": (0.0055, 0.0105),
            "slip_mag": (0.004, 0.010),
            "mig_mag": (0.018, 0.035),
            "n_mig": 1,
            "comp_drift": (0.12, 0.24),
            "n_reseat": 1,
            "reseat_range": (0.80, 1.20),
            "enc_sig_q": (0.0035, 0.0050),
            "enc_sig_w": (0.11, 0.16),
            "h_range": (0.42, 0.96),
            "n_h_trans": 3,
            "h_mode": "mixed",
            "L_range": (0.24, 0.38),
            "leak_range": (0.04, 0.12),
            "n_enc_glitch": 6,
            "n_enc_drop": 3,
            "n_imu_burst": 12,
            "n_imu_drop": 7,
            "n_emg_art": 6,
            "n_emg_drop": 4,
        },
    ),
    (
        "regime_1_cuff_vs_posture",
        {
            "cadence_range": (0.78, 1.14),
            "n_cadence_ramps": 3,
            "cadence_osc": (0.025, 0.05),
            "interlimb_phase_rad": (0.02, 0.05),
            "posture_mag": (0.048, 0.065),
            "n_posture": 2,
            "inertia_range": (1.40, 2.20),
            "stiffness_range": (172.0, 218.0),
            "beta_range": (0.22, 0.42),
            "d_choices": [2, 3],
            "g_range": (0.52, 0.68),
            "limit_choices": [15],
            "rho_range": (0.32, 0.68),
            "comp_range": (0.0088, 0.0128),
            "slip_mag": (0.009, 0.0138),
            "mig_mag": (0.040, 0.054),
            "n_mig": 2,
            "comp_drift": (0.26, 0.39),
            "n_reseat": 2,
            "reseat_range": (0.70, 1.30),
            "enc_sig_q": (0.0040, 0.0058),
            "enc_sig_w": (0.13, 0.18),
            "h_range": (0.42, 0.96),
            "n_h_trans": 3,
            "h_mode": "bilateral",
            "L_range": (0.25, 0.42),
            "leak_range": (0.05, 0.14),
            "n_enc_glitch": 7,
            "n_enc_drop": 4,
            "n_imu_burst": 14,
            "n_imu_drop": 9,
            "n_emg_art": 6,
            "n_emg_drop": 4,
        },
    ),
    (
        "regime_2_asymmetric_effort_unloading",
        {
            "cadence_range": (0.78, 1.14),
            "n_cadence_ramps": 2,
            "cadence_osc": (0.02, 0.045),
            "interlimb_phase_rad": (0.02, 0.045),
            "posture_mag": (0.028, 0.048),
            "n_posture": 1,
            "inertia_range": (1.40, 2.10),
            "stiffness_range": (175.0, 215.0),
            "beta_range": (0.22, 0.42),
            "d_choices": [2, 3],
            "g_range": (0.52, 0.66),
            "limit_choices": [15],
            "rho_range": (0.35, 0.65),
            "comp_range": (0.0065, 0.0115),
            "slip_mag": (0.006, 0.012),
            "mig_mag": (0.025, 0.045),
            "n_mig": 1,
            "comp_drift": (0.18, 0.32),
            "n_reseat": 1,
            "reseat_range": (0.75, 1.25),
            "enc_sig_q": (0.0038, 0.0055),
            "enc_sig_w": (0.12, 0.17),
            "h_range": (0.345, 0.99),
            "n_h_trans": 4,
            "h_mode": "alternating",
            "L_range": (0.36, 0.495),
            "leak_range": (0.11, 0.188),
            "n_enc_glitch": 6,
            "n_enc_drop": 3,
            "n_imu_burst": 13,
            "n_imu_drop": 8,
            "n_emg_art": 12,
            "n_emg_drop": 7,
        },
    ),
    (
        "regime_3_high_cadence_delay_saturation",
        {
            "cadence_range": (0.86, 1.24),
            "n_cadence_ramps": 3,
            "cadence_osc": (0.02, 0.045),
            "interlimb_phase_rad": (0.025, 0.055),
            "posture_mag": (0.030, 0.052),
            "n_posture": 2,
            "inertia_range": (1.32, 1.78),
            "stiffness_range": (172.0, 218.0),
            "beta_range": (0.26, 0.455),
            "d_choices": [2, 3],
            "g_range": (0.56, 0.695),
            "limit_choices": [10, 15],
            "rho_range": (0.35, 0.68),
            "comp_range": (0.0065, 0.0115),
            "slip_mag": (0.006, 0.012),
            "mig_mag": (0.025, 0.045),
            "n_mig": 1,
            "comp_drift": (0.18, 0.34),
            "n_reseat": 1,
            "reseat_range": (0.74, 1.26),
            "enc_sig_q": (0.0040, 0.0056),
            "enc_sig_w": (0.13, 0.18),
            "h_range": (0.40, 0.99),
            "n_h_trans": 3,
            "h_mode": "mixed",
            "L_range": (0.26, 0.44),
            "leak_range": (0.06, 0.15),
            "n_enc_glitch": 7,
            "n_enc_drop": 3,
            "n_imu_burst": 13,
            "n_imu_drop": 8,
            "n_emg_art": 7,
            "n_emg_drop": 4,
        },
    ),
    (
        "regime_4_multi_sensor_corruption",
        {
            "cadence_range": (0.70, 1.14),
            "n_cadence_ramps": 3,
            "cadence_osc": (0.025, 0.05),
            "interlimb_phase_rad": (0.02, 0.05),
            "posture_mag": (0.032, 0.056),
            "n_posture": 2,
            "inertia_range": (1.35, 2.22),
            "stiffness_range": (172.0, 218.0),
            "beta_range": (0.20, 0.44),
            "d_choices": [2, 3],
            "g_range": (0.51, 0.67),
            "limit_choices": [10, 15],
            "rho_range": (0.32, 0.68),
            "comp_range": (0.0070, 0.0122),
            "slip_mag": (0.007, 0.0135),
            "mig_mag": (0.030, 0.050),
            "n_mig": 2,
            "comp_drift": (0.20, 0.36),
            "n_reseat": 1,
            "reseat_range": (0.72, 1.28),
            "enc_sig_q": (0.0048, 0.00595),
            "enc_sig_w": (0.15, 0.189),
            "h_range": (0.38, 0.99),
            "n_h_trans": 3,
            "h_mode": "mixed",
            "L_range": (0.28, 0.46),
            "leak_range": (0.07, 0.17),
            "n_enc_glitch": 12,
            "n_enc_drop": 6,
            "n_imu_burst": 18,
            "n_imu_drop": 10,
            "n_emg_art": 12,
            "n_emg_drop": 7,
        },
    ),
    (
        "regime_5_slow_gait_braking_combined",
        {
            "cadence_range": (0.70, 1.08),
            "n_cadence_ramps": 3,
            "cadence_osc": (0.025, 0.055),
            "interlimb_phase_rad": (0.03, 0.06),
            "posture_mag": (0.045, 0.065),
            "n_posture": 2,
            "inertia_range": (1.32, 2.25),
            "stiffness_range": (171.0, 219.0),
            "beta_range": (0.20, 0.455),
            "d_choices": [3],
            "g_range": (0.505, 0.62),
            "limit_choices": [15, 15, 10],
            "rho_range": (0.31, 0.69),
            "comp_range": (0.0080, 0.0128),
            "slip_mag": (0.008, 0.0138),
            "mig_mag": (0.038, 0.054),
            "n_mig": 2,
            "comp_drift": (0.26, 0.39),
            "n_reseat": 2,
            "reseat_range": (0.70, 1.30),
            "enc_sig_q": (0.0045, 0.00595),
            "enc_sig_w": (0.14, 0.188),
            "h_range": (0.345, 0.99),
            "n_h_trans": 4,
            "h_mode": "alternating",
            "L_range": (0.34, 0.495),
            "leak_range": (0.10, 0.188),
            "n_enc_glitch": 10,
            "n_enc_drop": 5,
            "n_imu_burst": 16,
            "n_imu_drop": 9,
            "n_emg_art": 10,
            "n_emg_drop": 6,
        },
    ),
]


def build_full_suite(harmonics: StrideHarmonics) -> List[TrialSpec]:
    """Build 36 independent hidden trials (6 regimes x 6 trials each)."""
    trials: List[TrialSpec] = []
    base_seed = 2620100
    for r_idx, (r_name, cfg) in enumerate(REGIME_CONFIGS):
        for k in range(6):
            tid = f"r{r_idx}_t{k}"
            seed = base_seed + r_idx * 1009 + k * 97 + 13
            trials.append(_generate_trial(harmonics, tid, r_name, seed, cfg, FULL_TICKS))
    return trials


def build_steady_probe(harmonics: StrideHarmonics, trial_id: str, phi0: float, seed: int) -> TrialSpec:
    """420-tick steady 0.95 Hz, amp 0.90, neutral 0.13 rad, full effort probe."""
    rng = np.random.default_rng(seed)
    n_ticks = SHORT_TICKS
    t = np.arange(n_ticks, dtype=np.float64) * DT
    f_t = np.full_like(t, 0.95)
    phi_t = phi0 + 0.95 * t
    phi_sides = np.stack([phi_t, phi_t], axis=-1)
    H_val, dH_dphi = harmonics.eval_and_deriv(phi_sides)
    q_u = 0.13 + 0.90 * H_val
    w_u = 0.90 * dH_dphi * f_t[:, None]

    tr = TrialSpec(
        trial_id=trial_id,
        regime="probe_phase_shift",
        n_ticks=n_ticks,
        d=2,
        g=0.60,
        active_limit=10,
        q_u=q_u,
        w_u=w_u,
        inertia=np.array([1.65, 1.65]),
        stiffness=np.array([195.0, 195.0]),
        beta=np.full((n_ticks, 2), 0.30),
        enc_scale=np.array([1.01, 0.99]),
        enc_offset=np.array([0.02, -0.02]),
        enc_slip=np.zeros((n_ticks, 2)),
        enc_mig=np.zeros((n_ticks, 2)),
        rho=np.array([0.50, 0.50]),
        compliance=np.full((n_ticks, 2), 0.008),
        enc_noise_q=rng.normal(0.0, 0.004, size=(n_ticks, 2)),
        enc_noise_w=rng.normal(0.0, 0.12, size=(n_ticks, 2)),
        enc_glitch_q=np.zeros((n_ticks, 2)),
        enc_glitch_w=np.zeros((n_ticks, 2)),
        enc_missing=np.zeros((n_ticks, 2), dtype=bool),
        imu_gain_q=np.array([1.02, 0.98]),
        imu_gain_w=np.array([0.99, 1.01]),
        imu_bias_q=np.array([0.03, -0.03]),
        imu_bias_w=np.array([0.05, -0.05]),
        imu_noise_q=rng.normal(0.0, 0.015, size=(n_ticks, 2)),
        imu_noise_w=rng.normal(0.0, 0.112, size=(n_ticks, 2)),
        imu_burst_q=np.zeros((n_ticks, 2)),
        imu_burst_w=np.zeros((n_ticks, 2)),
        imu_missing=np.zeros((n_ticks, 2), dtype=bool),
        h=np.ones((n_ticks, 2)),
        unload_L=np.array([0.32, 0.32]),
        emg_rest=np.array([0.06, 0.07]),
        emg_gain=np.array([1.05, 0.98]),
        emg_leak=np.array([0.08, 0.08]),
        emg_noise=rng.normal(0.0, 0.041, size=(n_ticks, 2)),
        emg_artifact=np.zeros((n_ticks, 2)),
        emg_missing=np.zeros((n_ticks, 2), dtype=bool),
        meta={"phi0": phi0},
    )
    validate_trial_envelope(tr)
    return tr


def build_glitch_blackout_probe(harmonics: StrideHarmonics) -> TrialSpec:
    """Short probe with maximum encoder glitches followed immediately by 6 ticks bilateral encoder loss."""
    tr = _generate_trial(
        harmonics,
        "probe_glitch_blackout",
        "probe_glitch_blackout",
        seed=2629001,
        cfg=REGIME_CONFIGS[0][1],
        n_ticks=SHORT_TICKS,
    )
    # Clear random post-pilot artifacts and inject exact extreme glitch + 6-tick bilateral blackout
    tr.enc_glitch_q[:] = 0.0
    tr.enc_glitch_w[:] = 0.0
    tr.enc_missing[:] = False
    tr.imu_burst_q[:] = 0.0
    tr.imu_burst_w[:] = 0.0
    tr.imu_missing[:] = False
    tr.emg_artifact[:] = 0.0
    tr.emg_missing[:] = False

    # Ticks 340..342: maximum encoder glitches on both sides
    tr.enc_glitch_q[340:343, :] = np.array([0.05, -0.05])
    tr.enc_glitch_w[340:343, :] = np.array([1.60, -1.60])
    # Ticks 343..348: 6 consecutive ticks of bilateral encoder loss immediately following
    tr.enc_missing[343:349, :] = True
    # Also inject IMU burst & EMG artifact nearby (ticks 360..364)
    tr.imu_burst_q[360:365, 0] = 0.075
    tr.imu_burst_w[360:365, 0] = -0.78
    tr.emg_artifact[362:366, 1] = 0.35
    tr.emg_missing[375:385, 0] = True
    validate_trial_envelope(tr)
    return tr


def build_causality_pair(harmonics: StrideHarmonics) -> Tuple[TrialSpec, TrialSpec]:
    """Two 420-tick trials with identical prefix through k=350 and divergent artifacts from k=351."""
    tr_a = _generate_trial(
        harmonics,
        "probe_causality_a",
        "probe_causality",
        seed=2629002,
        cfg=REGIME_CONFIGS[1][1],
        n_ticks=SHORT_TICKS,
    )
    tr_b = _generate_trial(
        harmonics,
        "probe_causality_b",
        "probe_causality",
        seed=2629002,
        cfg=REGIME_CONFIGS[1][1],
        n_ticks=SHORT_TICKS,
    )
    # Diverge strictly at k >= 351
    tr_b.enc_glitch_q[351:355, :] += np.array([-0.048, 0.048])
    tr_b.enc_glitch_w[351:355, :] += np.array([-1.55, 1.55])
    tr_b.enc_missing[355:361, :] = True
    tr_b.imu_burst_q[351:357, :] += np.array([0.072, -0.072])
    tr_b.imu_burst_w[351:357, :] += np.array([0.75, -0.75])
    tr_b.emg_artifact[351:356, :] += np.array([0.34, -0.34])
    tr_b.emg_missing[360:370, :] = True
    validate_trial_envelope(tr_a)
    validate_trial_envelope(tr_b)
    return tr_a, tr_b
