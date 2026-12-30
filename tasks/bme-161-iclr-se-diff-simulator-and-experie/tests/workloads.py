"""Independent hidden workload generator strictly adhering to CONTRACT.md."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter

from utils.plant import FS, LEADS, render

# Six permutations of limb terminals (RA=0, LA=I, LL=II) -> (r, l, f)
# Recorded I' = l - r, II' = f - r as 2x2 matrix acting on [I, II]^T.
LIMB_PERMS = (
    np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),    # 0: (0, I, II) identity
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),    # 1: (0, II, I) LA-LL swap
    np.array([[-1.0, 0.0], [-1.0, 1.0]], dtype=np.float64),  # 2: (I, 0, II) RA-LA swap
    np.array([[-1.0, 1.0], [-1.0, 0.0]], dtype=np.float64),  # 3: (I, II, 0) cyclic
    np.array([[0.0, -1.0], [1.0, -1.0]], dtype=np.float64),  # 4: (II, 0, I) cyclic
    np.array([[1.0, -1.0], [0.0, -1.0]], dtype=np.float64),  # 5: (II, I, 0) RA-LL swap
)

TAU_BASE = np.array([5.0, 3.0, 12.0, 7.0], dtype=np.float64)
QUERY_U = np.array([-1.0, -0.4, 0.4, 1.0], dtype=np.float64)

REGIME_ORDER = (
    "Cable reseat",
    "Slow front end",
    "Motion dropout",
    "Axis excursion",
)

# Exact inclusive ceilings from CONTRACT.md
CEILINGS = {
    "Pooled": {
        "voltage": 7.589,
        "slew": 0.3535,
        "response": 12.843,
        "late": 7.27,
        "outage": 9.986,
        "guidance": 2.62,
    },
    "Cable reseat": {
        "voltage": 7.01,
        "slew": 0.3529,
        "response": 11.882,
        "late": 6.457,
        "outage": 9.3,
        "guidance": 2.669,
    },
    "Slow front end": {
        "voltage": 7.526,
        "slew": 0.3444,
        "response": 12.787,
        "late": 7.282,
        "outage": 9.842,
        "guidance": 2.574,
    },
    "Motion dropout": {
        "voltage": 8.651,
        "slew": 0.3897,
        "response": 14.606,
        "late": 8.504,
        "outage": 11.317,
        "guidance": 2.747,
    },
    "Axis excursion": {
        "voltage": 7.544,
        "slew": 0.3445,
        "response": 12.725,
        "late": 7.194,
        "outage": 9.975,
        "guidance": 2.617,
    },
}

# Regime physics configurations calibrated independently from CONTRACT.md
REGIME_CONFIGS = {
    "Cable reseat": {
        "seed_base": 510000,
        "load_amp": 1.05,
        "load_tim": 1.05,
        "sd_a": 0.0049,
        "sd_b": 0.0038,
        "sd_c": 0.0100,
        "sd_d": 0.0110,
        "sd_w": 0.0105,
        "dur_lo": 1.7,
        "dur_hi": 7.6,
        "stress_scale": 1.40,
        "p_dead3": 0.35,
        "p_half_sign": 0.32,
        "perm_probs": (0.04, 0.192, 0.192, 0.192, 0.192, 0.192),
        "D_lo": 0.06,
        "D_hi": 0.28,
        "F_lo": 0.095,
        "F_hi": 0.22,
        "bias_max": 0.22,
        "p_lo": 0.25,
        "p_hi": 0.50,
        "dial_err_lo": 0.025,
        "dial_err_hi": 0.105,
        "hp_lo": 0.974,
        "hp_hi": 0.992,
        "sig_lo": 0.0135,
        "sig_hi": 0.0205,
        "rho_lo": 0.885,
        "rho_hi": 0.930,
        "jitter_sd": 0.024,
        "step_prob": 0.18,
        "burst_prob": 0.70,
    },
    "Slow front end": {
        "seed_base": 620000,
        "load_amp": 1.05,
        "load_tim": 1.05,
        "sd_a": 0.0050,
        "sd_b": 0.0038,
        "sd_c": 0.0098,
        "sd_d": 0.0108,
        "sd_w": 0.0102,
        "dur_lo": 1.7,
        "dur_hi": 8.0,
        "stress_scale": 1.42,
        "p_dead3": 0.35,
        "p_half_sign": 0.32,
        "perm_probs": (0.35, 0.13, 0.13, 0.13, 0.13, 0.13),
        "D_lo": 0.06,
        "D_hi": 0.29,
        "F_lo": 0.10,
        "F_hi": 0.24,
        "bias_max": 0.14,
        "p_lo": 0.52,
        "p_hi": 0.715,
        "dial_err_lo": 0.045,
        "dial_err_hi": 0.114,
        "hp_lo": 0.942,
        "hp_hi": 0.976,
        "sig_lo": 0.0130,
        "sig_hi": 0.0195,
        "rho_lo": 0.915,
        "rho_hi": 0.955,
        "jitter_sd": 0.024,
        "step_prob": 0.18,
        "burst_prob": 0.70,
    },
    "Motion dropout": {
        "seed_base": 730000,
        "load_amp": 1.12,
        "load_tim": 1.12,
        "sd_a": 0.0058,
        "sd_b": 0.0044,
        "sd_c": 0.0110,
        "sd_d": 0.0120,
        "sd_w": 0.0112,
        "dur_lo": 1.6,
        "dur_hi": 8.2,
        "stress_scale": 1.48,
        "p_dead3": 0.75,
        "p_half_sign": 0.52,
        "perm_probs": (0.40, 0.12, 0.12, 0.12, 0.12, 0.12),
        "D_lo": 0.15,
        "D_hi": 0.385,
        "F_lo": 0.18,
        "F_hi": 0.318,
        "bias_max": 0.15,
        "p_lo": 0.32,
        "p_hi": 0.60,
        "dial_err_lo": 0.030,
        "dial_err_hi": 0.110,
        "hp_lo": 0.962,
        "hp_hi": 0.988,
        "sig_lo": 0.0150,
        "sig_hi": 0.0225,
        "rho_lo": 0.912,
        "rho_hi": 0.950,
        "jitter_sd": 0.032,
        "step_prob": 0.30,
        "burst_prob": 0.80,
    },
    "Axis excursion": {
        "seed_base": 840000,
        "load_amp": 1.40,
        "load_tim": 1.30,
        "sd_a": 0.0050,
        "sd_b": 0.0038,
        "sd_c": 0.0098,
        "sd_d": 0.0108,
        "sd_w": 0.0102,
        "dur_lo": 1.45,
        "dur_hi": 8.95,
        "stress_scale": 1.78,
        "p_dead3": 0.40,
        "p_half_sign": 0.36,
        "perm_probs": (0.35, 0.13, 0.13, 0.13, 0.13, 0.13),
        "D_lo": 0.10,
        "D_hi": 0.34,
        "F_lo": 0.12,
        "F_hi": 0.28,
        "bias_max": 0.15,
        "p_lo": 0.32,
        "p_hi": 0.58,
        "dial_err_lo": 0.030,
        "dial_err_hi": 0.110,
        "hp_lo": 0.962,
        "hp_hi": 0.988,
        "sig_lo": 0.0132,
        "sig_hi": 0.0195,
        "rho_lo": 0.912,
        "rho_hi": 0.950,
        "jitter_sd": 0.026,
        "step_prob": 0.18,
        "burst_prob": 0.70,
    },
}


def eta_to_x(eta, center: np.ndarray, width: np.ndarray) -> np.ndarray:
    c, d, w, A, B = eta
    w2 = (w[None, :] ** 2) / 7.5
    return np.concatenate([
        (A * w2).ravel(),
        (B * w2).ravel(),
        (c - center) / width,
        d / width,
        w / width,
    ])


def x_to_eta(x: np.ndarray, center: np.ndarray, width: np.ndarray):
    a_norm = x[:40].reshape(8, 5)
    b_norm = x[40:80].reshape(8, 5)
    c = center + x[80:85] * width
    d = x[85:90] * width
    w = x[90:95] * width
    inv_w2 = 7.5 / (w[None, :] ** 2)
    return (c.copy(), d.copy(), w.copy(), (a_norm * inv_w2).copy(), (b_norm * inv_w2).copy())


def check_physical_envelope(eta, u_q=None, phase_q=None, v_limit: float = 5.0) -> tuple[bool, str]:
    c, d, w, A, B = eta
    if np.any(w < 0.035) or np.any(w > 0.50):
        return False, f"width out of [0.035, 0.50]: min={w.min():.6g}, max={w.max():.6g}"
    if np.any(np.abs(c) + np.abs(d) > 2.95):
        return False, f"|c|+|d| > 2.95: max={np.max(np.abs(c)+np.abs(d)):.6g}"
    if np.any(np.abs(A) + np.abs(B) > 6000.0):
        return False, f"|A|+|B| > 6000: max={np.max(np.abs(A)+np.abs(B)):.6g}"
    for u_val in (-1.0, 1.0):
        gaps = np.diff(c + u_val * d)
        if np.any(gaps < 0.04):
            return False, f"adjacent center gap < 0.04 at u={u_val}: min={gaps.min():.6g}"
    if u_q is not None and phase_q is not None:
        v = render(eta, u_q, phase_q)
        vmax = float(np.max(np.abs(v)))
        if vmax > v_limit:
            return False, f"query |V|={vmax:.6g} > {v_limit}"
    return True, ""


def make_phase(rng: np.random.Generator, n_beats: int, bpm_lo: float = 50.0, bpm_hi: float = 98.0) -> np.ndarray:
    phases = np.empty((n_beats, 300), dtype=np.float64)
    min_dp = 45.0 * 2.0 * np.pi / (60.0 * FS) + 1e-6
    max_dp = 105.0 * 2.0 * np.pi / (60.0 * FS) - 1e-6
    t = (np.arange(299, dtype=np.float64) - 100.0) / FS
    for i in range(n_beats):
        bpm = rng.uniform(bpm_lo, bpm_hi)
        base_dp = bpm * 2.0 * np.pi / (60.0 * FS)
        mod_amp = rng.uniform(0.0, 0.075) * base_dp
        mod_freq = rng.uniform(0.35, 1.65)
        mod_phi = rng.uniform(0.0, 2.0 * np.pi)
        slope = rng.uniform(-0.045, 0.045) * base_dp
        dp = base_dp + mod_amp * np.sin(2.0 * np.pi * mod_freq * t + mod_phi) + slope * t
        dp = np.clip(dp, min_dp, max_dp)
        ph = np.empty(300, dtype=np.float64)
        ph[0] = 0.0
        ph[1:] = np.cumsum(dp)
        ph -= ph[100]
        phases[i] = ph
    return phases


def make_u(rng: np.random.Generator) -> np.ndarray:
    for _ in range(32):
        neg = -rng.uniform(0.16, 0.98, size=5)
        pos = rng.uniform(0.16, 0.98, size=5)
        s_neg, s_pos = float(-neg.sum()), float(pos.sum())
        if s_neg > s_pos:
            neg *= s_pos / s_neg
        else:
            pos *= s_neg / s_pos
        u = np.concatenate([neg, pos])
        # Exact zero sum correction on largest-magnitude entry while keeping sign & bounds
        idx_fix = int(np.argmax(np.abs(u)))
        u[idx_fix] -= float(u.sum())
        if (
            np.all(u >= -1.0)
            and np.all(u <= 1.0)
            and int(np.sum(u < 0.0)) == 5
            and int(np.sum(u > 0.0)) == 5
            and len(np.unique(np.round(u, 8))) == 10
            and abs(float(u.sum())) < 1e-13
        ):
            rng.shuffle(u)
            return u
    # Deterministic fallback
    u = np.linspace(-0.9, 0.9, 10)
    rng.shuffle(u)
    return u


def make_jitter(rng: np.random.Generator, u: np.ndarray, std_j: float) -> np.ndarray:
    raw = rng.normal(0.0, std_j, size=10)
    X = np.column_stack([np.ones(10, dtype=np.float64), u])
    j = raw - X @ np.linalg.lstsq(X, raw, rcond=None)[0]
    mx = float(np.max(np.abs(j)))
    if mx > 0.078:
        j *= 0.078 / mx
    # Two projection passes guarantee sum(j)=0 and dot(j,u)=0 well below 1e-14
    for _ in range(2):
        j = j - X @ np.linalg.lstsq(X, j, rcond=None)[0]
    return j


def make_stress_protocol(rng: np.random.Generator, scale: float, visit_idx: int) -> np.ndarray:
    """Structured multi-mode conditioning schedule (11, 4) with strong segment-10 provocation."""
    stress = np.empty((11, 4), dtype=np.float64)
    for m in range(4):
        kind = int(rng.integers(0, 4))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        amp = rng.uniform(0.55, 1.0) * scale
        if kind == 0:
            # Step reversal + strong terminal provocation
            split = int(rng.integers(4, 8))
            s = np.empty(11, dtype=np.float64)
            s[:split] = sign * amp * rng.uniform(0.65, 1.0, size=split)
            s[split:10] = -sign * amp * rng.uniform(0.55, 1.0, size=10 - split)
            s[10] = sign * rng.uniform(0.75, 1.0) * scale
        elif kind == 1:
            # Ramp with terminal surge
            s = sign * amp * np.linspace(-0.85, 0.95, 11) + rng.normal(0.0, 0.14 * scale, size=11)
            s[10] = sign * rng.uniform(0.70, 1.0) * scale
        elif kind == 2:
            # Multi-pulse conditioning
            t_grid = np.linspace(0.0, 1.0, 11)
            freq = rng.uniform(1.0, 2.2)
            phi = rng.uniform(0.0, 2.0 * np.pi)
            s = amp * np.sin(2.0 * np.pi * freq * t_grid + phi) + rng.normal(0.0, 0.15 * scale, size=11)
            if abs(s[10]) < 0.55 * scale:
                s[10] = (1.0 if s[10] >= 0 else -1.0) * rng.uniform(0.65, 1.0) * scale
        else:
            # Sustained plateau then late contrast
            s = sign * amp * rng.uniform(0.5, 1.0, size=11)
            s[8:10] *= -0.7
            s[10] = -sign * rng.uniform(0.75, 1.0) * scale
        # Visit-dependent polarity diversity
        if visit_idx % 2 == 1 and m % 2 == 0:
            s = -s
        stress[:, m] = np.clip(s, -1.8, 1.8)
    return stress


def chest_weights(D: float, F: float, belt: np.ndarray) -> np.ndarray:
    j = np.arange(6, dtype=np.float64)[None, :, None]
    k = np.arange(6, dtype=np.float64)[None, None, :]
    b = j + D + F * belt[:, None, None]
    w = np.exp(-0.5 * ((k - b) / 0.47) ** 2)
    w /= w.sum(axis=-1, keepdims=True)
    return w


def apply_front_end(s: np.ndarray, p: float, hp: float) -> np.ndarray:
    L = lfilter([1.0 - p], [1.0, -p], s, axis=-1)
    return lfilter([1.0, -1.0], [1.0, -hp], L, axis=-1)


def sample_ar1(rng: np.random.Generator, shape: tuple[int, ...], sigma: np.ndarray, rho: float) -> np.ndarray:
    """Stationary Gaussian AR(1) noise with Cov(n_i, n_j) = sigma^2 * rho^|i-j|."""
    innov_sd = math.sqrt(1.0 - rho * rho)
    z = rng.standard_normal(shape)
    out = np.empty(shape, dtype=np.float64)
    out[..., 0] = z[..., 0]
    for n in range(1, shape[-1]):
        out[..., n] = rho * out[..., n - 1] + innov_sd * z[..., n]
    return out * sigma[..., None]


def _make_subject_params(rng: np.random.Generator, cfg: dict) -> dict:
    center = np.array([-1.00, -0.23, 0.00, 0.24, 1.60], dtype=np.float64) + rng.uniform(
        [-0.08, -0.025, -0.015, -0.025, -0.10],
        [0.08, 0.025, 0.015, 0.025, 0.10],
    )
    width = np.array([0.18, 0.075, 0.095, 0.078, 0.29], dtype=np.float64) * rng.uniform(0.90, 1.10, size=5)

    # Anatomical 12-lead ECG resting normalized peak scales (mV at 7.5 rad/s)
    base_a = 0.78 * np.array([
        [0.11, -0.07, 0.75, -0.17, 0.24],   # I
        [0.17, -0.09, 1.18, -0.20, 0.34],   # II
        [0.06,  0.00, 0.27, -0.95, -0.06],  # V1
        [0.08, -0.02, 0.54, -1.22, 0.30],   # V2
        [0.09, -0.04, 0.94, -0.84, 0.42],   # V3
        [0.09, -0.07, 1.40, -0.45, 0.46],   # V4
        [0.09, -0.09, 1.30, -0.23, 0.38],   # V5
        [0.08, -0.08, 1.02, -0.13, 0.28],   # V6
    ], dtype=np.float64)
    a0 = base_a * rng.uniform(0.78, 1.22, size=(8, 5)) + rng.normal(0.0, 0.025, size=(8, 5))
    b0 = base_a * rng.uniform(-0.16, 0.16, size=(8, 5)) + rng.normal(0.0, 0.028, size=(8, 5))

    c0_norm = rng.uniform(-0.20, 0.20, size=5)
    d0_norm = rng.uniform(-0.24, 0.24, size=5)
    w0_norm = rng.uniform(0.91, 1.09, size=5)
    r0 = np.concatenate([a0.ravel(), b0.ravel(), c0_norm, d0_norm, w0_norm])

    # Load matrix (95, 4): [electrical axis, respiratory, recovery, conduction]
    load = np.zeros((95, 4), dtype=np.float64)
    amp_scale = cfg["load_amp"]
    tim_scale = cfg["load_tim"]

    # Mode 0: electrical axis
    ax_a = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.3, 0.6, 1.2, 1.0, 0.5])
    ax_b = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.2, 0.4, 0.8, 0.7, 0.3])
    load[:40, 0] = (ax_a * amp_scale * 0.042).ravel()
    load[40:80, 0] = (ax_b * amp_scale * 0.024).ravel()
    load[80:95, 0] = rng.normal(0.0, tim_scale * 0.015, size=15)

    # Mode 1: respiratory
    resp_a = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.4, 0.5, 0.9, 0.8, 0.6])
    resp_b = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.2, 0.3, 0.5, 0.5, 0.4])
    load[:40, 1] = (resp_a * amp_scale * 0.036).ravel()
    load[40:80, 1] = (resp_b * amp_scale * 0.020).ravel()
    load[80:95, 1] = rng.normal(0.0, tim_scale * 0.018, size=15)

    # Mode 2: recovery (T-wave dominant)
    rec_a = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.2, 0.2, 0.3, 0.4, 1.5])
    rec_b = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.1, 0.1, 0.2, 0.3, 0.9])
    load[:40, 2] = (rec_a * amp_scale * 0.038).ravel()
    load[40:80, 2] = (rec_b * amp_scale * 0.024).ravel()
    load[80:95, 2] = rng.normal(0.0, tim_scale * 0.024, size=15) * np.tile([0.2, 0.2, 0.2, 0.3, 1.5], 3)

    # Mode 3: conduction (timing & widths + moderate amplitude)
    cond_a = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.5, 0.8, 0.8, 0.8, 0.5])
    cond_b = rng.normal(0.0, 1.0, size=(8, 5)) * np.array([0.3, 0.5, 0.5, 0.5, 0.4])
    load[:40, 3] = (cond_a * amp_scale * 0.028).ravel()
    load[40:80, 3] = (cond_b * amp_scale * 0.020).ravel()
    load[80:95, 3] = rng.normal(0.0, tim_scale * 0.032, size=15)

    lm_w = np.tile(np.array([0.85, 1.05, 1.15, 1.05, 0.90]), 8)
    sd = np.empty(95, dtype=np.float64)
    sd[:40] = cfg["sd_a"] * lm_w * rng.uniform(0.80, 1.20, size=40)
    sd[40:80] = cfg["sd_b"] * lm_w * rng.uniform(0.80, 1.20, size=40)
    sd[80:85] = cfg["sd_c"] * rng.uniform(0.80, 1.20, size=5)
    sd[85:90] = cfg["sd_d"] * rng.uniform(0.80, 1.20, size=5)
    sd[90:95] = cfg["sd_w"] * rng.uniform(0.80, 1.20, size=5)

    g = np.exp(rng.uniform(-0.42, 0.42, size=4))
    tau = TAU_BASE * np.exp(rng.uniform(-0.65, 0.65, size=4))
    return dict(center=center, width=width, r0=r0, load=load, sd=sd, g=g, tau=tau)


def generate_subject(regime_name: str, subject_idx: int, seed_override: int | None = None) -> dict:
    """Generate a complete 5-visit subject trajectory strictly obeying CONTRACT.md."""
    cfg = REGIME_CONFIGS[regime_name]
    seed = cfg["seed_base"] + subject_idx * 97 + 13 if seed_override is None else seed_override
    rng = np.random.default_rng(seed)

    t_lin = np.linspace(-1.0, 1.0, 300, dtype=np.float64)

    for _attempt in range(256):
        subj = _make_subject_params(rng, cfg)
        r = subj["r0"].copy()
        h = np.zeros(4, dtype=np.float64)
        visits = []
        ok = True

        for v in range(5):
            if v > 0:
                z = rng.standard_normal(4)
                e = rng.standard_normal(95)
                r = r + 0.55 * (subj["load"] @ z) + subj["sd"] * e

            duration = rng.uniform(cfg["dur_lo"], cfg["dur_hi"], size=11)
            # Ensure segment 10 has substantive conditioning duration
            duration[10] = rng.uniform(max(2.2, cfg["dur_lo"]), cfg["dur_hi"])
            stress = make_stress_protocol(rng, cfg["stress_scale"], v)
            u = make_u(rng)
            phase = make_phase(rng, 10)
            q_outer = make_phase(rng, 1)[0]
            q_inner = make_phase(rng, 1)[0]
            phase_q = np.stack([q_outer, q_inner, q_inner, q_outer], axis=0)

            xs = []
            for seg in range(11):
                a = np.exp(-duration[seg] / subj["tau"])
                h = a * h + (1.0 - a) * subj["g"] * stress[seg]
                x_seg = r + subj["load"] @ h
                eta_seg = x_to_eta(x_seg, subj["center"], subj["width"])
                if seg < 10:
                    valid, _ = check_physical_envelope(eta_seg)
                else:
                    valid, _ = check_physical_envelope(eta_seg, QUERY_U, phase_q, v_limit=4.8)
                if not valid:
                    ok = False
                    break
                xs.append(x_seg.copy())
            if not ok:
                break

            eta_true = x_to_eta(xs[10], subj["center"], subj["width"])
            T_query = render(eta_true, QUERY_U, phase_q)

            # Acquisition chain parameters
            jitter = make_jitter(rng, u, cfg["jitter_sd"])
            perm_idx = 0 if v == 0 else int(rng.choice(6, p=cfg["perm_probs"]))
            if v == 0:
                D = 0.0
            else:
                d_sign = 1.0 if rng.random() < 0.5 else -1.0
                D = float(d_sign * rng.uniform(cfg["D_lo"], cfg["D_hi"]))
            F = float(rng.uniform(cfg["F_lo"], cfg["F_hi"]))
            belt = rng.uniform(-1.0, 1.0, size=10)
            bias = rng.uniform(-cfg["bias_max"], cfg["bias_max"], size=(6, 2))
            p_true = float(rng.uniform(cfg["p_lo"], cfg["p_hi"]))
            d_sign_p = 1.0 if rng.random() < 0.5 else -1.0
            d_mag = float(rng.uniform(cfg["dial_err_lo"], cfg["dial_err_hi"]))
            dial = p_true + d_sign_p * d_mag
            if dial < 0.22 or dial > 0.72:
                dial = p_true - d_sign_p * d_mag
            dial = float(np.clip(dial, 0.22, 0.72))
            if abs(p_true - dial) > 0.115:
                dial = float(np.clip(p_true + np.sign(dial - p_true) * 0.112, 0.22, 0.72))
            hp = float(rng.uniform(cfg["hp_lo"], cfg["hp_hi"]))
            sigma = rng.uniform(cfg["sig_lo"], cfg["sig_hi"], size=(10, 12))
            rho = float(rng.uniform(cfg["rho_lo"], cfg["rho_hi"]))

            # Render clean captures with per-beat jitter
            clean = np.empty((10, 12, 300), dtype=np.float64)
            for i in range(10):
                eta_i = x_to_eta(xs[i], subj["center"], subj["width"])
                clean[i] = render(eta_i, u[i : i + 1], phase[i : i + 1] - jitter[i])[0]

            # Limb permutation
            Pmat = LIMB_PERMS[perm_idx]
            I_II_p = np.einsum("ab,ibn->ian", Pmat, clean[:, :2, :])
            frontal_p = np.einsum("la,ian->iln", LEADS, I_II_p)

            # Chest strip spatial sensitivity minus reference bias using recorded I', II'
            W = chest_weights(D, F, belt)
            V_ref = np.einsum("ijk,ikn->ijn", W, clean[:, 6:, :]) - np.einsum("ja,ian->ijn", bias, I_II_p)
            s_all = np.concatenate([frontal_p, V_ref], axis=1)

            # Front-end IIR filter
            H = apply_front_end(s_all, p_true, hp)

            # Baseline offset + linear drift + AR(1) colored Gaussian noise
            offsets = rng.uniform(-0.35, 0.35, size=(10, 12, 1))
            drifts = rng.uniform(-0.18, 0.18, size=(10, 12, 1)) * t_lin[None, None, :]
            noise = sample_ar1(rng, (10, 12, 300), sigma, rho)
            y = H + offsets + drifts + noise

            # Abrupt additive step + optional burst white noise
            for i in range(10):
                for ch in range(12):
                    if rng.random() < cfg["step_prob"]:
                        n0 = int(rng.integers(25, 270))
                        step_sign = 1.0 if rng.random() < 0.5 else -1.0
                        step_mag = float(rng.uniform(0.16, 0.64))
                        y[i, ch, n0:] += step_sign * step_mag
                        if rng.random() < cfg["burst_prob"]:
                            blen = int(rng.integers(4, 14))  # 4..13 inclusive
                            bsd = float(rng.uniform(0.06, 0.19))
                            end = min(300, n0 + blen)
                            y[i, ch, n0:end] += rng.normal(0.0, bsd, size=end - n0)

            # Disconnection after mixing
            obs = np.ones((10, 12), dtype=bool)
            pos_idx = np.where(u > 0.0)[0]
            neg_idx = np.where(u < 0.0)[0]
            if v == 0:
                for ch in range(12):
                    if rng.random() < 0.22:
                        obs[rng.choice(pos_idx), ch] = False
                    if rng.random() < 0.22:
                        obs[rng.choice(neg_idx), ch] = False
            else:
                for ch in range(6):
                    n_dp = int(rng.choice([0, 1, 2], p=[0.52, 0.32, 0.16]))
                    n_dn = int(rng.choice([0, 1, 2], p=[0.52, 0.32, 0.16]))
                    if n_dp > 0:
                        obs[rng.choice(pos_idx, size=n_dp, replace=False), ch] = False
                    if n_dn > 0:
                        obs[rng.choice(neg_idx, size=n_dn, replace=False), ch] = False
                n_dead = 3 if rng.random() < cfg["p_dead3"] else 2
                dead_chest = np.sort(rng.choice(np.arange(6, 12), size=n_dead, replace=False))
                obs[:, dead_chest] = False
                alive_chest = [ch for ch in range(6, 12) if ch not in dead_chest]
                for ch in alive_chest:
                    if rng.random() < cfg["p_half_sign"]:
                        drop_sign = pos_idx if rng.random() < 0.5 else neg_idx
                        obs[drop_sign, ch] = False
                        keep_sign = neg_idx if drop_sign is pos_idx else pos_idx
                        if rng.random() < 0.25:
                            obs[rng.choice(keep_sign), ch] = False
                    else:
                        if rng.random() < 0.20:
                            obs[rng.choice(pos_idx), ch] = False
                        if rng.random() < 0.20:
                            obs[rng.choice(neg_idx), ch] = False

            y[~obs] = np.nan

            probe_seed = int(100000 + (REGIME_ORDER.index(regime_name) + 1) * 10000 + subject_idx * 17 + v)
            dead_chest_idx = np.where(~obs.any(axis=0))[0]
            dead_chest_idx = dead_chest_idx[dead_chest_idx >= 6]

            visits.append(dict(
                epoch=v,
                data_base=dict(
                    epoch=int(v),
                    y=y,
                    phase=phase,
                    u=u,
                    center=subj["center"].copy(),
                    width=subj["width"].copy(),
                    load=subj["load"].copy(),
                    sd=subj["sd"].copy(),
                    duration=duration,
                    stress=stress,
                    belt=belt,
                    bias=bias,
                    hp=float(hp),
                    dial=float(dial),
                    sigma=sigma,
                    rho=float(rho),
                ),
                eta_true=eta_true,
                T_query=T_query,
                u_q=QUERY_U.copy(),
                phase_q=phase_q,
                probe_seed=probe_seed,
                dead_chest=dead_chest_idx,
                # Ground-truth metadata (never passed to fit)
                meta=dict(
                    perm_idx=perm_idx,
                    D=D,
                    F=F,
                    p_true=p_true,
                    jitter=jitter,
                ),
            ))

        if ok:
            return dict(
                regime=regime_name,
                subject_idx=subject_idx,
                visits=visits,
            )

    raise RuntimeError(f"Failed to generate valid subject for {regime_name} #{subject_idx}")


def verify_generated_subject_contract(subj: dict) -> None:
    """Self-check verifying generated workload obeys every single CONTRACT.md law."""
    assert len(subj["visits"]) == 5
    for v, vis in enumerate(subj["visits"]):
        d = vis["data_base"]
        assert d["epoch"] == v
        assert d["y"].shape == (10, 12, 300) and d["y"].dtype == np.float64
        assert d["phase"].shape == (10, 300) and np.allclose(d["phase"][:, 100], 0.0, atol=1e-14)
        dp = np.diff(d["phase"], axis=-1)
        bpm = dp * FS * 60.0 / (2.0 * np.pi)
        assert np.all((bpm >= 45.0) & (bpm <= 105.0))
        u = d["u"]
        assert u.shape == (10,) and np.all((u >= -1.0) & (u <= 1.0))
        assert abs(float(u.sum())) < 1e-12
        assert int(np.sum(u > 0)) == 5 and int(np.sum(u < 0)) == 5
        assert len(np.unique(u)) == 10
        assert np.all((d["duration"] >= 1.4) & (d["duration"] <= 9.0))
        assert np.all(np.abs(d["stress"]) <= 1.8)
        assert np.all((d["belt"] >= -1.0) & (d["belt"] <= 1.0))
        assert 0.0 < d["hp"] < 1.0
        assert 0.22 <= vis["meta"]["p_true"] <= 0.72
        assert abs(vis["meta"]["p_true"] - d["dial"]) <= 0.115 + 1e-12
        assert 0.0 < d["rho"] < 1.0 and np.all(d["sigma"] > 0.0)
        j = vis["meta"]["jitter"]
        assert np.max(np.abs(j)) <= 0.08 + 1e-12
        assert abs(float(j.sum())) < 1e-12 and abs(float(np.dot(j, u))) < 1e-12
        if v == 0:
            assert vis["meta"]["perm_idx"] == 0 and vis["meta"]["D"] == 0.0
        else:
            assert -0.39 <= vis["meta"]["D"] <= 0.39
        assert 0.09 <= vis["meta"]["F"] <= 0.32
        # Missingness contract
        obs = np.all(np.isfinite(d["y"]), axis=-1)
        nan_all = np.all(np.isnan(d["y"]), axis=-1)
        assert np.all(obs ^ nan_all), "Traces must be all-finite or all-NaN"
        pos = u > 0.0
        neg = u < 0.0
        if v == 0:
            for ch in range(12):
                assert int(np.sum(obs[pos, ch])) >= 4 and int(np.sum(obs[neg, ch])) >= 4
        else:
            for ch in range(6):
                assert int(np.sum(obs[pos, ch])) >= 3 and int(np.sum(obs[neg, ch])) >= 3
            dead_chest = np.where(~obs[:, 6:].any(axis=0))[0]
            assert len(dead_chest) in (2, 3)
        # Query checks
        pq = vis["phase_q"]
        assert np.array_equal(pq[0], pq[3]) and np.array_equal(pq[1], pq[2])
        q_bpm = np.diff(pq, axis=-1) * FS * 60.0 / (2.0 * np.pi)
        assert np.all((q_bpm >= 45.0) & (q_bpm <= 105.0))
        ok, msg = check_physical_envelope(vis["eta_true"], vis["u_q"], pq, v_limit=4.8)
        assert ok, msg


def make_standalone_training_probes() -> list[dict]:
    """Four independent standalone training probes with diverse physically valid target eta."""
    rng = np.random.default_rng(912345)
    probes = []
    specs = [
        ("normal_sinus", 55.0, 82.0, 1.0, 4101),
        ("tachy_axis_shift", 82.0, 102.0, 1.15, 4202),
        ("brady_repol_shift", 46.0, 62.0, 0.85, 4303),
        ("high_amp_challenge", 64.0, 90.0, 1.25, 4404),
    ]
    for label, blo, bhi, amp_mul, pseed in specs:
        while True:
            cfg = REGIME_CONFIGS["Axis excursion"]
            subj = _make_subject_params(rng, cfg)
            x = subj["r0"].copy()
            x[:40] *= amp_mul
            x[40:80] *= amp_mul * 1.1
            eta = x_to_eta(x, subj["center"], subj["width"])
            q_out = make_phase(rng, 1, blo, bhi)[0]
            q_in = make_phase(rng, 1, blo, bhi)[0]
            phase_q = np.stack([q_out, q_in, q_in, q_out], axis=0)
            ok, _ = check_physical_envelope(eta, QUERY_U, phase_q, v_limit=4.8)
            if ok:
                probes.append(dict(
                    label=label,
                    eta=eta,
                    u=QUERY_U.copy(),
                    phase=phase_q,
                    probe_seed=pseed,
                ))
                break
    return probes
