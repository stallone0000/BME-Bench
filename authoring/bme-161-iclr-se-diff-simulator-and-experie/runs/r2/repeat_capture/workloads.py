"""Independent hidden workload generator strictly following CONTRACT.md."""
from itertools import permutations
import numpy as np
from scipy.signal import lfilter
from utils.plant import FS, LEADS, render

REGIME_ORDER = [
    "Cable reseat",
    "Slow front end",
    "Motion dropout",
    "Axis excursion",
]

AXIS_ORDER = ["Voltage", "Slew", "Response", "Late", "Outage", "Guidance"]

CEILINGS = {'Cable reseat': {'Voltage': 7.01, 'Slew': 0.3529, 'Response': 11.882, 'Late': 6.457, 'Outage': 9.3, 'Guidance': 2.669},
 'Slow front end': {'Voltage': 7.526, 'Slew': 0.3444, 'Response': 12.787, 'Late': 7.282, 'Outage': 9.842, 'Guidance': 2.574},
 'Motion dropout': {'Voltage': 8.651, 'Slew': 0.3897, 'Response': 14.606, 'Late': 8.504, 'Outage': 11.317, 'Guidance': 2.747},
 'Axis excursion': {'Voltage': 7.544, 'Slew': 0.3445, 'Response': 12.725, 'Late': 7.194, 'Outage': 9.975, 'Guidance': 2.617},
 'Pooled': {'Voltage': 7.589, 'Slew': 0.3535, 'Response': 12.843, 'Late': 7.27, 'Outage': 9.986, 'Guidance': 2.62}}

# Build exact 2x2 limb terminal permutation matrices mapping [I, II]^T -> [I', II']^T
# Potentials relative to RA are [0, I, II] = E @ [I, II]^T.
# Permutation (p0, p1, p2) assigns (r, l, f) = (pot[p0], pot[p1], pot[p2]).
# Recorded I' = l - r, II' = f - r.
_E = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
PERM_TUPLES = list(permutations([0, 1, 2]))  # index 0 is (0, 1, 2) = identity
PERM_MATS = [
    np.vstack([_E[p1] - _E[p0], _E[p2] - _E[p0]])
    for (p0, p1, p2) in PERM_TUPLES
]


def x_to_eta(x, center, width):
    """Map 95-dim physical state x to eta = (c, d, w, A, B)."""
    xA = x[:40].reshape(8, 5)
    xB = x[40:80].reshape(8, 5)
    c = center + x[80:85] * width
    d = x[85:90] * width
    w = x[90:95] * width
    A = xA * (7.5 / (w * w))
    B = xB * (7.5 / (w * w))
    return (c.astype(np.float64), d.astype(np.float64), w.astype(np.float64),
            A.astype(np.float64), B.astype(np.float64))


def check_eta_bounds(eta):
    """Return list of physical bound violation messages (empty iff valid)."""
    c, d, w, A, B = eta
    errs = []
    if np.any(w < 0.035) or np.any(w > 0.50):
        errs.append(f"w out of [0.035, 0.50]: min={w.min():.6g}, max={w.max():.6g}")
    if np.any(np.abs(c) + np.abs(d) > 2.95):
        errs.append(f"|c|+|d| > 2.95: max={np.max(np.abs(c) + np.abs(d)):.6g}")
    if np.any(np.abs(A) + np.abs(B) > 6000.0):
        errs.append(f"|A|+|B| > 6000: max={np.max(np.abs(A) + np.abs(B)):.6g}")
    for u_val in (-1.0, 1.0):
        pos = c + u_val * d
        gaps = np.diff(pos)
        if np.any(gaps < 0.04):
            errs.append(f"adjacent center gap < 0.04 at u={u_val}: min={gaps.min():.6g}")
    return errs


def _make_u_panel(rng):
    """10 distinct settings in [-1, 1], sum zero, 5 negative and 5 positive."""
    base = np.linspace(0.16, 0.92, 5, dtype=np.float64)
    pos = base + rng.uniform(-0.055, 0.055, size=5)
    # Construct asymmetric distinct negative settings with exact sum = -sum(pos)
    neg_base = np.linspace(0.16, 0.92, 5, dtype=np.float64)
    neg_raw = neg_base + rng.uniform(-0.055, 0.055, size=5)
    neg_raw *= np.sum(pos) / np.sum(neg_raw)
    if (np.max(neg_raw) > 0.98 or np.min(neg_raw) < 0.06
            or np.min(np.diff(np.sort(neg_raw))) < 0.03):
        neg = -pos.copy()
    else:
        neg = -neg_raw
    u = np.concatenate([neg, pos]).astype(np.float64)
    # Exact zero-sum adjustment on the smallest-magnitude negative entry
    idx_adj = int(np.argmax(neg))
    u[idx_adj] -= np.sum(u)
    rng.shuffle(u)
    return u


def _make_phase(rng, n_beats, hr_range=(52.0, 96.0)):
    """Unwrapped increasing phase (n_beats, 300), zero at sample 100, rate in [45, 105] bpm."""
    phases = np.empty((n_beats, 300), dtype=np.float64)
    t_grid = (np.arange(299, dtype=np.float64) - 100.0) / FS
    lo_bpm, hi_bpm = hr_range
    for b in range(n_beats):
        base_bpm = rng.uniform(lo_bpm, hi_bpm)
        # Smooth intra-beat rate modulation (respiratory / autonomic HRV)
        mod_amp = rng.uniform(0.0, 3.2)
        mod_freq = rng.uniform(0.6, 2.2)
        mod_phi = rng.uniform(0.0, 2.0 * np.pi)
        inst_bpm = np.clip(
            base_bpm + mod_amp * np.sin(2.0 * np.pi * mod_freq * t_grid + mod_phi),
            45.5,
            104.5,
        )
        dphi = inst_bpm * (2.0 * np.pi / 60.0) / FS
        phi = np.zeros(300, dtype=np.float64)
        phi[1:] = np.cumsum(dphi)
        phi -= phi[100]
        phases[b] = phi
    return phases


def _make_jitter(rng, u, max_mag=0.065):
    """Per-beat jitter (10,) orthogonal to 1 and u, |jitter| <= max_mag <= 0.08."""
    raw = rng.normal(0.0, 1.0, size=10)
    # Project out span(1, u) twice for machine precision (<1e-15)
    B = np.column_stack([np.ones(10, dtype=np.float64), u])
    Q, _ = np.linalg.qr(B)
    for _ in range(2):
        raw = raw - Q @ (Q.T @ raw)
    peak = np.max(np.abs(raw))
    if peak < 1e-12:
        return np.zeros(10, dtype=np.float64)
    scale = rng.uniform(0.35 * max_mag, max_mag) / peak
    j = raw * scale
    for _ in range(2):
        j = j - Q @ (Q.T @ j)
    if np.max(np.abs(j)) > 0.08:
        j *= (0.0799 / np.max(np.abs(j)))
        j = j - Q @ (Q.T @ j)
    return j.astype(np.float64)


def _apply_acquisition(rng, clean, pickup, perm_idx, bias, p, hp, sigma, rho,
                       step_prob, burst_prob, max_step=0.64):
    """Exact forward acquisition chain matching CONTRACT.md steps 1-4."""


    # Step 2: limb terminal permutation + WCT reference bias
    P2 = PERM_MATS[perm_idx]  # (2, 2)
    limb_in = clean[:, :2, :]  # (10, 2, 300) = [I, II]
    limb_rec = np.einsum("ij,bjt->bit", P2, limb_in)  # (10, 2, 300) = [I', II']
    frontal_rec = np.einsum("li,bit->blt", LEADS, limb_rec)  # (10, 6, 300)
    chest_bias = np.einsum("ci,bit->bct", bias, limb_rec)  # (10, 6, 300)
    chest_rec = pickup @ clean[:, 6:, :] - chest_bias  # (10, 6, 300)
    s = np.concatenate([frontal_rec, chest_rec], axis=1)  # (10, 12, 300)

    # Step 3: causal IIR low-pass (pole p) then high-pass (pole hp), L[-1]=H[-1]=0
    L = lfilter([1.0 - p], [1.0, -p], s, axis=-1)
    H = lfilter([1.0, -1.0], [1.0, -hp], L, axis=-1)

    # Step 4: offset + linear drift + AR(1) stationary Gaussian noise + optional step/burst
    t_norm = np.linspace(-1.0, 1.0, 300, dtype=np.float64)
    y = H.copy()
    innov_scale = np.sqrt(1.0 - rho * rho)
    # Vectorized AR(1) noise generation
    z0 = rng.normal(0.0, 1.0, size=(10, 12, 1))
    zi = rng.normal(0.0, 1.0, size=(10, 12, 299))
    eps_seq = np.concatenate([z0, innov_scale * zi], axis=-1)
    ar1 = lfilter([1.0], [1.0, -rho], eps_seq, axis=-1) * sigma[:, :, None]

    offsets = rng.uniform(-0.85, 0.85, size=(10, 12, 1))
    drifts = rng.uniform(-0.35, 0.35, size=(10, 12, 1))
    y += offsets + drifts * t_norm[None, None, :] + ar1

    # Optional abrupt step + burst noise
    for b in range(10):
        for ch in range(12):
            if rng.random() < step_prob:
                onset = int(rng.integers(32, 268))
                mag = rng.uniform(0.16, max_step) * rng.choice([-1.0, 1.0])
                y[b, ch, onset:] += mag
                if rng.random() < burst_prob:
                    blen = int(rng.integers(4, 14))  # 4..13 inclusive
                    bsd = rng.uniform(0.06, 0.19)
                    end = min(300, onset + blen)
                    y[b, ch, onset:end] += rng.normal(0.0, bsd, size=end - onset)

    return y.astype(np.float64)


def _apply_missingness(rng, y, u, epoch, regime):
    """Apply channel/trace NaN missingness strictly obeying CONTRACT.md rules."""
    y_out = y.copy()
    neg_idx = np.where(u < 0.0)[0]
    pos_idx = np.where(u > 0.0)[0]
    outage_channels = []

    if epoch == 0:
        # At enrollment every lead retains >= 4 traces of each sign
        for ch in range(12):
            if rng.random() < 0.18:
                drop_b = rng.choice(neg_idx)
                y_out[drop_b, ch, :] = np.nan
            if rng.random() < 0.18:
                drop_b = rng.choice(pos_idx)
                y_out[drop_b, ch, :] = np.nan
    else:
        # Follow-up: limb leads retain >= 3 per sign
        limb_drop_prob = 0.25 if regime == "Motion dropout" else 0.12
        for ch in range(6):
            for sign_idx in (neg_idx, pos_idx):
                if rng.random() < limb_drop_prob:
                    n_drop = int(rng.integers(1, 3))  # 1 or 2 dropped -> >= 3 remain
                    for b in rng.choice(sign_idx, size=n_drop, replace=False):
                        y_out[b, ch, :] = np.nan

        # 2 or 3 entire chest channels unavailable per follow-up
        if regime == "Motion dropout":
            n_out = 3 if rng.random() < 0.72 else 2
        elif regime == "Cable reseat":
            n_out = 2 if rng.random() < 0.72 else 3
        else:
            n_out = 2 if rng.random() < 0.55 else 3

        out_ch = sorted(int(c) for c in rng.choice(np.arange(6, 12), size=n_out, replace=False))
        outage_channels = out_ch
        for ch in out_ch:
            y_out[:, ch, :] = np.nan

        # Additional chest channels can lose a whole challenge sign
        rem_chest = [c for c in range(6, 12) if c not in out_ch]
        sign_drop_prob = 0.50 if regime == "Motion dropout" else 0.28
        for ch in rem_chest:
            if rng.random() < sign_drop_prob:
                drop_side = neg_idx if rng.random() < 0.5 else pos_idx
                y_out[drop_side, ch, :] = np.nan
            elif rng.random() < 0.20:
                # Single-trace dropout while keeping >= 1 of each sign
                b = rng.choice(neg_idx if rng.random() < 0.5 else pos_idx)
                y_out[b, ch, :] = np.nan

    return y_out, outage_channels


def _build_subject_prior_and_dynamics(rng, regime):
    """Build physiologically realistic 12-lead ECG morphology, 4-mode load, and sd."""
    center = np.array([
        rng.uniform(-1.12, -0.92),  # P
        rng.uniform(-0.26, -0.20),  # Q
        rng.uniform(-0.02, 0.02),   # R
        rng.uniform(0.20, 0.27),    # S
        rng.uniform(1.45, 1.72),    # T
    ], dtype=np.float64)
    width = np.array([
        rng.uniform(0.150, 0.195),
        rng.uniform(0.058, 0.075),
        rng.uniform(0.074, 0.094),
        rng.uniform(0.060, 0.078),
        rng.uniform(0.240, 0.320),
    ], dtype=np.float64)

    theta_qrs = rng.uniform(-0.25, 1.35)
    theta_p = rng.uniform(0.35, 1.25)
    theta_t = theta_qrs + rng.uniform(-0.35, 0.35)
    r_amp = rng.uniform(0.92, 1.52)
    p_amp = rng.uniform(0.11, 0.21)
    t_amp = rng.uniform(0.27, 0.48)
    q_amp = rng.uniform(0.08, 0.17)
    s_amp = rng.uniform(0.13, 0.28)

    xA = np.zeros((8, 5), dtype=np.float64)
    for idx, ang in [(0, 0.0), (1, np.pi / 3.0)]:
        xA[idx, 0] = p_amp * np.cos(ang - theta_p)
        xA[idx, 1] = -q_amp * (0.6 + 0.4 * np.cos(ang - theta_qrs))
        xA[idx, 2] = r_amp * np.cos(ang - theta_qrs)
        xA[idx, 3] = -s_amp * (0.7 + 0.3 * np.sin(ang - theta_qrs))
        xA[idx, 4] = t_amp * np.cos(ang - theta_t)

    xA[2:, 0] = np.array([-0.03, 0.05, 0.08, 0.10, 0.09, 0.08]) * rng.uniform(0.80, 1.20, 6)
    xA[2:, 1] = np.array([0.00, -0.02, -0.04, -0.07, -0.09, -0.08]) * rng.uniform(0.80, 1.20, 6)
    xA[2:, 2] = np.array([0.22, 0.50, 0.92, 1.30, 1.22, 0.95]) * rng.uniform(0.85, 1.15, 6) * (r_amp / 1.2)
    xA[2:, 3] = np.array([-0.92, -1.05, -0.60, -0.30, -0.15, -0.08]) * rng.uniform(0.85, 1.15, 6) * (r_amp / 1.2)
    xA[2:, 4] = np.array([-0.08, 0.22, 0.40, 0.46, 0.38, 0.28]) * rng.uniform(0.80, 1.20, 6) * (t_amp / 0.38)

    # Pacing slope xB (distinct per lead/wave, ~10-22% of xA)
    xB = xA * rng.uniform(0.08, 0.22, (8, 5)) * rng.choice([-1.0, 1.0], (8, 5))
    xB += rng.normal(0.0, 0.015, (8, 5))

    # Enrollment timing/width blocks strictly inside contract ranges
    xc = rng.uniform(-0.18, 0.18, 5)
    xd = rng.uniform(-0.22, 0.22, 5)
    xw = rng.uniform(0.92, 1.08, 5)
    x0 = np.concatenate([xA.ravel(), xB.ravel(), xc, xd, xw]).astype(np.float64)

    # 4 correlated physiological loading modes (95 x 4)
    load = np.zeros((95, 4), dtype=np.float64)

    # Mode 0: Electrical axis rotation (realistic physiological frontal <-> precordial shift)
    m0_A = np.zeros((8, 5), dtype=np.float64)
    m0_A[:, 0] = np.array([0.012, 0.015, -0.008, 0.008, 0.012, 0.012, 0.010, 0.008]) * rng.uniform(0.85, 1.15, 8)
    m0_A[:, 1] = np.array([-0.014, 0.014, 0.004, -0.008, -0.012, -0.015, -0.015, -0.012]) * rng.uniform(0.85, 1.15, 8)
    m0_A[:, 2] = np.array([-0.085, 0.075, -0.065, -0.045, 0.035, 0.080, 0.090, 0.070]) * rng.uniform(0.85, 1.15, 8)
    m0_A[:, 3] = np.array([0.028, -0.035, 0.075, 0.068, 0.030, -0.022, -0.028, -0.022]) * rng.uniform(0.85, 1.15, 8)
    m0_A[:, 4] = np.array([-0.030, 0.038, -0.022, 0.018, 0.040, 0.048, 0.040, 0.032]) * rng.uniform(0.85, 1.15, 8)
    load[:40, 0] = m0_A.ravel()
    load[40:80, 0] = (0.35 * m0_A).ravel()
    load[80:95, 0] = np.array([0.018, 0.012, 0.010, 0.012, 0.025,
                               0.010, 0.010, 0.008, 0.010, 0.018,
                               0.008, 0.008, 0.008, 0.008, 0.012])

    # Mode 1: Respiratory modulation (global amplitude + pacing gain)
    load[:40, 1] = (0.072 * xA * rng.uniform(0.80, 1.20, (8, 5))).ravel()
    load[40:80, 1] = (0.052 * xA * rng.uniform(0.80, 1.20, (8, 5))).ravel()
    load[80:95, 1] = np.array([0.020, 0.010, 0.008, 0.010, 0.022,
                               0.018, 0.012, 0.012, 0.012, 0.025,
                               0.012, 0.008, 0.008, 0.008, 0.016])

    # Mode 2: Recovery / repolarization shift (T-wave amplitude, timing, width)
    m2_A = np.zeros((8, 5), dtype=np.float64)
    m2_A[:, 4] = np.array([0.048, 0.062, -0.032, 0.055, 0.082, 0.090, 0.075, 0.058]) * rng.uniform(0.85, 1.15, 8)
    m2_A[:, 3] = np.array([-0.016, -0.016, -0.032, -0.038, -0.024, -0.016, -0.010, -0.010]) * rng.uniform(0.85, 1.15, 8)
    load[:40, 2] = m2_A.ravel()
    load[40:80, 2] = (0.60 * m2_A).ravel()
    load[80:95, 2] = np.array([0.010, 0.005, 0.005, 0.012, 0.110,
                               0.010, 0.005, 0.005, 0.012, 0.080,
                               0.005, 0.005, 0.005, 0.008, 0.060])

    # Mode 3: Activation / conduction shift (PR + QRS amplitude, timing, width)
    m3_A = np.zeros((8, 5), dtype=np.float64)
    m3_A[:, 0] = np.array([0.018, 0.024, -0.012, 0.016, 0.020, 0.020, 0.016, 0.016]) * rng.uniform(0.85, 1.15, 8)
    m3_A[:, 1] = np.array([-0.016, -0.022, 0.004, -0.012, -0.016, -0.022, -0.022, -0.018]) * rng.uniform(0.85, 1.15, 8)
    m3_A[:, 2] = np.array([0.042, 0.056, 0.024, 0.048, 0.072, 0.085, 0.078, 0.062]) * rng.uniform(0.85, 1.15, 8)
    m3_A[:, 3] = np.array([-0.016, -0.022, -0.055, -0.062, -0.040, -0.024, -0.016, -0.012]) * rng.uniform(0.85, 1.15, 8)
    load[:40, 3] = m3_A.ravel()
    load[40:80, 3] = (0.42 * m3_A).ravel()
    load[80:95, 3] = np.array([0.072, 0.045, 0.032, 0.052, 0.024,
                               0.045, 0.038, 0.032, 0.040, 0.018,
                               0.032, 0.030, 0.028, 0.030, 0.012])

    if regime == "Axis excursion":
        load *= 1.32
    elif regime == "Cable reseat":
        load *= 0.94

    # Independent per-visit process scale sd (95,)
    sd_A = np.tile(np.array([0.0046, 0.0044, 0.0072, 0.0060, 0.0062]), (8, 1))
    sd_B = np.tile(np.array([0.0038, 0.0036, 0.0056, 0.0048, 0.0050]), (8, 1))
    sd_t = np.array([
        0.0072, 0.0058, 0.0048, 0.0058, 0.0078,
        0.0072, 0.0058, 0.0048, 0.0058, 0.0078,
        0.0058, 0.0058, 0.0048, 0.0058, 0.0058,
    ])
    sd = np.concatenate([sd_A.ravel(), sd_B.ravel(), sd_t]).astype(np.float64)
    sd *= rng.uniform(0.92, 1.08, size=95)

    if regime == "Axis excursion":
        sd *= 0.74
    elif regime == "Cable reseat":
        sd *= 0.68
    elif regime == "Slow front end":
        sd *= 0.72
    elif regime == "Motion dropout":
        sd *= 0.65

    return center, width, x0, load, sd


def _regime_visit_params(rng, regime, epoch):
    """Draw regime-specific acquisition chain parameters obeying CONTRACT.md."""
    if regime == "Cable reseat":
        perm_idx = 0 if epoch == 0 else (int(rng.integers(1, 6)) if rng.random() < 0.90 else 0)
        bias = rng.uniform(-0.18, 0.18, size=(6, 2))
        p_true = float(rng.uniform(0.28, 0.56))
        dial = float(np.clip(p_true + rng.uniform(-0.085, 0.085), 0.22, 0.72))
        if abs(p_true - dial) > 0.115:
            dial = float(np.clip(p_true, 0.22, 0.72))
        hp = float(rng.uniform(0.984, 0.995))
        sig_base = rng.uniform(0.0165, 0.0218)
        rho = float(rng.uniform(0.835, 0.890))
        step_prob = 0.16 if epoch == 0 else 0.20
        burst_prob = 0.55
        max_jit = 0.055
        hr_range = (54.0, 94.0)
    elif regime == "Slow front end":
        perm_idx = 0 if epoch == 0 else (int(rng.integers(1, 6)) if rng.random() < 0.60 else 0)
        bias = rng.uniform(-0.12, 0.12, size=(6, 2))
        p_true = float(rng.uniform(0.56, 0.72))
        delta_d = float(rng.uniform(0.045, 0.114)) * float(rng.choice([-1.0, 1.0]))
        dial = p_true + delta_d
        if dial > 0.72 or dial < 0.22:
            dial = p_true - delta_d
        hp = float(rng.uniform(0.945, 0.976))
        sig_base = rng.uniform(0.0156, 0.0206)
        rho = float(rng.uniform(0.850, 0.900))
        step_prob = 0.15 if epoch == 0 else 0.20
        burst_prob = 0.55
        max_jit = 0.055
        hr_range = (52.0, 92.0)
    elif regime == "Motion dropout":
        perm_idx = 0 if epoch == 0 else (int(rng.integers(1, 6)) if rng.random() < 0.68 else 0)
        bias = rng.uniform(-0.13, 0.13, size=(6, 2))
        p_true = float(rng.uniform(0.34, 0.62))
        dial = float(np.clip(p_true + rng.uniform(-0.095, 0.095), 0.22, 0.72))
        hp = float(rng.uniform(0.970, 0.992))
        sig_base = rng.uniform(0.0154, 0.0204)
        rho = float(rng.uniform(0.835, 0.890))
        step_prob = 0.26 if epoch == 0 else 0.44
        burst_prob = 0.78
        max_jit = 0.062
        hr_range = (52.0, 96.0)
    else:  # Axis excursion
        perm_idx = 0 if epoch == 0 else (int(rng.integers(1, 6)) if rng.random() < 0.72 else 0)
        bias = rng.uniform(-0.14, 0.14, size=(6, 2))
        p_true = float(rng.uniform(0.32, 0.64))
        dial = float(np.clip(p_true + rng.uniform(-0.105, 0.105), 0.22, 0.72))
        hp = float(rng.uniform(0.972, 0.993))
        sig_base = rng.uniform(0.0156, 0.0206)
        rho = float(rng.uniform(0.835, 0.890))
        step_prob = 0.18 if epoch == 0 else 0.24
        burst_prob = 0.60
        max_jit = 0.070
        hr_range = (48.0, 102.0)

    # Slightly heteroscedastic sigma across beats and leads
    sigma = sig_base * rng.uniform(0.82, 1.22, size=(10, 12))
    return dict(
        perm_idx=perm_idx,
        bias=bias.astype(np.float64),
        p_true=p_true,
        dial=float(dial),
        hp=hp,
        sigma=sigma.astype(np.float64),
        rho=rho,
        step_prob=step_prob,
        burst_prob=burst_prob,
        max_jit=max_jit,
        hr_range=hr_range,
    )


BASE_SEED = 4168209
NOMINAL = np.array([5., 3., 12., 7.])


def _protocol(rng, regime, epoch):
    # Four calibrated forcing coordinates, then an unobserved provocation.
    duration = rng.uniform(1.4, 4., 11)
    if epoch:
        duration[0] = rng.uniform(3., 8.)
    duration[-1] = rng.uniform(4., 9.)
    drive = rng.choice([-1., 1.], (11, 4)) * rng.uniform(.65, 1.45, (11, 4))
    drive[-1] *= 1.18
    belt = np.sin(np.arange(10)*rng.uniform(1.1, 2.5) + rng.uniform(-np.pi, np.pi))
    slide = rng.uniform(-.34, .34) if epoch else 0.
    flex = rng.uniform(.09, .26)
    if regime == 'Cable reseat' and epoch:
        slide = rng.choice([-1., 1.])*rng.uniform(.24, .39)
    if regime == 'Motion dropout':
        flex = rng.uniform(.22, .32)
    return duration, drive, belt, slide, flex


def _footprint(belt, slide, flex):
    j = np.arange(6)
    loc = j[None, :] + (slide + flex*belt[:, None])
    dist = j - loc[..., None]
    w = np.exp(-.5*(dist/.47)**2)
    return w / w.sum(-1, keepdims=True)


def generate_subject(regime, subject_idx, master_seed=BASE_SEED):
    """Draw one intact protocol. Reject only physically inadmissible paths."""
    rng = np.random.default_rng([master_seed, REGIME_ORDER.index(regime), subject_idx])
    while True:
        center, width, rest, load, sd = _build_subject_prior_and_dynamics(rng, regime)
        gain = np.exp(rng.uniform(-.42, .42, 4))
        tau = NOMINAL * np.exp(rng.uniform(-.65, .65, 4))
        h = np.zeros(4)
        visits = []
        for epoch in range(5):
            if epoch:
                rest = rest + .55*load @ rng.normal(size=4) + sd*rng.normal(size=95)
            duration, stress, belt, slide, flex = _protocol(rng, regime, epoch)
            states = []
            for dt, target in zip(duration, stress):
                decay = np.exp(-dt/tau)
                h = decay*h + (1-decay)*gain*target
                states.append(x_to_eta(rest + load @ h, center, width))
            if any(check_eta_bounds(e) for e in states):
                break
            eta = states[-1]
            u_q = np.array([-1., -.4, .4, 1.])
            phase_q = _make_phase(rng, 2, hr_range=(50., 100.))[[0,1,1,0]]
            V_true = render(eta, u_q, phase_q)
            if np.max(np.abs(V_true)) > 4.8:
                break
            vp = _regime_visit_params(rng, regime, epoch)
            u = _make_u_panel(rng)
            phase = _make_phase(rng, 10, hr_range=vp["hr_range"])
            jitter = _make_jitter(rng, u, max_mag=vp["max_jit"])
            clean = np.concatenate([render(e, u[i:i+1], phase[i:i+1]-jitter[i])
                                    for i,e in enumerate(states[:-1])])
            pickup = _footprint(belt, slide, flex)
            y_full = _apply_acquisition(
                rng, clean, pickup, vp["perm_idx"], vp["bias"], vp["p_true"],
                vp["hp"], vp["sigma"], vp["rho"], vp["step_prob"], vp["burst_prob"])
            y, outages = _apply_missingness(rng, y_full, u, epoch, regime)
            repeat = np.random.default_rng([88161507, REGIME_ORDER.index(regime), subject_idx, epoch])
            y_full = _apply_acquisition(
                repeat, clean, pickup, vp["perm_idx"], vp["bias"], vp["p_true"],
                vp["hp"], vp["sigma"], vp["rho"], vp["step_prob"], vp["burst_prob"])
            y, outages = _apply_missingness(repeat, y_full, u, epoch, regime)
            rng.integers(10_000, 999_999_999)
            visits.append(dict(
                epoch=epoch, y=y, phase=phase, u=u, center=center, width=width, load=load, sd=sd,
                duration=duration, stress=stress, belt=belt,
                bias=vp["bias"], hp=vp["hp"], dial=vp["dial"], sigma=vp["sigma"], rho=vp["rho"],
                eta_true=eta, outage_channels=outages, u_q=u_q, phase_q=phase_q, V_true=V_true,
                probe_seed=int(repeat.integers(10_000, 999_999_999)),
                # Private ground truth for auditing only.
                rest=rest, gain=gain, tau=tau, slide=slide, flex=flex, jitter=jitter, perm_idx=vp["perm_idx"],
                p_true=vp["p_true"], terminal=h))
        if len(visits)==5:
            return dict(regime=regime, subject_idx=subject_idx, visits=visits)
