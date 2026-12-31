"""Independent biophysical 12-lead ECG phantom generator for blind grading.

Strictly derived from CONTRACT.md:
- 12 independent sites covering 6 distinct adversarial clinical/physical regimes.
- Each site: N=144 recordings (54 support, 90 query), B=10 beats, (12, 2500) @ 250 Hz.
- Clean beats obey exact Einthoven & Goldberger identities with zero isoelectric reference.
- Phenotypes: frontal electrical axis (LAD / Ordinary / RAD) and conduction morphology
  (Narrow / RBBB / LBBB) with systematic site-specific machine vs expert disagreements.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt

FS = 250.0
NSAMP = 2500
N_LEADS = 12
N_BEATS = 10
WIN_PRE = 60
WIN_LEN = 156
N_SUPPORT = 54
N_QUERY = 90
N_SITE = N_SUPPORT + N_QUERY
N_SITES = 12

SQRT3_2 = np.sqrt(3.0) / 2.0


@dataclass(frozen=True)
class SiteSpec:
    site_id: int
    regime: str
    seed: int
    line_hz: float
    emg_rms: float
    emg_burst: float
    line_amp: float
    harmonic_amp: float
    wander_amp: float
    dc_amp: float
    step_prob: float
    gain_prob: float
    gain_span: tuple[float, float]
    dropout_limb_prob: float
    dropout_prec_prob: float
    transient_rate: float
    borderline_prob: float
    axis_jitter_deg: float
    dur_jitter_frac: float
    machine_bias_id: int


SITE_SPECS: tuple[SiteSpec, ...] = (
    # Regime 1: Severe baseline wander, DC offsets, and step shifts
    SiteSpec(0, "baseline_drift_and_steps", 41001, 50.0, 0.014, 0.15, 0.09, 0.01, 0.52, 0.95, 0.65, 0.00, (1.0, 1.0), 0.00, 0.00, 0.0, 0.15, 5.0, 0.040, 0),
    SiteSpec(1, "baseline_drift_and_steps", 41002, 60.0, 0.015, 0.20, 0.10, 0.01, 0.56, 1.05, 0.70, 0.00, (1.0, 1.0), 0.00, 0.00, 0.0, 0.18, 5.5, 0.042, 1),
    # Regime 2: Limb electrode gain miscalibration (identifiable sparse 1- or 2-lead faults)
    SiteSpec(2, "limb_gain_miscalibration", 41003, 50.0, 0.014, 0.15, 0.09, 0.01, 0.28, 0.45, 0.00, 0.95, (1.50, 1.95), 0.00, 0.00, 0.0, 0.28, 5.5, 0.042, 2),
    SiteSpec(3, "limb_gain_miscalibration", 41004, 60.0, 0.015, 0.15, 0.10, 0.01, 0.30, 0.50, 0.00, 0.95, (1.52, 1.98), 0.00, 0.00, 0.0, 0.30, 5.8, 0.044, 3),
    # Regime 3: Contact dropouts (exact zero runs on limb and brief precordial leads)
    SiteSpec(4, "contact_dropouts_zero_runs", 41005, 50.0, 0.014, 0.15, 0.09, 0.01, 0.26, 0.45, 0.00, 0.00, (1.0, 1.0), 0.85, 0.35, 0.0, 0.15, 5.0, 0.040, 4),
    SiteSpec(5, "contact_dropouts_zero_runs", 41006, 60.0, 0.015, 0.15, 0.10, 0.01, 0.28, 0.50, 0.00, 0.00, (1.0, 1.0), 0.90, 0.40, 0.0, 0.18, 5.5, 0.042, 5),
    # Regime 4: Severe non-stationary EMG muscle interference + powerline & 2nd harmonic
    SiteSpec(6, "severe_emg_and_line_harmonics", 41007, 50.0, 0.025, 0.55, 0.24, 0.08, 0.26, 0.40, 0.00, 0.00, (1.0, 1.0), 0.00, 0.00, 0.0, 0.28, 5.5, 0.042, 0),
    SiteSpec(7, "severe_emg_and_line_harmonics", 41008, 60.0, 0.027, 0.60, 0.26, 0.09, 0.28, 0.45, 0.00, 0.00, (1.0, 1.0), 0.00, 0.00, 0.0, 0.30, 5.8, 0.044, 1),
    # Regime 5: Impulsive local transients and electrode pops
    SiteSpec(8, "impulsive_transients_and_pops", 41009, 50.0, 0.014, 0.15, 0.09, 0.01, 0.28, 0.45, 0.00, 0.00, (1.0, 1.0), 0.00, 0.00, 4.5, 0.15, 5.0, 0.040, 2),
    SiteSpec(9, "impulsive_transients_and_pops", 41010, 60.0, 0.015, 0.15, 0.10, 0.01, 0.30, 0.50, 0.00, 0.00, (1.0, 1.0), 0.00, 0.00, 5.5, 0.18, 5.5, 0.042, 3),
    # Regime 6: Combined multi-artifact stress + borderline pathological phenotype shift
    SiteSpec(10, "combined_pathological_shift", 41011, 50.0, 0.019, 0.35, 0.15, 0.05, 0.36, 0.60, 0.25, 0.75, (1.38, 1.72), 0.45, 0.18, 2.5, 0.42, 6.8, 0.050, 4),
    SiteSpec(11, "combined_pathological_shift", 41012, 60.0, 0.021, 0.40, 0.16, 0.05, 0.38, 0.65, 0.30, 0.80, (1.40, 1.75), 0.50, 0.20, 3.0, 0.45, 7.2, 0.052, 5),
)


def _limb_from_xy(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Derive exact 6 limb leads (I, II, III, aVR, aVL, aVF) from frontal vector (vx, vy)."""
    i_lead = vx
    ii_lead = 0.5 * vx + SQRT3_2 * vy
    iii_lead = ii_lead - i_lead
    avr = -0.5 * (i_lead + ii_lead)
    avl = i_lead - 0.5 * ii_lead
    avf = ii_lead - 0.5 * i_lead
    return np.stack((i_lead, ii_lead, iii_lead, avr, avl, avf), axis=0)


def _smooth_taper(dt: np.ndarray) -> np.ndarray:
    """Exact 1.0 on [-0.220, +0.355] s, smooth cosine taper to exact 0.0 at [-0.240, +0.380] s."""
    w = np.zeros_like(dt)
    core = (dt >= -0.220) & (dt <= 0.355)
    w[core] = 1.0
    left = (dt > -0.240) & (dt < -0.220)
    w[left] = 0.5 * (1.0 - np.cos(np.pi * (dt[left] + 0.240) / 0.020))
    right = (dt > 0.355) & (dt < 0.380)
    w[right] = 0.5 * (1.0 + np.cos(np.pi * (dt[right] - 0.355) / 0.025))
    return w


def _asym_gauss(dt: np.ndarray, mu: float, sig_l: float, sig_r: float) -> np.ndarray:
    z = dt - mu
    s = np.where(z < 0.0, sig_l, sig_r)
    return np.exp(-0.5 * (z / s) ** 2)


def _sample_marks(rng: np.random.Generator) -> np.ndarray:
    """Sample 10 strictly increasing ventricular marks inside [95, 2375] with non-overlapping windows."""
    # Beat window is [-60, +95], so gap >= 165 guarantees non-overlapping windows; use >= 195.
    mean_rr = rng.uniform(216.0, 238.0)
    # Generate 9 RR intervals with respiratory sinus arrhythmia
    phase = rng.uniform(0.0, 2.0 * np.pi)
    idx = np.arange(N_BEATS - 1, dtype=np.float64)
    rr = mean_rr + 6.5 * np.sin(2.0 * np.pi * idx / 4.2 + phase) + rng.normal(0.0, 3.0, size=N_BEATS - 1)
    rr = np.clip(np.round(rr), 196.0, 250.0).astype(np.int64)
    total_span = int(rr.sum())
    max_start = (NSAMP - 125) - total_span
    if max_start < 96:
        # Compress slightly to guarantee margins
        scale = (NSAMP - 125 - 102) / float(total_span)
        rr = np.maximum(196, np.floor(rr * scale).astype(np.int64))
        total_span = int(rr.sum())
        max_start = (NSAMP - 125) - total_span
    start = int(rng.integers(96, max(97, min(max_start, 260))))
    marks = np.empty(N_BEATS, dtype=np.int64)
    marks[0] = start
    marks[1:] = start + np.cumsum(rr)
    return marks


def _sample_phenotypes(rng: np.random.Generator, spec: SiteSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate stratified (frontal_id, cond_id, theta_deg, qrs_dur_ms) for N_SITE recordings."""
    # Support: 54 = 9 cells x 6; Query: 90 = 9 cells x 10
    sup_pairs = [(f, c) for f in range(3) for c in range(3) for _ in range(6)]
    qry_pairs = [(f, c) for f in range(3) for c in range(3) for _ in range(10)]
    rng.shuffle(sup_pairs)
    rng.shuffle(qry_pairs)
    pairs = sup_pairs + qry_pairs

    frontal = np.array([p[0] for p in pairs], dtype=np.int64)
    conduction = np.array([p[1] for p in pairs], dtype=np.int64)
    theta_deg = np.empty(N_SITE, dtype=np.float64)
    qrs_ms = np.empty(N_SITE, dtype=np.float64)

    for i in range(N_SITE):
        f = int(frontal[i])
        c = int(conduction[i])
        is_border_f = rng.random() < spec.borderline_prob
        is_border_c = rng.random() < spec.borderline_prob

        if f == 0:  # LAD: < -30 deg, within [-90, +180]
            theta_deg[i] = rng.uniform(-40.0, -32.0) if is_border_f else rng.uniform(-82.0, -38.0)
        elif f == 1:  # Ordinary: [-30, +90]
            if is_border_f:
                theta_deg[i] = rng.uniform(-28.0, -18.0) if rng.random() < 0.5 else rng.uniform(78.0, 88.0)
            else:
                theta_deg[i] = rng.uniform(-20.0, 78.0)
        else:  # RAD: > +90 deg, within [-90, +180]
            theta_deg[i] = rng.uniform(92.0, 102.0) if is_border_f else rng.uniform(100.0, 170.0)

        if c == 0:  # Narrow: < 120 ms
            qrs_ms[i] = rng.uniform(108.0, 117.0) if is_border_c else rng.uniform(80.0, 108.0)
        else:  # Broad RBBB (1) or LBBB (2): >= 120 ms
            qrs_ms[i] = rng.uniform(122.0, 130.0) if is_border_c else rng.uniform(130.0, 152.0)

    return frontal, conduction, theta_deg, qrs_ms


def _generate_machine_statements(
    rng: np.random.Generator,
    spec: SiteSpec,
    frontal: np.ndarray,
    conduction: np.ndarray,
    theta_deg: np.ndarray,
    qrs_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate systematic site-specific machine statements differing from expert."""
    m_front = frontal.copy()
    m_cond = conduction.copy()
    bias = spec.machine_bias_id

    # Site-specific systematic machine rules (feature-correlated confusions)
    for i in range(N_SITE):
        f, c = int(frontal[i]), int(conduction[i])
        th, dur = float(theta_deg[i]), float(qrs_ms[i])

        # Frontal machine confusion
        if bias in (0, 3):
            # Machine under-calls LAD as Normal, and shifts upper Normal toward RAD
            if f == 0 and (th > -58.0 or rng.random() < 0.45):
                m_front[i] = 1
            elif f == 1 and th > 52.0 and rng.random() < 0.65:
                m_front[i] = 2
            elif f == 2 and th < 115.0 and rng.random() < 0.45:
                m_front[i] = 1
        elif bias in (1, 4):
            # Machine confuses RAD with Normal and pulls low Normal into LAD
            if f == 2 and (th < 138.0 or rng.random() < 0.45):
                m_front[i] = 1
            elif f == 1 and th < 5.0 and rng.random() < 0.65:
                m_front[i] = 0
            elif f == 0 and th < -68.0 and rng.random() < 0.45:
                m_front[i] = 2
        else:
            # Machine compresses extremes toward Normal + swaps severe LAD/RAD occasionally
            if f == 0 and rng.random() < 0.55:
                m_front[i] = 1 if th > -65.0 else 2
            elif f == 2 and rng.random() < 0.55:
                m_front[i] = 1 if th < 145.0 else 0
            elif f == 1 and abs(th - 30.0) > 35.0 and rng.random() < 0.55:
                m_front[i] = 0 if th < 30.0 else 2

        # Conduction machine confusion
        if bias in (0, 2):
            # Machine under-calls moderate LBBB as Narrow and swaps some RBBB->LBBB
            if c == 2 and (dur < 142.0 or rng.random() < 0.40):
                m_cond[i] = 0
            elif c == 1 and dur < 138.0 and rng.random() < 0.55:
                m_cond[i] = 2
            elif c == 0 and dur > 98.0 and rng.random() < 0.50:
                m_cond[i] = 1
        elif bias in (1, 5):
            # Machine under-calls RBBB as Narrow and calls broad LBBB as RBBB
            if c == 1 and (dur < 142.0 or rng.random() < 0.40):
                m_cond[i] = 0
            elif c == 2 and dur > 136.0 and rng.random() < 0.55:
                m_cond[i] = 1
            elif c == 0 and dur > 96.0 and rng.random() < 0.50:
                m_cond[i] = 2
        else:
            # Machine confuses RBBB <-> LBBB and misses borderline narrow/broad
            if c == 1 and rng.random() < 0.52:
                m_cond[i] = 2 if dur >= 132.0 else 0
            elif c == 2 and rng.random() < 0.52:
                m_cond[i] = 1 if dur >= 132.0 else 0
            elif c == 0 and dur > 95.0 and rng.random() < 0.45:
                m_cond[i] = 1 if f == 2 else 2

    # Guarantee both agreement and disagreement subsets are well populated in support and query
    for sl in (slice(0, N_SUPPORT), slice(N_SUPPORT, N_SITE)):
        for arr, truth in ((m_front, frontal), (m_cond, conduction)):
            diff = arr[sl] != truth[sl]
            if diff.sum() < 8:
                idx = np.flatnonzero(~diff)[: 8 - int(diff.sum())]
                arr[sl][idx] = (truth[sl][idx] + 1) % 3
            elif (~diff).sum() < 8:
                idx = np.flatnonzero(diff)[: 8 - int((~diff).sum())]
                arr[sl][idx] = truth[sl][idx]

    return m_front, m_cond


def _synthesize_clean_recording(
    rng: np.random.Generator,
    marks: np.ndarray,
    theta_nom_deg: float,
    qrs_nom_ms: float,
    cond_id: int,
    spec: SiteSpec,
) -> np.ndarray:
    """Synthesize clean (12, 2500) physical 12-lead ECG in mV with exact limb identities."""
    t = np.arange(NSAMP, dtype=np.float64) / FS
    clean = np.zeros((N_LEADS, NSAMP), dtype=np.float64)

    # Recording-level physiological parameters (clinical 12-lead ECG norms with habitus diversity)
    rec_amp = rng.uniform(0.85, 1.85)
    p_amp_base = rng.uniform(0.15, 0.24)
    p_axis_deg = rng.uniform(28.0, 68.0)
    p_delay_base = rng.uniform(-0.165, -0.140)
    p_sig_base = rng.uniform(0.016, 0.0195)

    t_amp_base = rng.uniform(0.35, 0.54)
    t_axis_deg = rng.uniform(15.0, 62.0)
    t_delay_base = rng.uniform(0.220, 0.262)
    t_sig_l_base = rng.uniform(0.034, 0.041)
    t_sig_r_base = rng.uniform(0.025, 0.031)

    # Precordial horizontal-plane anatomical mixing weights (V1..V6)
    prec_gain = rng.uniform(0.88, 1.15, size=6)
    # R-wave progression profile across V1..V6 for principal ventricular vector
    # V1..V6 response to (vx, vy, vz_anterior)
    v_x_w = np.array([-0.18, 0.05, 0.35, 0.65, 0.88, 0.96]) * prec_gain
    v_y_w = np.array([-0.08, -0.02, 0.06, 0.14, 0.20, 0.22]) * prec_gain
    v_z_w = np.array([0.95, 0.86, 0.52, 0.16, -0.16, -0.32]) * prec_gain

    # Precordial P and T baseline projections
    p_prec_w = np.array([0.35, 0.55, 0.68, 0.72, 0.65, 0.55]) * prec_gain
    if cond_id == 0:
        t_prec_w = np.array([0.22, 0.68, 0.95, 1.05, 0.92, 0.75]) * prec_gain
    elif cond_id == 1:
        # RBBB: discordant negative T in V1-V2, positive in V4-V6
        t_prec_w = np.array([-0.75, -0.58, -0.05, 0.58, 0.82, 0.72]) * prec_gain
    else:
        # LBBB: discordant positive T in V1-V2, inverted in V5-V6
        t_prec_w = np.array([0.78, 0.85, 0.35, -0.25, -0.78, -0.85]) * prec_gain

    # Terminal force precordial profiles (distinctive RBBB vs LBBB vs Narrow)
    if cond_id == 0:
        term_prec_w = np.array([-0.22, -0.18, -0.08, -0.05, -0.12, -0.15]) * prec_gain
        term_front_amp = rng.uniform(0.12, 0.22)
        term_front_deg = theta_nom_deg + rng.uniform(135.0, 175.0)
    elif cond_id == 1:
        # RBBB: predominantly positive terminal right precordial forces (V1, V2 R') + lateral S
        term_prec_w = np.array([0.92, 0.70, 0.18, -0.18, -0.45, -0.52]) * prec_gain
        term_front_amp = rng.uniform(0.20, 0.32)
        term_front_deg = rng.uniform(135.0, 175.0)  # rightward slurred S in I/aVL
    else:
        # LBBB: predominantly positive terminal lateral forces (V5, V6) + deep V1-V2 QS
        term_prec_w = np.array([-0.92, -0.80, -0.25, 0.28, 0.84, 0.96]) * prec_gain
        term_front_amp = rng.uniform(0.22, 0.34)
        term_front_deg = rng.uniform(-25.0, 25.0)  # leftward lateral terminal plateau

    # Principal horizontal z-component (posterior-leftward in narrow/LBBB, moderate in RBBB)
    z_main_base = rng.uniform(-0.92, -0.62) if cond_id != 2 else rng.uniform(-1.05, -0.72)

    # Respiratory modulation phase across beats
    resp_phase = rng.uniform(0.0, 2.0 * np.pi)

    for b in range(N_BEATS):
        m = int(marks[b])
        lo = max(0, m - WIN_PRE)
        hi = min(NSAMP, m + (WIN_LEN - WIN_PRE))
        dt = t[lo:hi] - (m / FS)
        taper = _smooth_taper(dt)

        # Beat-to-beat physiological variability (amplitude, direction, duration, timing)
        resp = 1.0 + 0.045 * np.sin(2.0 * np.pi * b / 4.5 + resp_phase)
        beat_amp = rec_amp * resp * np.clip(1.0 + rng.normal(0.0, 0.045), 0.84, 1.16)
        th_b = np.deg2rad(theta_nom_deg + rng.normal(0.0, spec.axis_jitter_deg))
        d_b = (qrs_nom_ms / 1000.0) * np.clip(1.0 + rng.normal(0.0, spec.dur_jitter_frac), 0.86, 1.14)

        # 1. P wave
        p_t = p_delay_base + rng.normal(0.0, 0.0045)
        p_s = p_sig_base * np.clip(1.0 + rng.normal(0.0, 0.04), 0.88, 1.12)
        p_a = p_amp_base * beat_amp / rec_amp * np.clip(1.0 + rng.normal(0.0, 0.06), 0.82, 1.18)
        p_ang = np.deg2rad(p_axis_deg + rng.normal(0.0, 5.0))
        gp = np.exp(-0.5 * ((dt - p_t) / p_s) ** 2)
        px = p_a * np.cos(p_ang) * gp
        py = p_a * np.sin(p_ang) * gp
        p_prec = (p_a * p_prec_w)[:, None] * gp[None, :]

        # 2. QRS complex (septal Q + principal R centered at dt=0 + terminal wave)
        # Septal initial deflection
        q_t = -0.25 * d_b
        q_s = max(0.0058, 0.072 * d_b)
        gq = np.exp(-0.5 * ((dt - q_t) / q_s) ** 2)
        q_scale = 0.22 * beat_amp if cond_id != 2 else 0.07 * beat_amp
        q_ang = th_b + np.deg2rad(145.0 if cond_id != 2 else 20.0)
        qx = q_scale * np.cos(q_ang) * gq
        qy = q_scale * np.sin(q_ang) * gq
        qz = (0.28 * beat_amp if cond_id != 2 else -0.18 * beat_amp) * gq

        # Principal ventricular depolarization strictly centered at dt = 0 (marks[b])
        r_s = max(0.0062, (0.078 if cond_id == 0 else 0.076) * d_b)
        gr = np.exp(-0.5 * (dt / r_s) ** 2)
        rx = beat_amp * np.cos(th_b) * gr
        ry = beat_amp * np.sin(th_b) * gr
        rz = beat_amp * z_main_base * gr

        # Terminal ventricular depolarization
        s_t = (0.24 if cond_id == 0 else 0.275) * d_b
        s_s = max(0.0068, (0.080 if cond_id == 0 else 0.092) * d_b)
        gs = np.exp(-0.5 * ((dt - s_t) / s_s) ** 2)
        tf_ang = np.deg2rad(term_front_deg + rng.normal(0.0, 5.0))
        tf_a = term_front_amp * beat_amp
        sx = tf_a * np.cos(tf_ang) * gs
        sy = tf_a * np.sin(tf_ang) * gs

        # Combine frontal QRS + P
        vx = px + qx + rx + sx
        vy = py + qy + ry + sy

        # Precordial QRS
        qrs_prec = (
            v_x_w[:, None] * (qx + rx)[None, :]
            + v_y_w[:, None] * (qy + ry)[None, :]
            + v_z_w[:, None] * (qz + rz)[None, :]
            + (beat_amp * 0.78 * term_prec_w)[:, None] * gs[None, :]
        )

        # 3. T wave (asymmetric Gaussian)
        t_t = t_delay_base + (0.015 if cond_id != 0 else 0.0) + rng.normal(0.0, 0.006)
        t_sl = t_sig_l_base * np.clip(1.0 + rng.normal(0.0, 0.04), 0.88, 1.12)
        t_sr = t_sig_r_base * np.clip(1.0 + rng.normal(0.0, 0.04), 0.88, 1.12)
        t_a = t_amp_base * beat_amp / rec_amp * np.clip(1.0 + rng.normal(0.0, 0.06), 0.82, 1.18)
        t_ang = np.deg2rad(t_axis_deg + rng.normal(0.0, 6.0))
        gt = _asym_gauss(dt, t_t, t_sl, t_sr)
        if cond_id == 2:
            # Mild frontal T discordance with lateral LBBB forces
            tx = -0.55 * t_a * np.cos(th_b) * gt + 0.45 * t_a * np.cos(t_ang) * gt
            ty = -0.35 * t_a * np.sin(th_b) * gt + 0.55 * t_a * np.sin(t_ang) * gt
        else:
            tx = t_a * np.cos(t_ang) * gt
            ty = t_a * np.sin(t_ang) * gt
        t_prec = (t_a * t_prec_w)[:, None] * gt[None, :]

        # Assemble 12 leads with exact limb identities and smooth zero-isoelectric taper
        limb = _limb_from_xy((vx + tx) * taper, (vy + ty) * taper)
        prec = (p_prec + qrs_prec + t_prec) * taper[None, :]
        clean[:6, lo:hi] += limb
        clean[6:, lo:hi] += prec

    # Ensure well within physical [-4.0, 4.0] mV (contract bound is [-5, 5])
    peak = np.max(np.abs(clean))
    if peak > 3.6:
        clean *= 3.6 / peak
    return clean


def _corrupt_recording(
    rng: np.random.Generator,
    clean: np.ndarray,
    marks: np.ndarray,
    spec: SiteSpec,
    emg_sos: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Apply channel gain, baseline displacement, line pickup, EMG, transients, and zero runs."""
    t = np.arange(NSAMP, dtype=np.float64) / FS
    sig = clean.copy()

    # 1. Electrode / channel gain (all V1-V6 = 1.0, >=4/6 limb = 1.0, remaining 1-2 in [0.5, 2.0],
    #    non-reciprocal pairing allowed per CONTRACT.md)
    gains = np.ones(N_LEADS, dtype=np.float64)
    if spec.gain_prob > 0.0 and rng.random() < spec.gain_prob:
        g_lo, g_hi = spec.gain_span
        if rng.random() < 0.70:
            # Non-reciprocal 2-lead limb gain fault: each faulty lead independently >1 or <1
            pair = rng.choice(6, size=2, replace=False)
            for idx in pair:
                s = rng.uniform(g_lo, g_hi)
                g = s if rng.random() < 0.5 else 1.0 / s
                gains[int(idx)] = float(np.clip(g, 0.5, 2.0))
        else:
            # Single-lead limb gain fault: 5 of 6 limb leads have gain = 1.0
            idx = int(rng.integers(0, 6))
            s = rng.uniform(g_lo, g_hi)
            g = s if rng.random() < 0.5 else 1.0 / s
            gains[idx] = float(np.clip(g, 0.5, 2.0))
    sig *= gains[:, None]

    # 2. Baseline displacement (DC + low-freq respiratory wander + smooth drift + optional steps)
    dc = rng.uniform(-spec.dc_amp, spec.dc_amp, size=(N_LEADS, 1))
    wander = np.zeros((N_LEADS, NSAMP), dtype=np.float64)
    # Shared respiratory base + per-lead independent wander
    f_resp = rng.uniform(0.16, 0.34)
    ph_resp = rng.uniform(0.0, 2.0 * np.pi, size=(N_LEADS, 1))
    a_resp = rng.uniform(0.4, 1.0, size=(N_LEADS, 1)) * spec.wander_amp
    wander += a_resp * np.sin(2.0 * np.pi * f_resp * t[None, :] + ph_resp)
    f_slow = rng.uniform(0.05, 0.14)
    ph_slow = rng.uniform(0.0, 2.0 * np.pi, size=(N_LEADS, 1))
    a_slow = rng.uniform(0.2, 0.6, size=(N_LEADS, 1)) * spec.wander_amp
    wander += a_slow * np.sin(2.0 * np.pi * f_slow * t[None, :] + ph_slow)
    # Gentle polynomial drift
    tn = (t - 5.0) / 5.0
    c1 = rng.uniform(-0.22, 0.22, size=(N_LEADS, 1)) * (spec.wander_amp / 0.30)
    c2 = rng.uniform(-0.14, 0.14, size=(N_LEADS, 1)) * (spec.wander_amp / 0.30)
    wander += c1 * tn[None, :] + c2 * (tn[None, :] ** 2 - 1.0 / 3.0)

    if spec.step_prob > 0.0 and rng.random() < spec.step_prob:
        n_steps = int(rng.integers(1, 3))
        for _ in range(n_steps):
            # Place step between two beats (isoelectric TP region) on 2-5 leads
            b_idx = int(rng.integers(0, N_BEATS - 1))
            t_step = 0.5 * (marks[b_idx] + 95 + marks[b_idx + 1] - 60) / FS
            leads_hit = rng.choice(N_LEADS, size=int(rng.integers(2, 6)), replace=False)
            amps = rng.choice([-1.0, 1.0], size=len(leads_hit)) * rng.uniform(0.25, 0.60, size=len(leads_hit))
            step_prof = 0.5 * (1.0 + np.tanh((t - t_step) / 0.012))
            wander[leads_hit] += amps[:, None] * step_prof[None, :]

    sig += dc + wander

    # 3. Power-line pickup (50/60 Hz fundamental + optional 2nd harmonic)
    f_line = spec.line_hz + rng.uniform(-0.18, 0.18)
    ph1 = rng.uniform(0.0, 2.0 * np.pi, size=(N_LEADS, 1))
    a1 = rng.uniform(0.55, 1.15, size=(N_LEADS, 1)) * spec.line_amp
    mod = 1.0 + 0.12 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.25) * t[None, :] + rng.uniform(0, 6.28))
    sig += a1 * mod * np.sin(2.0 * np.pi * f_line * t[None, :] + ph1)
    if spec.harmonic_amp > 0.0:
        ph2 = rng.uniform(0.0, 2.0 * np.pi, size=(N_LEADS, 1))
        a2 = rng.uniform(0.50, 1.15, size=(N_LEADS, 1)) * spec.harmonic_amp
        sig += a2 * np.sin(2.0 * np.pi * (2.0 * f_line) * t[None, :] + ph2)

    # 4. Muscle interference (colored EMG 18-115 Hz + mild white noise + non-stationary envelope)
    b_bp, a_bp = emg_sos
    raw_noise = rng.standard_normal((N_LEADS, NSAMP))
    colored = filtfilt(b_bp, a_bp, raw_noise, axis=-1)
    colored /= np.maximum(colored.std(axis=-1, keepdims=True), 1e-8)
    white = rng.standard_normal((N_LEADS, NSAMP))
    emg = 0.85 * colored + 0.15 * white
    emg /= np.maximum(emg.std(axis=-1, keepdims=True), 1e-8)
    # Non-stationary burst envelope
    env = np.ones((N_LEADS, NSAMP), dtype=np.float64)
    if spec.emg_burst > 0.0:
        n_bursts = int(rng.integers(2, 5))
        for _ in range(n_bursts):
            center = rng.uniform(0.4, 9.6)
            width = rng.uniform(0.25, 0.70)
            l_hit = rng.choice(N_LEADS, size=int(rng.integers(3, 8)), replace=False)
            env[l_hit] += spec.emg_burst * np.exp(-0.5 * ((t - center) / width) ** 2)[None, :]
    lead_emg_scale = rng.uniform(0.80, 1.20, size=(N_LEADS, 1)) * spec.emg_rms
    sig += emg * env * lead_emg_scale

    # 5. Local transients (electrode pops / narrow spikes)
    if spec.transient_rate > 0.0:
        n_tr = int(rng.poisson(spec.transient_rate))
        n_tr = max(2, min(n_tr, 9))
        for _ in range(n_tr):
            lead = int(rng.integers(0, N_LEADS))
            # 60% inside a beat window, 40% anywhere in record
            if rng.random() < 0.60:
                b_hit = int(rng.integers(0, N_BEATS))
                pos = int(marks[b_hit] + rng.integers(-52, 86))
            else:
                pos = int(rng.integers(20, NSAMP - 30))
            pos = max(10, min(NSAMP - 25, pos))
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.85)
            kind = rng.random()
            if kind < 0.5:
                # Sharp impulse / spike (2-5 samples)
                w = int(rng.integers(2, 6))
                k = np.arange(w, dtype=np.float64)
                pulse = amp * np.exp(-0.5 * ((k - 0.5 * (w - 1)) / max(0.7, 0.35 * w)) ** 2)
                sig[lead, pos : pos + w] += pulse
            else:
                # Electrode pop: fast rise + short exponential decay (8-16 samples)
                w = int(rng.integers(8, 17))
                k = np.arange(w, dtype=np.float64)
                pulse = amp * np.exp(-k / rng.uniform(2.2, 4.2))
                sig[lead, pos : pos + w] += pulse

    # 6. Exact zero runs (lost electrode contact)
    if spec.dropout_limb_prob > 0.0 and rng.random() < spec.dropout_limb_prob:
        # 1 or 2 limb leads drop out (never more than 2 simultaneously -> >= 4 limb leads always active)
        n_drop = 2 if rng.random() < 0.35 else 1
        leads_drop = rng.choice(6, size=n_drop, replace=False)
        for lead in leads_drop:
            b_hit = int(rng.integers(0, N_BEATS))
            dur = int(rng.integers(45, 165))
            start = int(marks[b_hit] + rng.integers(-55, 35))
            start = max(0, min(NSAMP - dur, start))
            sig[lead, start : start + dur] = 0.0

    if spec.dropout_prec_prob > 0.0 and rng.random() < spec.dropout_prec_prob:
        # Brief single-lead precordial dropout (at most 1 beat affected)
        lead = int(rng.integers(6, N_LEADS))
        b_hit = int(rng.integers(0, N_BEATS))
        dur = int(rng.integers(24, 62))
        start = int(marks[b_hit] + rng.integers(-40, 45))
        start = max(0, min(NSAMP - dur, start))
        sig[lead, start : start + dur] = 0.0

    return sig.astype(np.float32)


def extract_clean_beats(clean: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Slice exact ground-truth (B, 12, 156) beats from clean (12, 2500)."""
    beats = np.empty((len(marks), N_LEADS, WIN_LEN), dtype=np.float64)
    for b, m in enumerate(marks):
        s = int(m) - WIN_PRE
        beats[b] = clean[:, s : s + WIN_LEN]
    return beats


def generate_site(spec: SiteSpec) -> dict[str, np.ndarray]:
    """Generate one complete independent site (144 recordings: 54 support + 90 query)."""
    rng = np.random.default_rng(spec.seed)
    emg_sos = butter(2, [18.0 / (FS / 2.0), 115.0 / (FS / 2.0)], btype="band")

    frontal, conduction, theta_deg, qrs_ms = _sample_phenotypes(rng, spec)
    m_front, m_cond = _generate_machine_statements(rng, spec, frontal, conduction, theta_deg, qrs_ms)

    raw = np.empty((N_SITE, N_LEADS, NSAMP), dtype=np.float32)
    marks_all = np.empty((N_SITE, N_BEATS), dtype=np.int64)
    truth_beats = np.empty((N_SITE, N_BEATS, N_LEADS, WIN_LEN), dtype=np.float64)

    for i in range(N_SITE):
        marks = _sample_marks(rng)
        clean = _synthesize_clean_recording(rng, marks, theta_deg[i], qrs_ms[i], int(conduction[i]), spec)
        raw[i] = _corrupt_recording(rng, clean, marks, spec, emg_sos)
        marks_all[i] = marks
        truth_beats[i] = extract_clean_beats(clean, marks)

    return {
        "raw": raw,
        "marks": marks_all,
        "truth": truth_beats,
        "frontal_expert": frontal,
        "frontal_machine": m_front,
        "conduction_expert": conduction,
        "conduction_machine": m_cond,
    }


def generate_boundary_probe(seed: int = 99001) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 4-recording boundary/edge-case probe batch (exact min/max mark margins, extreme offsets, dropouts)."""
    rng = np.random.default_rng(seed)
    emg_sos = butter(2, [18.0 / (FS / 2.0), 115.0 / (FS / 2.0)], btype="band")
    spec = SiteSpec(99, "boundary_probe", seed, 50.0, 0.025, 0.25, 0.15, 0.04, 0.45, 2.5, 0.5, 1.0, (1.35, 1.55), 1.0, 0.5, 4.0, 0.5, 5.0, 0.04, 0)
    raw = np.empty((4, N_LEADS, NSAMP), dtype=np.float32)
    marks_all = np.empty((4, N_BEATS), dtype=np.int64)
    truth_beats = np.empty((4, N_BEATS, N_LEADS, WIN_LEN), dtype=np.float64)

    # Exact edge mark boundaries: marks[0]=90, marks[9]=2380 (2500-2380=120)
    edge_marks = np.linspace(90, 2380, N_BEATS).round().astype(np.int64)
    edge_marks[0] = 90
    edge_marks[-1] = 2380

    configs = [(-30.0, 119.0, 0), (90.0, 120.0, 1), (-89.5, 148.0, 2), (179.5, 85.0, 0)]
    for i, (th, dur, cid) in enumerate(configs):
        m = edge_marks.copy() if i < 2 else _sample_marks(rng)
        clean = _synthesize_clean_recording(rng, m, th, dur, cid, spec)
        x = _corrupt_recording(rng, clean, m, spec, emg_sos)
        if i == 0:
            # Force simultaneous 2-limb zero run right across beat 0
            x[0, 30:190] = 0.0
            x[2, 30:190] = 0.0
        elif i == 1:
            # Large positive DC offset (+3.5 mV) testing range & baseline removal
            x += np.float32(3.5)
        elif i == 2:
            # Explicit same-side >1 non-reciprocal 2-limb gain fault (leads II and aVL)
            x2 = clean.copy()
            x2[1] *= 1.95
            x2[4] *= 1.85
            x = x2.astype(np.float32)
        elif i == 3:
            # Explicit same-side <1 non-reciprocal 2-limb gain fault (leads I and aVF)
            x3 = clean.copy()
            x3[0] *= 0.52
            x3[5] *= 0.56
            x = x3.astype(np.float32)
        raw[i] = x
        marks_all[i] = m
        truth_beats[i] = extract_clean_beats(clean, m)
    return raw, marks_all, truth_beats
