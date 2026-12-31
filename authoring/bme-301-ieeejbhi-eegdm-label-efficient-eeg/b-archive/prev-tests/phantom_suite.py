"""Independent hidden biomedical EEG phantom generator for 12 acquisition regimes."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

FS = 200.0
T_SAMPLES = 1000
BATCH_SIZE = 16
N_LEADS = 8
N_SOURCES = 2
PROTO_LEN = 101
PROTO_CENTER = 32
CLIP_UV = 240.0
MAX_TRUE_UV = 118.0
MAX_TRUE_SLOPE = 52.0
WEAK_MAX_UV = 52.0


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    bg_rms: tuple[float, float] = (6.8, 9.0)
    bg_alpha: tuple[float, float] = (0.85, 1.25)
    rhythm_rate: float = 1.2
    rhythm_amp: tuple[float, float] = (9.0, 18.0)
    ocular_rate: float = 0.7
    ocular_amp: tuple[float, float] = (55.0, 125.0)
    pulse_prob: float = 0.85
    pulse_amp: tuple[float, float] = (28.0, 56.0)
    emg_rate: float = 0.8
    emg_rms: tuple[float, float] = (12.0, 26.0)
    jump_rate: float = 0.6
    jump_amp: tuple[float, float] = (65.0, 145.0)
    lead_drift_std: float = 0.055
    map_perturb_std: float = 0.025
    contact_loss_prob: float = 0.15
    contact_loss_atten: tuple[float, float] = (0.0, 0.04)
    bilateral_sync_prob: float = 0.30
    contra_bleed: tuple[float, float] = (0.10, 0.26)
    morph_jitter: float = 0.20
    width_scale: float = 1.0
    n_weak: int = 6
    n_inactive: int = 2
    amp_gain: float = 1.0


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R01_nominal_clinical",
        description="Nominal clinical background, mild waxing alpha, light transients, mixed active/weak/inactive epochs",
        bg_rms=(6.5, 8.5),
        rhythm_rate=1.0,
        rhythm_amp=(8.0, 16.0),
        ocular_rate=0.6,
        pulse_prob=0.80,
        pulse_amp=(28.0, 52.0),
        emg_rate=0.6,
        jump_rate=0.5,
        lead_drift_std=0.04,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R02_colored_bg_rhythms",
        description="Elevated spatially correlated 1/f colored background and strong waxing posterior alpha rhythms",
        bg_rms=(7.2, 8.8),
        bg_alpha=(0.95, 1.35),
        rhythm_rate=1.6,
        rhythm_amp=(14.0, 22.0),
        ocular_rate=0.6,
        pulse_prob=0.80,
        emg_rate=0.8,
        jump_rate=0.5,
        lead_drift_std=0.05,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R03_ocular_contamination",
        description="Frequent high-amplitude frontal ocular blinks and lateral saccades (both polarities) overlapping targets",
        bg_rms=(6.6, 8.4),
        rhythm_rate=1.0,
        ocular_rate=2.6,
        ocular_amp=(75.0, 160.0),
        pulse_prob=0.85,
        emg_rate=0.6,
        jump_rate=0.6,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R04_recurring_pulse",
        description="Prominent quasi-periodic cardiac/BCG pulse pickup with consistent subject-specific scalp topography",
        bg_rms=(6.6, 8.4),
        ocular_rate=0.6,
        pulse_prob=1.0,
        pulse_amp=(36.0, 66.0),
        emg_rate=0.6,
        jump_rate=0.5,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R05_muscle_bursts",
        description="Dense broadband high-frequency EMG muscle bursts coinciding with focal spikes and inactive periods",
        bg_rms=(6.8, 8.6),
        ocular_rate=0.6,
        pulse_prob=0.85,
        emg_rate=3.2,
        emg_rms=(16.0, 36.0),
        jump_rate=0.6,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R06_electrode_jumps",
        description="Frequent single-lead electrode pop/step discontinuities with exponential recovery on active leads",
        bg_rms=(6.6, 8.4),
        ocular_rate=0.6,
        pulse_prob=0.85,
        emg_rate=0.6,
        jump_rate=2.8,
        jump_amp=(75.0, 175.0),
        contact_loss_prob=0.25,
    ),
    RegimeSpec(
        name="R07_lead_drift",
        description="Significant per-lead sensitivity drift and calibration-to-recording spatial map perturbation",
        bg_rms=(6.8, 8.6),
        ocular_rate=0.9,
        pulse_prob=0.85,
        emg_rate=0.9,
        jump_rate=0.7,
        lead_drift_std=0.10,
        map_perturb_std=0.025,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R08_contact_loss",
        description="Partial-epoch and partial-batch electrode contact loss cleanly suppressing 2-3 lead segments",
        bg_rms=(6.6, 8.4),
        ocular_rate=0.6,
        pulse_prob=0.85,
        emg_rate=0.6,
        jump_rate=0.7,
        lead_drift_std=0.06,
        contact_loss_prob=1.0,
        contact_loss_atten=(0.0, 0.02),
    ),
    RegimeSpec(
        name="R09_bilateral_overlap",
        description="High rate of near-synchronous bilateral discharges with stronger inter-hemispheric volume conduction",
        bg_rms=(6.6, 8.4),
        ocular_rate=0.6,
        pulse_prob=0.85,
        emg_rate=0.8,
        jump_rate=0.6,
        bilateral_sync_prob=0.72,
        contra_bleed=(0.24, 0.40),
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R10_morphology_shift",
        description="Wide within-subject variability in spike duration, asymmetry, rebound strength and rebound delay",
        bg_rms=(6.6, 8.4),
        ocular_rate=0.7,
        pulse_prob=0.85,
        emg_rate=0.8,
        jump_rate=0.7,
        morph_jitter=0.35,
        width_scale=1.14,
        contact_loss_prob=0.25,
    ),
    RegimeSpec(
        name="R11_low_snr_faint",
        description="Reduced discharge gain with higher share of faint/weak epochs (<=52 uV) and inactive epochs",
        bg_rms=(7.2, 8.8),
        rhythm_rate=1.1,
        rhythm_amp=(9.0, 16.0),
        ocular_rate=0.7,
        pulse_prob=0.85,
        pulse_amp=(26.0, 48.0),
        emg_rate=0.7,
        jump_rate=0.6,
        n_weak=7,
        n_inactive=2,
        amp_gain=0.82,
        contact_loss_prob=0.0,
    ),
    RegimeSpec(
        name="R12_compound_adversarial",
        description="Compound multi-artifact clinical stress with drift, partial contact loss and companding excursions",
        bg_rms=(7.0, 8.8),
        rhythm_rate=1.3,
        rhythm_amp=(11.0, 18.0),
        ocular_rate=1.3,
        ocular_amp=(65.0, 145.0),
        pulse_prob=1.0,
        pulse_amp=(30.0, 56.0),
        emg_rate=1.5,
        emg_rms=(14.0, 30.0),
        jump_rate=1.4,
        jump_amp=(65.0, 155.0),
        lead_drift_std=0.08,
        map_perturb_std=0.025,
        contact_loss_prob=0.55,
        contact_loss_atten=(0.0, 0.03),
        bilateral_sync_prob=0.45,
        contra_bleed=(0.14, 0.28),
        morph_jitter=0.24,
        amp_gain=0.92,
    ),
)


def _discharge_waveform(
    t_rel: np.ndarray,
    w_rise: float,
    w_fall: float,
    d_slow: float,
    w_slow_r: float,
    w_slow_f: float,
    r_slow: float,
    pre_dip: float = 0.0,
) -> np.ndarray:
    """Asymmetric negative epileptiform spike followed by slower positive rebound."""
    neg_mask = t_rel < 0.0
    spike = np.where(
        neg_mask,
        -np.exp(-0.5 * (t_rel / w_rise) ** 2),
        -np.exp(-0.5 * (t_rel / w_fall) ** 2),
    )
    onset = 0.5 * (1.0 + np.tanh((t_rel - 0.022) / 0.016))
    dt_slow = t_rel - d_slow
    slow = onset * r_slow * np.where(
        dt_slow < 0.0,
        np.exp(-0.5 * (dt_slow / w_slow_r) ** 2),
        np.exp(-0.5 * (dt_slow / w_slow_f) ** 2),
    )
    pre = pre_dip * np.exp(-0.5 * ((t_rel + 2.2 * w_rise) / (1.35 * w_rise)) ** 2)
    taper_l = 0.5 * (1.0 + np.tanh((t_rel + 0.145) / 0.014))
    taper_r = 0.5 * (1.0 + np.tanh((0.325 - t_rel) / 0.022))
    wave = (spike + slow + pre) * taper_l * taper_r
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak
    return wave


def _make_subject_calibration(
    rng: np.random.Generator, spec: RegimeSpec
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Generate nominal scalp maps (8, 2) and unit-peak prototypes (2, 101)."""
    x = np.arange(4, dtype=np.float64)
    for _ in range(50):
        # Realistic fronto-central to parietal foci (avoiding pure eye-socket lead 0 peak)
        pos_l = rng.uniform(0.75, 2.55)
        pos_r = rng.uniform(0.75, 2.55)
        sig_l = rng.uniform(0.85, 1.35)
        sig_r = rng.uniform(0.85, 1.35)
        bleed_l = rng.uniform(*spec.contra_bleed)
        bleed_r = rng.uniform(*spec.contra_bleed)
        ref_l = rng.uniform(-0.22, 0.02)
        ref_r = rng.uniform(-0.22, 0.02)

        col_l = np.concatenate([
            np.exp(-0.5 * ((x - pos_l) / sig_l) ** 2),
            bleed_l * np.exp(-0.5 * ((x - pos_l) / (1.35 * sig_l)) ** 2),
        ]) + ref_l
        col_r = np.concatenate([
            bleed_r * np.exp(-0.5 * ((x - pos_r) / (1.35 * sig_r)) ** 2),
            np.exp(-0.5 * ((x - pos_r) / sig_r) ** 2),
        ]) + ref_r

        if col_l[:4].max() <= 0 or col_r[4:].max() <= 0:
            continue
        col_l = col_l / np.max(np.abs(col_l))
        col_r = col_r / np.max(np.abs(col_r))
        if np.max(col_l[:4]) < 0.999 or np.max(col_r[4:]) < 0.999:
            continue
        maps = np.column_stack([col_l, col_r])
        svals = np.linalg.svd(maps, compute_uv=False)
        min_ratio = 0.34 if spec.contra_bleed[1] > 0.34 else 0.48
        if svals[1] / svals[0] >= min_ratio:
            break

    t_proto = (np.arange(PROTO_LEN, dtype=np.float64) - PROTO_CENTER) / FS
    prototypes = np.zeros((N_SOURCES, PROTO_LEN), dtype=np.float64)
    morph_params = []
    for s in range(N_SOURCES):
        p = {
            "w_rise": float(rng.uniform(0.0115, 0.0175)),
            "w_fall": float(rng.uniform(0.0135, 0.0220)),
            "d_slow": float(rng.uniform(0.082, 0.125)),
            "w_slow_r": float(rng.uniform(0.036, 0.056)),
            "w_slow_f": float(rng.uniform(0.050, 0.082)),
            "r_slow": float(rng.uniform(0.32, 0.52)),
            "pre_dip": float(rng.uniform(0.08, 0.22)),
        }
        w = _discharge_waveform(t_proto, **p)
        idx_min = int(np.argmin(w))
        if idx_min != PROTO_CENTER:
            t_shift = (idx_min - PROTO_CENTER) / FS
            w = _discharge_waveform(t_proto + t_shift, **p)
        w = w / np.max(np.abs(w))
        prototypes[s] = w
        morph_params.append(p)

    return maps, prototypes, morph_params


def _sample_event_wave(
    t: np.ndarray, t0: float, base_p: dict, rng: np.random.Generator, jitter: float, width_scale: float
) -> np.ndarray:
    """Sample one discharge waveform with within-subject morphological variation."""
    k = float(np.clip(width_scale * (1.0 + rng.uniform(-jitter, jitter)), 0.72, 1.42))
    w_rise = base_p["w_rise"] * k * float(np.clip(1.0 + rng.uniform(-0.3 * jitter, 0.3 * jitter), 0.85, 1.18))
    w_fall = base_p["w_fall"] * k * float(np.clip(1.0 + rng.uniform(-0.3 * jitter, 0.3 * jitter), 0.85, 1.18))
    d_slow = base_p["d_slow"] * k + float(rng.normal(0.0, 0.010 * (0.6 + jitter)))
    d_slow = float(np.clip(d_slow, 0.055, 0.190))
    w_slow_r = base_p["w_slow_r"] * k
    w_slow_f = base_p["w_slow_f"] * k
    r_slow = float(np.clip(base_p["r_slow"] * (1.0 + rng.uniform(-1.1 * jitter, 1.1 * jitter)), 0.16, 0.78))
    pre_dip = float(np.clip(base_p["pre_dip"] * (1.0 + rng.uniform(-0.4 * jitter, 0.4 * jitter)), 0.0, 0.28))
    return _discharge_waveform(t - t0, w_rise, w_fall, d_slow, w_slow_r, w_slow_f, r_slow, pre_dip)


def _spatial_cov_chol(rng: np.random.Generator) -> np.ndarray:
    """Cholesky factor of spatially correlated 8-lead EEG background covariance."""
    coords = np.array([
        [0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0],
        [0.0, 2.2], [1.0, 2.2], [2.0, 2.2], [3.0, 2.2],
    ])
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    l_corr = rng.uniform(0.9, 1.6)
    cm = rng.uniform(0.04, 0.12)
    # Realistic mix of ~50% independent local cortical/sensor noise + ~50% spatially correlated field
    spatial = (1.0 - cm) * np.exp(-dist / l_corr) + cm * np.ones((8, 8))
    cov = 0.48 * spatial + 0.52 * np.eye(8)
    d = np.sqrt(np.diag(cov))
    cov = cov / np.outer(d, d)
    return np.linalg.cholesky(cov)


def _colored_background(
    rng: np.random.Generator, chol: np.ndarray, rms: float, alpha: float
) -> np.ndarray:
    """Generate (8, 1000) spatially correlated 1/f^alpha colored EEG background."""
    freqs = np.fft.rfftfreq(T_SAMPLES, d=1.0 / FS)
    mag = 1.0 / ((1.0 + (freqs / 1.8) ** (1.4 * alpha)) ** 0.5)
    mag[0] = 0.0
    hi = freqs > 40.0
    mag[hi] *= np.exp(-0.5 * ((freqs[hi] - 40.0) / 14.0) ** 2)
    z = rng.normal(size=(N_LEADS, len(freqs))) + 1j * rng.normal(size=(N_LEADS, len(freqs)))
    z[:, 0] = 0.0
    raw = np.fft.irfft(z * mag[None, :], n=T_SAMPLES, axis=-1)
    raw = raw / (np.std(raw, axis=-1, keepdims=True) + 1e-8)
    corr = chol @ raw
    return corr * rms


def _make_pulse_topography(rng: np.random.Generator, maps: np.ndarray) -> np.ndarray:
    """Subject-specific recurring pulse/ECG scalp map distinct from focal source maps and ocular field."""
    eye = np.array([1.0, 0.42, 0.17, 0.06, 1.0, 0.42, 0.17, 0.06], dtype=np.float64)
    q, _ = np.linalg.qr(np.column_stack([maps, eye]))
    for _ in range(60):
        mode = int(rng.integers(0, 3))
        if mode == 0:
            side = int(rng.integers(0, 2))
            u = np.roll(np.array([-0.15, 0.30, 0.85, 1.0, 0.08, -0.15, -0.42, -0.65]), 4 * side)
            u += rng.normal(0, 0.10, 8)
        elif mode == 1:
            u = np.array([0.85, 0.25, -0.40, -0.90, 0.85, 0.25, -0.45, -0.95]) + rng.normal(0, 0.12, 8)
        else:
            side = int(rng.integers(0, 2))
            u = np.roll(np.array([-0.30, 0.15, 0.90, 0.75, 0.25, -0.20, -0.65, -0.80]), 4 * side)
            u += rng.normal(0, 0.10, 8)
        proj = q @ (q.T @ u)
        resid_ratio = np.linalg.norm(u - proj) / (np.linalg.norm(u) + 1e-12)
        if resid_ratio >= 0.62:
            return u / np.max(np.abs(u))
    # Fallback strictly orthogonalized + slight in-span mix
    v = rng.normal(size=8)
    v = v - q @ (q.T @ v)
    v = v / (np.linalg.norm(v) + 1e-12)
    return v / np.max(np.abs(v))


def _make_subject_mixing(
    rng: np.random.Generator, maps: np.ndarray, spec: RegimeSpec
) -> np.ndarray:
    """Actual mixing matrix M_true (8, 2) with zero-centered per-hemisphere lead gain drift."""
    log_g = rng.normal(0.0, spec.lead_drift_std, size=N_LEADS)
    log_g[:4] -= np.mean(log_g[:4])
    log_g[4:] -= np.mean(log_g[4:])
    g = np.clip(np.exp(log_g), 0.76, 1.28)

    m_true = maps.copy()
    if spec.map_perturb_std > 0:
        pert = rng.normal(0.0, spec.map_perturb_std, size=maps.shape)
        for s in range(N_SOURCES):
            pk = int(np.argmax(np.abs(maps[:, s])))
            pert[pk, s] *= 0.25
        m_true = maps + pert
    return g[:, None] * m_true


def generate_subject(
    regime_idx: int,
    subject_idx: int,
    *,
    batch_size: int = BATCH_SIZE,
    all_inactive: bool = False,
    seed_salt: int = 20260301,
) -> dict[str, np.ndarray]:
    """Generate one independent subject (X_uv, Y, maps, prototype)."""
    spec = REGIMES[regime_idx]
    seed = seed_salt + regime_idx * 1009 + subject_idx * 97 + (77777 if all_inactive else 0)
    rng = np.random.default_rng(seed)

    t = np.arange(T_SAMPLES, dtype=np.float64) / FS
    maps, prototype, morph_params = _make_subject_calibration(rng, spec)
    m_true = _make_subject_mixing(rng, maps, spec)
    chol = _spatial_cov_chol(rng)

    # Subject-level pulse generator parameters
    has_pulse = rng.random() < spec.pulse_prob
    u_pulse = _make_pulse_topography(rng, maps)
    pulse_period = rng.uniform(0.68, 1.04)
    pulse_amp = rng.uniform(*spec.pulse_amp)
    pulse_w = rng.uniform(0.013, 0.018)
    pulse_pol = float(rng.choice([-1.0, 1.0]))
    pulse_t_ratio = rng.uniform(0.15, 0.34)

    # Subject-level contact loss setup
    has_contact_loss = rng.random() < spec.contact_loss_prob

    # Assign epoch types: active, weak, inactive (then shuffle)
    if all_inactive:
        epoch_types = ["inactive"] * batch_size
    elif batch_size == 1:
        epoch_types = ["active"]
    else:
        n_weak = min(spec.n_weak, max(1, batch_size // 2))
        n_inactive = min(spec.n_inactive, max(0, batch_size - n_weak - 1))
        n_active = batch_size - n_weak - n_inactive
        epoch_types = ["active"] * n_active + ["weak"] * n_weak + ["inactive"] * n_inactive
        rng.shuffle(epoch_types)

    Y = np.zeros((batch_size, N_SOURCES, T_SAMPLES), dtype=np.float64)
    X = np.zeros((batch_size, N_LEADS, T_SAMPLES), dtype=np.float64)

    for b, etype in enumerate(epoch_types):
        # 1. Target discharges Y[b] (realistic burst/train density: 4-8 centers per active epoch)
        if etype in ("active", "weak"):
            n_base = int(rng.integers(4, 8)) if etype == "active" else int(rng.integers(3, 6))
            grid = np.linspace(0.45, 4.45, n_base)
            centers: list[tuple[int, float]] = []
            for tc_nom in grid:
                t0 = float(np.clip(tc_nom + rng.uniform(-0.18, 0.18), 0.30, 4.55))
                s = int(rng.integers(0, N_SOURCES))
                centers.append((s, t0))
                if rng.random() < spec.bilateral_sync_prob:
                    dt_lr = float(rng.uniform(-0.045, 0.095))
                    centers.append((1 - s, float(np.clip(t0 + dt_lr, 0.30, 4.60))))

            # A short burst can obscure the preceding slow component. Keep
            # both centers inside the acquisition, even in bilateral trains.
            if rng.random() < (0.85 if etype == "weak" else 0.55):
                side, first = centers[int(rng.integers(len(centers)))]
                centers.append((side, first + rng.uniform(0.175, 0.265)))

            # Per-epoch mild time-varying lead sensitivity modulation
            epoch_drift = rng.normal(0.0, spec.lead_drift_std * 0.65, size=N_LEADS)
            epoch_drift[:4] -= np.mean(epoch_drift[:4])
            epoch_drift[4:] -= np.mean(epoch_drift[4:])

            sensor = np.zeros((N_LEADS, T_SAMPLES), dtype=np.float64)
            for s, t0 in centers:
                if etype == "weak":
                    amp = float(rng.uniform(27.0, 41.0))
                else:
                    amp = float(rng.uniform(50.0, 92.0) * spec.amp_gain)
                w = amp * _sample_event_wave(t, t0, morph_params[s], rng, spec.morph_jitter, spec.width_scale)
                Y[b, s] += w
                lead = m_true[:, s] * (1.0 + epoch_drift * np.sin(t0 * 1.1)) + rng.normal(0.0, 0.025, N_LEADS)
                sensor += np.outer(lead, w)

            # Enforce physical target caps cleanly (and strict <=52 uV for weak epochs)
            if etype == "weak":
                pk = np.max(np.abs(Y[b]))
                if pk > 50.5:
                    scale = 50.5 / pk
                    Y[b] *= scale
                    sensor *= scale
            else:
                pk = np.max(np.abs(Y[b]))
                if pk > MAX_TRUE_UV:
                    scale = MAX_TRUE_UV / pk
                    Y[b] *= scale
                    sensor *= scale
                sl = np.max(np.abs(np.diff(Y[b], axis=-1)))
                if sl > MAX_TRUE_SLOPE:
                    scale = MAX_TRUE_SLOPE / sl
                    Y[b] *= scale
                    sensor *= scale
        else:
            sensor = np.zeros((N_LEADS, T_SAMPLES), dtype=np.float64)

        # 2. Spatially correlated colored background
        bg_rms = float(rng.uniform(*spec.bg_rms))
        bg_alpha = float(rng.uniform(*spec.bg_alpha))
        sensor += _colored_background(rng, chol, bg_rms, bg_alpha)

        # 3. Waxing physiological alpha / mu rhythms (8.2 - 12.2 Hz, slow hemisphere-specific waxing)
        for h in range(2):
            if rng.random() > min(1.0, spec.rhythm_rate * 0.65):
                continue
            f_r = rng.uniform(8.2, 12.2)
            u_r = rng.normal(0.0, 0.22, 8)
            u_r[h * 4 + 2 : h * 4 + 4] += np.array([0.55, 1.0])
            u_r /= np.max(np.abs(u_r))
            f_mod = rng.uniform(0.16, 0.42)
            phi_mod = rng.uniform(0.0, 2.0 * np.pi)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            amp_r = rng.uniform(*spec.rhythm_amp)
            env = 0.78 + 0.38 * np.cos(2.0 * np.pi * f_mod * t + phi_mod)
            sensor += np.outer(u_r, amp_r * env * np.sin(2.0 * np.pi * f_r * t + phase))

        # 4. Ocular transients (frontal blinks & lateral saccades)
        n_eog = int(rng.poisson(spec.ocular_rate))
        for _ in range(min(n_eog, 5)):
            asym = rng.uniform(0.90, 1.10)
            u_eog = np.array([1.0, 0.42, 0.18, 0.06, asym, 0.42 * asym, 0.18 * asym, 0.06 * asym]) + rng.normal(0, 0.03, 8)
            u_eog /= np.max(np.abs(u_eog))
            tc = rng.uniform(0.20, 4.80)
            sr = rng.uniform(0.055, 0.115)
            sf = rng.uniform(0.085, 0.165)
            pol = float(rng.choice([-1.0, 1.0])) if rng.random() < 0.25 else 1.0
            amp_e = rng.uniform(*spec.ocular_amp)
            dt = t - tc
            w_eog = np.where(dt < 0.0, np.exp(-0.5 * (dt / sr) ** 2), np.exp(-0.5 * (dt / sf) ** 2))
            sensor += np.outer(u_eog, pol * amp_e * w_eog)

        # 5. Recurring pulse pickup (ECG / BCG)
        if has_pulse:
            t_cur = rng.uniform(0.05, pulse_period)
            pulse_sig = np.zeros(T_SAMPLES, dtype=np.float64)
            while t_cur < 4.95:
                dt = t - t_cur
                a_beat = pulse_amp * rng.uniform(0.88, 1.12)
                w_b = pulse_w * rng.uniform(0.90, 1.10)
                qrs = -np.exp(-0.5 * (dt / w_b) ** 2) + 0.24 * np.exp(-0.5 * ((dt + 2.0 * w_b) / (0.8 * w_b)) ** 2)
                s_wave = 0.32 * np.exp(-0.5 * ((dt - 0.06) / 0.030) ** 2)
                t_wave = pulse_t_ratio * np.exp(-0.5 * ((dt - 0.24) / 0.050) ** 2)
                pulse_sig += pulse_pol * a_beat * (qrs + s_wave + t_wave)
                t_cur += pulse_period * rng.uniform(0.93, 1.07)
            sensor += np.outer(u_pulse + rng.normal(0.0, 0.03, N_LEADS), pulse_sig)

        # 6. High-frequency muscle bursts (EMG)
        n_emg = int(rng.poisson(spec.emg_rate))
        freqs = np.fft.rfftfreq(T_SAMPLES, d=1.0 / FS)
        emg_band = (freqs >= 28.0) & (freqs <= 92.0)
        for _ in range(min(n_emg, 6)):
            ch = int(rng.integers(0, N_LEADS))
            z = rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs))
            z[~emg_band] = 0.0
            burst = np.fft.irfft(z, n=T_SAMPLES)
            burst = burst / (np.std(burst) + 1e-8)
            tc = rng.uniform(0.25, 4.75)
            dur = rng.uniform(0.10, 0.35)
            env = np.exp(-0.5 * ((t - tc) / dur) ** 2)
            rms_e = rng.uniform(*spec.emg_rms)
            sensor[ch] += rms_e * env * burst

        # 7. Single-lead electrode jumps (pop + exponential recovery)
        n_jmp = int(rng.poisson(spec.jump_rate))
        for _ in range(min(n_jmp, 5)):
            ch = int(rng.integers(0, N_LEADS))
            t_j = rng.uniform(0.10, 4.90)
            tau = rng.uniform(0.04, 0.26)
            pol = float(rng.choice([-1.0, 1.0]))
            amp_j = rng.uniform(*spec.jump_amp)
            dt = t - t_j
            step = (dt >= 0.0) * np.exp(-np.maximum(dt, 0.0) / tau)
            sensor[ch] += pol * amp_j * step

        # 8. Partial contact loss: clean suppression of 1-3 lead segments per epoch
        if has_contact_loss:
            n_drops = 3 if spec.contact_loss_prob >= 0.99 else 1
            for _ in range(n_drops):
                ch = int(rng.integers(0, N_LEADS))
                atten = rng.uniform(*spec.contact_loss_atten)
                t_start = int(rng.integers(20, 820))
                dur_s = int(rng.integers(60, 320))
                t_end = min(T_SAMPLES, t_start + dur_s)
                sensor[ch, t_start:t_end] *= atten

        # 9. Clip to ±240 uV before encoder
        X[b] = np.clip(sensor, -CLIP_UV, CLIP_UV)

    return {
        "X_uv": X.astype(np.float32),
        "Y": Y.astype(np.float64),
        "maps": maps.astype(np.float64),
        "prototype": prototype.astype(np.float64),
    }


def compute_metrics(P: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Compute exact CONTRACT.md scoring metrics in float64 without rounding."""
    P64 = np.asarray(P, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    assert P64.shape == Y64.shape and P64.ndim == 3 and P64.shape[1:] == (2, 1000)

    def norm(a: np.ndarray) -> float:
        return float(np.sqrt(np.sum(a * a)))

    lo = np.minimum(0.0, Y64)
    hi = np.maximum(0.0, Y64)
    K = np.clip(P64, lo, hi)

    nY = norm(Y64)
    lost = norm(K - Y64) / nY
    extra = norm(P64 - K) / nY

    dP = P64[..., 1:] - P64[..., :-1]
    dY = Y64[..., 1:] - Y64[..., :-1]
    slope = norm(dP - dY) / norm(dY)

    csP = np.cumsum(np.pad(P64, ((0, 0), (0, 0), (11, 10)), mode="constant"), axis=-1)
    sP = (csP[..., 21:] - csP[..., :-21]) / 21.0
    csY = np.cumsum(np.pad(Y64, ((0, 0), (0, 0), (11, 10)), mode="constant"), axis=-1)
    sY = (csY[..., 21:] - csY[..., :-21]) / 21.0
    slow = norm(sP - sY) / norm(sY)

    max_abs = np.max(np.abs(Y64), axis=(1, 2))
    W = (max_abs > 0.0) & (max_abs <= WEAK_MAX_UV)
    assert np.any(W), "Regime must contain at least one weak epoch"
    weak = norm(P64[W] - Y64[W]) / norm(Y64[W])

    return {
        "lost_deflection": lost,
        "extraneous_voltage": extra,
        "slope": slope,
        "slow_component": slow,
        "weak_activity": weak,
        "weak_loss": norm(K[W] - Y64[W]) / norm(Y64[W]),
        "n_weak_epochs": int(np.sum(W)),
        "n_inactive_epochs": int(np.sum(max_abs == 0.0)),
    }
