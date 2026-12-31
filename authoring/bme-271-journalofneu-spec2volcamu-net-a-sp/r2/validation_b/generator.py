"""Deterministic hidden workload generator strictly following CONTRACT.md."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    description: str
    cap_shift_range: tuple[float, float]
    peak_shift_range: tuple[float, float]
    n_interf_range: tuple[int, int]
    interf_amp: float
    interf_burst_mult: float
    broadband_offset_std: float
    base_noise_std: float
    hetero_ratio: float
    transient_rate: float
    transient_amp: tuple[float, float]
    dropout_epoch_prob: float
    dropout_count_range: tuple[int, int]
    drainage_range: tuple[float, float]
    convergent_drainage: bool
    rebound_range: tuple[float, float]
    load_shift_query: float
    paired_outlier_rate: float
    paired_tissue_offset_std: float
    paired_voxel_noise_std: float
    atlas_sigma_xy: float


PROFILES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="R1_large_reseat_and_spectral_drift",
        description="Extreme per-run cap displacements and large regional spectral peak shifts",
        cap_shift_range=(0.55, 0.98),
        peak_shift_range=(0.65, 1.22),
        n_interf_range=(2, 2),
        interf_amp=2.4,
        interf_burst_mult=2.6,
        broadband_offset_std=0.40,
        base_noise_std=0.137,
        hetero_ratio=2.3,
        transient_rate=0.015,
        transient_amp=(3.5, 6.5),
        dropout_epoch_prob=0.50,
        dropout_count_range=(1, 4),
        drainage_range=(0.22, 0.39),
        convergent_drainage=False,
        rebound_range=(0.08, 0.22),
        load_shift_query=0.0,
        paired_outlier_rate=0.065,
        paired_tissue_offset_std=0.35,
        paired_voxel_noise_std=0.105,
        atlas_sigma_xy=2.15,
    ),
    RegimeSpec(
        name="R2_nonstationary_coherent_interference",
        description="Strong overlapping coherent interference with abrupt within-run variance jumps",
        cap_shift_range=(0.25, 0.72),
        peak_shift_range=(0.35, 0.92),
        n_interf_range=(2, 3),
        interf_amp=3.0,
        interf_burst_mult=3.5,
        broadband_offset_std=0.45,
        base_noise_std=0.109,
        hetero_ratio=2.5,
        transient_rate=0.015,
        transient_amp=(3.5, 7.0),
        dropout_epoch_prob=0.50,
        dropout_count_range=(1, 4),
        drainage_range=(0.22, 0.39),
        convergent_drainage=False,
        rebound_range=(0.08, 0.22),
        load_shift_query=0.0,
        paired_outlier_rate=0.065,
        paired_tissue_offset_std=0.35,
        paired_voxel_noise_std=0.105,
        atlas_sigma_xy=2.15,
    ),
    RegimeSpec(
        name="R3_dropouts_transients_heteroscedastic",
        description="Heavy full-epoch electrode losses (up to 6), high-energy transients, unequal noise",
        cap_shift_range=(0.25, 0.70),
        peak_shift_range=(0.30, 0.85),
        n_interf_range=(2, 2),
        interf_amp=2.6,
        interf_burst_mult=2.8,
        broadband_offset_std=0.65,
        base_noise_std=0.112,
        hetero_ratio=4.6,
        transient_rate=0.036,
        transient_amp=(4.5, 9.5),
        dropout_epoch_prob=0.78,
        dropout_count_range=(3, 6),
        drainage_range=(0.22, 0.39),
        convergent_drainage=False,
        rebound_range=(0.08, 0.22),
        load_shift_query=0.0,
        paired_outlier_rate=0.070,
        paired_tissue_offset_std=0.40,
        paired_voxel_noise_std=0.110,
        atlas_sigma_xy=2.15,
    ),
    RegimeSpec(
        name="R4_vascular_gain_saturation_shift",
        description="High-contrast early network load dynamics and paired-to-query load shift",
        cap_shift_range=(0.25, 0.72),
        peak_shift_range=(0.30, 0.88),
        n_interf_range=(2, 2),
        interf_amp=2.5,
        interf_burst_mult=2.8,
        broadband_offset_std=0.40,
        base_noise_std=0.138,
        hetero_ratio=2.4,
        transient_rate=0.016,
        transient_amp=(3.5, 6.5),
        dropout_epoch_prob=0.52,
        dropout_count_range=(1, 4),
        drainage_range=(0.24, 0.40),
        convergent_drainage=False,
        rebound_range=(0.08, 0.22),
        load_shift_query=0.22,
        paired_outlier_rate=0.070,
        paired_tissue_offset_std=0.40,
        paired_voxel_noise_std=0.105,
        atlas_sigma_xy=2.15,
    ),
    RegimeSpec(
        name="R5_convergent_drainage_and_corrupted_calib",
        description="High convergent vascular drainage, wide HRF rebounds, heavily corrupted paired volumes",
        cap_shift_range=(0.25, 0.70),
        peak_shift_range=(0.30, 0.85),
        n_interf_range=(2, 2),
        interf_amp=2.4,
        interf_burst_mult=2.6,
        broadband_offset_std=0.40,
        base_noise_std=0.138,
        hetero_ratio=2.3,
        transient_rate=0.015,
        transient_amp=(3.5, 6.5),
        dropout_epoch_prob=0.50,
        dropout_count_range=(1, 4),
        drainage_range=(0.30, 0.41),
        convergent_drainage=True,
        rebound_range=(0.14, 0.24),
        load_shift_query=0.05,
        paired_outlier_rate=0.115,
        paired_tissue_offset_std=0.55,
        paired_voxel_noise_std=0.115,
        atlas_sigma_xy=2.25,
    ),
    RegimeSpec(
        name="R6_coupled_multi_stress_adversarial",
        description="Simultaneous cap/spectral drift, nonstationary interference, dropouts, gain saturation, convergent drainage",
        cap_shift_range=(0.45, 0.95),
        peak_shift_range=(0.55, 1.15),
        n_interf_range=(2, 3),
        interf_amp=2.68,
        interf_burst_mult=3.05,
        broadband_offset_std=0.50,
        base_noise_std=0.108,
        hetero_ratio=3.4,
        transient_rate=0.022,
        transient_amp=(4.0, 8.5),
        dropout_epoch_prob=0.65,
        dropout_count_range=(2, 6),
        drainage_range=(0.27, 0.41),
        convergent_drainage=True,
        rebound_range=(0.10, 0.24),
        load_shift_query=0.15,
        paired_outlier_rate=0.090,
        paired_tissue_offset_std=0.45,
        paired_voxel_noise_std=0.096,
        atlas_sigma_xy=2.25,
    ),
)

@dataclass(frozen=True)
class StressGroup:
    name: str
    sensors: tuple[int, int, int]
    vascular: tuple[int, int, int]


# Cross two acquisition families with two vascular challenges. Each
# group uses three sensor profiles with a 2:1 split between two vascular profiles.
REGIMES = (
    StressGroup("remount_variable_load", (0, 1, 3), (0, 3, 3)),
    StressGroup("contact_variable_load", (2, 4, 5), (0, 3, 3)),
    StressGroup("remount_convergent", (0, 1, 3), (4, 4, 5)),
    StressGroup("contact_convergent", (2, 4, 5), (4, 4, 5)),
)


def profile(group, index):
    from dataclasses import replace
    sensor = PROFILES[group.sensors[index % 3]]
    vascular = PROFILES[group.vascular[(index // 3) % 3]]
    fields = ("drainage_range", "convergent_drainage", "rebound_range", "load_shift_query",
              "paired_outlier_rate", "paired_tissue_offset_std", "paired_voxel_noise_std", "atlas_sigma_xy")
    return replace(sensor, name=group.name, **{key: getattr(vascular,key) for key in fields})


HISTORY_VALUES = (3, 4, 5, 6, 7, 8)
K_BANDS = ((0.25, 0.34), (0.34, 0.43), (0.43, 0.52))


def _ring_shifted_lead(lead: np.ndarray, d: float) -> np.ndarray:
    """Contract exact ring interpolation for cap displacement d in [-1, 1]."""
    ad = abs(d)
    if ad == 0.0:
        return lead.copy()
    step = 1 if d > 0.0 else -1
    idx = (np.arange(16) - step) % 16
    return (1.0 - ad) * lead + ad * lead[idx]


def _make_lead_and_spectra(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e_idx = np.arange(16, dtype=np.float64)
    lead = np.zeros((16, 6), dtype=np.float64)
    base_offset = rng.uniform(0.0, 16.0)
    for r in range(6):
        center = (base_offset + r * (16.0 / 6.0) + rng.uniform(-0.28, 0.28)) % 16.0
        diff = np.abs(e_idx - center)
        dist = np.minimum(diff, 16.0 - diff)
        width = rng.uniform(1.45, 1.95)
        gain = rng.uniform(0.88, 1.12)
        prof = np.exp(-0.5 * (dist / width) ** 2) + 0.06 * np.exp(-0.5 * (dist / (2.3 * width)) ** 2)
        lead[:, r] = gain * (prof / np.max(prof))

    # Nominal unit-peak Gaussian spectra in bin coordinates f = 0..11
    f = np.arange(12, dtype=np.float64)
    base_mus = np.linspace(2.1, 9.6, 6) + rng.uniform(-0.28, 0.28, size=6)
    mus = rng.permutation(base_mus)
    sigmas = rng.uniform(1.20, 1.65, size=6)
    spectra = np.exp(-0.5 * ((f[None, :] - mus[:, None]) / sigmas[:, None]) ** 2)
    return lead, spectra, mus, sigmas


def _make_atlas_and_mask(rng: np.random.Generator, sigma_xy: float) -> tuple[np.ndarray, np.ndarray]:
    zz, yy, xx = np.meshgrid(
        np.arange(6, dtype=np.float64),
        np.arange(16, dtype=np.float64),
        np.arange(16, dtype=np.float64),
        indexing="ij",
    )
    cx0 = 7.5 + rng.uniform(-0.4, 0.4)
    cy0 = 7.5 + rng.uniform(-0.4, 0.4)
    cz0 = 2.5 + rng.uniform(-0.15, 0.15)
    rx = rng.uniform(6.4, 7.1)
    ry = rng.uniform(6.4, 7.1)
    rz = rng.uniform(2.7, 3.0)
    mask = (((xx - cx0) / rx) ** 2 + ((yy - cy0) / ry) ** 2 + ((zz - cz0) / rz) ** 2) <= 1.0

    atlas = np.zeros((6, 6, 16, 16), dtype=np.float64)
    ang0 = rng.uniform(0.0, 2.0 * np.pi)
    for r in range(6):
        ang = ang0 + 2.0 * np.pi * r / 6.0 + rng.uniform(-0.12, 0.12)
        rad = rng.uniform(3.9, 4.5)
        cy = cy0 + rad * np.sin(ang)
        cx = cx0 + rad * np.cos(ang)
        cz = cz0 + rng.uniform(-1.05, 1.05)
        sxy = sigma_xy * rng.uniform(0.90, 1.10)
        sz = rng.uniform(1.25, 1.75)
        atlas[r] = np.exp(
            -0.5 * (((xx - cx) / sxy) ** 2 + ((yy - cy) / sxy) ** 2 + ((zz - cz) / sz) ** 2)
        )
    return atlas, mask


def _smooth_time(x: np.ndarray) -> np.ndarray:
    """Gentle 3-tap temporal smoothing along last axis."""
    xp = np.pad(x, ((0, 0), (1, 1)), mode="edge")
    return 0.25 * xp[:, :-2] + 0.50 * xp[:, 1:-1] + 0.25 * xp[:, 2:]


def _make_clean_activity(
    rng: np.random.Generator,
    n_epochs: int,
    load_shift_query: float,
) -> np.ndarray:
    """Generate clean regional modulations A in [-2, 2] with quiet, low/mid/high load, and localized events."""
    t_grid = np.arange(10, dtype=np.float64)
    n_per_run = n_epochs // 3
    A = np.zeros((n_epochs, 6, 10), dtype=np.float64)

    for run_idx in range(3):
        start = run_idx * n_per_run
        is_query_run = run_idx >= 1
        # Balanced trial types per run
        n_quiet = max(2, int(round(0.22 * n_per_run)))
        n_active = n_per_run - n_quiet
        if is_query_run and load_shift_query > 0.0:
            # Shift query runs toward more high-load + low-load contrast
            n_high = max(1, int(round((0.32 + load_shift_query) * n_active)))
            n_low = max(1, int(round(0.34 * n_active)))
            n_mid = max(0, n_active - n_high - n_low)
        else:
            n_low = max(1, int(round(0.34 * n_active)))
            n_mid = max(1, int(round(0.34 * n_active)))
            n_high = max(0, n_active - n_low - n_mid)

        trial_types = (
            ["quiet"] * n_quiet
            + ["low"] * n_low
            + ["mid"] * n_mid
            + ["high"] * n_high
        )
        rng.shuffle(trial_types)

        for local_i, ttype in enumerate(trial_types):
            n = start + local_i
            if ttype == "quiet":
                # Very small smooth background so |B| stays well below 0.04
                bg = _smooth_time(rng.normal(0.0, 0.008, size=(6, 10)))
                A[n] = np.clip(bg, -0.02, 0.02)
                continue

            # Early background activity varying in temporal extent so H in {3..8} is sharply identifiable
            bg = np.zeros((6, 10), dtype=np.float64)
            if ttype == "low":
                bg_amp = rng.uniform(0.01, 0.09)
                early_end = int(rng.integers(3, 9))
            elif ttype == "mid":
                bg_amp = rng.uniform(0.24, 0.56)
                early_end = int(rng.choice([3, 4, 5, 6, 7, 8]))
            else:  # high
                bg_amp = rng.uniform(0.72, 1.15)
                early_end = int(rng.choice([3, 4, 5, 6, 7, 8]))

            # Envelope focused on early part [0, early_end) or sub-interval to distinguish H
            mode_early = int(rng.integers(0, 3))
            env = np.zeros(10, dtype=np.float64)
            if mode_early == 0:
                env[:early_end] = 1.0
                if early_end < 10:
                    env[early_end:] = np.exp(-0.9 * np.arange(1, 10 - early_end + 1))
            elif mode_early == 1:
                c_early = max(0.5, early_end - 1.6)
                env = np.exp(-0.5 * ((t_grid - c_early) / rng.uniform(1.1, 2.0)) ** 2)
            else:
                c_early = rng.uniform(0.5, 2.0) if rng.random() < 0.5 else rng.uniform(3.0, 5.8)
                env = np.exp(-0.5 * ((t_grid - c_early) / rng.uniform(1.0, 1.7)) ** 2)

            raw_bg = _smooth_time(rng.normal(0.0, 1.0, size=(6, 10)))
            raw_bg_rms = np.sqrt(np.mean((raw_bg * env[None, :]) ** 2)) + 1e-8
            bg = raw_bg * env[None, :] * (bg_amp / raw_bg_rms)

            # Localized positive and negative regional events
            if ttype == "low":
                # Late localized events (t=6.5..9.5) keep early load low so gain stays near 1.0
                n_events = int(rng.choice([1, 2], p=[0.45, 0.55]))
                ev_regions = rng.choice(6, size=n_events, replace=False)
                for r in ev_regions:
                    t0 = rng.uniform(6.8, 9.4)
                    w = rng.uniform(1.25, 2.00)
                    sign = 1.0 if rng.random() < 0.52 else -1.0
                    amp = sign * rng.uniform(1.35, 2.00)
                    bg[r] += amp * np.exp(-0.5 * ((t_grid - t0) / w) ** 2)
            else:
                n_events = int(rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
                ev_regions = rng.choice(6, size=n_events, replace=False)
                for r in ev_regions:
                    t0 = rng.uniform(5.2, 9.2) if rng.random() < 0.86 else rng.uniform(1.2, 4.8)
                    w = rng.uniform(1.40, 2.50)
                    sign = 1.0 if rng.random() < 0.52 else -1.0
                    amp = sign * rng.uniform(1.10, 1.95)
                    bg[r] += amp * np.exp(-0.5 * ((t_grid - t0) / w) ** 2)

            A[n] = np.clip(bg, -2.0, 2.0)

    return A.astype(np.float32)


def _sample_interference_atoms(
    rng: np.random.Generator,
    L: np.ndarray,
    S: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate coherent interference scalp patterns u[c,e] and spectral profiles v[c,f].

    Patterns intentionally overlap neural fields and bands while keeping a substantial
    component orthogonal to the 6D neural subspace so separation is well-posed.
    """
    # Neural atom matrix M_neu: (192, 6)
    M_neu = np.stack([np.outer(L[:, r], S[r]).ravel() for r in range(6)], axis=1)
    Q_neu, _ = np.linalg.qr(M_neu)

    e_grid = np.arange(16, dtype=np.float64)
    f_grid = np.arange(12, dtype=np.float64)

    us = []
    vs = []
    prev_atoms: list[np.ndarray] = []

    for _ in range(n_comp):
        for _attempt in range(50):
            # Scalp pattern overlapping 1-2 neural leadfields plus smooth/localized pattern
            r1, r2 = rng.choice(6, size=2, replace=False)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            freq_sp = rng.choice([1.0, 2.0, 3.0])
            spatial_extra = np.cos(2.0 * np.pi * freq_sp * e_grid / 16.0 + phase)
            if rng.random() < 0.5:
                spatial_extra += rng.normal(0.0, 0.35, size=16)
            u = rng.uniform(0.4, 0.9) * L[:, r1] + rng.uniform(-0.5, 0.5) * L[:, r2] + rng.uniform(0.5, 1.0) * spatial_extra
            u = u / (np.linalg.norm(u) + 1e-12)

            # Spectral profile overlapping neural bands
            c1 = rng.uniform(1.0, 10.5)
            w1 = rng.uniform(1.2, 2.8)
            v = np.exp(-0.5 * ((f_grid - c1) / w1) ** 2)
            if rng.random() < 0.45:
                c2 = rng.uniform(1.0, 10.5)
                v += rng.uniform(0.3, 0.7) * np.exp(-0.5 * ((f_grid - c2) / rng.uniform(1.0, 2.2)) ** 2)
            v = v / (np.linalg.norm(v) + 1e-12)

            atom = np.outer(u, v).ravel()
            proj_neu = np.linalg.norm(Q_neu.T @ atom)
            orth_neu = np.sqrt(max(0.0, 1.0 - proj_neu ** 2))
            if not (0.20 <= proj_neu <= 0.78 and orth_neu >= 0.60):
                continue
            if prev_atoms:
                max_prev = max(abs(float(np.dot(atom, pa))) for pa in prev_atoms)
                if max_prev > 0.55:
                    continue
            us.append(u)
            vs.append(v)
            prev_atoms.append(atom)
            break
        else:
            # Deterministic fallback if random attempts exhaust
            u = np.cos(2.0 * np.pi * (len(us) + 1) * e_grid / 16.0)
            u /= np.linalg.norm(u)
            v = np.sin(np.pi * (f_grid + 1.0) / 13.0)
            v /= np.linalg.norm(v)
            us.append(u)
            vs.append(v)
            prev_atoms.append(np.outer(u, v).ravel())

    return np.asarray(us, dtype=np.float64), np.asarray(vs, dtype=np.float64)


def _sample_hrf_and_drainage(
    rng: np.random.Generator,
    spec: RegimeSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau = 25.0 - 2.0 * np.arange(10, dtype=np.float64)
    W = np.zeros((6, 10), dtype=np.float64)
    for r in range(6):
        c_pos = rng.uniform(6.5, 13.5)
        w_pos = rng.uniform(1.5, 3.5)
        g_pos = np.exp(-0.5 * ((tau - c_pos) / w_pos) ** 2)
        p_pos = g_pos / np.sum(g_pos)

        c_reb = rng.uniform(14.5, 24.5)
        w_reb = rng.uniform(2.5, 4.5)
        h_reb = rng.uniform(spec.rebound_range[0], spec.rebound_range[1])
        g_reb = (h_reb * float(np.max(p_pos))) * np.exp(-0.5 * ((tau - c_reb) / w_reb) ** 2)

        reg_gain = rng.uniform(0.78, 1.22)
        W[r] = reg_gain * (p_pos - g_reb)

    p = rng.uniform(spec.drainage_range[0], spec.drainage_range[1], size=6)
    if spec.convergent_drainage:
        # Force at least two hub destinations receiving from both adjacent neighbors
        hub = int(rng.integers(0, 6))
        j = np.array([(r + int(rng.choice([-1, 1]))) % 6 for r in range(6)], dtype=np.int64)
        j[(hub - 1) % 6] = hub
        j[(hub + 1) % 6] = hub
        hub2 = (hub + 3) % 6
        j[(hub2 - 1) % 6] = hub2
        j[(hub2 + 1) % 6] = hub2
    else:
        j = np.array([(r + int(rng.choice([-1, 1]))) % 6 for r in range(6)], dtype=np.int64)
    return W, p, j


def vigilance(rng, activity):
    # Alternating bouts with variable lengths and no observed boundaries.
    # The shared network can be rotated or reversed between subjects.
    n = len(activity)
    axis = np.roll(np.array([1.,1.,1.,-1.,-1.,-1.]), rng.integers(6))
    axis *= rng.uniform(.78, 1.22, 6)
    state = np.empty(n)
    for run in np.split(state, 3):
        low = max(2, len(run)//8)
        high = max(low, len(run)//4)
        for _ in range(100):
            value = rng.choice([-1, 1])
            start = 0
            while start < len(run):
                stop = start + rng.integers(low, high + 1)
                run[start:stop] = value
                start, value = stop, -value
            if abs(run.mean()) <= .21:
                break
        else:
            raise RuntimeError("Could not balance vigilance bouts")
    magnitude = rng.uniform(.126,.167)
    strength = magnitude*state + rng.normal(0, .079, n)
    env = np.array([1.,1.,.93,.72,.38,.11,0.,0.,0.,0.])
    marker = strength[:,None,None]*axis[None,:,None]*env
    A = np.clip(activity + marker, -2., 2.).astype(np.float32)
    vascular = rng.uniform(.44,.54)*state
    return A, vascular


def recorder(rng, n):
    # Unlogged changes in the spectral contrast scale, independent of physiology.
    low = rng.uniform(.43,.63)
    for _ in range(100):
        changes = rng.random(n) < rng.uniform(.16,.41)
        mode = (rng.integers(2) + changes.cumsum()) % 2
        if .30 <= mode.mean() <= .70:
            break
    else:
        raise RuntimeError("Could not balance recorder settings")
    return np.where(mode,low,1.) * rng.uniform(.956,1.044,n)


def generate_subject(
    seed: int,
    spec: RegimeSpec | StressGroup,
    H: int,
    k: float,
    features_fn,
    maps_fn,
    volumes_fn,
    n_epochs: int = 144,
    m_paired: int = 48,
) -> dict:
    """Generate one complete subject (inputs + clean float64 ground truth)."""
    if isinstance(spec, StressGroup):
        spec = profile(spec, 0)
    rng = np.random.default_rng(seed)
    n_per_run = n_epochs // 3
    f_grid = np.arange(12, dtype=np.float64)

    lead, spectra, mus, sigmas = _make_lead_and_spectra(rng)
    atlas, mask = _make_atlas_and_mask(rng, spec.atlas_sigma_xy)

    A_f32 = _make_clean_activity(rng, n_epochs, spec.load_shift_query)
    A_f32, vascular = vigilance(rng, A_f32)
    spectra_f32 = spectra.astype(np.float32)
    lead_f32 = lead.astype(np.float32)
    atlas_f32 = atlas.astype(np.float32)

    # Synthesize contaminated scalp power across 3 runs
    power = np.zeros((n_epochs, 16, 12, 10), dtype=np.float64)
    for run_idx in range(3):
        s_idx = run_idx * n_per_run
        e_idx = s_idx + n_per_run

        d_mag = rng.uniform(spec.cap_shift_range[0], spec.cap_shift_range[1])
        d_sign = 1.0 if ((run_idx + int(rng.integers(0, 2))) % 2 == 0) else -1.0
        d = float(np.clip(d_sign * d_mag, -1.0, 1.0))
        L_run = _ring_shifted_lead(lead, d)

        delta_mag = rng.uniform(spec.peak_shift_range[0], spec.peak_shift_range[1], size=6)
        delta_sign = rng.choice([-1.0, 1.0], size=6)
        delta = np.clip(delta_sign * delta_mag, -1.25, 1.25)
        S_run = np.exp(-0.5 * ((f_grid[None, :] - (mus[:, None] + delta[:, None])) / sigmas[:, None]) ** 2)

        # Neural contribution: sum_r A[n,r,t] L[e,r] S[r,f]
        A_run = A_f32[s_idx:e_idx].astype(np.float64)
        P_run = np.einsum("nrt,er,rf->neft", A_run, L_run, S_run, optimize=True)

        # Coherent nonstationary interference per run
        n_comp = int(rng.integers(spec.n_interf_range[0], spec.n_interf_range[1] + 1))
        u_int, v_int = _sample_interference_atoms(rng, L_run, S_run, n_comp)
        for c in range(n_comp):
            # Abrupt within-run variance transitions across 3 blocks
            z = rng.normal(0.0, 1.0, size=(n_per_run, 10))
            b1 = n_per_run // 3
            b2 = (2 * n_per_run) // 3
            block_mults = rng.permutation([0.35, 1.0, spec.interf_burst_mult])
            scale_vec = np.empty(n_per_run, dtype=np.float64)
            scale_vec[:b1] = block_mults[0]
            scale_vec[b1:b2] = block_mults[1]
            scale_vec[b2:] = block_mults[2]
            z *= (spec.interf_amp * scale_vec[:, None])
            # Add occasional extra signed burst spikes in envelope
            burst_mask = rng.random((n_per_run, 10)) < 0.06
            z[burst_mask] *= rng.uniform(1.6, 2.5, size=int(burst_mask.sum()))
            P_run += z[:, None, None, :] * u_int[c][None, :, None, None] * v_int[c][None, None, :, None]

        # Additive sensor-specific broadband offsets (per run, constant across f and t)
        bb_off = rng.normal(0.0, spec.broadband_offset_std, size=16)
        P_run += bb_off[None, :, None, None]

        # Heteroscedastic Gaussian noise
        log_r = np.log(spec.hetero_ratio) * 0.5
        ch_scale = np.exp(rng.uniform(-log_r, log_r, size=16))
        ch_scale /= np.exp(np.mean(np.log(ch_scale)))
        f_scale = np.exp(rng.uniform(-0.5 * log_r, 0.5 * log_r, size=12))
        f_scale /= np.exp(np.mean(np.log(f_scale)))
        noise_sigma = spec.base_noise_std * ch_scale[None, :, None, None] * f_scale[None, None, :, None]
        P_run += rng.normal(0.0, 1.0, size=P_run.shape) * noise_sigma

        # Unmarked high-energy transients
        n_trans = int(round(spec.transient_rate * n_per_run * 16 * 10))
        for _ in range(n_trans):
            tn = int(rng.integers(0, n_per_run))
            tt = int(rng.integers(0, 10))
            te = int(rng.integers(0, 16))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(spec.transient_amp[0], spec.transient_amp[1]))
            # Localized or broadband transient across frequency
            if rng.random() < 0.5:
                f_prof = np.ones(12, dtype=np.float64)
            else:
                fc = rng.uniform(0.0, 11.0)
                f_prof = np.exp(-0.5 * ((f_grid - fc) / rng.uniform(0.8, 2.5)) ** 2)
            P_run[tn, te, :, tt] += amp * f_prof

        # Full-epoch electrode losses (strictly <= 6 per epoch)
        for tn in range(n_per_run):
            if rng.random() < spec.dropout_epoch_prob:
                k_drop = int(rng.integers(spec.dropout_count_range[0], spec.dropout_count_range[1] + 1))
                k_drop = min(6, max(1, k_drop))
                drop_e = rng.choice(16, size=k_drop, replace=False)
                P_run[tn, drop_e, :, :] = np.nan

        power[s_idx:e_idx] = P_run * recorder(rng,n_per_run)[:,None,None,None]

    power_f32 = power.astype(np.float32)

    # Exact float64 vascular forward model
    R_f32 = features_fn(A_f32, spectra_f32)
    R = np.asarray(R_f32, dtype=np.float64)
    load = np.sqrt(np.mean(R[:, :, :H] ** 2, axis=(1, 2)))
    gain = 0.28 + 0.72 / (1.0 + np.exp((load - k) / 0.035))

    W, p_drain, j_drain = _sample_hrf_and_drainage(rng, spec)
    D = ((1. + vascular)*gain)[:, None] * np.einsum("nrt,rt->nr", R, W)

    C = (1.0 - p_drain[None, :]) * D
    for i in range(6):
        C[:, j_drain[i]] += p_drain[i] * D[:, i]

    np.testing.assert_allclose(C.sum(1), D.sum(1), atol=1e-12, rtol=1e-12)
    max_c = float(np.max(np.abs(C)))
    scale = min(1.0, 3.8 / max_c) if max_c > 0.0 else 1.0
    B = C * scale

    basis_f32 = maps_fn(atlas_f32, mask)
    basis_f64 = np.asarray(basis_f32, dtype=np.float64)
    V_all = volumes_fn(B, basis_f64)

    # Noisy calibration images (first M epochs)
    paired = V_all[:m_paired].copy()
    # Occasional large signed corruptions in individual regional maps
    n_corrupt = max(1, int(round(spec.paired_outlier_rate * m_paired * 6)))
    corrupt_indices = rng.choice(m_paired * 6, size=n_corrupt, replace=False)
    for flat_idx in corrupt_indices:
        cm = int(flat_idx // 6)
        cr = int(flat_idx % 6)
        delta_b = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.15, 2.45))
        paired[cm] += delta_b * basis_f64[cr]

    # Per-epoch common tissue offsets
    tissue_offs = rng.normal(0.0, spec.paired_tissue_offset_std, size=m_paired)
    paired += tissue_offs[:, None, None, None] * mask[None, :, :, :]

    # Spatial voxel noise inside tissue
    paired += rng.normal(0.0, spec.paired_voxel_noise_std, size=paired.shape) * mask[None, :, :, :]
    paired[:, ~mask] = 0.0
    paired_f32 = paired.astype(np.float32)

    return {
        "inputs": {
            "power": power_f32,
            "lead": lead_f32,
            "spectra": spectra_f32,
            "atlas": atlas_f32,
            "mask": mask,
            "paired": paired_f32,
        },
        "truth": {
            "A_q": A_f32[m_paired:].astype(np.float64),
            "B_q": B[m_paired:],
            "V_q": V_all[m_paired:],
            "basis_f32": basis_f32,
            "basis_f64": basis_f64,
        },
        "meta": {
            "H": H,
            "k": k,
            "regime": spec.name,
            "seed": seed,
        },
    }


def build_regime_schedule(regime_idx: int, base_seed: int = 3654773800) -> list[tuple[int, int, float]]:
    """Cover all histories and bands, then add three histories per band."""
    rng = np.random.default_rng(base_seed + 1009 * (regime_idx + 1))
    combos: list[tuple[int, tuple[float, float]]] = []
    for H in HISTORY_VALUES:
        for band in K_BANDS:
            combos.append((H, band))
    for b, band in enumerate(K_BANDS):
        for h in HISTORY_VALUES[(regime_idx+b)%2::2]:
            combos.append((h,band))
    order = rng.permutation(len(combos))
    schedule = []
    for idx_in_regime, c_idx in enumerate(order):
        H, (k_lo, k_hi) = combos[int(c_idx)]
        k = float(rng.uniform(k_lo, k_hi))
        subj_seed = int(base_seed + 100000 * (regime_idx + 1) + 997 * (idx_in_regime + 1))
        schedule.append((subj_seed, H, k))
    return schedule
