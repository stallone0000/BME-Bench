"""Independent synthetic spatial proteomics workload generator (12 regimes x 3 assays).

Strictly derived from CONTRACT.md specifications:
- Paired primary (slide 0) and local recurrence (slide 1) sections
- 216 laser-collected regions (36 per slide-niche combination, niches 0/1/2)
- 720 initial noncontaminant proteins (+ contaminant and missing-gene rows for reader QC)
- Linear-scale 3-population cell mixture (tumor, immune, stroma summing to 100)
- Coordinated spatial expression programs, focal local markers, common & niche-specific
  recurrence shifts, and individual site variation
- Run-dependent technical response A (sample recovery, smooth RT curve, categorical W0..W9
  isolation windows) with run-order drift, abrupt step changes, and systematic slide shifts
- Quantitative noise, strictly positive co-eluting ion interference, MNAR censoring,
  MAR stochastic losses, and contiguous RT elution gaps
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


REGIMES: tuple[dict, ...] = (
    {
        "name": "baseline_balanced",
        "order_mode": "randomized",
        "site_sigma": 0.068,
        "noise_sigma": 0.148,
        "mnar_mid": 16.4,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 18,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.065,
        "interf_burst": 0.0,
        "rt_amp": 0.50,
        "win_amp": 0.40,
        "rec_amp": 0.50,
        "step_amp": 0.35,
        "slide_tech_amp": 0.40,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": True,
    },
    {
        "name": "slide_confounded_batch",
        "order_mode": "slide_blocked",
        "site_sigma": 0.070,
        "noise_sigma": 0.150,
        "mnar_mid": 16.5,
        "mnar_slope": 2.3,
        "mar_rate": 0.025,
        "gap_runs": 20,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.070,
        "interf_burst": 0.0,
        "rt_amp": 0.60,
        "win_amp": 0.50,
        "rec_amp": 0.55,
        "step_amp": 0.45,
        "slide_tech_amp": 0.85,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.06,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "abrupt_step_regimes",
        "order_mode": "niche_blocked",
        "site_sigma": 0.069,
        "noise_sigma": 0.150,
        "mnar_mid": 16.4,
        "mnar_slope": 2.2,
        "mar_rate": 0.030,
        "gap_runs": 22,
        "gap_width": (0.04, 0.09),
        "interf_rate": 0.070,
        "interf_burst": 0.0,
        "rt_amp": 0.60,
        "win_amp": 0.50,
        "rec_amp": 0.50,
        "step_amp": 0.90,
        "slide_tech_amp": 0.50,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "raster_spatial_drift",
        "order_mode": "raster_spatial",
        "site_sigma": 0.069,
        "noise_sigma": 0.152,
        "mnar_mid": 16.4,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 20,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.070,
        "interf_burst": 0.0,
        "rt_amp": 0.65,
        "win_amp": 0.45,
        "rec_amp": 0.70,
        "step_amp": 0.40,
        "slide_tech_amp": 0.45,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.05,
        "grid_ties": True,
    },
    {
        "name": "severe_elution_gaps",
        "order_mode": "randomized",
        "site_sigma": 0.069,
        "noise_sigma": 0.148,
        "mnar_mid": 16.4,
        "mnar_slope": 2.1,
        "mar_rate": 0.025,
        "gap_runs": 84,
        "gap_width": (0.07, 0.14),
        "interf_rate": 0.065,
        "interf_burst": 0.0,
        "rt_amp": 0.75,
        "win_amp": 0.40,
        "rec_amp": 0.50,
        "step_amp": 0.40,
        "slide_tech_amp": 0.45,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "heavy_mnar_censoring",
        "order_mode": "randomized",
        "site_sigma": 0.067,
        "noise_sigma": 0.148,
        "mnar_mid": 17.5,
        "mnar_slope": 2.9,
        "mar_rate": 0.020,
        "gap_runs": 18,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.065,
        "interf_burst": 0.0,
        "rt_amp": 0.50,
        "win_amp": 0.40,
        "rec_amp": 0.55,
        "step_amp": 0.40,
        "slide_tech_amp": 0.50,
        "marker_scale": 1.05,
        "slide_comp_shift": 0.04,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "heavy_ion_interference",
        "order_mode": "randomized",
        "site_sigma": 0.068,
        "noise_sigma": 0.148,
        "mnar_mid": 16.4,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 18,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.130,
        "interf_burst": 0.05,
        "rt_amp": 0.55,
        "win_amp": 0.45,
        "rec_amp": 0.50,
        "step_amp": 0.40,
        "slide_tech_amp": 0.45,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "strong_window_distortion",
        "order_mode": "skewed_drift",
        "site_sigma": 0.069,
        "noise_sigma": 0.150,
        "mnar_mid": 16.5,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 20,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.070,
        "interf_burst": 0.02,
        "rt_amp": 0.50,
        "win_amp": 0.90,
        "rec_amp": 0.50,
        "step_amp": 0.55,
        "slide_tech_amp": 0.60,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "nonlinear_cell_mixture",
        "order_mode": "randomized",
        "site_sigma": 0.068,
        "noise_sigma": 0.150,
        "mnar_mid": 16.5,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 18,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.065,
        "interf_burst": 0.0,
        "rt_amp": 0.50,
        "win_amp": 0.40,
        "rec_amp": 0.50,
        "step_amp": 0.40,
        "slide_tech_amp": 0.45,
        "marker_scale": 1.45,
        "slide_comp_shift": 0.12,
        "asymmetric_shift": False,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "asymmetric_recurrence_programs",
        "order_mode": "slide_blocked",
        "site_sigma": 0.069,
        "noise_sigma": 0.150,
        "mnar_mid": 16.6,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 20,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.070,
        "interf_burst": 0.0,
        "rt_amp": 0.55,
        "win_amp": 0.45,
        "rec_amp": 0.55,
        "step_amp": 0.45,
        "slide_tech_amp": 0.60,
        "marker_scale": 1.05,
        "slide_comp_shift": 0.05,
        "asymmetric_shift": True,
        "focal_strength": 1.0,
        "grid_ties": False,
    },
    {
        "name": "focal_local_hotspots",
        "order_mode": "raster_spatial",
        "site_sigma": 0.067,
        "noise_sigma": 0.148,
        "mnar_mid": 16.4,
        "mnar_slope": 2.2,
        "mar_rate": 0.025,
        "gap_runs": 20,
        "gap_width": (0.04, 0.08),
        "interf_rate": 0.070,
        "interf_burst": 0.0,
        "rt_amp": 0.55,
        "win_amp": 0.40,
        "rec_amp": 0.50,
        "step_amp": 0.40,
        "slide_tech_amp": 0.45,
        "marker_scale": 1.0,
        "slide_comp_shift": 0.0,
        "asymmetric_shift": False,
        "focal_strength": 1.55,
        "grid_ties": True,
    },
    {
        "name": "compound_adversarial",
        "order_mode": "skewed_drift",
        "site_sigma": 0.068,
        "noise_sigma": 0.150,
        "mnar_mid": 16.7,
        "mnar_slope": 2.3,
        "mar_rate": 0.028,
        "gap_runs": 48,
        "gap_width": (0.05, 0.10),
        "interf_rate": 0.100,
        "interf_burst": 0.03,
        "rt_amp": 0.65,
        "win_amp": 0.65,
        "rec_amp": 0.55,
        "step_amp": 0.55,
        "slide_tech_amp": 0.55,
        "marker_scale": 1.20,
        "slide_comp_shift": 0.06,
        "asymmetric_shift": True,
        "focal_strength": 1.20,
        "grid_ties": False,
    },
)


@dataclass
class AssayTruth:
    regime_idx: int
    regime_name: str
    rep_idx: int
    seed: int
    slide: np.ndarray          # (216,) int64
    niche: np.ndarray          # (216,) int64
    x: np.ndarray              # (216,) float64
    y: np.ndarray              # (216,) float64
    tumor: np.ndarray          # (216,) int64
    immune: np.ndarray         # (216,) int64
    stroma: np.ndarray         # (216,) int64
    retained_mask: np.ndarray  # (720,) bool
    X_true: np.ndarray         # (216, p) float64
    A_true: np.ndarray         # (216, p) float64
    missing_mask: np.ndarray   # (216, p) bool
    interf_mask: np.ndarray    # (216, p) bool
    clean_mask: np.ndarray     # (216, p) bool
    n_retained: int


def _legendre_basis(rt: np.ndarray) -> np.ndarray:
    """Degree 1..4 Legendre polynomials on u = 2*rt - 1 in [-1, 1], column-normalized."""
    u = 2.0 * rt - 1.0
    p1 = u
    p2 = 0.5 * (3.0 * u**2 - 1.0)
    p3 = 0.5 * (5.0 * u**3 - 3.0 * u)
    p4 = 0.125 * (35.0 * u**4 - 30.0 * u**2 + 3.0)
    B = np.column_stack([p1, p2, p3, p4])
    B = B - B.mean(axis=0, keepdims=True)
    B = B / np.std(B, axis=0, keepdims=True)
    return B


def _sample_slide_geometry(
    rng: np.random.Generator,
    slide_id: int,
    comp_shift: float,
    grid_ties: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 108 spatially coherent centroids, 36 per niche, with integer cell counts."""
    # Start from a 9x12 perturbed lattice (~240 um spacing => ~25,000 um^2 regions)
    gx, gy = np.meshgrid(np.arange(12, dtype=np.float64), np.arange(9, dtype=np.float64))
    px = gx.ravel() * 240.0
    py = gy.ravel() * 240.0

    if grid_ties and slide_id == 0:
        # Leave a clean regular sub-block untouched to produce exact Euclidean ties
        jitter_x = rng.uniform(-55.0, 55.0, size=108)
        jitter_y = rng.uniform(-55.0, 55.0, size=108)
        jitter_x[:24] = 0.0
        jitter_y[:24] = 0.0
    else:
        jitter_x = rng.uniform(-65.0, 65.0, size=108)
        jitter_y = rng.uniform(-65.0, 65.0, size=108)

    px = px + jitter_x
    py = py + jitter_y

    # Independent frame per slide: random rotation + translation
    theta = rng.uniform(0.0, 2.0 * np.pi)
    if grid_ties and slide_id == 0:
        theta = 0.0  # preserve exact tie distances
    c, s = np.cos(theta), np.sin(theta)
    rx = c * px - s * py
    ry = s * px + c * py
    rx = rx - rx.min() + rng.uniform(120.0, 420.0)
    ry = ry - ry.min() + rng.uniform(120.0, 420.0)
    # Round to clean float64 micrometres so TSV/CSV round-trip is bit-exact
    rx = np.round(rx, 4)
    ry = np.round(ry, 4)

    # Smooth curved tissue axis defining tumor core -> interface -> immune margin
    nx = (rx - rx.mean()) / (rx.std() + 1e-8)
    ny = (ry - ry.mean()) / (ry.std() + 1e-8)
    axis_ang = rng.uniform(0.0, 2.0 * np.pi)
    u = np.cos(axis_ang) * nx + np.sin(axis_ang) * ny
    v = -np.sin(axis_ang) * nx + np.cos(axis_ang) * ny
    depth = u + 0.30 * np.sin(1.3 * v + rng.uniform(0.0, 2.0 * np.pi)) + 0.12 * (v**2 - 1.0)
    depth = depth + rng.normal(0.0, 0.08, size=108)

    order = np.argsort(depth)
    niche = np.empty(108, dtype=np.int64)
    niche[order[:36]] = 0
    niche[order[36:72]] = 1
    niche[order[72:]] = 2

    # Smooth spatial rank in [0, 1] for cell proportions
    rank = np.empty(108, dtype=np.float64)
    rank[order] = np.linspace(0.0, 1.0, 108)
    # Smooth stromal modulation orthogonal to depth
    stroma_wave = 0.06 * np.sin(1.5 * v + rng.uniform(0.0, 2.0 * np.pi))

    # Base cell fractions modulated by niche + smooth spatial position + optional slide shift
    s_shift = comp_shift if slide_id == 1 else -0.5 * comp_shift
    p_tumor = np.clip(0.80 - 0.70 * rank + s_shift + rng.normal(0.0, 0.045, size=108), 0.04, 0.90)
    p_immune = np.clip(0.08 + 0.68 * rank - 0.6 * s_shift + rng.normal(0.0, 0.045, size=108), 0.04, 0.88)
    p_stroma = np.clip(0.18 + 0.10 * np.sin(np.pi * rank) + stroma_wave + rng.normal(0.0, 0.035, size=108), 0.04, 0.50)

    # Convert to integer counts summing to exactly 100
    probs = np.column_stack([p_tumor, p_immune, p_stroma])
    probs = probs / probs.sum(axis=1, keepdims=True)
    raw_counts = probs * 100.0
    counts = np.floor(raw_counts).astype(np.int64)
    counts = np.maximum(counts, 1)
    # Adjust remainders deterministically by largest fractional part
    rem = 100 - counts.sum(axis=1)
    frac = raw_counts - np.floor(raw_counts)
    for i in range(108):
        if rem[i] > 0:
            idx_add = np.argsort(-frac[i])[: rem[i]]
            counts[i, idx_add] += 1
        elif rem[i] < 0:
            for _ in range(-rem[i]):
                jmax = int(np.argmax(counts[i]))
                counts[i, jmax] -= 1

    assert np.all(counts >= 0) and np.all(counts.sum(axis=1) == 100)
    return rx, ry, niche, counts[:, 0], counts[:, 1], counts[:, 2]


def _smooth_gp_fields(
    rng: np.random.Generator,
    x: np.ndarray,
    y: np.ndarray,
    n_fields: int,
    length_scales: list[float],
) -> np.ndarray:
    """Draw smooth 2D RBF Gaussian-process fields on a single slide, unit variance each."""
    m = len(x)
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx * dx + dy * dy
    fields = np.empty((m, n_fields), dtype=np.float64)
    for k in range(n_fields):
        ell = length_scales[k % len(length_scales)]
        K = np.exp(-0.5 * d2 / (ell * ell)) + 1e-6 * np.eye(m)
        L = np.linalg.cholesky(K)
        f = L @ rng.normal(size=m)
        f = (f - f.mean()) / (f.std() + 1e-8)
        fields[:, k] = f
    return fields


def _build_run_order(
    rng: np.random.Generator,
    slide: np.ndarray,
    niche: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Return a permutation of 0..215 defining chronological acquisition order."""
    n = len(slide)
    if mode == "randomized":
        return rng.permutation(n)
    if mode == "slide_blocked":
        s0 = np.where(slide == 0)[0]
        s1 = np.where(slide == 1)[0]
        return np.concatenate([rng.permutation(s0), rng.permutation(s1)])
    if mode == "niche_blocked":
        blocks = [rng.permutation(np.where(niche == k)[0]) for k in rng.permutation(3)]
        return np.concatenate(blocks)
    if mode == "raster_spatial":
        out = []
        for s in (0, 1):
            idx = np.where(slide == s)[0]
            band = np.floor((y[idx] - y[idx].min()) / 320.0).astype(np.int64)
            # Serpentine raster order
            keys = np.lexsort((np.where(band % 2 == 0, x[idx], -x[idx]), band))
            out.append(idx[keys])
        return np.concatenate(out)
    if mode == "skewed_drift":
        # Monotonic slide imbalance + soft niche clustering
        score = slide.astype(np.float64) * 0.9 + niche.astype(np.float64) * 0.35 + rng.normal(0.0, 0.75, size=n)
        return np.argsort(score)
    raise ValueError(f"Unknown order mode: {mode}")


def _make_temporal_profile(
    rng: np.random.Generator,
    n: int,
    slide: np.ndarray,
    smooth_amp: float,
    step_amp: float,
    slide_amp: float,
    iid_amp: float,
    changepoints: np.ndarray,
) -> np.ndarray:
    """Construct a 1D run-dependent technical trajectory."""
    t = np.linspace(0.0, 1.0, n)
    # Smooth drift (low-frequency Fourier + linear trend)
    phase1 = rng.uniform(0.0, 2.0 * np.pi)
    phase2 = rng.uniform(0.0, 2.0 * np.pi)
    drift = (
        rng.normal(0.0, 0.55) * (2.0 * t - 1.0)
        + rng.normal(0.0, 0.45) * np.sin(2.0 * np.pi * t + phase1)
        + rng.normal(0.0, 0.30) * np.cos(4.0 * np.pi * t + phase2)
    )
    drift = drift / (np.std(drift) + 1e-8) * smooth_amp

    # Piecewise-constant abrupt step changes
    steps = np.zeros(n, dtype=np.float64)
    for cp in changepoints:
        jump = rng.normal(0.0, step_amp)
        steps[cp:] += jump

    # Systematic slide difference
    slide_eff = rng.normal(0.0, slide_amp) * (2.0 * slide - 1.0)

    # Per-run independent jitter
    iid = rng.normal(0.0, iid_amp, size=n)
    return drift + steps + slide_eff + iid


def generate_assay(regime_idx: int, rep_idx: int, seed_offset: int = 0) -> tuple[AssayTruth, dict]:
    """Generate one synthetic paired spatial proteomics assay and its TSV/CSV payload."""
    cfg = REGIMES[regime_idx]
    seed = 243100 + 1000 * regime_idx + 17 * rep_idx + seed_offset
    rng = np.random.default_rng(seed)

    n = 216
    p_init = 720

    # 1. Tissue geometry & cell composition for slide 0 and slide 1
    x0, y0, niche0, t0, im0, st0 = _sample_slide_geometry(rng, 0, cfg["slide_comp_shift"], cfg["grid_ties"])
    x1, y1, niche1, t1, im1, st1 = _sample_slide_geometry(rng, 1, cfg["slide_comp_shift"], cfg["grid_ties"])

    slide_raw = np.concatenate([np.zeros(108, dtype=np.int64), np.ones(108, dtype=np.int64)])
    niche_raw = np.concatenate([niche0, niche1])
    x_raw = np.concatenate([x0, x1])
    y_raw = np.concatenate([y0, y1])
    tumor_raw = np.concatenate([t0, t1])
    immune_raw = np.concatenate([im0, im1])
    stroma_raw = np.concatenate([st0, st1])

    perm = _build_run_order(rng, slide_raw, niche_raw, x_raw, y_raw, cfg["order_mode"])
    slide = slide_raw[perm]
    niche = niche_raw[perm]
    x = x_raw[perm]
    y = y_raw[perm]
    tumor = tumor_raw[perm]
    immune = immune_raw[perm]
    stroma = stroma_raw[perm]

    # 2. Protein acquisition coordinates (RT in [0,1], windows W0..W9) — independent of biology
    rt = rng.uniform(0.0, 1.0, size=p_init)
    rt[0] = 0.0
    rt[1] = 1.0
    rt = np.round(rt, 6)
    win = np.tile(np.arange(10, dtype=np.int64), p_init // 10)
    rng.shuffle(win)

    # 3. Biological abundance X (216 x 720)
    # Baseline log2 intensities; include low-abundance proteins so coverage QC removes ~20-60
    mu = rng.uniform(17.0, 23.8, size=p_init)
    low_idx = rng.choice(np.arange(2, p_init), size=56, replace=False)
    mu[low_idx[:24]] = rng.uniform(14.5, 16.3, size=24)
    mu[low_idx[24:]] = rng.uniform(16.1, 17.4, size=32)
    # Keep RT endpoint proteins well-detected so retained RT spans [0, 1]
    mu[0] = 22.5
    mu[1] = 22.0

    # Linear-scale 3-population cell mixture profiles
    fracs = np.column_stack([tumor, immune, stroma]).astype(np.float64) / 100.0
    log_e = np.zeros((p_init, 3), dtype=np.float64)
    housekeeping = np.zeros(p_init, dtype=bool)
    mscale = cfg["marker_scale"]
    for j in range(p_init):
        u = rng.random()
        if u < 0.18:
            # True housekeeping / spatially flat baseline protein
            housekeeping[j] = True
            log_e[j] = 0.0
        elif u < 0.36:
            # Mild cell-type variation
            log_e[j] = rng.normal(0.0, 0.14, size=3)
        elif u < 0.80:
            # Single-population enriched marker
            dom = int(rng.integers(0, 3))
            log_e[j] = rng.normal(0.0, 0.15, size=3)
            log_e[j, dom] += rng.uniform(0.70, 2.35) * mscale
        else:
            # Single-population depleted / dual-population marker
            dep = int(rng.integers(0, 3))
            log_e[j] = rng.normal(0.0, 0.15, size=3)
            log_e[j, dep] -= rng.uniform(0.70, 2.10) * mscale
    e_lin = np.power(2.0, log_e)
    e_lin = e_lin / e_lin.mean(axis=1, keepdims=True)
    X_mix = mu[None, :] + np.log2(np.maximum(fracs @ e_lin.T, 1e-6))

    # Coordinated spatial expression programs (5 smooth GP programs per slide, sparse loadings)
    n_prog = 5
    U_prog = np.zeros((n, n_prog), dtype=np.float64)
    for s in (0, 1):
        idx_s = np.where(slide == s)[0]
        U_prog[idx_s] = _smooth_gp_fields(
            rng, x[idx_s], y[idx_s], n_prog, [480.0, 680.0, 900.0, 1150.0, 600.0]
        )
    V_prog = np.zeros((p_init, n_prog), dtype=np.float64)
    for k in range(n_prog):
        active = (~housekeeping) & (rng.random(p_init) < 0.24)
        V_prog[active, k] = rng.choice([-1.0, 1.0], size=active.sum()) * rng.uniform(0.28, 0.62, size=active.sum())
    X_prog = U_prog @ V_prog.T

    # Focal local biological hotspots (co-expressed small modules, genuine strong local responses)
    n_focal = 3
    U_focal = np.zeros((n, n_focal), dtype=np.float64)
    for s in (0, 1):
        idx_s = np.where(slide == s)[0]
        for k in range(n_focal):
            center = int(rng.choice(idx_s))
            d2 = (x[idx_s] - x[center]) ** 2 + (y[idx_s] - y[center]) ** 2
            radius = rng.uniform(290.0, 440.0)
            bump = np.exp(-0.5 * d2 / (radius * radius))
            bump = bump - bump.mean()
            U_focal[idx_s, k] = bump / (np.max(np.abs(bump)) + 1e-8)
    V_focal = np.zeros((p_init, n_focal), dtype=np.float64)
    f_amp = cfg["focal_strength"]
    non_hk = np.where(~housekeeping)[0]
    for k in range(n_focal):
        mod_size = int(rng.integers(14, 24))
        members = rng.choice(non_hk, size=mod_size, replace=False)
        signs = rng.choice([-1.0, 1.0], size=mod_size)
        V_focal[members, k] = signs * rng.uniform(0.65, 1.35, size=mod_size) * f_amp
    X_focal = U_focal @ V_focal.T

    # Microenvironment (niche) baseline shifts beyond cell mixture
    # Restrict to proteins with adequate intensity across all niches so shifts remain identifiable
    min_mix_by_prot = X_mix.min(axis=0)
    X_niche = np.zeros((n, p_init), dtype=np.float64)
    niche_active = (~housekeeping) & (min_mix_by_prot >= 17.8) & (rng.random(p_init) < 0.25)
    for j in np.where(niche_active)[0]:
        nk = int(rng.integers(0, 3))
        shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.65)
        X_niche[niche == nk, j] += shift

    # Primary -> recurrence (slide 0 -> slide 1) biological changes: common & niche-specific
    # Restrict niche-specific shifts to well-detected proteins so no unobservable shift occurs
    # on an all-missing (slide, niche) group.
    X_slide = np.zeros((n, p_init), dtype=np.float64)
    eligible = np.where(min_mix_by_prot >= 18.0)[0]
    perm_p = rng.permutation(eligible)
    n_common = min(int(0.16 * p_init), len(perm_p) // 2)
    n_niche_sp = min(int(0.16 * p_init), len(perm_p) - n_common)
    common_idx = perm_p[:n_common]
    niche_sp_idx = perm_p[n_common : n_common + n_niche_sp]

    if cfg["asymmetric_shift"]:
        # Predominantly positive recurrence induction while >65% of proteins stay invariant
        common_signs = np.where(rng.random(n_common) < 0.85, 1.0, -1.0)
        niche_signs = np.where(rng.random(n_niche_sp) < 0.82, 1.0, -1.0)
    else:
        common_signs = rng.choice([-1.0, 1.0], size=n_common)
        niche_signs = rng.choice([-1.0, 1.0], size=n_niche_sp)

    common_delta = common_signs * rng.uniform(0.35, 1.05, size=n_common)
    s1_mask = slide == 1
    X_slide[np.ix_(s1_mask, common_idx)] += common_delta[None, :]

    for idx_pos, j in enumerate(niche_sp_idx):
        nk = int(rng.integers(0, 3))
        delta = niche_signs[idx_pos] * rng.uniform(0.45, 1.25)
        X_slide[(slide == 1) & (niche == nk), j] += delta

    # Individual site biological variation
    site_scale = cfg["site_sigma"] * rng.uniform(0.85, 1.15, size=p_init)
    eta = rng.normal(0.0, 1.0, size=(n, p_init)) * site_scale[None, :]

    X_full = X_mix + X_prog + X_focal + X_niche + X_slide + eta
    X_full = np.clip(X_full, 4.0, 36.0)

    # 4. Technical response A (216 x 720) in span{1, smooth(RT), onehot(W0..W9)}
    # Shared abrupt changepoints (2 to 4 run-order breakpoints)
    n_cp = int(rng.integers(2, 5))
    changepoints = np.sort(rng.choice(np.arange(24, n - 24), size=n_cp, replace=False))

    # 4a. Sample-wide recovery
    c_run = _make_temporal_profile(
        rng, n, slide,
        smooth_amp=cfg["rec_amp"] * 0.65,
        step_amp=cfg["step_amp"] * 0.60,
        slide_amp=cfg["slide_tech_amp"] * 0.70,
        iid_amp=cfg["rec_amp"] * 0.55,
        changepoints=changepoints,
    )

    # 4b. Smooth RT variation (degree 1..4 Legendre polynomials)
    B_rt = _legendre_basis(rt)  # (720, 4)
    rt_weights = np.array([1.0, 0.72, 0.48, 0.30], dtype=np.float64)
    rt_weights = rt_weights / np.sqrt(np.sum(rt_weights**2))
    alpha_rt = np.zeros((n, 4), dtype=np.float64)
    for d in range(4):
        w_d = rt_weights[d]
        alpha_rt[:, d] = _make_temporal_profile(
            rng, n, slide,
            smooth_amp=cfg["rt_amp"] * w_d * 0.70,
            step_amp=cfg["step_amp"] * w_d * 0.45,
            slide_amp=cfg["slide_tech_amp"] * w_d * 0.60,
            iid_amp=cfg["rt_amp"] * w_d * 0.42,
            changepoints=changepoints,
        )
    A_rt = alpha_rt @ B_rt.T

    # 4c. Categorical isolation window offsets (W0..W9), zero-mean across windows per run
    W_eff = np.zeros((n, 10), dtype=np.float64)
    for m in range(10):
        W_eff[:, m] = _make_temporal_profile(
            rng, n, slide,
            smooth_amp=cfg["win_amp"] * 0.60,
            step_amp=cfg["step_amp"] * 0.40,
            slide_amp=cfg["slide_tech_amp"] * 0.55,
            iid_amp=cfg["win_amp"] * 0.45,
            changepoints=changepoints,
        )
    W_eff = W_eff - W_eff.mean(axis=1, keepdims=True)
    A_win = W_eff[:, win]

    A_raw = c_run[:, None] + A_rt + A_win
    A_full = A_raw - A_raw.mean(axis=0, keepdims=True)
    # Safety check on amplitude bound |A| <= 8
    max_a = float(np.max(np.abs(A_full)))
    if max_a > 5.5:
        A_full = A_full * (5.5 / max_a)
        A_full = A_full - A_full.mean(axis=0, keepdims=True)

    # 5. Clean signal, quantitative noise, missingness, and positive ion interference
    S_full = X_full + A_full

    # Quantitative noise (mildly intensity-dependent)
    noise_mult = 1.0 + 0.12 * np.clip((20.0 - S_full) / 4.0, -0.5, 1.0)
    eps = rng.normal(0.0, cfg["noise_sigma"], size=(n, p_init)) * noise_mult

    # Missingness: MNAR + MAR + contiguous RT elution gaps
    run_thresh = cfg["mnar_mid"] + rng.normal(0.0, 0.25, size=n)
    logits = -cfg["mnar_slope"] * (S_full - run_thresh[:, None])
    p_mnar = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    miss_mnar = rng.random((n, p_init)) < p_mnar
    miss_mar = rng.random((n, p_init)) < cfg["mar_rate"]

    miss_gap = np.zeros((n, p_init), dtype=bool)
    gap_run_ids = rng.choice(n, size=min(cfg["gap_runs"], n), replace=False)
    w_lo, w_hi = cfg["gap_width"]
    for i in gap_run_ids:
        n_gaps = 2 if (cfg["gap_runs"] >= 50 and rng.random() < 0.35) else 1
        for _ in range(n_gaps):
            gw = rng.uniform(w_lo, w_hi)
            r0 = rng.uniform(0.02, max(0.03, 0.98 - gw))
            in_band = (rt >= r0) & (rt <= r0 + gw)
            miss_gap[i, in_band] |= rng.random(in_band.sum()) < 0.95

    missing_full = miss_mnar | miss_mar | miss_gap
    # Protect exact RT endpoint proteins (indices 0, 1) from dropping below coverage threshold
    missing_full[:, 0] &= (rng.random(n) < 0.05)
    missing_full[:, 1] &= (rng.random(n) < 0.05)

    # Positive co-eluting ion interference on detected entries only
    det_full = ~missing_full
    p_interf = np.full((n, p_init), cfg["interf_rate"], dtype=np.float64)
    if cfg["interf_burst"] > 0.0:
        # Co-elution burst windows in random (run, window) pairs
        burst_runs = rng.choice(n, size=24, replace=False)
        for i in burst_runs:
            bw = int(rng.integers(0, 10))
            p_interf[i, win == bw] += cfg["interf_burst"] * 3.0
            r0 = rng.uniform(0.05, 0.85)
            p_interf[i, (rt >= r0) & (rt <= r0 + 0.08)] += cfg["interf_burst"] * 2.5
    p_interf = np.clip(p_interf, 0.0, 0.45)
    interf_full = det_full & (rng.random((n, p_init)) < p_interf)

    # Strictly positive substantial co-eluting ion interference (+0.85 to +3.2 log2)
    delta_interf = 0.80 + rng.gamma(shape=2.3, scale=0.45, size=(n, p_init))
    Y_full = S_full + eps + np.where(interf_full, delta_interf, 0.0)
    Y_full = np.where(missing_full, np.nan, Y_full)

    # 6. Compute exact retained protein mask matching filter_features_byNaNs(..., threshold=0.7, grouping="niche", ANY)
    retained = np.zeros(p_init, dtype=bool)
    for k in (0, 1, 2):
        mk = niche == k
        valid_counts = (~np.isnan(Y_full[mk])).sum(axis=0)
        retained |= valid_counts >= 0.7 * int(mk.sum())

    # Round observed values cleanly for exact TSV round-trip
    Y_tsv = np.where(np.isnan(Y_full), np.nan, np.round(Y_full, 10))

    # Build TSV rows: 720 real proteins + 12 Cont_ contaminants + 6 NaN-gene rows
    sample_names = [f"Run_{i:03d}" for i in range(n)]
    genes = [f"GENE{j:04d}" for j in range(p_init)]
    # Add multi-gene entries and a few duplicate gene symbols to exercise DIANN_to_adata
    for j in range(10, 45):
        genes[j] = f"GENE{j:04d};GENE{j:04d}B"
    for j in range(50, 56):
        genes[j] = genes[j - 5]

    rows_meta = []
    rows_vals = []
    for j in range(p_init):
        rows_meta.append((f"PG{j:04d}", f"W{win[j]}", genes[j], f"{rt[j]:.6f}"))
        rows_vals.append(Y_tsv[:, j])

    # Insert contaminant and missing-gene decoy rows at interleaved positions
    n_cont = 12
    n_nangene = 6
    decoy_meta = []
    decoy_vals = []
    for c_idx in range(n_cont):
        decoy_meta.append((f"Cont_KRT{c_idx:02d}", f"W{c_idx % 10}", f"KRT{c_idx:02d}", f"{rng.random():.6f}"))
        decoy_vals.append(np.round(21.0 + rng.normal(0.0, 1.0, size=n), 6))
    for g_idx in range(n_nangene):
        decoy_meta.append((f"PG_NOGENE_{g_idx:02d}", f"W{(g_idx + 3) % 10}", "", f"{rng.random():.6f}"))
        decoy_vals.append(np.round(20.0 + rng.normal(0.0, 1.0, size=n), 6))

    # Interleave decoys deterministically without changing relative order of the 720 real proteins
    insert_pos = np.sort(rng.choice(p_init + len(decoy_meta), size=len(decoy_meta), replace=False))
    insert_set = set(insert_pos.tolist())
    all_meta = []
    all_vals = []
    r_ptr = 0
    d_ptr = 0
    for pos in range(p_init + len(decoy_meta)):
        if pos in insert_set:
            all_meta.append(decoy_meta[d_ptr])
            all_vals.append(decoy_vals[d_ptr])
            d_ptr += 1
        else:
            all_meta.append(rows_meta[r_ptr])
            all_vals.append(rows_vals[r_ptr])
            r_ptr += 1

    # Shuffle metadata CSV row order relative to TSV columns to verify File.Name alignment
    meta_perm = rng.permutation(n)

    payload = {
        "sample_names": sample_names,
        "all_meta": all_meta,
        "all_vals": all_vals,
        "meta_perm": meta_perm,
        "slide": slide,
        "niche": niche,
        "x": x,
        "y": y,
        "tumor": tumor,
        "immune": immune,
        "stroma": stroma,
    }

    missing_ret = missing_full[:, retained]
    interf_ret = interf_full[:, retained]
    clean_ret = (~missing_ret) & (~interf_ret)
    truth = AssayTruth(
        regime_idx=regime_idx,
        regime_name=cfg["name"],
        rep_idx=rep_idx,
        seed=seed,
        slide=slide,
        niche=niche,
        x=x,
        y=y,
        tumor=tumor,
        immune=immune,
        stroma=stroma,
        retained_mask=retained,
        X_true=X_full[:, retained].copy(),
        A_true=A_full[:, retained].copy(),
        missing_mask=missing_ret.copy(),
        interf_mask=interf_ret.copy(),
        clean_mask=clean_ret.copy(),
        n_retained=int(retained.sum()),
    )
    return truth, payload


def write_assay_files(payload: dict, pg_path: Path, meta_path: Path) -> None:
    """Write tab-delimited protein matrix and comma-delimited metadata CSV."""
    sample_names = payload["sample_names"]
    with open(pg_path, "w", encoding="utf-8") as f:
        f.write("\t".join(["Protein.Group", "Protein.Names", "Genes", "RT", *sample_names]) + "\n")
        for (pg, pn, gn, rt_s), vals in zip(payload["all_meta"], payload["all_vals"]):
            val_strs = ["" if np.isnan(v) else f"{v:.10g}" for v in vals]
            f.write("\t".join([pg, pn, gn, rt_s, *val_strs]) + "\n")

    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("File.Name,slide,niche,x,y,tumor,immune,stroma\n")
        for i in payload["meta_perm"]:
            f.write(
                f"{sample_names[i]},{int(payload['slide'][i])},{int(payload['niche'][i])},"
                f"{payload['x'][i]:.4f},{payload['y'][i]:.4f},"
                f"{int(payload['tumor'][i])},{int(payload['immune'][i])},{int(payload['stroma'][i])}\n"
            )
