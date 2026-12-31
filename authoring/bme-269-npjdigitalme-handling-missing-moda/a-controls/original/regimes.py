"""Independent 6-regime hidden biomedical data generator for paired transfer audit.

Strictly implements the generative mechanisms described in CONTRACT.md:
- Stage II-III lung cancer patients with 3 streams (clinical, planning CT, biopsy slide),
  16 continuous descriptors each, common + stream-specific biological factors + idiosyncratic noise.
- Referral mix shifts (mixture weights, means, covariances) between QC panel and patient cohorts,
  including genuine large adverse disease readings.
- Two unobserved local pipeline versions per center (one version applies across all 3 streams of
  a profile), with version prevalence shifts and severity-dependent version assignment.
- Within-version offsets, invertible linear transforms with off-diagonal mixing, version-dependent
  additive technical variation shared across streams, Gaussian measurement noise, and sparse +
  multi-coordinate signed burst extraction errors (with distinct panel vs patient failure rates).
- Severity/version-dependent coordinate and whole-stream imaging missingness (clinical always
  represented).
- Proportional hazards survival times rounded up to integer months 1..72 after determining status.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


REGIME_SPECS: List[Dict] = [
    {
        "name": "balanced_mixed_shift",
        "description": "Dual-version off-diagonal mixing with moderate shared technical drift and bursts",
        "seed_base": 41001,
        "panel_v1_prob": 0.48,
        "patient_v_intercept": 0.35,
        "patient_v_sev_slope": 0.35,
        "panel_mix": [0.65, 0.25, 0.10],
        "patient_mix": [0.45, 0.35, 0.20],
        "patient_mean_shift": 0.22,
        "patient_scale_shift": 1.08,
        "idio_std": 0.055,
        "noise_std": (0.056, 0.062),
        "tech_strength": (0.22, 0.48),
        "offdiag_scale": 0.26,
        "version_offset_scale": 0.48,
        "version_mix_diff": 0.34,
        "panel_sparse_rate": 0.025,
        "panel_burst_prob": 0.025,
        "patient_sparse_rate": 0.030,
        "patient_burst_prob": 0.045,
        "burst_size_range": (3, 5),
        "ct_miss_base": -1.75,
        "slide_miss_base": -1.45,
        "stream_miss_sev": 0.35,
        "stream_miss_v1": 0.35,
        "coord_miss_base": -2.75,
        "coord_miss_sev": 0.25,
        "coord_miss_v1": 0.25,
        "cox_slope_range": (0.85, 1.30),
    },
    {
        "name": "severe_referral_shift",
        "description": "Sharp referral shift toward high-burden stage III disease with genuine extreme readings",
        "seed_base": 42001,
        "panel_v1_prob": 0.45,
        "patient_v_intercept": -0.25,
        "patient_v_sev_slope": 0.55,
        "panel_mix": [0.78, 0.17, 0.05],
        "patient_mix": [0.22, 0.40, 0.38],
        "patient_mean_shift": 0.65,
        "patient_scale_shift": 1.25,
        "idio_std": 0.057,
        "noise_std": (0.057, 0.063),
        "tech_strength": (0.20, 0.45),
        "offdiag_scale": 0.28,
        "version_offset_scale": 0.52,
        "version_mix_diff": 0.36,
        "panel_sparse_rate": 0.025,
        "panel_burst_prob": 0.025,
        "patient_sparse_rate": 0.030,
        "patient_burst_prob": 0.050,
        "burst_size_range": (3, 5),
        "ct_miss_base": -1.65,
        "slide_miss_base": -1.35,
        "stream_miss_sev": 0.45,
        "stream_miss_v1": 0.30,
        "coord_miss_base": -2.65,
        "coord_miss_sev": 0.30,
        "coord_miss_v1": 0.20,
        "cox_slope_range": (0.75, 1.25),
    },
    {
        "name": "severity_coupled_versions",
        "description": "Sharp version prevalence flip strongly coupled with disease severity and subtle per-stream overlap",
        "seed_base": 43001,
        "panel_v1_prob": 0.32,
        "patient_v_intercept": 0.85,
        "patient_v_sev_slope": 1.25,
        "panel_mix": [0.60, 0.28, 0.12],
        "patient_mix": [0.38, 0.38, 0.24],
        "patient_mean_shift": 0.35,
        "patient_scale_shift": 1.12,
        "idio_std": 0.056,
        "noise_std": (0.057, 0.063),
        "tech_strength": (0.24, 0.52),
        "offdiag_scale": 0.28,
        "version_offset_scale": 0.43,
        "version_mix_diff": 0.34,
        "panel_sparse_rate": 0.025,
        "panel_burst_prob": 0.030,
        "patient_sparse_rate": 0.030,
        "patient_burst_prob": 0.045,
        "burst_size_range": (3, 5),
        "ct_miss_base": -1.55,
        "slide_miss_base": -1.25,
        "stream_miss_sev": 0.40,
        "stream_miss_v1": 0.50,
        "coord_miss_base": -2.60,
        "coord_miss_sev": 0.30,
        "coord_miss_v1": 0.35,
        "cox_slope_range": (0.85, 1.35),
    },
    {
        "name": "strong_shared_tech_drift",
        "description": "Strong version-dependent additive technical variation shared across all three streams",
        "seed_base": 44001,
        "panel_v1_prob": 0.46,
        "patient_v_intercept": 0.55,
        "patient_v_sev_slope": 0.50,
        "panel_mix": [0.62, 0.26, 0.12],
        "patient_mix": [0.40, 0.36, 0.24],
        "patient_mean_shift": 0.30,
        "patient_scale_shift": 1.10,
        "idio_std": 0.056,
        "noise_std": (0.056, 0.062),
        "tech_strength": (0.26, 0.88),
        "offdiag_scale": 0.26,
        "version_offset_scale": 0.46,
        "version_mix_diff": 0.34,
        "panel_sparse_rate": 0.025,
        "panel_burst_prob": 0.025,
        "patient_sparse_rate": 0.030,
        "patient_burst_prob": 0.045,
        "burst_size_range": (3, 5),
        "ct_miss_base": -1.70,
        "slide_miss_base": -1.40,
        "stream_miss_sev": 0.35,
        "stream_miss_v1": 0.40,
        "coord_miss_base": -2.70,
        "coord_miss_sev": 0.25,
        "coord_miss_v1": 0.25,
        "cox_slope_range": (0.85, 1.35),
    },
    {
        "name": "heavy_burst_and_panel_faults",
        "description": "Elevated panel extraction contamination and frequent multi-coordinate signed patient bursts",
        "seed_base": 45001,
        "panel_v1_prob": 0.50,
        "patient_v_intercept": -0.30,
        "patient_v_sev_slope": 0.45,
        "panel_mix": [0.60, 0.28, 0.12],
        "patient_mix": [0.42, 0.36, 0.22],
        "patient_mean_shift": 0.28,
        "patient_scale_shift": 1.12,
        "idio_std": 0.057,
        "noise_std": (0.057, 0.063),
        "tech_strength": (0.22, 0.50),
        "offdiag_scale": 0.28,
        "version_offset_scale": 0.50,
        "version_mix_diff": 0.36,
        "panel_sparse_rate": 0.055,
        "panel_burst_prob": 0.060,
        "patient_sparse_rate": 0.045,
        "patient_burst_prob": 0.085,
        "burst_size_range": (4, 6),
        "ct_miss_base": -1.65,
        "slide_miss_base": -1.35,
        "stream_miss_sev": 0.35,
        "stream_miss_v1": 0.30,
        "coord_miss_base": -2.65,
        "coord_miss_sev": 0.25,
        "coord_miss_v1": 0.25,
        "cox_slope_range": (0.80, 1.30),
    },
    {
        "name": "mnar_modality_loss",
        "description": "Severe version- and severity-dependent whole-stream imaging and coordinate loss",
        "seed_base": 46001,
        "panel_v1_prob": 0.44,
        "patient_v_intercept": 0.45,
        "patient_v_sev_slope": 0.65,
        "panel_mix": [0.64, 0.24, 0.12],
        "patient_mix": [0.36, 0.38, 0.26],
        "patient_mean_shift": 0.32,
        "patient_scale_shift": 1.14,
        "idio_std": 0.053,
        "noise_std": (0.056, 0.062),
        "tech_strength": (0.24, 0.56),
        "offdiag_scale": 0.26,
        "version_offset_scale": 0.48,
        "version_mix_diff": 0.34,
        "panel_sparse_rate": 0.030,
        "panel_burst_prob": 0.030,
        "patient_sparse_rate": 0.035,
        "patient_burst_prob": 0.050,
        "burst_size_range": (3, 4),
        "ct_miss_base": -0.95,
        "slide_miss_base": -0.55,
        "stream_miss_sev": 0.70,
        "stream_miss_v1": 0.75,
        "coord_miss_base": -2.05,
        "coord_miss_sev": 0.45,
        "coord_miss_v1": 0.45,
        "cox_slope_range": (0.85, 1.35),
    },
]

CENTERS_PER_REGIME = 4
N_PANEL = 512
N_HIST = 1024
N_EVAL = 1536
N_PATIENTS = N_HIST + N_EVAL
N_STREAMS = 3
N_FEATS = 16


@dataclass
class CenterData:
    regime_name: str
    center_idx: int
    central_panel: np.ndarray   # (512, 3, 16) float64
    local_panel: np.ndarray     # (512, 3, 16) float64
    x_local: np.ndarray         # (2560, 3, 16) float64 with NaNs
    z_true: np.ndarray          # (2560, 3, 16) float64 with same NaNs as x_local
    fault_mask: np.ndarray      # (2560, 3, 16) bool (only meaningful on observed cells)
    labels: np.ndarray          # (1024, 2) float64: col0 in {0,1}, col1 in {1..72}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _random_mixing_matrix(rng: np.random.Generator, offdiag_scale: float) -> np.ndarray:
    """Create well-conditioned 16x16 invertible matrix with genuine off-diagonal mixing."""
    diag_scale = rng.uniform(0.82, 1.24, size=N_FEATS)
    skew = rng.normal(scale=offdiag_scale / np.sqrt(N_FEATS), size=(N_FEATS, N_FEATS))
    skew = 0.5 * (skew - skew.T)
    rot = np.linalg.solve(np.eye(N_FEATS) + skew, np.eye(N_FEATS) - skew)
    shear = rng.normal(scale=offdiag_scale * 0.18, size=(N_FEATS, N_FEATS))
    np.fill_diagonal(shear, 0.0)
    a = np.diag(diag_scale) @ rot + shear
    u, s, vt = np.linalg.svd(a)
    s = np.clip(s, 0.62, 1.70)
    return (u * s) @ vt


def _sample_biology(
    rng: np.random.Generator,
    n: int,
    mix_weights: List[float],
    mean_shift: float,
    scale_shift: float,
    common_loadings: np.ndarray,
    spec_loadings: np.ndarray,
    idio_std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample central biological descriptors (n, 3, 16) and latent severity (n,)."""
    comp = rng.choice(3, size=n, p=mix_weights)
    comp_means = np.array(
        [
            [-0.45, -0.15, -0.20],
            [0.35, 0.15, 0.25],
            [1.65, 0.65, 0.85],
        ],
        dtype=np.float64,
    )
    comp_scales = np.array(
        [
            [0.65, 0.75, 0.70],
            [0.80, 0.85, 0.80],
            [1.05, 0.95, 1.00],
        ],
        dtype=np.float64,
    )
    corr_chol = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.30, np.sqrt(1.0 - 0.09), 0.0],
            [0.35, 0.15, np.sqrt(1.0 - 0.35**2 - 0.15**2)],
        ],
        dtype=np.float64,
    )
    eps_c = rng.normal(size=(n, 3)) @ corr_chol.T
    f_common = comp_means[comp] + eps_c * (comp_scales[comp] * scale_shift)
    f_common[:, 0] += mean_shift
    f_common[:, 1] += 0.35 * mean_shift
    f_common[:, 2] += 0.25 * mean_shift

    z = np.empty((n, N_STREAMS, N_FEATS), dtype=np.float64)
    for m in range(N_STREAMS):
        f_spec = rng.normal(scale=0.85 * scale_shift, size=(n, 2))
        f_spec[:, 0] += 0.25 * (comp - 0.6) + 0.15 * mean_shift
        signal = f_common @ common_loadings[m].T + f_spec @ spec_loadings[m].T
        idio = rng.normal(scale=idio_std, size=(n, N_FEATS))
        z[:, m, :] = signal + idio

    z = np.clip(z, -9.5, 9.5)
    severity = f_common[:, 0].copy()
    return z, severity


def _apply_local_pipeline(
    rng: np.random.Generator,
    z: np.ndarray,
    versions: np.ndarray,
    offsets: np.ndarray,
    transforms: np.ndarray,
    tech_loadings: np.ndarray,
    noise_stds: np.ndarray,
    sparse_rate: float,
    burst_prob: float,
    burst_size_range: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply version-specific local pipeline, shared cross-stream technical noise, and faults."""
    n = z.shape[0]
    x = np.empty_like(z)
    u_tech = rng.normal(size=(n, 2))

    for v in (0, 1):
        idx = np.where(versions == v)[0]
        if idx.size == 0:
            continue
        uv = u_tech[idx]
        for m in range(N_STREAMS):
            clean = (
                offsets[v, m][None, :]
                + z[idx, m, :] @ transforms[v, m].T
                + uv @ tech_loadings[v, m].T
                + rng.normal(size=(idx.size, N_FEATS)) * noise_stds[v, m][None, :]
            )
            x[idx, m, :] = clean

    fault_mask = rng.random(size=(n, N_STREAMS, N_FEATS)) < sparse_rate
    fault_delta = np.zeros_like(x)
    n_sparse = int(fault_mask.sum())
    if n_sparse > 0:
        signs = rng.choice([-1.0, 1.0], size=n_sparse)
        mags = rng.uniform(1.70, 3.90, size=n_sparse)
        fault_delta[fault_mask] = signs * mags

    lo, hi = burst_size_range
    burst_events = rng.random(size=(n, N_STREAMS)) < burst_prob
    rows, streams = np.where(burst_events)
    for i, m in zip(rows, streams):
        k = int(rng.integers(lo, hi + 1))
        cols = rng.choice(N_FEATS, size=k, replace=False)
        burst_sign = float(rng.choice([-1.0, 1.0]))
        burst_mags = rng.uniform(1.80, 4.10, size=k)
        flips = np.where(rng.random(size=k) < 0.85, burst_sign, -burst_sign)
        fault_delta[i, m, cols] += flips * burst_mags
        fault_mask[i, m, cols] = True

    x = x + fault_delta
    return np.ascontiguousarray(x, dtype=np.float64), fault_mask


def generate_center(spec: Dict, center_idx: int, net) -> CenterData:
    """Deterministically generate one independent center under a hidden regime."""
    rng = np.random.default_rng(spec["seed_base"] + 997 * center_idx)

    common_loadings = np.empty((N_STREAMS, N_FEATS, 3), dtype=np.float64)
    spec_loadings = np.empty((N_STREAMS, N_FEATS, 2), dtype=np.float64)
    for m in range(N_STREAMS):
        l0 = rng.uniform(0.28, 0.78, size=N_FEATS) * rng.choice([1.0, 1.0, 1.0, 1.0, -0.35], size=N_FEATS)
        l1 = rng.normal(scale=0.45, size=N_FEATS)
        l2 = rng.normal(scale=0.38, size=N_FEATS)
        lc = np.column_stack([l0, l1, l2])
        ls = rng.normal(scale=0.42, size=(N_FEATS, 2))
        row_norm = np.sqrt(np.sum(lc**2, axis=1) + 0.72 * np.sum(ls**2, axis=1))
        scale = rng.uniform(0.70, 0.96, size=N_FEATS) / np.maximum(row_norm, 0.25)
        common_loadings[m] = lc * scale[:, None]
        spec_loadings[m] = ls * scale[:, None]

    z_panel, _ = _sample_biology(
        rng,
        N_PANEL,
        spec["panel_mix"],
        mean_shift=0.0,
        scale_shift=1.0,
        common_loadings=common_loadings,
        spec_loadings=spec_loadings,
        idio_std=spec["idio_std"],
    )

    z_patients, sev_patients = _sample_biology(
        rng,
        N_PATIENTS,
        spec["patient_mix"],
        mean_shift=spec["patient_mean_shift"],
        scale_shift=spec["patient_scale_shift"],
        common_loadings=common_loadings,
        spec_loadings=spec_loadings,
        idio_std=spec["idio_std"],
    )

    v_panel = (rng.random(size=N_PANEL) < spec["panel_v1_prob"]).astype(np.int64)
    for v_req in (0, 1):
        if np.sum(v_panel == v_req) < 110:
            flip_idx = rng.choice(np.where(v_panel != v_req)[0], size=110 - int(np.sum(v_panel == v_req)), replace=False)
            v_panel[flip_idx] = v_req

    sev_std = (sev_patients - np.mean(sev_patients)) / (np.std(sev_patients) + 1e-8)
    p_v1_pat = _sigmoid(spec["patient_v_intercept"] + spec["patient_v_sev_slope"] * sev_std)
    v_patients = (rng.random(size=N_PATIENTS) < p_v1_pat).astype(np.int64)
    for start, end in ((0, N_HIST), (N_HIST, N_PATIENTS)):
        sub = v_patients[start:end]
        for v_req in (0, 1):
            cnt = int(np.sum(sub == v_req))
            if cnt < 60:
                cand = np.where(sub != v_req)[0]
                pick = rng.choice(cand, size=60 - cnt, replace=False)
                sub[pick] = v_req
        v_patients[start:end] = sub

    offsets = np.empty((2, N_STREAMS, N_FEATS), dtype=np.float64)
    transforms = np.empty((2, N_STREAMS, N_FEATS, N_FEATS), dtype=np.float64)
    tech_loadings = np.empty((2, N_STREAMS, N_FEATS, 2), dtype=np.float64)
    noise_stds = np.empty((2, N_STREAMS, N_FEATS), dtype=np.float64)

    for m in range(N_STREAMS):
        base_off = rng.normal(scale=0.35, size=N_FEATS)
        diff_scale = spec["version_offset_scale"]
        if spec["name"] == "severity_coupled_versions" and m == 0:
            diff_scale *= 0.72
        delta_off = rng.normal(scale=diff_scale, size=N_FEATS)
        offsets[0, m] = base_off - 0.5 * delta_off
        offsets[1, m] = base_off + 0.5 * delta_off

        a0 = _random_mixing_matrix(rng, spec["offdiag_scale"])
        pert = _random_mixing_matrix(rng, spec["version_mix_diff"])
        a1 = pert @ a0
        u, s, vt = np.linalg.svd(a1)
        s = np.clip(s, 0.62, 1.72)
        a1 = (u * s) @ vt
        transforms[0, m] = a0
        transforms[1, m] = a1

        for v in (0, 1):
            t_str = spec["tech_strength"][v]
            g = rng.normal(size=(N_FEATS, 2))
            rms = np.sqrt(np.mean(np.sum(g**2, axis=1)))
            tech_loadings[v, m] = g * (t_str / max(rms, 1e-6))
            noise_stds[v, m] = spec["noise_std"][v] * rng.uniform(0.85, 1.15, size=N_FEATS)

    local_panel, _ = _apply_local_pipeline(
        rng,
        z_panel,
        v_panel,
        offsets,
        transforms,
        tech_loadings,
        noise_stds,
        sparse_rate=spec["panel_sparse_rate"],
        burst_prob=spec["panel_burst_prob"],
        burst_size_range=spec["burst_size_range"],
    )

    x_local_full, fault_mask = _apply_local_pipeline(
        rng,
        z_patients,
        v_patients,
        offsets,
        transforms,
        tech_loadings,
        noise_stds,
        sparse_rate=spec["patient_sparse_rate"],
        burst_prob=spec["patient_burst_prob"],
        burst_size_range=spec["burst_size_range"],
    )

    miss_mask = np.zeros((N_PATIENTS, N_STREAMS, N_FEATS), dtype=bool)
    p_ct_miss = _sigmoid(spec["ct_miss_base"] + spec["stream_miss_sev"] * sev_std + spec["stream_miss_v1"] * v_patients)
    p_sl_miss = _sigmoid(spec["slide_miss_base"] + spec["stream_miss_sev"] * sev_std + spec["stream_miss_v1"] * v_patients)
    ct_absent = rng.random(size=N_PATIENTS) < np.clip(p_ct_miss, 0.02, 0.55)
    sl_absent = rng.random(size=N_PATIENTS) < np.clip(p_sl_miss, 0.02, 0.65)
    miss_mask[ct_absent, 1, :] = True
    miss_mask[sl_absent, 2, :] = True

    p_coord = _sigmoid(spec["coord_miss_base"] + spec["coord_miss_sev"] * sev_std + spec["coord_miss_v1"] * v_patients)
    p_coord = np.clip(p_coord, 0.01, 0.25)
    coord_miss = rng.random(size=(N_PATIENTS, N_STREAMS, N_FEATS)) < p_coord[:, None, None]
    miss_mask |= coord_miss

    clin_obs = (~miss_mask[:, 0, :]).sum(axis=1)
    for i in np.where(clin_obs < 8)[0]:
        missing_cols = np.where(miss_mask[i, 0, :])[0]
        restore_cols = rng.choice(missing_cols, size=8 - int(clin_obs[i]), replace=False)
        miss_mask[i, 0, restore_cols] = False

    for m in (1, 2):
        absent = ct_absent if m == 1 else sl_absent
        obs_cnt = (~miss_mask[:, m, :]).sum(axis=1)
        for i in np.where((~absent) & (obs_cnt < 4))[0]:
            missing_cols = np.where(miss_mask[i, m, :])[0]
            restore_cols = rng.choice(missing_cols, size=4 - int(obs_cnt[i]), replace=False)
            miss_mask[i, m, restore_cols] = False

    for m in (1, 2):
        eval_has_m = (~miss_mask[N_HIST:, m, :]).any(axis=1)
        if eval_has_m.sum() < 400:
            absent_eval = np.where(~eval_has_m)[0] + N_HIST
            pick = rng.choice(absent_eval, size=400 - int(eval_has_m.sum()), replace=False)
            miss_mask[pick, m, :] = False

    x_local = x_local_full.copy()
    z_true = z_patients.copy()
    x_local[miss_mask] = np.nan
    z_true[miss_mask] = np.nan
    fault_mask = fault_mask & (~miss_mask)

    assert int((~miss_mask & ~fault_mask).sum()) > 1000
    assert int(fault_mask.sum()) > 100

    r_hist = net.scores(z_true[:N_HIST])
    b_true = float(rng.uniform(*spec["cox_slope_range"]))
    kappa = float(rng.uniform(0.90, 1.18))
    med_hr = float(np.exp(b_true * np.median(r_hist)))
    lam0 = float(np.log(2.0) / (med_hr * (42.0 ** kappa)))
    u_surv = np.clip(rng.random(size=N_HIST), 1e-12, 1.0 - 1e-12)
    hr = np.exp(np.clip(b_true * r_hist, -8.0, 8.0))
    t_event = (-np.log(u_surv) / (lam0 * hr)) ** (1.0 / kappa)

    c_rand = rng.uniform(14.0, 110.0, size=N_HIST)
    c_time = np.minimum(72.0, c_rand)
    event = (t_event <= c_time).astype(np.float64)
    follow_cont = np.minimum(t_event, c_time)
    months = np.clip(np.ceil(follow_cont), 1.0, 72.0).astype(np.float64)

    if not np.any((event == 1.0) & (months <= 12.0)):
        top_risk = int(np.argmax(r_hist))
        event[top_risk] = 1.0
        months[top_risk] = float(rng.integers(2, 11))

    labels = np.ascontiguousarray(np.column_stack([event, months]), dtype=np.float64)

    return CenterData(
        regime_name=spec["name"],
        center_idx=center_idx,
        central_panel=np.ascontiguousarray(z_panel, dtype=np.float64),
        local_panel=np.ascontiguousarray(local_panel, dtype=np.float64),
        x_local=np.ascontiguousarray(x_local, dtype=np.float64),
        z_true=np.ascontiguousarray(z_true, dtype=np.float64),
        fault_mask=np.ascontiguousarray(fault_mask, dtype=bool),
        labels=labels,
    )
