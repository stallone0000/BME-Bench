"""Paired batch audit with private biology, shared drift and extraction faults."""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


# Frozen stress families. All loadings and batch histories are center specific.
BASE = dict(
    panel_v1_prob=.47, patient_v_intercept=.2, patient_v_sev_slope=.6,
    panel_mix=[.65,.25,.10], patient_mix=[.40,.37,.23],
    patient_mean_shift=.24, patient_scale_shift=1.08,
    idio_std=.056, noise_std=(.058,.064), tech_strength=(.18,.32),
    offdiag_scale=.39, version_offset_scale=.74, version_mix_diff=.33,
    panel_sparse_rate=.025, panel_burst_prob=.025, patient_sparse_rate=.028,
    patient_burst_prob=.045, burst_size_range=(3,5),
    ct_miss_base=-1.75, slide_miss_base=-1.30, stream_miss_sev=.4, stream_miss_v1=.3,
    coord_miss_base=-2.75, coord_miss_sev=.25, coord_miss_v1=.2,
    cox_slope_range=(1.01,1.12), zero=.32, gain=.18, focal=.48, drift=.52
)
REGIME_SPECS = [
    dict(BASE, name="referral", seed_base=4030324433598231,
         patient_mix=[.22,.44,.34], patient_mean_shift=.52, patient_scale_shift=1.18,
         patient_v_sev_slope=1.27, drift=.90, focal=.59),
    dict(BASE, name="normalization", seed_base=1046047035395216,
         zero=.53, gain=.26, tech_strength=(.24,.42), panel_v1_prob=.39),
    dict(BASE, name="contamination", seed_base=1601273291652643,
         panel_sparse_rate=.044, panel_burst_prob=.055, patient_sparse_rate=.044,
         patient_burst_prob=.075, burst_size_range=(4,6), focal=.40),
    dict(BASE, name="attrition", seed_base=2104992248994254,
         ct_miss_base=-1.05, slide_miss_base=-.65, stream_miss_sev=.66,
         stream_miss_v1=.56, coord_miss_base=-2.26, coord_miss_sev=.38,
         patient_v_intercept=.58, patient_v_sev_slope=1.1),
]
CENTERS_PER_REGIME = 8
BATCHES = 20
N_PANEL = 800
N_HIST = 1024
N_EVAL = 1536
N_PATIENTS = N_HIST + N_EVAL
N_STREAMS = 3
N_FEATS = 16


@dataclass
class CenterData:
    regime_name: str
    center_idx: int
    central_panel: np.ndarray   # (800, 3, 16) float64
    local_panel: np.ndarray     # (800, 3, 16) float64
    x_local: np.ndarray         # (2560, 3, 16) float64 with NaNs
    z_true: np.ndarray          # (2560, 3, 16) float64 with same NaNs as x_local
    fault_mask: np.ndarray      # (2560, 3, 16) bool (only meaningful on observed cells)
    focal_mask: np.ndarray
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
    drift: float,
    focal: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    f_common[:,0] += np.repeat(rng.normal(0, drift, BATCHES), n//BATCHES)
    z = np.empty((n, N_STREAMS, N_FEATS), dtype=np.float64)
    for m in range(N_STREAMS):
        f_spec = rng.normal(scale=0.85 * scale_shift, size=(n, 2))
        f_spec[:, 0] += 0.25 * (comp - 0.6) + 0.15 * mean_shift
        signal = f_common @ common_loadings[m].T + f_spec @ spec_loadings[m].T
        idio = rng.normal(scale=idio_std, size=(n, N_FEATS))
        z[:, m, :] = signal + idio

    # A genuine localized change in one descriptor (before any local mixing).
    focal_mask = np.zeros_like(z, dtype=bool)
    i, m = np.where(rng.random((n,3)) < focal)
    j = rng.integers(16, size=len(i))
    focal_mask[i,m,j] = True
    z[i,m,j] += rng.uniform(1.35, 2.85, len(i)) * rng.choice([-1.,1.],len(i))
    z = np.clip(z, -9.5, 9.5)
    severity = f_common[:, 0].copy()
    return z, severity, focal_mask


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

    z_panel, _, _ = _sample_biology(
        rng,
        N_PANEL,
        spec["panel_mix"],
        mean_shift=0.0, drift=0., focal=.68,
        scale_shift=1.0,
        common_loadings=common_loadings,
        spec_loadings=spec_loadings,
        idio_std=spec["idio_std"],
    )

    z_patients, sev_patients, focal_mask = _sample_biology(
        rng,
        N_PATIENTS,
        spec["patient_mix"],
        drift=spec["drift"], focal=spec["focal"],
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
    p_v1_pat = _sigmoid(spec["patient_v_intercept"] + spec["patient_v_sev_slope"] * sev_std
                        + np.repeat(rng.normal(0,.85,BATCHES), N_PATIENTS//BATCHES))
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

    # Changing normalization applied to the entire export including QC.
    bias = rng.normal(0, spec["zero"], (BATCHES,3,16))
    gain = np.exp(np.clip(rng.normal(0, spec["gain"], bias.shape), -.56, .56))
    for arr in (local_panel, x_local_full):
        runs = arr.reshape(BATCHES,-1,3,16)
        runs *= gain[:,None]
        runs += bias[:,None]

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
        focal_mask=focal_mask,
        fault_mask=np.ascontiguousarray(fault_mask, dtype=bool),
        labels=labels,
    )
