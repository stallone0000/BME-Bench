"""Motor EEG with contact telemetry, changing bridges and reference noise."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

N_WINDOWS = 16
N_ELEC = 16
N_SRC = 5
N_SAMPLES = 200
N_FEAT = 6
CAL_TRIALS = 80
QUERY_TRIALS = 320

REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)
LOW_FREQS = np.array([8, 9, 10, 11, 12], dtype=np.float64)
HIGH_FREQS = np.array([18, 19, 20, 21, 22], dtype=np.float64)


def _make_band_basis(freqs: np.ndarray) -> np.ndarray:
    """Return (2*len(freqs), 200) orthonormal-in-RMS real Fourier basis."""
    t = np.arange(N_SAMPLES, dtype=np.float64) / float(N_SAMPLES)
    rows = []
    scale = np.sqrt(2.0)
    for k in freqs:
        ang = 2.0 * np.pi * k * t
        rows.append(scale * np.cos(ang))
        rows.append(scale * np.sin(ang))
    return np.stack(rows, axis=0)  # (10, 200)


BASIS_LOW = _make_band_basis(LOW_FREQS)
BASIS_HIGH = _make_band_basis(HIGH_FREQS)

# 4x4 electrode grid: frontal (y=+1) to parietal (y=-1), left (x=-1) to right (x=+1)
_Y_GRID = np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0], dtype=np.float64)
_X_GRID = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float64)
ELEC_X = np.tile(_X_GRID, 4)
ELEC_Y = np.repeat(_Y_GRID, 4)


@dataclass(frozen=True)
class CohortSpec:
    cohort_id: int
    name: str
    family: str
    seed: int
    sigma_cort: float
    sigma_interf: float
    dipolar_lobe: float
    s_mean: float
    s_std: float
    c_depth_lo: float
    c_depth_hi: float
    rebound_prob: float
    fast_kinetics: bool
    log_g_static: float
    log_g_drift: float
    ocular_rms: float
    muscle_rms: float
    interf_burst_prob: float
    noise_sigma: float
    fault_rate: float
    fault_cluster_prob: float
    pairs: int
    reference: float
    motion: float


def suite(seed=391853):
    # Three independently instrumented sessions per stress stratum.
    settings = {
        "wet": (.55,.61,0.,-.07,.35,.53,1.,.58,False,.27,.17,12.,12.,.20,1.8,.065,.12,6,5.,.26),
        "motion": (.54,.60,0.,-.06,.36,.50,.98,.60,False,.36,.26,12.,13.,.19,1.75,.092,.25,4,7.,.56),
        "overlap": (.60,.67,0.,-.06,.35,.52,1.,.55,False,.25,.16,20.,19.,.29,1.65,.055,.08,4,9.,.30),
        "rapid": (.56,.63,.20,-.16,.37,.60,1.1,.74,True,.30,.21,15.,14.,.23,2.,.075,.15,4,6.,.35),
    }
    return [CohortSpec(3*i+j, f"{name}_{j}", name, seed+3*i+j, *args)
            for i,(name,args) in enumerate(settings.items()) for j in range(3)]


COHORT_SPECS = suite()
# RMS-orthonormal signed quadratures of four test carriers
H = np.array([[1.]])
for _ in range(3):
    H = np.block([[H,H],[H,-H]])
ROW, COL = np.divmod(np.arange(16),4)
PILOT = 2.25 * H[(ROW+2*COL)%5] @ _make_band_basis(np.array([31,37,43,49])) / np.sqrt(8.)
EDGES = np.argwhere(np.triu(abs(ROW[:,None]-ROW)+abs(COL[:,None]-COL)==1))


def contacts(rng, spec, n):
    # Random partial matchings. Conductive gel migration changes the layout.
    matrices = np.broadcast_to(np.eye(16),(n,2,16,16)).copy()
    for trial in matrices:
        for block in trial:
            left = spec.pairs
            for i,j in rng.permutation(EDGES):
                if block[i,i] == block[j,j] == 1:
                    h = rng.uniform(.13,.36)
                    block[i,i] = block[j,j] = 1-h
                    block[i,j] = block[j,i] = h
                    left -= 1
                    if not left:
                        break
    switch = rng.integers(4,13,(n,1,1,1))
    active = np.arange(16)[None,:,None,None] >= switch
    return np.where(active, matrices[:,1:2], matrices[:,:1]), active[...,0]


def _generate_maps(rng: np.random.Generator, n_trials: int, spec: CohortSpec) -> np.ndarray:
    """Generate (N, 16, 5) pre-contact individual sensor field maps, each column peak 1."""
    maps = np.empty((n_trials, N_ELEC, N_SRC), dtype=np.float64)
    for i in range(n_trials):
        best_M = None
        best_cond = 1e9
        for _attempt in range(40):
            M = np.empty((N_ELEC, N_SRC), dtype=np.float64)
            # Cortical centers: Left, Midline (slightly posterior), Right
            centers_x = [-0.68 + rng.normal(0, 0.06),
                         0.00 + rng.normal(0, 0.06),
                         0.68 + rng.normal(0, 0.06)]
            centers_y = [-0.20 + rng.normal(0, 0.08),
                         -0.42 + rng.normal(0, 0.08),
                         -0.20 + rng.normal(0, 0.08)]
            for m in range(3):
                sx = spec.sigma_cort * rng.uniform(0.90, 1.12)
                sy = spec.sigma_cort * rng.uniform(0.90, 1.12)
                dx = ELEC_X - centers_x[m]
                dy = ELEC_Y - centers_y[m]
                col = np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
                if spec.dipolar_lobe > 0.0:
                    ang = rng.uniform(0, 2.0 * np.pi)
                    ox = centers_x[m] + 0.95 * np.cos(ang)
                    oy = centers_y[m] + 0.95 * np.sin(ang)
                    lobe = np.exp(-0.5 * (((ELEC_X - ox) / (0.75 * sx)) ** 2 + ((ELEC_Y - oy) / (0.75 * sy)) ** 2))
                    col = col - spec.dipolar_lobe * lobe
                col = col / np.max(np.abs(col))
                if np.max(col) < 0.999:
                    col = -col
                M[:, m] = col

            # Col 3: Frontal ocular interference
            s_oc = spec.sigma_interf * rng.uniform(0.88, 1.14)
            w_l = rng.uniform(0.70, 1.30)
            w_r = rng.uniform(0.70, 1.30)
            y_oc = 1.04 + rng.normal(0, 0.05)
            col3 = (
                w_l * np.exp(-0.5 * (((ELEC_X + 0.42) / s_oc) ** 2 + ((ELEC_Y - y_oc) / s_oc) ** 2))
                + w_r * np.exp(-0.5 * (((ELEC_X - 0.42) / s_oc) ** 2 + ((ELEC_Y - y_oc) / s_oc) ** 2))
            )
            M[:, 3] = col3 / np.max(np.abs(col3))

            # Col 4: Temporal muscle interference (anterior-lateral temporal, asymmetric L/R)
            s_mu = spec.sigma_interf * rng.uniform(0.85, 1.14)
            if rng.random() < 0.5:
                wm_l, wm_r = rng.uniform(0.9, 1.4), rng.uniform(0.25, 0.75)
            else:
                wm_l, wm_r = rng.uniform(0.25, 0.75), rng.uniform(0.9, 1.4)
            y_mu = 0.28 + rng.normal(0, 0.14)
            col4 = (
                wm_l * np.exp(-0.5 * (((ELEC_X + 1.06) / s_mu) ** 2 + ((ELEC_Y - y_mu) / s_mu) ** 2))
                + wm_r * np.exp(-0.5 * (((ELEC_X - 1.06) / s_mu) ** 2 + ((ELEC_Y - y_mu) / s_mu) ** 2))
            )
            M[:, 4] = col4 / np.max(np.abs(col4))

            svals = np.linalg.svd(M, compute_uv=False)
            cond = float(svals[0] / max(svals[-1], 1e-12))
            if cond < best_cond:
                best_cond = cond
                best_M = M
            if cond < 11.5:
                break
        maps[i] = best_M

    maps32 = maps.astype(np.float32)
    peaks = np.max(np.abs(maps32), axis=1, keepdims=True)
    maps32 = (maps32 / peaks).astype(np.float32)
    return np.ascontiguousarray(maps32)


def _generate_latents(rng: np.random.Generator, n_trials: int, spec: CohortSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean (C, S) in float32 strictly obeying CONTRACT.md."""
    cov_s = np.array([
        [1.00, 0.65, 0.55, 0.35, 0.25, 0.20],
        [0.65, 1.00, 0.65, 0.25, 0.35, 0.25],
        [0.55, 0.65, 1.00, 0.20, 0.25, 0.35],
        [0.35, 0.25, 0.20, 1.00, 0.65, 0.55],
        [0.25, 0.35, 0.25, 0.65, 1.00, 0.65],
        [0.20, 0.25, 0.35, 0.55, 0.65, 1.00],
    ], dtype=np.float64) * (spec.s_std ** 2)
    L_s = np.linalg.cholesky(cov_s)
    S = spec.s_mean + rng.standard_normal((n_trials, N_FEAT)) @ L_s.T
    S = np.clip(S, -1.15, 1.15).astype(np.float32)

    C = np.zeros((n_trials, N_WINDOWS, N_FEAT), dtype=np.float64)
    w_grid = np.arange(N_WINDOWS, dtype=np.float64)
    active = (w_grid >= 3) & (w_grid <= 13)

    for i in range(n_trials):
        mode = int(rng.integers(0, 3))
        if mode == 0:
            spatial_w = np.array([1.0, rng.uniform(0.35, 0.70), rng.uniform(0.10, 0.45)])
        elif mode == 1:
            spatial_w = np.array([rng.uniform(0.10, 0.45), rng.uniform(0.35, 0.70), 1.0])
        else:
            spatial_w = np.array([rng.uniform(0.55, 0.90), 1.0, rng.uniform(0.55, 0.90)])

        depth_low = rng.uniform(spec.c_depth_lo, spec.c_depth_hi)
        depth_high = rng.uniform(spec.c_depth_lo * 0.90, spec.c_depth_hi * 1.05)

        if spec.fast_kinetics:
            w_on = rng.uniform(3.2, 6.2)
            dur = rng.uniform(2.5, 4.5)
            sharp = rng.uniform(1.5, 2.3)
        else:
            w_on = rng.uniform(3.5, 6.8)
            dur = rng.uniform(3.2, 5.6)
            sharp = rng.uniform(1.0, 1.6)

        u = (w_grid - w_on) / dur
        erd = np.where((u > 0.0) & (u < 1.0), np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** (1.0 / sharp), 0.0)
        u_hi = (w_grid - (w_on + rng.uniform(-0.35, 0.35))) / (dur * rng.uniform(0.88, 1.12))
        erd_hi = np.where((u_hi > 0.0) & (u_hi < 1.0), np.sin(np.pi * np.clip(u_hi, 0.0, 1.0)) ** (1.0 / sharp), 0.0)

        ers_low = np.zeros(N_WINDOWS, dtype=np.float64)
        ers_hi = np.zeros(N_WINDOWS, dtype=np.float64)
        if rng.random() < spec.rebound_prob:
            w_reb = min(w_on + dur - 0.3, 10.5)
            dur_reb = rng.uniform(2.2, 3.8)
            ur = (w_grid - w_reb) / dur_reb
            reb_env = np.where((ur > 0.0) & (ur < 1.0), np.sin(np.pi * np.clip(ur, 0.0, 1.0)), 0.0)
            ers_low = rng.uniform(0.10, 0.32) * reb_env
            ers_hi = rng.uniform(0.20, 0.52) * reb_env

        taper = np.where(active, np.sin(np.pi * np.clip((w_grid - 2.5) / 11.0, 0.0, 1.0)), 0.0)
        for m in range(3):
            jitter_l = rng.normal(0.0, 0.05) * taper * np.cos(rng.uniform(0.4, 1.1) * w_grid + rng.uniform(0, 2 * np.pi))
            C[i, :, m] = -depth_low * spatial_w[m] * erd + ers_low * spatial_w[m] + jitter_l
            jitter_h = rng.normal(0.0, 0.05) * taper * np.cos(rng.uniform(0.4, 1.1) * w_grid + rng.uniform(0, 2 * np.pi))
            C[i, :, 3 + m] = -depth_high * spatial_w[m] * erd_hi + ers_hi * spatial_w[m] + jitter_h

    C[:, [0, 1, 2, 14, 15], :] = 0.0
    C = np.clip(C, -1.6, 1.2).astype(np.float32)
    return np.ascontiguousarray(C), np.ascontiguousarray(S)


def _sample_unit_band_coeffs(rng: np.random.Generator, shape_prefix: Tuple[int, ...]) -> np.ndarray:
    """Sample (*shape_prefix, 10) unit-L2 real Fourier coefficients with random spectral shapes & phases."""
    spec_logits = rng.normal(0.0, 0.75, size=shape_prefix + (5,))
    amps = np.exp(spec_logits)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=shape_prefix + (5,))
    c_cos = amps * np.cos(phases)
    c_sin = amps * np.sin(phases)
    coeffs = np.empty(shape_prefix + (10,), dtype=np.float64)
    coeffs[..., 0::2] = c_cos
    coeffs[..., 1::2] = c_sin
    norms = np.linalg.norm(coeffs, axis=-1, keepdims=True)
    return coeffs / np.maximum(norms, 1e-12)


def generate_split(spec: CohortSpec, n_trials: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (eeg, maps, C, S) as C-order float32 arrays strictly obeying CONTRACT.md."""
    rng = np.random.default_rng(seed)
    maps = _generate_maps(rng, n_trials, spec)
    C, S = _generate_latents(rng, n_trials, spec)

    S64 = S.astype(np.float64)
    C64 = C.astype(np.float64)
    Z64 = S64[:, None, :] + np.exp(0.5 * S64[:, None, :]) * C64
    A = REF_RMS[None, None, :] * np.exp(Z64)

    c_cort_low = _sample_unit_band_coeffs(rng, (n_trials, N_WINDOWS, 3)) * A[:, :, :3, None]
    c_cort_high = _sample_unit_band_coeffs(rng, (n_trials, N_WINDOWS, 3)) * A[:, :, 3:, None]

    oc_low = spec.ocular_rms * np.exp(rng.normal(0.0, 0.35, (n_trials, N_WINDOWS)))
    oc_high = (0.45 * spec.ocular_rms) * np.exp(rng.normal(0.0, 0.35, (n_trials, N_WINDOWS)))
    mu_low = (0.55 * spec.muscle_rms) * np.exp(rng.normal(0.0, 0.35, (n_trials, N_WINDOWS)))
    mu_high = spec.muscle_rms * np.exp(rng.normal(0.0, 0.35, (n_trials, N_WINDOWS)))

    burst_oc = rng.random((n_trials, N_WINDOWS)) < spec.interf_burst_prob
    burst_mu = rng.random((n_trials, N_WINDOWS)) < spec.interf_burst_prob
    oc_low = np.where(burst_oc, oc_low * rng.uniform(1.6, 2.5, (n_trials, N_WINDOWS)), oc_low)
    oc_high = np.where(burst_oc, oc_high * rng.uniform(1.4, 2.1, (n_trials, N_WINDOWS)), oc_high)
    mu_low = np.where(burst_mu, mu_low * rng.uniform(1.5, 2.3, (n_trials, N_WINDOWS)), mu_low)
    mu_high = np.where(burst_mu, mu_high * rng.uniform(1.6, 2.6, (n_trials, N_WINDOWS)), mu_high)

    c_int_low = _sample_unit_band_coeffs(rng, (n_trials, N_WINDOWS, 2))
    c_int_low[:, :, 0, :] *= oc_low[:, :, None]
    c_int_low[:, :, 1, :] *= mu_low[:, :, None]

    c_int_high = _sample_unit_band_coeffs(rng, (n_trials, N_WINDOWS, 2))
    c_int_high[:, :, 0, :] *= oc_high[:, :, None]
    c_int_high[:, :, 1, :] *= mu_high[:, :, None]

    c_all_low = np.concatenate([c_cort_low, c_int_low], axis=2)
    c_all_high = np.concatenate([c_cort_high, c_int_high], axis=2)

    M64 = maps.astype(np.float64)
    elec_low = np.einsum("nem,nwmf->nwef", M64, c_all_low)
    elec_high = np.einsum("nem,nwmf->nwef", M64, c_all_high)
    # Unknown session filter program shared with the calibration subjects.
    hardware = np.random.default_rng(spec.seed * 10)
    # Counterbalance filter levels within each band to keep calibration
    # difficulty comparable across independent instrument programs.
    levels = np.array([-.16,-.07,.07,.16])
    tilt = hardware.permutation(levels)
    profile = np.stack([tilt, -tilt],axis=1)
    profile += hardware.uniform(-.03,.03,(4,2))
    cuts = [0,hardware.integers(3,6),hardware.integers(7,10),hardware.integers(11,14),16]
    f = np.exp(np.repeat(profile,np.diff(cuts),axis=0)).T[:,:,None,None]
    bridge, switched = contacts(rng,spec,n_trials)
    y_clean = bridge @ ((elec_low*f[0]) @ BASIS_LOW + (elec_high*f[1]) @ BASIS_HIGH + PILOT)

    tau = np.linspace(-1.0, 1.0, N_WINDOWS, dtype=np.float64)
    u0 = rng.normal(0.0, spec.log_g_static, (n_trials, 1, N_ELEC))
    u1 = rng.normal(0.0, spec.log_g_drift * 0.70, (n_trials, 1, N_ELEC)) * tau[None, :, None]
    u2 = rng.normal(0.0, spec.log_g_drift * 0.35, (n_trials, 1, N_ELEC)) * (tau[None, :, None] ** 2 - 1.0 / 3.0)
    u3 = rng.normal(0.0, spec.log_g_drift * 0.35, (n_trials, 1, N_ELEC)) * np.sin(np.pi * tau[None, :, None])
    log_g = u0 + u1 + u2 + u3
    log_g += rng.normal(0,.14,(n_trials,1,1))
    log_g += switched*rng.normal(0,.22,u0.shape)
    log_g += rng.normal(0,.055,log_g.shape)
    log_g += (np.arange(16)[None,:,None]>=rng.integers(3,14,(n_trials,1,1))) * rng.normal(0,.18,(n_trials,1,1))
    log_g = np.clip(log_g,-1.,1.)
    gains = np.exp(log_g)

    eeg = gains[:, :, :, None] * y_clean
    # Post-gain reference pickup and isolated electrode motion escape
    # broadband quality flags. Neither is present on the test carriers.
    for basis in [BASIS_LOW,BASIS_HIGH]:
        eeg += spec.reference * _sample_unit_band_coeffs(rng,(n_trials,16,1)) @ basis
    ii,ww = np.where(rng.random((n_trials,16)) < spec.motion)
    ee = rng.integers(16,size=len(ii))
    for basis in [BASIS_LOW,BASIS_HIGH]:
        bursts = _sample_unit_band_coeffs(rng,(len(ii),)) * rng.uniform(4,22,(len(ii),1))
        eeg[ii,ww,ee] += bursts @ basis
    eeg += rng.normal(0.0, spec.noise_sigma, size=eeg.shape)

    fault_mask = rng.random((n_trials, N_WINDOWS, N_ELEC)) < spec.fault_rate
    streak = fault_mask[:, :-1, :] & (rng.random((n_trials, N_WINDOWS - 1, N_ELEC)) < 0.35)
    fault_mask[:, 1:, :] |= streak
    if spec.fault_cluster_prob > 0.0:
        for i in range(n_trials):
            for w in range(N_WINDOWS):
                if rng.random() < spec.fault_cluster_prob * 0.12:
                    center_e = int(rng.integers(0, N_ELEC))
                    r0, c0 = divmod(center_e, 4)
                    n_clust = int(rng.integers(2, 5))
                    dists = np.hypot(ELEC_X - _X_GRID[c0], ELEC_Y - _Y_GRID[r0])
                    nbrs = np.argsort(dists)[:n_clust]
                    fault_mask[i, w, nbrs] = True

    for i in range(n_trials):
        for w in range(N_WINDOWS):
            bad_idx = np.flatnonzero(fault_mask[i, w])
            if bad_idx.size > 6:
                keep_bad = rng.choice(bad_idx, size=6, replace=False)
                fault_mask[i, w] = False
                fault_mask[i, w, keep_bad] = True

    bad_coords = np.argwhere(fault_mask)
    if bad_coords.size > 0:
        n_bad = bad_coords.shape[0]
        kinds = rng.random(n_bad)
        for idx_k in range(n_bad):
            i, w, e = bad_coords[idx_k]
            kind = kinds[idx_k]
            if kind < 0.35:
                dc = 0.0 if rng.random() < 0.5 else float(rng.normal(0.0, 4.0))
                eeg[i, w, e, :] = dc
            elif kind < 0.70:
                sig_art = float(rng.uniform(18.0, 70.0))
                eeg[i, w, e, :] = rng.normal(0.0, sig_art, size=N_SAMPLES)
            else:
                sig_art = float(rng.uniform(12.0, 50.0))
                art = rng.normal(0.0, sig_art, size=N_SAMPLES)
                j0 = int(rng.integers(20, 180))
                step = float(rng.choice([-1.0, 1.0]) * rng.uniform(40.0, 160.0))
                art[j0:] += step
                eeg[i, w, e, :] = art

    eeg32 = np.ascontiguousarray(eeg.astype(np.float32))
    return eeg32, maps, C, S


def generate_cohort(spec: CohortSpec, k_cal: int = CAL_TRIALS, b_query: int = QUERY_TRIALS) -> Dict[str, object]:
    """Generate disjoint calibration and query splits for one cohort."""
    cal_eeg, cal_maps, cal_C, cal_S = generate_split(spec, k_cal, seed=spec.seed * 10 + 1)
    q_eeg, q_maps, q_C, q_S = generate_split(spec, b_query, seed=spec.seed * 10 + 2)
    return {
        "spec": spec,
        "cal": (cal_eeg, cal_maps, cal_C, cal_S),
        "query_eeg": q_eeg,
        "query_maps": q_maps,
        "query_C": q_C,
        "query_S": q_S,
    }
