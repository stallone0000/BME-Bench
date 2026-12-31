"""Independent hidden phantom generator strictly implementing CONTRACT.md."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# Reference RMS vector R = (8, 8, 8, 5, 5, 5) microvolts.
REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)

# 12 hidden cohorts: 4 regimes x 3 cohorts, interleaved deterministically.
COHORT_SPECS: List[Tuple[str, int, int, float]] = [
    # (regime, regime_idx, seed, sigma_E)
    ("Wet", 0, 2870101, 1.72),
    ("Motion", 0, 2870201, 1.76),
    ("Overlap", 0, 2870301, 1.70),
    ("Rapid", 0, 2870401, 1.68),
    ("Wet", 1, 2870102, 1.84),
    ("Motion", 1, 2870202, 1.88),
    ("Overlap", 1, 2870302, 1.82),
    ("Rapid", 1, 2870402, 1.79),
    ("Wet", 2, 2870103, 1.95),
    ("Motion", 2, 2870203, 1.98),
    ("Overlap", 2, 2870303, 1.94),
    ("Rapid", 2, 2870403, 1.91),
]

# Precompute 4x4 electrode grid coordinates and adjacent edges.
_GRID_R = np.repeat(np.arange(4, dtype=np.float64), 4)
_GRID_C = np.tile(np.arange(4, dtype=np.float64), 4)

_ADJ_EDGES: List[Tuple[int, int]] = []
for _r in range(4):
    for _c in range(4):
        _u = 4 * _r + _c
        if _c + 1 < 4:
            _ADJ_EDGES.append((_u, _u + 1))
        if _r + 1 < 4:
            _ADJ_EDGES.append((_u, _u + 4))

_NEIGHBORS: List[List[int]] = [[] for _ in range(16)]
for _u, _v in _ADJ_EDGES:
    _NEIGHBORS[_u].append(_v)
    _NEIGHBORS[_v].append(_u)


def _build_bases() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact lower-band, upper-band, and pilot bases per CONTRACT.md."""
    j = np.arange(200, dtype=np.float64)

    def band_basis(freqs: Tuple[int, ...]) -> np.ndarray:
        B = np.empty((2 * len(freqs), 200), dtype=np.float64)
        for idx, k in enumerate(freqs):
            ang = 2.0 * np.pi * k * j / 200.0
            B[2 * idx] = np.cos(ang)
            B[2 * idx + 1] = np.sin(ang)
        return B

    B_lo = band_basis((8, 9, 10, 11, 12))
    B_hi = band_basis((18, 19, 20, 21, 22))

    # Sylvester Hadamard W: start from [1], replace with [[W,W],[W,-W]] 3 times -> 8x8.
    W = np.array([[1.0]], dtype=np.float64)
    for _ in range(3):
        W = np.block([[W, W], [W, -W]])

    V_pilot = band_basis((31, 37, 43, 49))  # 8 x 200
    scale = 2.25 * np.sqrt(2.0 / 8.0)
    P_coeff = np.empty((16, 8), dtype=np.float64)
    for e in range(16):
        r, c = divmod(e, 4)
        P_coeff[e] = scale * W[(r + 2 * c) % 5]
    return B_lo, B_hi, P_coeff, V_pilot


B_LO, B_HI, P_COEFF, V_PILOT = _build_bases()
PILOT_WAVEFORM = P_COEFF @ V_PILOT  # 16 x 200


@dataclass
class CohortData:
    regime: str
    regime_idx: int
    seed: int
    sigma_e: float
    eeg: np.ndarray        # (B, 16, 16, 200) float32
    maps: np.ndarray       # (B, 16, 5) float32
    C: np.ndarray          # (B, 16, 6) float32
    S: np.ndarray          # (B, 6) float32
    cal_eeg: np.ndarray    # (K, 16, 16, 200) float32
    cal_maps: np.ndarray   # (K, 16, 5) float32
    cal_C: np.ndarray      # (K, 16, 6) float32
    cal_S: np.ndarray      # (K, 6) float32


def _gauss2d(r0: float, c0: float, sr: float, sc: float) -> np.ndarray:
    return np.exp(-0.5 * (((_GRID_R - r0) / sr) ** 2 + ((_GRID_C - c0) / sc) ** 2))


def _sample_single_map(rng: np.random.Generator, regime: str) -> np.ndarray:
    """Sample a 16x5 nominal lead field [F, N] with unit absolute peak per column."""
    is_rapid = regime == "Rapid"
    is_overlap = regime == "Overlap"
    ones = np.ones((16, 1), dtype=np.float64)

    for _ in range(2000):
        M = np.empty((16, 5), dtype=np.float64)

        # Three broad sensorimotor fields with dipolar negative return lobes.
        neg_lo, neg_hi = (0.55, 0.88) if is_rapid else (0.18, 0.48)

        # Left cortical: left sensorimotor + right-side return lobe
        p0 = _gauss2d(rng.uniform(1.4, 2.5), rng.uniform(0.0, 0.35), rng.uniform(1.00, 1.30), rng.uniform(0.68, 0.88))
        n0 = _gauss2d(rng.uniform(0.3, 2.7), rng.uniform(2.5, 3.2), rng.uniform(1.00, 1.30), rng.uniform(0.75, 1.00))
        M[:, 0] = p0 - rng.uniform(neg_lo, neg_hi) * n0

        # Midline cortical: central strip + frontal or lateral return
        p1 = _gauss2d(rng.uniform(1.4, 2.5), rng.uniform(1.35, 1.65), rng.uniform(0.95, 1.25), rng.uniform(0.55, 0.74))
        if rng.random() < 0.5:
            n1 = _gauss2d(rng.uniform(-0.2, 0.2), rng.uniform(0.8, 2.2), rng.uniform(0.75, 1.00), rng.uniform(1.15, 1.50))
        else:
            n1 = 0.5 * (
                _gauss2d(1.9, -0.1, 1.0, 0.55)
                + _gauss2d(1.9, 3.1, 1.0, 0.55)
            )
        M[:, 1] = p1 - rng.uniform(neg_lo, neg_hi) * n1

        # Right cortical: right sensorimotor + left-side return lobe
        p2 = _gauss2d(rng.uniform(1.4, 2.5), rng.uniform(2.65, 3.0), rng.uniform(1.00, 1.30), rng.uniform(0.68, 0.88))
        n2 = _gauss2d(rng.uniform(0.3, 2.7), rng.uniform(-0.2, 0.5), rng.uniform(1.00, 1.30), rng.uniform(0.75, 1.00))
        M[:, 2] = p2 - rng.uniform(neg_lo, neg_hi) * n2

        # Frontal ocular (col 3) & temporal muscle (col 4).
        if is_overlap:
            oc = _gauss2d(rng.uniform(0.05, 0.50), rng.uniform(0.7, 2.3), rng.uniform(0.82, 1.10), rng.uniform(1.05, 1.40))
            oc = oc + rng.uniform(0.24, 0.42) * M[:, int(rng.integers(0, 3))]
            c_m = rng.uniform(-0.10, 0.25) if rng.integers(0, 2) else rng.uniform(2.75, 3.10)
            mu = _gauss2d(rng.uniform(0.8, 2.5), c_m, rng.uniform(0.82, 1.10), rng.uniform(0.60, 0.85))
            mu = mu + rng.uniform(0.22, 0.40) * M[:, 0 if c_m < 1.5 else 2]
        else:
            oc = _gauss2d(rng.uniform(-0.25, 0.20), rng.uniform(0.7, 2.3), rng.uniform(0.68, 0.92), rng.uniform(0.95, 1.30))
            c_m = rng.uniform(-0.25, 0.10) if rng.integers(0, 2) else rng.uniform(2.90, 3.25)
            mu = _gauss2d(rng.uniform(0.5, 2.6), c_m, rng.uniform(0.68, 0.92), rng.uniform(0.52, 0.74))
        M[:, 3] = oc
        M[:, 4] = mu

        M += rng.normal(0.0, 0.025, size=(16, 5))
        peaks = np.max(np.abs(M), axis=0)
        if np.any(peaks < 1e-6):
            continue
        M /= peaks[None, :]

        sv = np.linalg.svd(np.hstack([M, ones]), compute_uv=False)
        if sv[-1] < (0.44 if is_overlap else 0.50):
            continue

        F_n = M[:, :3] / np.linalg.norm(M[:, :3], axis=0, keepdims=True)
        N_n = M[:, 3:] / np.linalg.norm(M[:, 3:], axis=0, keepdims=True)
        cos_max = float(np.max(np.abs(F_n.T @ N_n)))
        if is_overlap:
            if cos_max < 0.54 or cos_max > 0.82:
                continue
        else:
            if cos_max > 0.68:
                continue
        if is_rapid:
            if float(np.max(np.min(M[:, :3], axis=0))) > -0.26:
                continue
        return M

    raise RuntimeError(f"Failed to sample valid lead field for regime={regime}")


def _sample_latents(rng: np.random.Generator, n_trials: int, regime: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample clean S (N, 6), C (N, 16, 6), and primary motor onset w_on (N,)."""
    is_rapid = regime == "Rapid"

    # Subject resting profiles S in [-1.0, 0.8].
    if is_rapid:
        base = rng.uniform(-0.52, 0.16, size=(n_trials, 1))
        band_off = rng.normal(0.0, 0.11, size=(n_trials, 2))
        chan_off = rng.normal(0.0, 0.11, size=(n_trials, 6))
        S = np.repeat(band_off, 3, axis=1) + base + chan_off
        S = np.clip(S, -0.88, 0.48)
    else:
        base = rng.uniform(-0.34, 0.54, size=(n_trials, 1))
        band_off = rng.normal(0.0, 0.14, size=(n_trials, 2))
        chan_off = rng.normal(0.0, 0.13, size=(n_trials, 6))
        S = np.repeat(band_off, 3, axis=1) + base + chan_off
        S = np.clip(S, -0.85, 0.78)

    C = np.zeros((n_trials, 16, 6), dtype=np.float64)
    w_on_primary = np.zeros(n_trials, dtype=np.int64)

    def make_pulse(start: int, dur: int, peak: float, sharp: bool) -> np.ndarray:
        env = np.zeros(16, dtype=np.float64)
        end = min(14, start + dur)
        length = end - start
        if length <= 0:
            return env
        if length == 1:
            env[start] = peak
        elif length == 2:
            env[start] = peak * 0.85
            env[start + 1] = peak * 0.90
        else:
            u = np.linspace(0.0, 1.0, length)
            shape = np.sin(np.pi * (0.12 + 0.76 * u))
            if sharp:
                shape = shape ** 0.80
            env[start:end] = peak * (shape / np.max(shape))
        return env

    for i in range(n_trials):
        # Motif: 0=left, 1=right, 2=midline, 3=bilateral-asym, 4=single-band-lo, 5=single-band-hi
        motif = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.24, 0.24, 0.16, 0.14, 0.11, 0.11]))
        dur_lo = int(rng.integers(3, 5)) if is_rapid else int(rng.integers(4, 7))
        dur_hi = int(rng.integers(3, 5)) if is_rapid else int(rng.integers(4, 7))
        max_start_lo = max(3, 13 - dur_lo)
        w_lo = int(rng.integers(3, min(8, max_start_lo) + 1))
        lat_shift = int(rng.integers(-1, 2)) if is_rapid else int(rng.integers(-2, 3))
        w_hi = int(np.clip(w_lo + lat_shift, 3, max(3, 13 - dur_hi)))
        w_on_primary[i] = w_lo

        # Spatial weights for the 3 cortical channels (left, midline, right).
        if motif == 0:
            sp = np.array([1.0, rng.uniform(0.0, 0.35), 0.0])
        elif motif == 1:
            sp = np.array([0.0, rng.uniform(0.0, 0.35), 1.0])
        elif motif == 2:
            sp = np.array([rng.uniform(0.0, 0.25), 1.0, rng.uniform(0.0, 0.25)])
        elif motif == 3:
            if rng.random() < 0.5:
                sp = np.array([1.0, rng.uniform(0.15, 0.55), rng.uniform(0.35, 0.70)])
            else:
                sp = np.array([rng.uniform(0.35, 0.70), rng.uniform(0.15, 0.55), 1.0])
        else:
            side = int(rng.integers(0, 3))
            sp = np.zeros(3)
            sp[side] = 1.0
            if side != 1 and rng.random() < 0.5:
                sp[1] = rng.uniform(0.15, 0.40)

        # Band weights.
        if motif == 4:
            bw_lo, bw_hi = 1.0, 0.0
        elif motif == 5:
            bw_lo, bw_hi = 0.0, 1.0
        else:
            bw_lo = rng.uniform(0.75, 1.15)
            bw_hi = rng.uniform(0.75, 1.15)

        amp_lo = -rng.uniform(0.55, 1.15) * bw_lo
        amp_hi = -rng.uniform(0.55, 1.15) * bw_hi

        env_lo = make_pulse(w_lo, dur_lo, amp_lo, is_rapid)
        env_hi = make_pulse(w_hi, dur_hi, amp_hi, is_rapid)

        # Optional post-suppression rebound within windows <= 13.
        if rng.random() < 0.55 and bw_lo > 0 and w_lo + dur_lo <= 12:
            rb_dur = int(rng.integers(1, 3)) if is_rapid else int(rng.integers(2, 4))
            env_lo += make_pulse(w_lo + dur_lo, rb_dur, rng.uniform(0.22, 0.68), is_rapid)
        if rng.random() < 0.60 and bw_hi > 0 and w_hi + dur_hi <= 12:
            rb_dur = int(rng.integers(1, 3)) if is_rapid else int(rng.integers(2, 4))
            env_hi += make_pulse(w_hi + dur_hi, rb_dur, rng.uniform(0.25, 0.72), is_rapid)

        for ch in range(3):
            if sp[ch] > 0:
                C[i, :, ch] += sp[ch] * env_lo
                C[i, :, 3 + ch] += sp[ch] * env_hi

        # Additional local single-band increase or decrease (including on less responsive side).
        if rng.random() < (0.20 if is_rapid else 0.30):
            d_loc = int(rng.integers(0, 6))
            loc_dur = int(rng.integers(3, 5))
            loc_start = int(rng.integers(3, 14 - loc_dur + 1))
            loc_peak = rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.42)
            C[i, :, d_loc] += make_pulse(loc_start, loc_dur, loc_peak, is_rapid)

        # Exact zeros at windows 0, 1, 2, 14, 15 and bounds [-1.4, 0.9].
        C[i, [0, 1, 2, 14, 15], :] = 0.0
        C[i] = np.clip(C[i], -1.38, 0.88)

    return S, C, w_on_primary


def _sample_cohort_f_b(rng: np.random.Generator) -> np.ndarray:
    """Cohort-shared band responses f_b of shape (2, 16) per CONTRACT.md."""
    e1 = int(rng.integers(3, 6))    # 3..5
    e2 = int(rng.integers(7, 10))   # 7..9
    e3 = int(rng.integers(11, 14))  # 11..13
    bounds = [0, e1, e2, e3, 16]

    nom_levels = np.array([-0.16, -0.07, 0.07, 0.16], dtype=np.float64)
    perm = rng.permutation(nom_levels)

    log_f = np.empty((2, 16), dtype=np.float64)
    for ep in range(4):
        s_w, e_w = bounds[ep], bounds[ep + 1]
        log_f[0, s_w:e_w] = perm[ep] + rng.uniform(-0.029, 0.029)
        log_f[1, s_w:e_w] = -perm[ep] + rng.uniform(-0.029, 0.029)
    return np.exp(log_f)


def _sample_disjoint_bridges(
    rng: np.random.Generator,
    n_pairs: int,
    h_lo: float,
    h_hi: float,
    persist_pairs: List[Tuple[int, int, float]] | None = None,
) -> List[Tuple[int, int, float]]:
    """Sample disjoint adjacent electrode pairs with h in [h_lo, h_hi]."""
    chosen: List[Tuple[int, int, float]] = []
    used = set()
    if persist_pairs:
        for u, v, h in persist_pairs:
            if u not in used and v not in used and len(chosen) < n_pairs:
                chosen.append((u, v, h))
                used.add(u)
                used.add(v)
    order = rng.permutation(len(_ADJ_EDGES))
    for idx in order:
        if len(chosen) >= n_pairs:
            break
        u, v = _ADJ_EDGES[int(idx)]
        if u not in used and v not in used:
            chosen.append((u, v, float(rng.uniform(h_lo, h_hi))))
            used.add(u)
            used.add(v)
    return chosen


def _bridges_to_matrix(pairs: List[Tuple[int, int, float]]) -> np.ndarray:
    L = np.eye(16, dtype=np.float64)
    for u, v, h in pairs:
        L[u, u] = 1.0 - h
        L[v, v] = 1.0 - h
        L[u, v] = h
        L[v, u] = h
    return L


def _sample_band_coeffs(rng: np.random.Generator, target_rms: np.ndarray) -> np.ndarray:
    """Generate (..., 10) Fourier coefficients with varying spectral shapes, random phases, exact RMS."""
    shape = target_rms.shape
    # Draw varying non-flat spectral profiles over the 5 integer frequencies.
    peak_idx = rng.integers(0, 5, size=shape + (1,))
    freq_grid = np.arange(5, dtype=np.float64).reshape((1,) * len(shape) + (5,))
    bw = rng.uniform(0.7, 2.2, size=shape + (1,))
    env = np.exp(-0.5 * ((freq_grid - peak_idx) / bw) ** 2) * rng.uniform(0.4, 1.6, size=shape + (5,))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=shape + (5,))
    cos_c = env * np.cos(phases)
    sin_c = env * np.sin(phases)
    coeffs = np.empty(shape + (10,), dtype=np.float64)
    coeffs[..., 0::2] = cos_c
    coeffs[..., 1::2] = sin_c
    cur_rms = np.sqrt(0.5 * np.sum(coeffs ** 2, axis=-1, keepdims=True))
    coeffs *= (target_rms[..., None] / np.maximum(cur_rms, 1e-12))
    return coeffs


def _sample_fault_mask(rng: np.random.Generator, regime: str) -> np.ndarray:
    """Sample boolean replacement fault mask (16 windows x 16 electrodes), <= 6 faults/window."""
    mask = np.zeros((16, 16), dtype=bool)
    is_motion = regime == "Motion"

    # Build persistent / clustered fault events, strictly capped at <= 6 electrodes per window.
    n_events = int(rng.integers(5, 10)) if is_motion else int(rng.integers(1, 5))
    for _ in range(n_events):
        w0 = int(rng.integers(0, 16))
        dur = int(rng.integers(2, 5)) if is_motion else int(rng.integers(1, 3))
        w1 = min(16, w0 + dur)
        e0 = int(rng.integers(0, 16))
        cluster = [e0]
        if rng.random() < (0.60 if is_motion else 0.30):
            nbrs = _NEIGHBORS[e0]
            cluster.append(int(nbrs[int(rng.integers(0, len(nbrs)))]))
            if is_motion and rng.random() < 0.30 and len(nbrs) > 1:
                c2 = int(nbrs[int(rng.integers(0, len(nbrs)))])
                if c2 not in cluster:
                    cluster.append(c2)
        for w in range(w0, w1):
            for e in cluster:
                if mask[w].sum() < 6:
                    mask[w, e] = True

    # In Motion, inject 1-2 severe burst windows hitting 5-6 faults to stress heavy dropout.
    if is_motion:
        for _ in range(int(rng.integers(1, 3))):
            wb = int(rng.integers(2, 14))
            target = int(rng.integers(5, 7))
            avail = np.flatnonzero(~mask[wb])
            need = max(0, target - int(mask[wb].sum()))
            if need > 0 and len(avail) >= need:
                mask[wb, rng.choice(avail, size=need, replace=False)] = True
    return mask


def generate_cohort(
    regime: str,
    regime_idx: int,
    seed: int,
    sigma_e: float,
    n_query: int = 512,
    n_cal: int = 96,
) -> CohortData:
    """Generate one complete independent cohort (query + calibration) with identical acquisition conditions."""
    rng = np.random.default_rng(seed)
    n_total = n_query + n_cal

    f_b = _sample_cohort_f_b(rng)  # (2, 16), shared across entire cohort including calibration.

    maps_all = np.empty((n_total, 16, 5), dtype=np.float32)
    for i in range(n_total):
        maps_all[i] = _sample_single_map(rng, regime).astype(np.float32)

    S_all, C_all, w_on_all = _sample_latents(rng, n_total, regime)
    S_f32 = S_all.astype(np.float32)
    C_f32 = C_all.astype(np.float32)

    # Recompute clean Z and A from exact float32 targets so targets match float32 contract cleanly.
    Z_all = S_f32.astype(np.float64)[:, None, :] + np.exp(0.5 * S_f32.astype(np.float64)[:, None, :]) * C_f32.astype(np.float64)
    A_all = REF_RMS[None, None, :] * np.exp(Z_all)  # (N, 16, 6)

    eeg_all = np.empty((n_total, 16, 16, 200), dtype=np.float32)

    is_wet = regime == "Wet"
    is_motion = regime == "Motion"
    is_overlap = regime == "Overlap"

    chunk_size = 64
    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        m = end - start

        # Preallocate frequency-domain sensor coefficients (m, 16, 16, 10) for lower/upper and (m, 16, 16, 8) for pilot.
        Y_lo_c = np.empty((m, 16, 16, 10), dtype=np.float64)
        Y_hi_c = np.empty((m, 16, 16, 10), dtype=np.float64)
        Y_pi_c = np.empty((m, 16, 16, 8), dtype=np.float64)
        fault_masks = np.zeros((m, 16, 16), dtype=bool)

        for local_i in range(m):
            ti = start + local_i
            M = maps_all[ti].astype(np.float64)
            F = M[:, :3]
            N_map = M[:, 3:]

            # 1. Posture-dependent artifact leakage H_w in [-0.52, 0.52]^(3x2).
            w_post = int(rng.integers(4, 13))  # 4..12 inclusive
            h_scale = 0.45 if is_overlap else 0.40
            H0 = rng.uniform(-h_scale, h_scale, size=(3, 2))
            H1 = H0.copy()
            persist_mask = rng.random((3, 2)) < 0.30
            if np.all(persist_mask):
                persist_mask[0, 0] = False
            H1[~persist_mask] = rng.uniform(-h_scale, h_scale, size=int((~persist_mask).sum()))
            # Ensure genuine posture change on non-persisting entries.
            if float(np.max(np.abs(H1 - H0))) < 0.16:
                r_j, c_j = int(rng.integers(0, 3)), int(rng.integers(0, 2))
                H1[r_j, c_j] = float(np.clip(-H0[r_j, c_j] + rng.choice([-0.22, 0.22]), -0.48, 0.48))
            walk = np.zeros((16, 3, 2), dtype=np.float64)
            walk[1:] = np.cumsum(rng.normal(0.0, 0.009, size=(15, 3, 2)), axis=0)
            H_w = np.empty((16, 3, 2), dtype=np.float64)
            H_w[:w_post] = H0[None, :, :]
            H_w[w_post:] = H1[None, :, :]
            H_w = np.clip(H_w + walk, -0.52, 0.52)

            # 2. Private log tilt t_w: at most one interval of 2..6 windows in 3..13, |lvl| in [0.115, 0.255], dev <= 0.018.
            t_w = np.zeros(16, dtype=np.float64)
            if rng.random() < 0.82:
                r_mode = rng.random()
                if r_mode < 0.22 and 3 <= w_post <= 11:
                    t_start = w_post
                elif r_mode < 0.44 and 3 <= int(w_on_all[ti]) <= 11:
                    t_start = int(w_on_all[ti])
                else:
                    t_start = int(rng.integers(3, 12))  # 3..11
                max_len = min(6, 14 - t_start)
                t_len = int(rng.integers(2, max_len + 1))
                t_sign = -1.0 if rng.random() < 0.5 else 1.0
                t_lvl = rng.uniform(0.115, 0.255)
                t_dev = rng.uniform(-0.018, 0.018, size=t_len)
                t_w[t_start : t_start + t_len] = t_sign * t_lvl + t_dev

            # 3. Conductive bridging L: piecewise constant across w_bridge in 4..12.
            w_bridge = int(rng.integers(4, 13))
            if is_wet:
                n_p0 = int(rng.integers(4, 7))  # 4..6 pairs
                n_p1 = int(rng.integers(4, 7))
                h_lo, h_hi = 0.20, 0.36
            else:
                n_p0 = int(rng.integers(1, 5))  # 1..4 pairs
                n_p1 = int(rng.integers(1, 5))
                h_lo, h_hi = 0.13, 0.33
            pairs0 = _sample_disjoint_bridges(rng, n_p0, h_lo, h_hi)
            n_keep = int(rng.integers(0, min(len(pairs0), 3) + 1))
            persist = pairs0[:n_keep]
            pairs1 = _sample_disjoint_bridges(rng, n_p1, h_lo, h_hi, persist_pairs=persist)
            L0 = _bridges_to_matrix(pairs0)
            L1 = _bridges_to_matrix(pairs1)

            # 4. Electrode gains g: ln(g) in [-1, 1], unknown mean, drift, offsets, jitter, bridge jump, common gain step.
            w_idx = np.arange(16, dtype=np.float64)[:, None]  # (16, 1)
            global_off = rng.uniform(-0.22, 0.22)
            elec_off = rng.uniform(-0.34, 0.34, size=(1, 16))
            drift_amp = rng.uniform(0.08, 0.22) if is_motion else rng.uniform(0.04, 0.14)
            drift_slope = rng.uniform(-drift_amp, drift_amp, size=(1, 16)) * ((w_idx - 7.5) / 7.5)
            drift_wave = rng.uniform(-0.05, 0.05, size=(1, 16)) * np.sin(2.0 * np.pi * w_idx / 16.0 + rng.uniform(0, 2 * np.pi, size=(1, 16)))
            jitter_sd = 0.022 if is_motion else 0.014
            jitter = rng.normal(0.0, jitter_sd, size=(16, 16))
            log_g = global_off + elec_off + drift_slope + drift_wave + jitter
            # Jump at bridge change
            bridge_jump_sd = 0.16 if (is_wet or is_motion) else 0.11
            log_g[w_bridge:] += rng.normal(0.0, bridge_jump_sd, size=(1, 16))
            # Independent common gain step at w_step in 3..13
            w_step = int(rng.integers(3, 14))
            step_mag = rng.uniform(0.16, 0.34) if is_motion else rng.uniform(0.10, 0.24)
            log_g[w_step:] += rng.choice([-1.0, 1.0]) * step_mag
            log_g = np.clip(log_g, -1.0, 1.0)
            g = np.exp(log_g)  # (16, 16)

            # 5. Source amplitudes: cortical A_all[ti] (16, 6) + nuisance (16, 2) per band.
            if is_overlap:
                nuis_lo = rng.uniform(6.5, 13.5, size=(16, 2))
                nuis_hi = rng.uniform(5.0, 11.0, size=(16, 2))
                burst_prob = 0.38
                burst_mult_lo, burst_mult_hi = 1.4, 2.0
            else:
                nuis_lo = rng.uniform(5.0, 11.0, size=(16, 2))
                nuis_hi = rng.uniform(4.0, 9.0, size=(16, 2))
                burst_prob = 0.28
                burst_mult_lo, burst_mult_hi = 1.4, 1.9

            # Multi-band interference bursts (ocular & muscle can burst in both bands at once).
            for s_idx in range(2):
                burst_w = rng.random(16) < burst_prob
                if np.any(burst_w):
                    mult = rng.uniform(burst_mult_lo, burst_mult_hi, size=int(burst_w.sum()))
                    nuis_lo[burst_w, s_idx] *= mult
                    # Most bursts hit both bands at once; some single-band.
                    hi_mult = np.where(rng.random(int(burst_w.sum())) < 0.80, mult * rng.uniform(0.85, 1.15, size=int(burst_w.sum())), 1.0)
                    nuis_hi[burst_w, s_idx] *= hi_mult

            rms_lo = np.concatenate([A_all[ti, :, :3], nuis_lo], axis=1)  # (16, 5)
            rms_hi = np.concatenate([A_all[ti, :, 3:], nuis_hi], axis=1)  # (16, 5)

            X_lo_c = _sample_band_coeffs(rng, rms_lo)  # (16, 5, 10)
            X_hi_c = _sample_band_coeffs(rng, rms_hi)  # (16, 5, 10)

            # 6. Apply [F, N + F H_w] and f_b * exp(s_b t_w) per window.
            # Notice [F, N + F H_w] @ [X_cort; X_nuis] = F @ (X_cort + H_w @ X_nuis) + N @ X_nuis.
            scale_lo = f_b[0] * np.exp(t_w)   # (16,)
            scale_hi = f_b[1] * np.exp(-t_w)  # (16,)

            eff_cort_lo = X_lo_c[:, :3, :] + np.einsum("wcn,wnk->wck", H_w, X_lo_c[:, 3:, :])
            eff_cort_hi = X_hi_c[:, :3, :] + np.einsum("wcn,wnk->wck", H_w, X_hi_c[:, 3:, :])

            S_lo = (np.einsum("ec,wck->wek", F, eff_cort_lo) + np.einsum("en,wnk->wek", N_map, X_lo_c[:, 3:, :])) * scale_lo[:, None, None]
            S_hi = (np.einsum("ec,wck->wek", F, eff_cort_hi) + np.einsum("en,wnk->wek", N_map, X_hi_c[:, 3:, :])) * scale_hi[:, None, None]

            # 7. Apply diag(g) L to (S_lo, S_hi, P_COEFF).
            L_S_lo = np.empty_like(S_lo)
            L_S_hi = np.empty_like(S_hi)
            L_P = np.empty((16, 16, 8), dtype=np.float64)

            L_S_lo[:w_bridge] = np.einsum("ef,wfk->wek", L0, S_lo[:w_bridge])
            L_S_lo[w_bridge:] = np.einsum("ef,wfk->wek", L1, S_lo[w_bridge:])
            L_S_hi[:w_bridge] = np.einsum("ef,wfk->wek", L0, S_hi[:w_bridge])
            L_S_hi[w_bridge:] = np.einsum("ef,wfk->wek", L1, S_hi[w_bridge:])
            L_P[:w_bridge] = (L0 @ P_COEFF)[None, :, :]
            L_P[w_bridge:] = (L1 @ P_COEFF)[None, :, :]

            Y_lo = g[:, :, None] * L_S_lo
            Y_hi = g[:, :, None] * L_S_hi
            Y_pi = g[:, :, None] * L_P

            # 8. Common pickup q: 5..9 uV RMS per band, added to all electrodes.
            q_lo_c = _sample_band_coeffs(rng, rng.uniform(5.0, 9.0, size=(16,)))  # (16, 10)
            q_hi_c = _sample_band_coeffs(rng, rng.uniform(5.0, 9.0, size=(16,)))  # (16, 10)
            Y_lo += q_lo_c[:, None, :]
            Y_hi += q_hi_c[:, None, :]

            # 9. Replacement fault mask (<= 6 electrodes/window).
            fmask = _sample_fault_mask(rng, regime)
            fault_masks[local_i] = fmask

            # 10. Isolated burst U on at most 1 electrode per window (4..22 uV RMS per band).
            u_prob = 0.60 if is_motion else 0.25
            for w in range(16):
                if rng.random() < u_prob:
                    clean_es = np.flatnonzero(~fmask[w])
                    e_u = int(clean_es[int(rng.integers(0, len(clean_es)))]) if len(clean_es) > 0 else int(rng.integers(0, 16))
                    u_lo_rms = rng.uniform(9.0, 22.0) if is_motion else rng.uniform(4.0, 18.0)
                    u_hi_rms = rng.uniform(9.0, 22.0) if is_motion else rng.uniform(4.0, 18.0)
                    Y_lo[w, e_u] += _sample_band_coeffs(rng, np.array(u_lo_rms))
                    Y_hi[w, e_u] += _sample_band_coeffs(rng, np.array(u_hi_rms))

            Y_lo_c[local_i] = Y_lo
            Y_hi_c[local_i] = Y_hi
            Y_pi_c[local_i] = Y_pi

        # Convert chunk from frequency coefficients to time domain + white noise E.
        Y_chunk = (
            np.einsum("mwek,kt->mwet", Y_lo_c, B_LO)
            + np.einsum("mwek,kt->mwet", Y_hi_c, B_HI)
            + np.einsum("mwek,kt->mwet", Y_pi_c, V_PILOT)
        )
        Y_chunk += rng.normal(0.0, sigma_e, size=Y_chunk.shape)

        # Apply replacement faults completely erasing Y (including pilot P) on masked rows.
        fault_locs = np.argwhere(fault_masks)
        for mi, wi, ei in fault_locs:
            ftype = int(rng.integers(0, 4))
            if ftype == 0:
                # Constant rail
                Y_chunk[mi, wi, ei, :] = rng.uniform(-90.0, 90.0)
            elif ftype == 1:
                # Constant + step artifact
                c0 = rng.uniform(-60.0, 60.0)
                step = rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 110.0)
                j0 = int(rng.integers(15, 185))
                Y_chunk[mi, wi, ei, :j0] = c0
                Y_chunk[mi, wi, ei, j0:] = c0 + step
            elif ftype == 2:
                # Broadband artifact with optional step
                sig = rng.uniform(18.0, 65.0)
                row = rng.normal(rng.uniform(-30.0, 30.0), sig, size=200)
                if rng.random() < 0.5:
                    j0 = int(rng.integers(15, 185))
                    row[j0:] += rng.choice([-1.0, 1.0]) * rng.uniform(20.0, 80.0)
                Y_chunk[mi, wi, ei, :] = row
            else:
                # Drift + broadband artifact
                sig = rng.uniform(12.0, 45.0)
                ramp = np.linspace(rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0), 200)
                Y_chunk[mi, wi, ei, :] = ramp + rng.normal(0.0, sig, size=200)

        eeg_all[start:end] = Y_chunk.astype(np.float32)

    # Split disjoint calibration (first n_cal) and query (remaining n_query) after random permutation.
    perm = rng.permutation(n_total)
    cal_idx = perm[:n_cal]
    qry_idx = perm[n_cal:]

    return CohortData(
        regime=regime,
        regime_idx=regime_idx,
        seed=seed,
        sigma_e=sigma_e,
        eeg=np.ascontiguousarray(eeg_all[qry_idx], dtype=np.float32),
        maps=np.ascontiguousarray(maps_all[qry_idx], dtype=np.float32),
        C=np.ascontiguousarray(C_f32[qry_idx], dtype=np.float32),
        S=np.ascontiguousarray(S_f32[qry_idx], dtype=np.float32),
        cal_eeg=np.ascontiguousarray(eeg_all[cal_idx], dtype=np.float32),
        cal_maps=np.ascontiguousarray(maps_all[cal_idx], dtype=np.float32),
        cal_C=np.ascontiguousarray(C_f32[cal_idx], dtype=np.float32),
        cal_S=np.ascontiguousarray(S_f32[cal_idx], dtype=np.float32),
    )
