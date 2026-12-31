"""Hidden EEG phantom generator strictly adhering to CONTRACT.md."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)
REGIMES = ("wet", "motion", "overlap", "rapid")
COHORTS_PER_REGIME = 3
N_WINDOWS = 16
N_ELEC = 16
N_SAMPLES = 200
K_CAL = 96
B_QUERY = 512
DEFAULT_BASE_SEED = 7331951

# All 24 orthogonal edges on the 4x4 electrode grid (e = 4*r + c)
GRID_EDGES: List[Tuple[int, int]] = []
for _r in range(4):
    for _c in range(4):
        _u = 4 * _r + _c
        if _c + 1 < 4:
            GRID_EDGES.append((_u, _u + 1))
        if _r + 1 < 4:
            GRID_EDGES.append((_u, _u + 4))


def _build_bases() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact pilot waveform P (16x200) and RMS-normalized cos/sin bases for bands 0 and 1."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(3):
        H = np.block([[H, H], [H, -H]])

    j = np.arange(N_SAMPLES, dtype=np.float64)
    pilot_freqs = (31, 37, 43, 49)
    V = np.empty((8, N_SAMPLES), dtype=np.float64)
    for idx, k in enumerate(pilot_freqs):
        ang = (2.0 * np.pi * k / N_SAMPLES) * j
        V[2 * idx] = np.cos(ang)
        V[2 * idx + 1] = np.sin(ang)

    scale = 2.25 * math.sqrt(2.0 / 8.0)
    P = np.empty((N_ELEC, N_SAMPLES), dtype=np.float64)
    for r in range(4):
        for c in range(4):
            e = 4 * r + c
            P[e] = scale * (H[(r + 2 * c) % 5] @ V)

    def band_basis(freqs: Tuple[int, ...]) -> np.ndarray:
        B = np.empty((2 * len(freqs), N_SAMPLES), dtype=np.float64)
        s2 = math.sqrt(2.0)
        for idx, k in enumerate(freqs):
            ang = (2.0 * np.pi * k / N_SAMPLES) * j
            B[2 * idx] = s2 * np.cos(ang)
            B[2 * idx + 1] = s2 * np.sin(ang)
        return B

    B_lo = band_basis((8, 9, 10, 11, 12))
    B_hi = band_basis((18, 19, 20, 21, 22))
    return P, B_lo, B_hi


PILOT_P, BASIS_LO, BASIS_HI = _build_bases()
GRID_RC = np.array([[e // 4, e % 4] for e in range(N_ELEC)], dtype=np.float64)


def _sample_matching(
    rng: np.random.Generator,
    n_pairs: int,
    carry_pairs: List[Tuple[int, int]] | None = None,
) -> List[Tuple[int, int]]:
    """Sample up to n_pairs disjoint adjacent electrode pairs on the 4x4 grid."""
    used = set()
    pairs: List[Tuple[int, int]] = []
    if carry_pairs:
        for u, v in carry_pairs:
            if u not in used and v not in used and len(pairs) < n_pairs:
                pairs.append((u, v))
                used.add(u)
                used.add(v)
    order = rng.permutation(len(GRID_EDGES))
    for idx in order:
        if len(pairs) >= n_pairs:
            break
        u, v = GRID_EDGES[idx]
        if u not in used and v not in used:
            pairs.append((u, v))
            used.add(u)
            used.add(v)
    return pairs


def _pairs_to_L(pairs: List[Tuple[int, int]], strengths: np.ndarray) -> np.ndarray:
    L = np.eye(N_ELEC, dtype=np.float64)
    for (u, v), h in zip(pairs, strengths):
        L[u, u] = 1.0 - h
        L[u, v] = h
        L[v, u] = h
        L[v, v] = 1.0 - h
    return L


def _sample_maps(rng: np.random.Generator, n_trials: int, regime: str) -> np.ndarray:
    """Generate individual 16x5 sensor lead fields with exact unit absolute peak per column."""
    maps = np.empty((n_trials, N_ELEC, 5), dtype=np.float64)
    r = GRID_RC[:, 0]
    c = GRID_RC[:, 1]
    ones = np.ones(N_ELEC, dtype=np.float64)

    for i in range(n_trials):
        best_M = None
        best_dist = 1e9
        for _ in range(7):
            M = np.empty((N_ELEC, 5), dtype=np.float64)
            if regime == "overlap":
                c_centers = [
                    (rng.uniform(1.5, 2.4), rng.uniform(0.25, 0.75)),
                    (rng.uniform(1.3, 2.3), rng.uniform(1.25, 1.75)),
                    (rng.uniform(1.5, 2.4), rng.uniform(2.25, 2.75)),
                ]
                sig_c = rng.uniform(0.85, 1.15, size=3)
                neg_prob = 0.75
                neg_amp_range = (0.30, 0.58)
            elif regime == "rapid":
                c_centers = [
                    (rng.uniform(1.4, 2.4), rng.uniform(0.25, 0.80)),
                    (rng.uniform(1.3, 2.4), rng.uniform(1.20, 1.80)),
                    (rng.uniform(1.4, 2.4), rng.uniform(2.20, 2.75)),
                ]
                sig_c = rng.uniform(0.85, 1.15, size=3)
                neg_prob = 1.0
                neg_amp_range = (0.48, 0.88)
            else:
                c_centers = [
                    (rng.uniform(1.4, 2.4), rng.uniform(0.20, 0.75)),
                    (rng.uniform(1.3, 2.4), rng.uniform(1.20, 1.80)),
                    (rng.uniform(1.4, 2.4), rng.uniform(2.25, 2.80)),
                ]
                sig_c = rng.uniform(0.90, 1.18, size=3)
                neg_prob = 0.70
                neg_amp_range = (0.28, 0.55)

            for s in range(3):
                r0, c0 = c_centers[s]
                d2 = (r - r0) ** 2 + (c - c0) ** 2
                col = np.exp(-0.5 * d2 / (sig_c[s] ** 2))
                if rng.random() < neg_prob:
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                    dist = rng.uniform(1.4, 2.2)
                    rn = np.clip(r0 + dist * math.sin(ang), 0.0, 3.0)
                    cn = np.clip(c0 + dist * math.cos(ang), 0.0, 3.0)
                    dn2 = (r - rn) ** 2 + (c - cn) ** 2
                    amp_n = rng.uniform(*neg_amp_range)
                    sig_n = rng.uniform(0.80, 1.15)
                    col = col - amp_n * np.exp(-0.5 * dn2 / (sig_n ** 2))
                col += rng.normal(0.0, 0.025, size=N_ELEC)
                if regime == "rapid" and rng.random() < 0.45:
                    col = -col
                M[:, s] = col / np.max(np.abs(col))

            # Column 3: frontal ocular interference
            if regime == "overlap":
                ro, co = rng.uniform(0.0, 0.55), rng.uniform(0.8, 2.2)
                so_r, so_c = rng.uniform(0.95, 1.35), rng.uniform(1.05, 1.50)
            else:
                ro, co = rng.uniform(-0.1, 0.30), rng.uniform(0.8, 2.2)
                so_r, so_c = rng.uniform(0.70, 1.00), rng.uniform(0.85, 1.30)
            col3 = np.exp(-0.5 * (((r - ro) / so_r) ** 2 + ((c - co) / so_c) ** 2))
            if rng.random() < 0.55:
                col3 -= rng.uniform(0.20, 0.50) * np.exp(-0.5 * ((r - 3.0) ** 2 + (c - co) ** 2) / 1.4)
            col3 += rng.normal(0.0, 0.02, size=N_ELEC)
            M[:, 3] = col3 / np.max(np.abs(col3))

            # Column 4: temporal muscle interference
            side = 0.0 if rng.random() < 0.5 else 3.0
            if regime == "overlap":
                rm = rng.uniform(1.0, 2.3)
                cm = side + (0.45 if side == 0.0 else -0.45) * rng.uniform(0.3, 1.0)
                sm_r, sm_c = rng.uniform(0.90, 1.25), rng.uniform(0.85, 1.20)
            else:
                rm = rng.uniform(1.0, 2.4)
                cm = side
                sm_r, sm_c = rng.uniform(0.75, 1.05), rng.uniform(0.65, 0.95)
            col4 = np.exp(-0.5 * (((r - rm) / sm_r) ** 2 + ((c - cm) / sm_c) ** 2))
            if rng.random() < 0.50:
                other_c = 3.0 - side
                sign_m = -1.0 if rng.random() < 0.65 else 1.0
                col4 += sign_m * rng.uniform(0.25, 0.60) * np.exp(
                    -0.5 * (((r - rm) / sm_r) ** 2 + ((c - other_c) / sm_c) ** 2)
                )
            col4 += rng.normal(0.0, 0.02, size=N_ELEC)
            M[:, 4] = col4 / np.max(np.abs(col4))

            H = np.column_stack([M, ones])
            G = H.T @ H
            try:
                invG = np.linalg.inv(G)
                kmax = float(np.sqrt(np.max(np.diag(invG)[:3])))
            except np.linalg.LinAlgError:
                continue

            if regime == "overlap":
                target_lo, target_hi = 0.64, 0.86
            elif regime == "wet":
                target_lo, target_hi = 0.72, 0.96
            elif regime == "rapid":
                target_lo, target_hi = 0.58, 0.80
            else:
                target_lo, target_hi = 0.60, 0.82

            mid = 0.5 * (target_lo + target_hi)
            if abs(kmax - mid) < best_dist:
                best_dist = abs(kmax - mid)
                best_M = M

            if target_lo <= kmax <= target_hi:
                best_M = M
                break
        maps[i] = best_M
    return maps


def _sample_latents(rng: np.random.Generator, n_trials: int, regime: str) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean (C, S) strictly obeying CONTRACT.md."""
    S = np.empty((n_trials, 6), dtype=np.float64)
    C = np.zeros((n_trials, N_WINDOWS, 6), dtype=np.float64)

    for i in range(n_trials):
        if regime == "rapid":
            base = rng.uniform(-0.50, -0.12)
            band_off = rng.uniform(-0.15, 0.15, size=2)
            spatial_off = rng.normal(0.0, 0.15, size=6)
        else:
            base = rng.uniform(-0.28, 0.18)
            band_off = rng.uniform(-0.15, 0.15, size=2)
            spatial_off = rng.normal(0.0, 0.15, size=6)
        s_i = base + np.repeat(band_off, 3) + spatial_off
        S[i] = np.clip(s_i, -1.00, 0.80)

        mode = rng.choice(["left", "right", "central", "bilateral", "weak"], p=[0.30, 0.30, 0.16, 0.14, 0.10])
        w_grid = np.arange(N_WINDOWS, dtype=np.float64)

        if regime == "rapid":
            onset = rng.uniform(3.8, 9.8)
            width = rng.uniform(0.78, 1.32)
            peak_supp = rng.uniform(0.52, 1.00) if mode != "weak" else rng.uniform(0.0, 0.16)
        else:
            onset = rng.uniform(4.0, 9.2)
            width = rng.uniform(1.15, 2.15)
            peak_supp = rng.uniform(0.54, 1.04) if mode != "weak" else rng.uniform(0.0, 0.15)

        dt = w_grid - onset
        sig_l = width * rng.uniform(0.60, 0.90)
        sig_r = width * rng.uniform(0.75, 1.20)
        env = np.where(dt < 0, np.exp(-0.5 * (dt / sig_l) ** 2), np.exp(-0.5 * (dt / sig_r) ** 2))
        env[:3] = 0.0
        env[14:] = 0.0
        env = np.where(env < 0.025, 0.0, env)
        if np.max(env) > 0:
            env = env / np.max(env)

        reb_env = np.zeros(N_WINDOWS, dtype=np.float64)
        reb_center = onset + width * rng.uniform(1.4, 2.2)
        if reb_center <= 12.8 and rng.random() < 0.70 and mode != "weak":
            reb_w = rng.uniform(0.60, 1.10) if regime == "rapid" else rng.uniform(0.90, 1.55)
            reb_env = np.exp(-0.5 * ((w_grid - reb_center) / reb_w) ** 2)
            reb_env[:3] = 0.0
            reb_env[14:] = 0.0
            reb_env = np.where(reb_env < 0.03, 0.0, reb_env)

        if mode == "left":
            w_sp = np.array([1.0, rng.uniform(0.15, 0.45), rng.uniform(0.0, 0.12)])
        elif mode == "right":
            w_sp = np.array([rng.uniform(0.0, 0.12), rng.uniform(0.15, 0.45), 1.0])
        elif mode == "central":
            w_sp = np.array([rng.uniform(0.10, 0.38), 1.0, rng.uniform(0.10, 0.38)])
        elif mode == "bilateral":
            w_sp = np.array([rng.uniform(0.65, 1.0), rng.uniform(0.30, 0.65), rng.uniform(0.65, 1.0)])
        else:
            w_sp = rng.uniform(0.0, 0.4, size=3)

        lo_scale = rng.uniform(0.82, 1.12)
        hi_scale = rng.uniform(0.75, 1.08)
        reb_amp_lo = rng.uniform(0.08, 0.28)
        reb_amp_hi = rng.uniform(0.18, 0.48)

        # Independent band/channel timing shift + secondary variability inside windows 3..13
        hi_shift = int(rng.choice([-1, 0, 0, 1]))
        env_hi = np.roll(env, hi_shift)
        env_hi[:3] = 0.0
        env_hi[14:] = 0.0

        active_w = np.zeros(N_WINDOWS, dtype=np.float64)
        active_w[3:14] = 1.0
        var_std = 0.030 if regime == "rapid" else 0.032

        for k in range(3):
            c_lo = -peak_supp * lo_scale * w_sp[k] * env + reb_amp_lo * w_sp[k] * reb_env
            c_hi = -peak_supp * hi_scale * w_sp[k] * env_hi + reb_amp_hi * w_sp[k] * reb_env
            # Add realistic non-template variability on windows 3..13 (preserving quiet zeros on inactive channels)
            if w_sp[k] > 0.20:
                c_lo += rng.normal(0.0, var_std, size=N_WINDOWS) * active_w
                c_hi += rng.normal(0.0, var_std, size=N_WINDOWS) * active_w
            C[i, :, k] = c_lo
            C[i, :, k + 3] = c_hi

        # Temporal dissociation can be local to a single band, including
        # on the less active side during recovery from a broad response.
        if rng.random() < (0.64 if regime == "rapid" else 0.45):
            band = rng.integers(2)
            focus = rng.integers(3)
            center = rng.uniform(4, 12)
            duration = rng.uniform(.55, 1.45)
            side = rng.uniform(.0, .22, 3)
            side[focus] = 1.
            height = rng.uniform(.22, .58) * rng.choice([-1., 1.])
            event = height * np.exp(-.5*((w_grid-center)/duration)**2)
            C[i, :, 3*band:3*band+3] += event[:, None] * side
        C[i, :3, :] = 0.0
        C[i, 14:, :] = 0.0
        C[i] = np.clip(C[i], -1.40, 0.90)

    return C, S


def _sample_cohort_band_response(rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    """Generate cohort-shared f_b of shape (2, 16) strictly obeying CONTRACT.md."""
    e1 = int(rng.integers(3, 6))
    e2 = int(rng.integers(7, 10))
    e3 = int(rng.integers(11, 14))
    starts = [0, e1, e2, e3]
    ends = [e1, e2, e3, N_WINDOWS]

    nominal = np.array([-0.16, -0.07, 0.07, 0.16], dtype=np.float64)
    perm = rng.permutation(nominal)
    dev_lo = rng.uniform(-0.03, 0.03, size=4)
    dev_hi = rng.uniform(-0.03, 0.03, size=4)

    log_f = np.empty((2, N_WINDOWS), dtype=np.float64)
    for ep in range(4):
        log_f[0, starts[ep]:ends[ep]] = perm[ep] + dev_lo[ep]
        log_f[1, starts[ep]:ends[ep]] = -perm[ep] + dev_hi[ep]
    f_b = np.exp(log_f)
    meta = {"starts": starts, "perm": perm.tolist()}
    return f_b, meta


def _synthesize_band_waveforms(
    rng: np.random.Generator,
    basis: np.ndarray,
    rms_targets: np.ndarray,
) -> np.ndarray:
    shape = rms_targets.shape
    freq_w = rng.uniform(0.3, 1.5, size=shape + (5,))
    w10 = np.repeat(freq_w, 2, axis=-1)
    coeffs = rng.standard_normal(size=shape + (10,)) * w10
    norms = np.sqrt(np.sum(coeffs ** 2, axis=-1, keepdims=True))
    norms = np.maximum(norms, 1e-12)
    coeffs = coeffs / norms * rms_targets[..., None]
    return coeffs @ basis


def _sample_gains(
    rng: np.random.Generator,
    regime: str,
    w_bridge: int,
    bridged_mask: np.ndarray,
) -> np.ndarray:
    """Generate per-window electrode gains g (16, 16) with ln(g) strictly in [-1, 1]."""
    w = np.arange(N_WINDOWS, dtype=np.float64)[:, None]
    w_norm = (w - 7.5) / 7.5

    if regime == "motion":
        base_level = rng.uniform(-0.28, 0.28)
        elec_off = rng.uniform(-0.22, 0.22, size=(1, N_ELEC))
        drift_slope = rng.uniform(-0.16, 0.16, size=(1, N_ELEC))
        drift_quad = rng.uniform(-0.07, 0.07, size=(1, N_ELEC))
        jitter_std = 0.022
        bridge_jump_scale = 0.16
        common_step_mag = rng.uniform(0.15, 0.30) * rng.choice([-1.0, 1.0])
    elif regime == "wet":
        base_level = rng.uniform(-0.26, 0.26)
        elec_off = rng.uniform(-0.20, 0.20, size=(1, N_ELEC))
        drift_slope = rng.uniform(-0.12, 0.12, size=(1, N_ELEC))
        drift_quad = rng.uniform(-0.05, 0.05, size=(1, N_ELEC))
        jitter_std = 0.017
        bridge_jump_scale = 0.18
        common_step_mag = rng.uniform(0.08, 0.20) * rng.choice([-1.0, 1.0])
    else:
        base_level = rng.uniform(-0.24, 0.24)
        elec_off = rng.uniform(-0.18, 0.18, size=(1, N_ELEC))
        drift_slope = rng.uniform(-0.10, 0.10, size=(1, N_ELEC))
        drift_quad = rng.uniform(-0.04, 0.04, size=(1, N_ELEC))
        jitter_std = 0.015
        bridge_jump_scale = 0.10
        common_step_mag = rng.uniform(0.08, 0.18) * rng.choice([-1.0, 1.0])

    log_g = base_level + elec_off + drift_slope * w_norm + drift_quad * (w_norm ** 2)
    log_g += rng.normal(0.0, jitter_std, size=(N_WINDOWS, N_ELEC))

    jump_vec = rng.normal(0.0, bridge_jump_scale, size=(1, N_ELEC)) * (0.4 + 0.6 * bridged_mask[None, :])
    log_g[w_bridge:, :] += jump_vec

    w_step = int(rng.integers(3, 14))
    log_g[w_step:, :] += common_step_mag

    log_g = np.clip(log_g, -0.92, 0.92)
    return np.exp(log_g)


def _sample_fault_mask(rng: np.random.Generator, regime: str) -> np.ndarray:
    mask = np.zeros((N_WINDOWS, N_ELEC), dtype=bool)
    if regime == "motion":
        n_events = int(rng.integers(4, 8))
        cluster_p = 0.65
        persist_max = 3
    elif regime == "wet":
        n_events = int(rng.integers(2, 5))
        cluster_p = 0.50
        persist_max = 3
    else:
        n_events = int(rng.integers(2, 5))
        cluster_p = 0.40
        persist_max = 2

    for _ in range(n_events):
        w0 = int(rng.integers(0, N_WINDOWS))
        dur = int(rng.integers(1, persist_max + 1))
        e0 = int(rng.integers(0, N_ELEC))
        elecs = [e0]
        if rng.random() < cluster_p:
            r0, c0 = e0 // 4, e0 % 4
            nbrs = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < 4 and 0 <= cc < 4:
                    nbrs.append(4 * rr + cc)
            k_add = int(rng.integers(1, min(3, len(nbrs) + 1)))
            elecs.extend(rng.choice(nbrs, size=k_add, replace=False).tolist())
        for w in range(w0, min(N_WINDOWS, w0 + dur)):
            for e in elecs:
                if np.sum(mask[w]) < 6:
                    mask[w, e] = True
    return mask


def _generate_replacement_row(rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["const", "const_step", "broadband", "broadband_step"], p=[0.25, 0.20, 0.30, 0.25])
    if kind == "const":
        return np.full(N_SAMPLES, rng.uniform(-120.0, 120.0), dtype=np.float64)
    if kind == "const_step":
        y = np.full(N_SAMPLES, rng.uniform(-100.0, 100.0), dtype=np.float64)
        t0 = int(rng.integers(25, 175))
        y[t0:] = rng.uniform(-100.0, 100.0)
        return y
    raw = rng.normal(0.0, rng.uniform(15.0, 80.0), size=N_SAMPLES)
    drift = np.cumsum(rng.normal(0.0, rng.uniform(1.5, 6.0), size=N_SAMPLES))
    y = raw + drift - np.mean(drift) + rng.uniform(-40.0, 40.0)
    if kind == "broadband_step":
        t0 = int(rng.integers(25, 175))
        y[t0:] += rng.uniform(40.0, 140.0) * rng.choice([-1.0, 1.0])
    return y


def _session_artifacts(rng, regime, response):
    # Nuisance fields can rotate into the cortical span as the head moves.
    # A posture change need not move the electrical bridges.
    scale = {"wet": .24, "motion": .29, "rapid": .19, "overlap": .21}[regime]
    switch = rng.integers(4, 13)
    segment = (np.arange(16) >= switch).astype(int)
    offset = rng.normal(size=(2, 3, 2))
    # Some components persist through the change of posture.
    keep = rng.random((3, 2)) < .23
    offset[1, keep] = offset[0, keep]
    wander = rng.normal(0, .009, (16,3,2)).cumsum(axis=0)
    leak = np.clip(scale * offset[segment] + wander, -.52, .52)

    # Individual, transient equalizer reconfiguration. Its onset can
    # coincide with a change in posture or the onset of motor activity.
    tilt = np.zeros(16)
    if rng.random() < .87:
        start = rng.integers(3, 12)
        if rng.random() < .33:
            start = min(11, switch)
        elif rng.random() < .45:
            start = int(np.clip((-response).sum(-1).argmax()-1, 3, 11))
        end = min(start + rng.integers(2, 7), 14)
        level = rng.uniform(.115, .255) * rng.choice([-1., 1.])
        tilt[start:end] = level + rng.uniform(-.018, .018, end-start)
    return leak, tilt


def _generate_trials(
    rng: np.random.Generator,
    n_trials: int,
    regime: str,
    f_b: np.ndarray,
    sigma_e: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    maps = _sample_maps(rng, n_trials, regime)
    C, S = _sample_latents(rng, n_trials, regime)
    Z = S[:, None, :] + np.exp(0.5 * S[:, None, :]) * C
    A_cort = REF_RMS[None, None, :] * np.exp(Z)

    eeg = np.empty((n_trials, N_WINDOWS, N_ELEC, N_SAMPLES), dtype=np.float32)

    for i in range(n_trials):
        M = maps[i]
        if regime == "overlap":
            i_lo = rng.uniform(8.0, 19.0, size=(N_WINDOWS, 2))
            i_hi = rng.uniform(6.0, 16.0, size=(N_WINDOWS, 2))
            burst_p = 0.25
        else:
            i_lo = rng.uniform(3.5, 11.0, size=(N_WINDOWS, 2))
            i_hi = rng.uniform(2.5, 9.0, size=(N_WINDOWS, 2))
            burst_p = 0.14
        burst_mask = rng.random((N_WINDOWS, 2)) < burst_p
        burst_mult = rng.uniform(1.8, 3.0, size=(N_WINDOWS, 2))
        i_lo = np.where(burst_mask, i_lo * burst_mult, i_lo)
        i_hi = np.where(burst_mask, i_hi * burst_mult, i_hi)

        rms_lo = np.concatenate([A_cort[i, :, :3], i_lo], axis=-1)
        rms_hi = np.concatenate([A_cort[i, :, 3:], i_hi], axis=-1)

        X_lo = _synthesize_band_waveforms(rng, BASIS_LO, rms_lo)
        X_hi = _synthesize_band_waveforms(rng, BASIS_HI, rms_hi)

        leak, tilt = _session_artifacts(rng, regime, C[i])
        actual = np.broadcast_to(M, (16,16,5)).copy()
        actual[:, :, 3:] += M[:, :3] @ leak
        response = f_b * np.exp(np.stack((tilt, -tilt)))
        X_mix = response[0, :, None, None] * X_lo + response[1, :, None, None] * X_hi
        sensor_pre = actual @ X_mix + PILOT_P

        w_bridge = int(rng.integers(4, 13))
        if regime == "wet":
            n_pre = int(rng.integers(4, 7))
            n_post = int(rng.integers(4, 7))
            h_lo_b, h_hi_b = 0.19, 0.36
        elif regime == "motion":
            n_pre = int(rng.integers(1, 5))
            n_post = int(rng.integers(2, 6))
            h_lo_b, h_hi_b = 0.14, 0.34
        else:
            n_pre = int(rng.integers(1, 4))
            n_post = int(rng.integers(1, 5))
            h_lo_b, h_hi_b = 0.13, 0.32

        pairs_pre = _sample_matching(rng, n_pre)
        h_pre = rng.uniform(h_lo_b, h_hi_b, size=len(pairs_pre))
        keep_n = int(rng.integers(0, len(pairs_pre) + 1)) if pairs_pre else 0
        carry = [pairs_pre[idx] for idx in rng.choice(len(pairs_pre), size=keep_n, replace=False)] if keep_n > 0 else []
        pairs_post = _sample_matching(rng, n_post, carry_pairs=carry)
        h_post = rng.uniform(h_lo_b, h_hi_b, size=len(pairs_post))
        pre_map = {p: h for p, h in zip(pairs_pre, h_pre)}
        for idx_p, p in enumerate(pairs_post):
            if p in pre_map and rng.random() < 0.6:
                h_post[idx_p] = pre_map[p]

        L_pre = _pairs_to_L(pairs_pre, h_pre)
        L_post = _pairs_to_L(pairs_post, h_post)

        bridged_mask = np.zeros(N_ELEC, dtype=np.float64)
        for u, v in set(pairs_pre) | set(pairs_post):
            bridged_mask[u] = 1.0
            bridged_mask[v] = 1.0

        g = _sample_gains(rng, regime, w_bridge, bridged_mask)

        Y = np.empty((N_WINDOWS, N_ELEC, N_SAMPLES), dtype=np.float64)
        Y[:w_bridge] = g[:w_bridge, :, None] * L_pre @ sensor_pre[:w_bridge]
        Y[w_bridge:] = g[w_bridge:, :, None] * L_post @ sensor_pre[w_bridge:]

        if regime == "overlap":
            q_lo_rms = rng.uniform(6.5, 9.0, size=(N_WINDOWS,))
            q_hi_rms = rng.uniform(6.5, 9.0, size=(N_WINDOWS,))
        else:
            q_lo_rms = rng.uniform(5.0, 9.0, size=(N_WINDOWS,))
            q_hi_rms = rng.uniform(5.0, 9.0, size=(N_WINDOWS,))
        q_wave = _synthesize_band_waveforms(rng, BASIS_LO, q_lo_rms) + _synthesize_band_waveforms(rng, BASIS_HI, q_hi_rms)
        Y += q_wave[:, None, :]

        u_prob = 0.55 if regime == "motion" else (0.28 if regime == "wet" else 0.22)
        for w in range(N_WINDOWS):
            if rng.random() < u_prob:
                e_u = int(rng.integers(0, N_ELEC))
                if regime == "motion":
                    u_lo_r = np.array(rng.uniform(8.0, 22.0))
                    u_hi_r = np.array(rng.uniform(8.0, 22.0))
                else:
                    u_lo_r = np.array(rng.uniform(4.0, 18.0))
                    u_hi_r = np.array(rng.uniform(4.0, 18.0))
                Y[w, e_u] += _synthesize_band_waveforms(rng, BASIS_LO, u_lo_r) + _synthesize_band_waveforms(rng, BASIS_HI, u_hi_r)

        Y += rng.normal(0.0, sigma_e, size=(N_WINDOWS, N_ELEC, N_SAMPLES))

        fmask = _sample_fault_mask(rng, regime)
        for w in range(N_WINDOWS):
            fault_elecs = np.flatnonzero(fmask[w])
            for e in fault_elecs:
                Y[w, e] = _generate_replacement_row(rng)

        eeg[i] = Y.astype(np.float32)

    return (
        np.ascontiguousarray(eeg, dtype=np.float32),
        np.ascontiguousarray(maps.astype(np.float32), dtype=np.float32),
        np.ascontiguousarray(C.astype(np.float32), dtype=np.float32),
        np.ascontiguousarray(S.astype(np.float32), dtype=np.float32),
    )


def generate_cohort(cohort_idx: int, base_seed: int = DEFAULT_BASE_SEED) -> Dict:
    regime_idx = cohort_idx // COHORTS_PER_REGIME
    rep_idx = cohort_idx % COHORTS_PER_REGIME
    regime = REGIMES[regime_idx]
    seed = base_seed + 1009 * cohort_idx + 7919 * (regime_idx + 1)
    rng = np.random.default_rng(seed)

    f_b, fb_meta = _sample_cohort_band_response(rng)
    # Stratified amplifier noise levels across replicate sessions.
    lower = {"rapid": 1.80, "motion": 1.75}.get(regime, 1.65)
    upper = {"rapid": 2.00, "motion": 1.98}.get(regime, 1.95)
    sigma_e = lower + (upper-lower) * (rep_idx + rng.random()) / 3

    cal_eeg, cal_maps, cal_C, cal_S = _generate_trials(rng, K_CAL, regime, f_b, sigma_e)
    q_eeg, q_maps, q_C, q_S = _generate_trials(rng, B_QUERY, regime, f_b, sigma_e)

    assert np.any(q_C < -0.35), f"Cohort {cohort_idx} missing suppressed targets"
    assert np.any(np.abs(q_C[:, 3:14, :]) < 0.05), f"Cohort {cohort_idx} missing quiet targets"
    assert np.all(q_C[:, [0, 1, 2, 14, 15], :] == 0.0)
    assert np.all(cal_C[:, [0, 1, 2, 14, 15], :] == 0.0)

    return {
        "cohort_idx": cohort_idx,
        "regime": regime,
        "rep_idx": rep_idx,
        "sigma_e": sigma_e,
        "fb_meta": fb_meta,
        "q_eeg": q_eeg,
        "q_maps": q_maps,
        "q_C": q_C,
        "q_S": q_S,
        "cal_eeg": cal_eeg,
        "cal_maps": cal_maps,
        "cal_C": cal_C,
        "cal_S": cal_S,
    }
