"""Independent blind biophysical workload generator for helix-pair CTMC verification."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

N_EVAL = 21
M_EVAL = 20
N_PAIRS = 3200
N_REGIMES = 6
WINDOWS_PER_REGIME = 144
TOTAL_WINDOWS = 864

# 37 transmembrane residue positions (206..242), with realistic Glycine positions (missing side chain)
_GLY_MASK = np.zeros(37, dtype=bool)
_GLY_MASK[[4, 8, 15, 19, 27, 32]] = True

# Master independent seed (fixed deterministic RNG tree)
_MASTER_SEED = 176503981


def _laplacian_pattern(n: int, m: int):
    r_idx, c_idx = [], []
    for i in range(1, n - 1):
        for j in range(m):
            idx = (i - 1) * m + j
            jm = (j - 1) % m
            jp = (j + 1) % m
            r_idx.append(idx)
            c_idx.append(idx)
            if i > 1:
                r_idx.append(idx)
                c_idx.append((i - 2) * m + j)
            if i < n - 2:
                r_idx.append(idx)
                c_idx.append(i * m + j)
            r_idx.append(idx)
            c_idx.append((i - 1) * m + jm)
            r_idx.append(idx)
            c_idx.append((i - 1) * m + jp)
    return np.asarray(r_idx, dtype=np.int32), np.asarray(c_idx, dtype=np.int32)


_PAT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def solve_ctmc(F: np.ndarray, Dr: np.ndarray, Dp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve exact reversible CTMC committor p and interior equilibrium mass pi."""
    n, m = F.shape
    n_int = (n - 2) * m
    key = (n, m)
    if key not in _PAT_CACHE:
        _PAT_CACHE[key] = _laplacian_pattern(n, m)
    r_idx, c_idx = _PAT_CACHE[key]

    # Symmetric equilibrium conductances c_ab = D_ab * exp(-(F_a + F_b) / 2)
    c_r = Dr * np.exp(-0.5 * (F[:-1, :] + F[1:, :]))
    c_p = Dp * np.exp(-0.5 * (F + np.roll(F, -1, axis=1)))

    vals = []
    b = np.zeros(n_int, dtype=np.float64)
    for i in range(1, n - 1):
        for j in range(m):
            idx = (i - 1) * m + j
            jm = (j - 1) % m
            cu = c_r[i - 1, j]
            cd = c_r[i, j]
            cl = c_p[i, jm]
            cr = c_p[i, j]
            vals.append(cu + cd + cl + cr)
            if i > 1:
                vals.append(-cu)
            if i < n - 2:
                vals.append(-cd)
            else:
                b[idx] = cd
            vals.append(-cl)
            vals.append(-cr)

    A = csr_matrix((np.asarray(vals, dtype=np.float64), (r_idx, c_idx)), shape=(n_int, n_int))
    p_flat = spsolve(A, b)
    res = np.max(np.abs(A @ p_flat - b))
    if not np.isfinite(res) or res > 1e-10:
        raise RuntimeError(f"CTMC linear solve residual too large: {res}")
    p = np.clip(p_flat, 0.0, 1.0).reshape(n - 2, m)
    F_int = F[1:-1]
    pi = np.exp(-(F_int - np.min(F_int)))
    pi /= np.sum(pi)
    return p, pi


def directed_rates(F: np.ndarray, Dr: np.ndarray, Dp: np.ndarray) -> np.ndarray:
    """Directed jump rates k[i, j, dir] obeying detailed balance on the (N, M) cylinder."""
    n, m = F.shape
    k = np.zeros((n, m, 4), dtype=np.float64)
    k[1:, :, 0] = Dr * np.exp(0.5 * (F[1:, :] - F[:-1, :]))
    k[:-1, :, 1] = Dr * np.exp(0.5 * (F[:-1, :] - F[1:, :]))
    Fp_m = np.roll(F, 1, axis=1)
    Dp_m = np.roll(Dp, 1, axis=1)
    k[:, :, 2] = Dp_m * np.exp(0.5 * (F - Fp_m))
    Fp_p = np.roll(F, -1, axis=1)
    k[:, :, 3] = Dp * np.exp(0.5 * (F - Fp_p))
    return k


def _build_helix_cv(
    phi_grid: np.ndarray,
    d_center: np.ndarray,
    tilt1: np.ndarray,
    tilt2: np.ndarray,
    phase0: float,
    cross_sign: float,
    twist_offset: float,
) -> np.ndarray:
    """Build SE(2)-invariant 77-channel coarse two-helix descriptors."""
    n, m = d_center.shape
    k = np.arange(37, dtype=np.float64)
    z0 = (k - 18.0) * 0.15  # nm along helix axis
    alpha_ang = k * (100.0 * np.pi / 180.0) + twist_offset
    r_bb = 0.23
    r_sc = np.where(_GLY_MASK, r_bb, 0.45 + 0.08 * np.sin(1.7 * k + 0.3))

    dc = d_center[:, :, None]
    t1 = tilt1[:, :, None]
    t2 = tilt2[:, :, None]
    ph = (phi_grid + phase0)[:, :, None]

    az1 = 0.5 * np.pi * cross_sign + 0.35 * np.sin(ph)
    az2 = -0.5 * np.pi * cross_sign + 0.35 * np.sin(ph + 0.8)

    u1x, u1y, u1z = np.sin(t1) * np.cos(az1), np.sin(t1) * np.sin(az1), np.cos(t1)
    u2x, u2y, u2z = np.sin(t2) * np.cos(az2), np.sin(t2) * np.sin(az2), np.cos(t2)

    def ortho_frame(ux, uy, uz):
        e1x = 1.0 - ux * ux
        e1y = -ux * uy
        e1z = -ux * uz
        n1 = np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z) + 1e-12
        e1x /= n1
        e1y /= n1
        e1z /= n1
        e2x = uy * e1z - uz * e1y
        e2y = uz * e1x - ux * e1z
        e2z = ux * e1y - uy * e1x
        return (e1x, e1y, e1z), (e2x, e2y, e2z)

    (a1x, a1y, a1z), (b1x, b1y, b1z) = ortho_frame(u1x, u1y, u1z)
    (a2x, a2y, a2z), (b2x, b2y, b2z) = ortho_frame(u2x, u2y, u2z)

    ang1 = alpha_ang[None, None, :] + ph
    ang2 = alpha_ang[None, None, :] - ph + np.pi
    z = z0[None, None, :]
    c1, s1 = np.cos(ang1), np.sin(ang1)
    c2, s2 = np.cos(ang2), np.sin(ang2)

    x1_bb = -0.5 * dc + z * u1x + r_bb * (c1 * a1x + s1 * b1x)
    y1_bb = z * u1y + r_bb * (c1 * a1y + s1 * b1y)
    z1_bb = z * u1z + r_bb * (c1 * a1z + s1 * b1z)
    x2_bb = 0.5 * dc + z * u2x + r_bb * (c2 * a2x + s2 * b2x)
    y2_bb = z * u2y + r_bb * (c2 * a2y + s2 * b2y)
    z2_bb = z * u2z + r_bb * (c2 * a2z + s2 * b2z)
    d_bb = np.sqrt((x1_bb - x2_bb) ** 2 + (y1_bb - y2_bb) ** 2 + (z1_bb - z2_bb) ** 2)

    rsc = r_sc[None, None, :]
    x1_sc = -0.5 * dc + z * u1x + rsc * (c1 * a1x + s1 * b1x)
    y1_sc = z * u1y + rsc * (c1 * a1y + s1 * b1y)
    z1_sc = z * u1z + rsc * (c1 * a1z + s1 * b1z)
    x2_sc = 0.5 * dc + z * u2x + rsc * (c2 * a2x + s2 * b2x)
    y2_sc = z * u2y + rsc * (c2 * a2y + s2 * b2y)
    z2_sc = z * u2z + rsc * (c2 * a2z + s2 * b2z)
    d_sc = np.sqrt((x1_sc - x2_sc) ** 2 + (y1_sc - y2_sc) ** 2 + (z1_sc - z2_sc) ** 2)
    d_sc[:, :, _GLY_MASK] = d_bb[:, :, _GLY_MASK]

    def switch(d):
        return 1.0 / (1.0 + (d / 1.7) ** 12)

    cv = np.empty((n, m, 77), dtype=np.float64)
    cv[:, :, 0:37] = switch(d_bb)
    cv[:, :, 37:74] = switch(d_sc)
    cv[:, :, 74] = switch(d_center)
    cv[:, :, 75] = np.abs(tilt1)
    cv[:, :, 76] = np.abs(tilt2)
    return cv


def generate_window(
    assay: int,
    rng: np.random.Generator,
    n: int = N_EVAL,
    m: int = M_EVAL,
    n_pairs: int = N_PAIRS,
    regime_idx: int = 0,
):
    """Generate one independent biophysical window and its exact CTMC ground truth."""
    r = np.linspace(0.0, 1.0, n)[:, None]
    phi = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)[None, :]
    r_mid = 0.5 * (r[:-1] + r[1:])
    phi_mid = phi + np.pi / m

    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    twist_off = float(rng.uniform(0.0, 2.0 * np.pi))
    cross_sign = float(rng.choice([-1.0, 1.0]))

    d_min = float(rng.uniform(0.82, 1.02))
    d_max = float(rng.uniform(2.30, 2.70))
    d_center = (
        d_max
        - (d_max - d_min) * (r ** rng.uniform(0.85, 1.15))
        + 0.08 * np.cos(phi + phase0) * np.sin(np.pi * r)
    )
    t_base = float(rng.uniform(0.18, 0.38))
    tilt1 = np.clip(t_base + 0.14 * r + 0.06 * np.sin(phi + phase0), 0.05, 0.85)
    tilt2 = np.clip(t_base + 0.12 * (1.0 - r) + 0.06 * np.cos(phi + phase0), 0.05, 0.85)
    if regime_idx == 11:
        tilt1 = np.clip(0.25 + 0.35 * r + 0.10 * np.sin(2.0 * phi + phase0), 0.05, 0.95)
        tilt2 = np.clip(0.22 + 0.32 * r + 0.10 * np.cos(phi + phase0), 0.05, 0.95)

    cv = _build_helix_cv(phi, d_center, tilt1, tilt2, phase0, cross_sign, twist_off)
    sc_contacts = cv[:, :, 37:74]
    bb_contacts = cv[:, :, 0:37]
    motif = rng.choice(37, size=6, replace=False)
    sc_pack = sc_contacts[:, :, motif].mean(axis=2)
    bb_pack = bb_contacts.mean(axis=2)
    tilt_energy = (cv[:, :, 75] - 0.32) ** 2 + (cv[:, :, 76] - 0.32) ** 2

    ph_s = phi + phase0
    r0 = float(rng.uniform(0.43, 0.57))
    w_bar = float(rng.uniform(0.22, 0.29))
    B = float(rng.uniform(1.85, 2.38))
    tilt_r = float(rng.uniform(-0.6, 0.6))

    F = (
        B * np.exp(-((r - r0) / w_bar) ** 2)
        + tilt_r * (r - 0.5)
        + rng.uniform(0.45, 0.95) * np.cos(ph_s)
        + rng.uniform(0.30, 0.70) * np.cos(2.0 * ph_s + rng.uniform(-1.0, 1.0))
        - rng.uniform(0.45, 0.90) * sc_pack
        + rng.uniform(0.20, 0.55) * bb_pack
        + rng.uniform(0.50, 1.40) * tilt_energy
    )

    def add_bump(F_in, amp, rc, phic, sr, sp):
        dphi = np.sin(0.5 * (phi - phic))
        return F_in + amp * np.exp(-((r - rc) / sr) ** 2 - (dphi / sp) ** 2)

    F = add_bump(
        F,
        float(rng.uniform(-0.5, 0.5)),
        float(rng.uniform(0.25, 0.75)),
        float(rng.uniform(0.0, 2.0 * np.pi)),
        0.14,
        0.42,
    )

    log_scale = float(rng.uniform(np.log(0.48), np.log(0.85)))
    logDr = (
        log_scale
        + rng.uniform(-0.35, 0.35) * (r_mid - 0.5)
        + rng.uniform(-0.30, 0.30) * np.cos(phi + phase0)
        - 0.30 * np.exp(-((r_mid - 0.5) / 0.28) ** 2)
    )
    logDp = (
        log_scale
        + rng.uniform(-0.25, 0.25)
        + rng.uniform(-0.35, 0.35) * (r - 0.5)
        + rng.uniform(-0.30, 0.30) * np.sin(phi_mid + phase0)
    )

    exp_base = rng.uniform(34.0, 82.0, size=(n, m))
    exp_t = exp_base * np.exp(
        rng.uniform(-0.4, 0.4) * np.cos(ph_s) - 0.35 * np.exp(-((r - 0.5) / 0.3) ** 2)
    )
    exp_t[rng.random((n, m)) < 0.05] = 0.0
    shot_bias_mode = "moderate"

    if regime_idx == 0:
        pass
    elif regime_idx == 1:
        F = (
            rng.uniform(2.05, 2.45) * np.exp(-((r - r0) / rng.uniform(0.18, 0.23)) ** 2)
            + 0.75 * np.cos(2.0 * ph_s)
            - 0.55 * sc_pack
            + 0.50 * tilt_energy
        )
    elif regime_idx == 2:
        sgn = float(rng.choice([-1.0, 1.0]))
        F += sgn * rng.uniform(1.5, 2.2) * (r - 0.5)
    elif regime_idx == 3:
        F = (
            2.45 * np.exp(-((r - 0.5) / 0.24) ** 2)
            - 1.15 * np.exp(-((r - 0.5) / 0.28) ** 2) * (np.cos(ph_s) ** 4)
            + 0.55 * np.cos(ph_s)
            - 0.50 * sc_pack
        )
    elif regime_idx == 4:
        # Smooth metastable encounter intermediate flanked by two well-resolved barriers
        F = (
            1.95 * np.exp(-((r - 0.25) / 0.18) ** 2)
            + 1.95 * np.exp(-((r - 0.75) / 0.18) ** 2)
            + 0.75 * np.cos(2.0 * ph_s)
            - 0.50 * sc_pack
        )
    elif regime_idx == 5:
        F -= 1.35 * sc_pack
        for _ in range(3):
            F = add_bump(
                F,
                float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.55, 0.85)),
                float(rng.uniform(0.22, 0.78)),
                float(rng.uniform(0.0, 2.0 * np.pi)),
                0.14,
                0.38,
            )
    elif regime_idx == 6:
        # Strong anisotropy: slow rotational diffusion Dp << Dr
        logDr += 0.55
        logDp -= rng.uniform(0.95, 1.30)
        logDp -= 0.35 * r
    elif regime_idx == 7:
        # Spatially localized radial diffusion bottleneck
        rb = float(rng.uniform(0.32, 0.68))
        logDr -= (
            rng.uniform(1.25, 1.75)
            * np.exp(-((r_mid - rb) / 0.17) ** 2)
            * (0.5 + 0.5 * np.cos(phi + phase0))
        )
        logDp += 0.45
    elif regime_idx == 8:
        # Severe accessibility holes in transition zone
        mid_mask = np.broadcast_to(np.abs(r - r0) < 0.18, (n, m))
        hole = mid_mask & (rng.random((n, m)) < 0.42)
        exp_t[hole] = 0.0
        exp_t[mid_mask & ~hole] *= 0.25
        shot_bias_mode = "barrier"
    elif regime_idx == 9:
        # Skewed exposure across approach + 12% random zeros
        sgn = float(rng.choice([-1.0, 1.0]))
        exp_t = np.clip(
            rng.uniform(40.0, 115.0, size=(n, m)) * np.exp(sgn * 1.4 * (r - 0.5)),
            0.0,
            200.0,
        )
        exp_t[rng.random((n, m)) < 0.12] = 0.0
        shot_bias_mode = "boundary_skew"
    elif regime_idx == 10:
        # Heavily mis-centered shooting bias far from TS
        shot_bias_mode = "miscentered"
    elif regime_idx == 11:
        # Combined multi-factor stress: oblique channel + anisotropy + interlock + tilt + skewed exposure
        F = (
            2.15 * np.exp(-((r - 0.5 - 0.10 * np.sin(ph_s)) / 0.23) ** 2)
            + 0.75 * np.cos(2.0 * ph_s)
            - 0.85 * sc_pack
            + 1.00 * tilt_energy
        )
        F = add_bump(
            F,
            float(rng.choice([-1.0, 1.0])) * 0.60,
            0.48,
            float(rng.uniform(0.0, 2.0 * np.pi)),
            0.15,
            0.40,
        )
        logDr -= 0.55 * np.exp(-((r_mid - 0.5) / 0.23) ** 2)
        logDp -= 0.45 * r
        exp_t = np.clip(exp_t * np.exp(-0.45 * np.cos(ph_s)), 0.0, 200.0)
        exp_t[rng.random((n, m)) < 0.07] = 0.0
        shot_bias_mode = "skewed_phase"

    F -= np.mean(F)
    exp_t = np.clip(exp_t, 0.0, 200.0)
    Dr = np.exp(logDr)
    Dp = np.exp(logDp)

    p_true, pi_true = solve_ctmc(F, Dr, Dp)
    # Only short runs see a residual signed bias from a distance/phase
    # restraint. A negative quadratic coefficient represents overcompensation.
    x = 2*r-1
    sign = (1, -1, 1, -1, 1, -1)[assay]
    az = rng.uniform(-np.pi, np.pi)
    linear = sign * rng.uniform(.65, 1.35)
    bend = rng.choice([-1,1]) * rng.uniform(.50, 1.10)
    coupling = rng.uniform(.65, 1.25)
    umbrella = x * (linear + bend*x + coupling*np.cos(phi-az))
    k_local = directed_rates(F + umbrella, Dr, Dp)

    # A subset of source/direction records has incomplete jump logging.
    # The loss pattern moves independently of free energy.
    offset = rng.uniform(-np.pi,np.pi)
    zone = (np.cos(phi-offset) if assay%2 else sign*x)
    loss = rng.random(k_local.shape) < (.095 + .07*zone[...,None])
    capture = np.where(loss, rng.uniform(.04, .32, size=k_local.shape), 1.)
    counts = rng.poisson(exp_t[...,None] * k_local * capture).astype(np.int64)

    r_int = np.broadcast_to(r[1:-1], (n - 2, m))
    ph_int = np.broadcast_to(ph_s, (n - 2, m))
    if shot_bias_mode == "moderate":
        w_s = (0.15 + p_true * (1.0 - p_true)) * np.exp(0.6 * np.cos(ph_int))
    elif shot_bias_mode == "barrier":
        w_s = 0.05 + (p_true * (1.0 - p_true)) ** 1.5
    elif shot_bias_mode == "boundary_skew":
        w_s = np.exp(float(rng.choice([-1.0, 1.0])) * 2.0 * (r_int - 0.5))
    elif shot_bias_mode == "miscentered":
        c_off = float(rng.choice([0.18, 0.82]))
        w_s = np.exp(-((r_int - c_off) / 0.16) ** 2) + 0.04
    else:
        w_s = np.exp(1.2 * np.sin(ph_int) + 0.8 * (r_int - 0.5))

    w_s = w_s.ravel()
    w_s /= np.sum(w_s)
    int_ids = np.arange(m, (n - 1) * m, dtype=np.int64)
    chosen = rng.choice(int_ids, size=n_pairs, replace=True, p=w_s)
    # Retained launch pairs are sampled conditional on site. Split and
    # nonsplit paths have different, unknown archive inclusion probabilities.
    sgn = (1,-1,-1,1,1,-1)[assay]
    alpha = rng.uniform(-np.pi,np.pi)
    slope = rng.choice([-1,1])*rng.uniform(.35,.85)
    skew = rng.uniform(.35,.85)
    if assay == 4:
        skew += .65
    if assay == 5:
        slope *= 2
    log_enrich = sgn*rng.uniform(.7,1.45) + slope*x + skew*np.cos(phi-alpha)
    q = p_true.ravel()[chosen-m]
    enrich = np.exp(log_enrich.ravel()[chosen])
    w0, w1, w2 = (1-q)**2, 2*q*(1-q)*enrich, q*q
    draw = rng.random(n_pairs)*(w0+w1+w2)
    nB = (draw >= w0).astype(int) + (draw >= w0+w1)
    ends = np.column_stack([2 - nB, nB]).astype(np.float64)

    return cv, exp_t, counts, chosen, ends, p_true, pi_true


def generate_full_eval_dataset():
    """Generate all balanced assay regimes in shuffled deterministic order."""
    ss = np.random.SeedSequence(_MASTER_SEED)
    child_seeds = ss.spawn(TOTAL_WINDOWS + 1)

    cvs = np.empty((TOTAL_WINDOWS, N_EVAL, M_EVAL, 77), dtype=np.float64)
    exps = np.empty((TOTAL_WINDOWS, N_EVAL, M_EVAL), dtype=np.float64)
    cnts = np.empty((TOTAL_WINDOWS, N_EVAL, M_EVAL, 4), dtype=np.int64)
    ids = np.empty((TOTAL_WINDOWS, N_PAIRS), dtype=np.int64)
    ends = np.empty((TOTAL_WINDOWS, N_PAIRS, 2), dtype=np.float64)
    p_trues = np.empty((TOTAL_WINDOWS, N_EVAL - 2, M_EVAL), dtype=np.float64)
    pi_trues = np.empty((TOTAL_WINDOWS, N_EVAL - 2, M_EVAL), dtype=np.float64)
    regimes = np.empty(TOTAL_WINDOWS, dtype=np.int64)

    # Interleave/shuffle window order so no cross-window regime ordering can be exploited
    perm_rng = np.random.default_rng(child_seeds[-1])
    raw_regimes = np.repeat(np.arange(N_REGIMES, dtype=np.int64), WINDOWS_PER_REGIME)
    order = perm_rng.permutation(TOTAL_WINDOWS)

    for out_idx, raw_idx in enumerate(order):
        g = int(raw_regimes[raw_idx])
        w_rng = np.random.default_rng(child_seeds[raw_idx])
        cv, ex, ct, ch, en, pt, pit = generate_window(g, w_rng, regime_idx=int(raw_idx % 12))
        cvs[out_idx] = cv
        exps[out_idx] = ex
        cnts[out_idx] = ct
        ids[out_idx] = ch
        ends[out_idx] = en
        p_trues[out_idx] = pt
        pi_trues[out_idx] = pit
        regimes[out_idx] = g

    return {
        "cv": cvs,
        "exposure": exps,
        "counts": cnts,
        "ids": ids,
        "ends": ends,
        "p_true": p_trues,
        "pi_true": pi_trues,
        "regimes": regimes,
    }


def generate_probe_windows():
    """Generate small (9, 8) and standard (21, 20) probe windows for invariant tests."""
    ss = np.random.SeedSequence(_MASTER_SEED + 777)
    s0, s1, s2 = ss.spawn(3)
    w_small = generate_window(0, np.random.default_rng(s0), n=9, m=8, n_pairs=48)
    w_a = generate_window(4, np.random.default_rng(s1), regime_idx=8, n=N_EVAL, m=M_EVAL, n_pairs=N_PAIRS)
    w_b = generate_window(5, np.random.default_rng(s2), regime_idx=11, n=N_EVAL, m=M_EVAL, n_pairs=N_PAIRS)
    return w_small, w_a, w_b
