"""Independent Bayesian drainage reference and hidden six-regime phantom generator.
Derived strictly from environment/CONTRACT.md without importing /workspace code.
"""
from __future__ import annotations

import numpy as np

LIMITS_POOLED = np.array([0.0145, 0.0145, 0.0145, 1.535, 0.526], dtype=np.float64)
LIMITS_REGIME = np.array([0.0148, 0.0148, 0.0148, 1.565, 0.548], dtype=np.float64)
LOSS_NAMES = ("ipsilateral_salivary", "contralateral_salivary", "swallowing", "bath", "residual")

# Exact state tables in graph order:
# Side alone: weights 8, 4, 2, 1 for levels I, II, III, IV.
# Joint state: ipsi (128, 64, 32, 16) followed by contra (8, 4, 2, 1).
LOCAL_BITS = np.array([[(s >> (3 - l)) & 1 for l in range(4)] for s in range(16)], dtype=np.int8)
JOINT_BITS = np.array([[(s >> (7 - l)) & 1 for l in range(8)] for s in range(256)], dtype=np.int8)
_S_GRID = np.arange(256, dtype=np.int32)[None, :]
_F_GRID = np.arange(256, dtype=np.int32)[:, None]
# MISS_MATRIX[f, s] == 1.0 iff state s has at least one involved level outside field mask f
MISS_MATRIX = ((_S_GRID & (~_F_GRID & 0xFF)) != 0).astype(np.float64)


def ref_unilateral_prior(theta_side: np.ndarray) -> np.ndarray:
    """Independent float64 prior over 16 local states under noisy-OR binary chain."""
    t = np.asarray(theta_side, dtype=np.float64)
    p_dir = t[:4]
    p_chain = t[4:]
    probs = np.ones(16, dtype=np.float64)
    for l in range(4):
        x_l = LOCAL_BITS[:, l]
        q_zero = np.full(16, 1.0 - p_dir[l], dtype=np.float64)
        if l > 0:
            q_zero[LOCAL_BITS[:, l - 1] == 1] *= (1.0 - p_chain[l - 1])
        probs *= np.where(x_l == 0, q_zero, 1.0 - q_zero)
    return probs


def ref_unilateral_evidence(findings: np.ndarray, cal_side: np.ndarray) -> np.ndarray:
    """Independent float64 likelihood P(findings | local_state) in graph order."""
    f_arr = np.asarray(findings, dtype=np.int64)
    c_arr = np.asarray(cal_side, dtype=np.float64)
    ev = np.ones(16, dtype=np.float64)
    for m in range(2):
        for l in range(4):
            obs = int(f_arr[m, l])
            if obs == -1:
                continue
            spec = float(c_arr[m, l, 0])
            sens = float(c_arr[m, l, 1])
            x_l = LOCAL_BITS[:, l]
            if obs == 0:
                ev *= np.where(x_l == 0, spec, 1.0 - sens)
            elif obs == 1:
                ev *= np.where(x_l == 0, 1.0 - spec, sens)
            else:
                raise ValueError(f"Invalid scan finding: {obs}")
    return ev


def ref_assess(case: dict) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 evaluation of posterior (D,16,16) and miss (D,256)."""
    theta = np.asarray(case["theta"], dtype=np.float64)
    scans = np.asarray(case["scans"], dtype=np.int64)
    cal = np.asarray(case["cal"], dtype=np.float64)
    # Evaluate the same independent event table for all draws in one pass.
    # Small per-draw matrix-vector BLAS calls are costly on a shared CPU.
    def side(i):
        x = LOCAL_BITS[None, :, :]
        u = np.broadcast_to(1.0-theta[:,i,None,:4], (len(theta),16,4)).copy()
        u[:,:,1:] *= 1.0 - x[:,:,:3]*theta[:,i,None,4:]
        prob = np.where(x, 1-u, u).prod(axis=2)
        for m in range(2):
            for j in range(4):
                z = scans[m,4*i+j]
                if z < 0:
                    continue
                sp, se = cal[:,m,4*i+j,:].T
                if z == 0:
                    prob *= np.where(x[:,:,j], (1-se)[:,None], sp[:,None])
                else:
                    prob *= np.where(x[:,:,j], se[:,None], (1-sp)[:,None])
        return prob
    posterior = side(0)[:,:,None] * side(1)[:,None,:]
    posterior /= posterior.sum(axis=(1,2),keepdims=True)
    miss = np.einsum("fs,ds->df",MISS_MATRIX,posterior.reshape(len(theta),256))
    return posterior, miss


def q975_linear(vals: np.ndarray) -> np.ndarray | float:
    """Exact 97.5th percentile along axis 0 using CONTRACT linear interpolation at 0.975*(D-1)."""
    s = np.sort(vals, axis=0)
    D = s.shape[0]
    idx = 0.975 * (D - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] + frac * (s[hi] - s[lo])


def positive_mask(scans: np.ndarray) -> int:
    pos = 0
    for l in range(8):
        if int(scans[0, l]) == 1 or int(scans[1, l]) == 1:
            pos |= (1 << (7 - l))
    return pos


def diag_feasible_summary(scans: np.ndarray, miss_ref: np.ndarray, tau: float) -> tuple[int, list[int], int, np.ndarray]:
    pos = positive_mask(scans)
    q = q975_linear(miss_ref)
    feas = [f for f in range(256) if (f & pos) == pos and float(q[f]) < float(tau)]
    K = max(1, min(int(f).bit_count() for f in feas))
    return pos, feas, K, q


def eval_case_losses(case, miss_ref, K, field, weights, reserve):
    # Separate reference for microscopic burden from single-bit omissions.
    d = np.max(np.einsum("sgrb,b->sgr", case["organ"], weights), axis=0)
    functional = (d * reserve).sum(axis=1) / (12 * K)
    bath = np.dot(case["bath"], weights) / K
    m = miss_ref.mean(axis=0)
    p = np.array([m[255 ^ (128 >> j)] for j in range(8)])
    _, valid, _, _ = diag_feasible_summary(case["scans"], miss_ref, case["tau"])
    ref = min(p[JOINT_BITS[f] == 0].sum() for f in valid if f.bit_count() <= K)
    dose = np.einsum("sjb,b->sj", case["target"], weights).reshape(3,8,3)
    survival = np.maximum(0., 1. - dose.min(axis=(0,2)))**2
    return np.r_[functional, bath, p @ survival / max(ref, 1e-10)]


# (name, offset, spread, diagnostic quality, setup, cross-dose, interference,
#  projection noise, contaminated fraction, dropout, cord load)
REGIME_SPECS = [
    ("lateral_drift", 41, "lat", "clean", .055,.042, .82,.020,.14,.08,.38),
    ("midline_dropout", 83, "midline", "missing", .063,.054, .74,.025,.11,.22,.42),
    ("chain_streaks", 129, "chain", "noisy", .06,.085, .86,.016,.19,.08,.41),
    ("tail_discordance", 160, "bimodal", "discordant", .06,.045, .68,.026,.16,.13,.45),
    ("offset_washout", 239, "lat", "missing", .095,.054, .90,.014,.13,.13,.43),
    ("cord_interference", 301, "midline", "noisy", .055,.055, .78,.022,.16,.12,.57),
]


def acquisition(rng, f, interference, noise, corruption, missing):
    # Blood-pool retention is a different spatial map. Relative contribution
    # falls over the dynamic scan. Different frames have different views.
    pool = 1 + interference * (1 - f) * rng.uniform(-.65,1.45,(3,1)) + rng.normal(0, .39, f.shape)
    pool = pool.clip(.06)
    pool /= pool.mean(axis=1, keepdims=True)
    frames, bins = 8, 64
    rho = np.linspace(2.4, 2.10, frames) * rng.uniform(.975, 1.025, frames)
    a = np.zeros((frames, bins, 36))
    idx = rng.random(a.shape).argsort(axis=2)[:, :, :5]
    np.put_along_axis(a, idx, rng.uniform(.06, 1, idx.shape), axis=2)
    a *= rng.uniform(.55, 1.55, (frames,bins,1)) / a.sum(axis=-1,keepdims=True)
    gain = rng.uniform(.62, 1.65, (frames,1))
    gain[frames//2:] *= rng.choice([.76,1.32])
    offset = rng.uniform(-.45,.55,(frames,1))
    z = f.ravel() + rho[:,None] * pool.ravel()
    y = gain * np.einsum("frj,fj->fr", a, z) + offset
    y += rng.normal(size=y.shape) * (.36 * noise)
    # Random bad bins and contiguous streaks, with no reliability flag.
    for row in y:
        bad = rng.random(bins) < corruption
        start = rng.integers(bins-5)
        bad[start:start+3] = True
        row[bad] += rng.laplace(0, 2.4, bad.sum())
    ok = (rng.random(y.shape) >= missing).astype(float)
    return dict(view=a, wash=rho, signal=y*ok, live=ok)


def _gen_spread_and_scans(
    rng: np.random.Generator, D: int, spread_mode: str, scan_mode: str, tau_tight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    if spread_mode == "lat":
        base_i = np.array([0.14, 0.34, 0.15, 0.05, 0.22, 0.32, 0.20])
        base_c = np.array([0.05, 0.11, 0.05, 0.02, 0.12, 0.16, 0.10])
        disp = 0.115
    elif spread_mode == "midline":
        base_i = np.array([0.12, 0.28, 0.13, 0.04, 0.20, 0.28, 0.18])
        base_c = np.array([0.10, 0.22, 0.10, 0.035, 0.18, 0.24, 0.16])
        disp = 0.125
    elif spread_mode == "chain":
        base_i = np.array([0.22, 0.20, 0.07, 0.025, 0.38, 0.42, 0.30])
        base_c = np.array([0.12, 0.15, 0.06, 0.020, 0.28, 0.32, 0.22])
        disp = 0.115
    else:
        base_i = np.array([0.12, 0.27, 0.12, 0.035, 0.18, 0.26, 0.16])
        base_c = np.array([0.09, 0.19, 0.08, 0.030, 0.16, 0.22, 0.14])
        disp = 0.14

    mu_i = np.clip(base_i * rng.uniform(0.80, 1.25, size=7), 0.012, 0.62)
    mu_c = np.clip(base_c * rng.uniform(0.80, 1.25, size=7), 0.010, 0.55)

    theta = np.empty((D, 2, 7), dtype=np.float64)
    z_shared = rng.normal(0.0, disp, size=D)
    if spread_mode == "bimodal":
        tail = rng.random(D) < 0.06
        z_shared = np.where(tail, z_shared + 0.32, z_shared - 0.03)

    for s_idx, mu in enumerate((mu_i, mu_c)):
        logit_mu = np.log(mu / (1.0 - mu))
        logits = logit_mu[None, :] + z_shared[:, None] + rng.normal(0.0, 0.075, size=(D, 7))
        theta[:, s_idx, :] = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.005, 0.92)

    cal = np.empty((D, 2, 8, 2), dtype=np.float64)
    spec_b = {"clean": [0.90, 0.88], "missing": [0.87, 0.84], "discordant": [0.82, 0.86], "noisy": [0.84, 0.82]}[scan_mode]
    sens_b = {"clean": [0.80, 0.84], "missing": [0.76, 0.80], "discordant": [0.74, 0.80], "noisy": [0.72, 0.76]}[scan_mode]
    for m in range(2):
        cal[:, m, :, 0] = np.clip(spec_b[m] + rng.normal(0.0, 0.025, size=(D, 8)), 0.62, 0.97)
        cal[:, m, :, 1] = np.clip(sens_b[m] + rng.normal(0.0, 0.030, size=(D, 8)), 0.55, 0.96)

    d_true = int(rng.integers(0, D))
    pi = ref_unilateral_prior(theta[d_true, 0])
    pc = ref_unilateral_prior(theta[d_true, 1])
    si = int(rng.choice(16, p=pi / pi.sum()))
    sc = int(rng.choice(16, p=pc / pc.sum()))
    true_bits = JOINT_BITS[(si << 4) | sc]

    scans = np.zeros((2, 8), dtype=np.int64)
    for m in range(2):
        for l in range(8):
            if true_bits[l] == 1:
                scans[m, l] = 1 if rng.random() < cal[d_true, m, l, 1] else 0
            else:
                scans[m, l] = 0 if rng.random() < cal[d_true, m, l, 0] else 1

    if scan_mode == "missing":
        scans[rng.random((2, 8)) < 0.35] = -1
    elif scan_mode == "discordant":
        lvl = int(rng.choice([1, 2, 5]))
        scans[0, lvl] = 1
        scans[1, lvl] = 0
        if rng.random() < 0.35:
            scans[1, int(rng.integers(0, 8))] = -1
    else:
        scans[rng.random((2, 8)) < 0.10] = -1

    pos_lvls = [l for l in range(8) if scans[0, l] == 1 or scans[1, l] == 1]
    if len(pos_lvls) > 3:
        for l in pos_lvls[3:]:
            scans[:, l] = 0

    _, miss = ref_assess({"theta": theta, "scans": scans, "cal": cal})
    pos = positive_mask(scans)
    q = q975_linear(miss)
    k_lo = max(2, pos.bit_count() + 1)
    k_hi = min(5, max(k_lo, 4))
    min_q_by_k: dict[int, float] = {}
    for f in range(256):
        if (f & pos) != pos:
            continue
        k = int(f).bit_count()
        if k not in min_q_by_k or float(q[f]) < min_q_by_k[k]:
            min_q_by_k[k] = float(q[f])
    cands = []
    for k in range(k_lo, k_hi + 1):
        if k in min_q_by_k and 0.03 < min_q_by_k[k] < 0.42:
            prev_q = min_q_by_k.get(k - 1, 1.0)
            if prev_q > min_q_by_k[k] * 1.08:
                cands.append((k, min_q_by_k[k], prev_q))
    if cands:
        _, q_k, q_prev = cands[int(rng.integers(0, len(cands)))]
        lo_t = q_k * rng.uniform(tau_tight, tau_tight + 0.04)
        hi_t = min(q_prev * 0.96, q_k * (tau_tight + 0.13))
        tau = float(np.clip(rng.uniform(lo_t, max(lo_t + 1e-4, hi_t)), 0.03, 0.48))
    else:
        tau = float(np.clip(rng.uniform(0.10, 0.22), 0.03, 0.48))

    return theta, scans, cal, tau, miss


def generate_regime_phantom(rng, spec, idx):
    _, _, spread, quality, setup, cross, interference, noise, corruption, missing, load = spec
    # Equal representation of small and large elective volumes.
    k = 3 + idx % 2
    while True:
        theta, scans, cal, tau, miss = _gen_spread_and_scans(
            rng, int(rng.integers(12, 29)), spread, quality, 1.025)
        pos, valid, K, q = diag_feasible_summary(scans, miss, tau)
        if K == k and pos.bit_count() < K and np.min(abs(q-tau)) > 1e-7:
            break
    # Sector paths can traverse either of two lobes per organ. Each library
    # contains conformal fields, adjacent-level apertures, and oblique fields.
    patches = np.array([rng.permutation(12) for _ in range(3)]).reshape(3,3,4)
    f = np.empty((3,12))
    for g in range(3):
        vals = np.array([.21, 1.72, 1.07])[:, None] * rng.uniform(.76,1.24,(3,4))
        f[g,patches[g]] = vals / vals.mean(axis=1,keepdims=True) * np.array([.21,1.72,1.07])[:,None]
    images = acquisition(rng, f, interference, noise, corruption, missing)
    # Symmetric route set, independently shuffled so column indices do not
    # identify the relative uptake of either lobe.
    paths = JOINT_BITS[:8,-3:]
    pairs = np.array([0,1,2,4,5,6])
    level = np.r_[np.tile(np.arange(8),8), np.tile(pairs,8),rng.integers(0,8,32)]
    route = np.r_[np.repeat(paths,8,0),np.repeat(paths,6,0),rng.integers(0,3,(32,3))]
    B = len(level)
    shared = (np.arange(B)>=64) & (np.arange(B)<112)
    oblique = np.arange(B)>=112
    incidence = np.eye(8)[level]
    incidence[shared,level[shared]+1] = 1
    near = np.eye(8,k=1)+np.eye(8,k=-1)
    near[3,4]=near[4,3]=0
    core = incidence + (1-incidence)*(incidence @ near)*rng.uniform(.3,1,(B,8))*cross
    nominal = core.T.repeat(3,axis=0)*rng.uniform(.976,1.024,(24,B))
    slope = rng.uniform(-setup,setup,(24,B))
    slope[:,oblique] *= 3
    target = np.stack([nominal,nominal*(1+slope),nominal*(1-slope)])
    # Trade paths with different scatter, traversal length and cord proximity.
    cost = rng.uniform(.85,1.28,B)
    mult = (1 + .66*shared) * np.where(oblique,.78,1.)
    bath = cost * mult
    cord0 = rng.uniform(.52,.97,(4,B))*load*mult/k
    cord0[:,oblique] *= 2.7
    cord = cord0 * rng.uniform(.91,1.12,(3,4,B))
    scale = rng.uniform(.68,1.32,(3,1,B)) / cost**.84 * mult
    organ0 = rng.uniform(.0038,.0056,(3,12,B))
    for g in range(3):
        organ0[g,patches[g,route[:,g]],np.arange(B)[:,None]] = rng.uniform(.077,.105,(B,4))
    organ = organ0 * scale * rng.uniform(.92,1.09,(3,3,12,B))
    order = rng.permutation(B)
    case = dict(theta=theta, scans=scans, cal=cal, tau=tau, target=target[:,:,order],
                organ=organ[:,:,:,order], cord=cord[:,:,order], bath=bath[order],
                volume=.011*k, **images)
    return case, f


def _simple_beam_matrices(rng: np.random.Generator, B: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Guaranteed strictly feasible beam matrices for any mask 0..255 with B in [8, 192]."""
    assert 8 <= B <= 192
    target = np.zeros((3, 24, B), dtype=np.float64)
    organ = np.zeros((3, 3, 12, B), dtype=np.float64)
    cord = np.zeros((3, 4, B), dtype=np.float64)
    bath = np.zeros(B, dtype=np.float64)
    for j in range(B):
        lvl = j % 8
        target[0, 3 * lvl:3 * lvl + 3, j] = rng.uniform(0.99, 1.03, size=3)
        target[1, 3 * lvl:3 * lvl + 3, j] = rng.uniform(0.95, 1.01, size=3)
        target[2, 3 * lvl:3 * lvl + 3, j] = rng.uniform(0.95, 1.01, size=3)
        organ[:, :, :, j] = rng.uniform(0.002, 0.015, size=(3, 3, 12))
        cord[:, :, j] = rng.uniform(0.005, 0.035, size=(3, 4))
        bath[j] = float(rng.uniform(0.95, 1.25))
    perm = rng.permutation(B)
    return target[:, :, perm], organ[:, :, :, perm], cord[:, :, perm], bath[perm]


def generate_boundary_cases() -> list[tuple[str, dict]]:
    """Adversarial boundary, edge-dimension, numerical-stability and invariance cases."""
    rng = np.random.default_rng(2026123099)
    cases: list[tuple[str, dict]] = []

    def add(name: str, D: int, B: int, theta: np.ndarray, scans: np.ndarray, cal: np.ndarray, tau: float):
        t, o, c, b = _simple_beam_matrices(rng, B)
        cases.append((
            name,
            {
                "theta": np.asarray(theta, dtype=np.float64),
                "scans": np.asarray(scans, dtype=np.int64),
                "cal": np.asarray(cal, dtype=np.float64),
                "tau": float(tau),
                "target": t,
                "organ": o,
                "cord": c,
                "bath": b,
            },
        ))

    # 1. D=1 (exact index 0)
    add("B01_D1_single_draw", 1, 16,
        rng.uniform(0.05, 0.30, (1, 2, 7)),
        np.array([[0, 1, 0, 0, 0, 0, 0, 0], [0, 1, -1, 0, 0, 0, -1, 0]]),
        rng.uniform(0.75, 0.92, (1, 2, 8, 2)), 0.18)

    # 2. D=2 (linear interpolation at 0.975)
    add("B02_D2_linear_interp", 2, 20,
        np.array([np.full((2, 7), 0.08), np.full((2, 7), 0.32)]),
        np.array([[0, 0, 0, 0, 0, 0, 0, 0], [-1, 1, 0, 0, 0, 0, 0, 0]]),
        rng.uniform(0.72, 0.90, (2, 2, 8, 2)), 0.25)

    # 3. D=41 (exact integer index 0.975 * 40 = 39)
    add("B03_D41_exact_index39", 41, 32,
        rng.uniform(0.04, 0.28, (41, 2, 7)),
        np.array([[0, 1, 0, -1, 0, 0, 0, 0], [0, 0, 1, 0, 0, -1, 0, 0]]),
        rng.uniform(0.75, 0.92, (41, 2, 8, 2)), 0.15)

    # 4. D=64 (max draw count)
    add("B04_D64_max_draws", 64, 48,
        rng.uniform(0.03, 0.30, (64, 2, 7)),
        np.array([[1, 0, 0, 0, 0, 1, 0, 0], [1, -1, 0, 0, 0, 0, 0, -1]]),
        rng.uniform(0.70, 0.94, (64, 2, 8, 2)), 0.16)

    # 5. B=8 (minimum field count)
    add("B05_B8_min_fields", 8, 8,
        rng.uniform(0.05, 0.25, (8, 2, 7)),
        np.array([[0, 1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, -1, -1, -1, -1]]),
        rng.uniform(0.78, 0.93, (8, 2, 8, 2)), 0.15)

    # 6. B=192 (maximum field count)
    add("B06_B192_max_fields", 16, 192,
        rng.uniform(0.05, 0.25, (16, 2, 7)),
        np.array([[0, 1, 1, 0, 0, 0, 0, 0], [-1, 1, 0, 0, 0, 0, -1, 0]]),
        rng.uniform(0.75, 0.92, (16, 2, 8, 2)), 0.15)

    # 7. All unobserved scans (-1 everywhere -> posterior == prior)
    add("B07_all_unobserved_prior", 12, 24,
        rng.uniform(0.04, 0.26, (12, 2, 7)),
        np.full((2, 8), -1, dtype=np.int64),
        rng.uniform(0.65, 0.95, (12, 2, 8, 2)), 0.20)

    # 8. All negative scans with K=1 floor (field=0 is diagnostically feasible!)
    add("B08_all_negative_K1_floor", 10, 16,
        rng.uniform(0.005, 0.015, (10, 2, 7)),
        np.zeros((2, 8), dtype=np.int64),
        np.full((10, 2, 8, 2), 0.90, dtype=np.float64), 0.25)

    # 9. All positive scans (only field=255 feasible, miss[:, 255] == 0.0)
    add("B09_all_positive_mask255", 10, 24,
        rng.uniform(0.10, 0.40, (10, 2, 7)),
        np.ones((2, 8), dtype=np.int64),
        rng.uniform(0.75, 0.92, (10, 2, 8, 2)), 0.05)

    # 10. Discordant scans with tight tau cleanly separated (> 5e-5 >> 2e-9 tolerance) from all mask q975 values
    th10 = rng.uniform(0.06, 0.24, (16, 2, 7))
    sc10 = np.array([[0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0]], dtype=np.int64)
    ca10 = rng.uniform(0.75, 0.90, (16, 2, 8, 2))
    _, m10 = ref_assess({"theta": th10, "scans": sc10, "cal": ca10})
    q10 = q975_linear(m10)
    pos10 = positive_mask(sc10)
    q_vals = sorted({float(q10[f]) for f in range(256) if (f & pos10) == pos10 and 0.04 < float(q10[f]) < 0.35})
    tau10 = 0.15
    for a, b in zip(q_vals, q_vals[1:]):
        if b - a >= 1e-3:
            tau10 = 0.5 * (a + b)
            break
    add("B10_discordant_strict_tau", 16, 32, th10, sc10, ca10, tau10)

    # 11. Extreme probabilities (near 0 and near 1) testing float64 stability
    th11 = rng.uniform(1e-4, 0.01, (12, 2, 7))
    th11[:, 0, 1] = rng.uniform(0.95, 0.99, 12)
    th11[:, 0, 5] = rng.uniform(0.92, 0.985, 12)
    ca11 = rng.uniform(0.06, 0.994, (12, 2, 8, 2))
    sc11 = np.array([[0, 1, 1, 0, 0, 0, 0, 0], [0, 1, 0, -1, 0, 0, 0, 0]], dtype=np.int64)
    add("B11_extreme_probabilities", 12, 24, th11, sc11, ca11, 0.15)

    for _, c in cases:
        c.update(volume=.95, **acquisition(rng, np.ones((3,12)), .5, .01, .05, .1))
    return cases


def generate_evidence_unit_cases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Direct unit tests for Unilateral.evidence(self, findings, calibration)."""
    rng = np.random.default_rng(2026123077)
    out = []
    specs = [
        ("E01_all_unobserved", np.full((2, 4), -1, dtype=np.int64), rng.uniform(0.6, 0.95, (2, 4, 2))),
        ("E02_all_negative", np.zeros((2, 4), dtype=np.int64), rng.uniform(0.7, 0.95, (2, 4, 2))),
        ("E03_all_positive", np.ones((2, 4), dtype=np.int64), rng.uniform(0.7, 0.95, (2, 4, 2))),
        ("E04_mixed_asymmetric", np.array([[0, 1, -1, 0], [1, 0, 1, -1]], dtype=np.int64),
         np.array([[[0.91, 0.72], [0.83, 0.88], [0.77, 0.69], [0.95, 0.81]],
                   [[0.64, 0.93], [0.89, 0.61], [0.82, 0.79], [0.71, 0.85]]], dtype=np.float64)),
        ("E05_discordant_all_levels", np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int64),
         rng.uniform(0.65, 0.94, (2, 4, 2))),
        ("E06_extreme_near_zero_one", np.array([[0, 1, 0, 1], [1, 0, -1, 1]], dtype=np.int64),
         np.array([[[0.995, 0.02], [0.03, 0.992], [0.98, 0.05], [0.04, 0.97]],
                   [[0.02, 0.99], [0.991, 0.04], [0.50, 0.50], [0.96, 0.03]]], dtype=np.float64)),
        ("E07_single_entry_obs", np.array([[-1, -1, 1, -1], [-1, -1, -1, -1]], dtype=np.int64),
         rng.uniform(0.55, 0.95, (2, 4, 2))),
        ("E08_spec_vs_sens_swap_trap", np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.int64),
         np.array([[[0.95, 0.55], [0.55, 0.95], [0.92, 0.58], [0.58, 0.92]],
                   [[0.52, 0.96], [0.96, 0.52], [0.54, 0.94], [0.94, 0.54]]], dtype=np.float64)),
    ]
    for name, findings, cal in specs:
        theta_side = rng.uniform(0.05, 0.35, size=7)
        out.append((name, theta_side, findings, cal))
    return out
