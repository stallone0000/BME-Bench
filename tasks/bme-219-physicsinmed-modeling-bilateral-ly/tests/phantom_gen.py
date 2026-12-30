"""Independent Bayesian drainage reference and hidden 12-regime phantom generator.
Derived strictly from environment/CONTRACT.md without importing /workspace code.
"""
from __future__ import annotations

import numpy as np

LIMITS_POOLED = np.array([0.159, 0.162, 0.151, 1.378, 0.580], dtype=np.float64)
LIMITS_REGIME = np.array([0.194, 0.187, 0.178, 1.440, 0.741], dtype=np.float64)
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
    D = theta.shape[0]
    posterior = np.empty((D, 16, 16), dtype=np.float64)
    miss = np.empty((D, 256), dtype=np.float64)
    for d in range(D):
        pi = ref_unilateral_prior(theta[d, 0])
        pc = ref_unilateral_prior(theta[d, 1])
        ei = ref_unilateral_evidence(scans[:, :4], cal[d, :, :4, :])
        ec = ref_unilateral_evidence(scans[:, 4:], cal[d, :, 4:, :])
        joint = np.outer(pi * ei, pc * ec)
        total = float(np.sum(joint))
        joint = joint / total
        posterior[d] = joint
        miss[d] = MISS_MATRIX @ joint.reshape(256)
        miss[d, 255] = 0.0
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


def eval_case_losses(case: dict, miss_ref: np.ndarray, K: int, field: int, weights: np.ndarray) -> np.ndarray:
    """Exact CONTRACT loss vector: [ipsi_sal, contra_sal, swallowing, bath, residual]."""
    organ_d = np.einsum("sgkb,b->sgk", case["organ"], weights)
    organ_max = np.max(organ_d, axis=0)  # (3, 12)
    spared = np.empty(3, dtype=np.float64)
    scale = 100.0 / float(K * K)
    for g in range(3):
        spared[g] = float(np.mean(np.sort(organ_max[g])[:8])) * scale
    bath_loss = float(np.dot(case["bath"], weights)) / float(K)
    residual_loss = float(np.mean(miss_ref[:, int(field)])) / float(case["tau"])
    return np.array([spared[0], spared[1], spared[2], bath_loss, residual_loss], dtype=np.float64)


# ---------------------------------------------------------------------------
# 12 Distinct Clinical/Physical Hidden Regimes (40 independent phantoms each)
# ---------------------------------------------------------------------------

REGIME_SPECS = [
    # (name, seed_offset, D_range, B_range, spread_mode, scan_mode, setup_amp, cross_amp, cord_tight, spared_mult, bath_scale, tau_tight)
    ("regime_01_lateralized_standard",      101, (12, 24), (36, 52),  "lat",      "clean",      0.05, 0.05, 0.36, 1.00, 1.20, 1.025),
    ("regime_02_midline_bilateral_coupled", 102, (16, 28), (40, 60),  "midline",  "clean",      0.06, 0.06, 0.40, 1.02, 1.22, 1.025),
    ("regime_03_missing_modality_sparse",   103, (20, 40), (40, 60),  "midline",  "missing",    0.06, 0.06, 0.38, 1.01, 1.21, 1.025),
    ("regime_04_discordant_false_positive", 104, (18, 36), (40, 60),  "lat",      "discordant", 0.06, 0.06, 0.40, 1.01, 1.21, 1.025),
    ("regime_05_heavy_tail_posterior",      105, (28, 56), (44, 64),  "bimodal",  "noisy",      0.05, 0.05, 0.38, 1.00, 1.20, 1.020),
    ("regime_06_tight_cord_constraint",     106, (16, 28), (44, 64),  "midline",  "clean",      0.06, 0.06, 0.56, 1.02, 1.23, 1.025),
    ("regime_07_high_setup_sensitivity",    107, (16, 28), (44, 64),  "lat",      "noisy",      0.12, 0.06, 0.42, 1.01, 1.22, 1.025),
    ("regime_08_strong_cross_dose_sharing", 108, (18, 32), (44, 68),  "chain",    "clean",      0.06, 0.11, 0.40, 1.01, 1.22, 1.020),
    ("regime_09_bimodal_parotid_trap",      109, (16, 28), (44, 68),  "midline",  "clean",      0.06, 0.06, 0.40, 1.05, 1.21, 1.025),
    ("regime_10_swallowing_constrictor",    110, (18, 32), (44, 68),  "chain",    "missing",    0.06, 0.07, 0.44, 1.04, 1.22, 1.025),
    ("regime_11_high_scatter_dense_bath",   111, (20, 36), (64, 96),  "midline",  "noisy",      0.07, 0.07, 0.44, 1.03, 1.25, 1.025),
    ("regime_12_multistress_large_library", 112, (28, 64), (84, 144), "bimodal",  "discordant", 0.10, 0.09, 0.50, 1.05, 1.24, 1.020),
]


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


def generate_regime_phantom(rng: np.random.Generator, spec: tuple) -> dict:
    (_name, _soff, D_rng, B_rng, spread_mode, scan_mode, setup_amp, cross_amp,
     cord_tight, spared_mult, bath_scale, tau_tight) = spec
    D = int(rng.integers(D_rng[0], D_rng[1] + 1))
    B = int(rng.integers(B_rng[0], B_rng[1] + 1))

    theta, scans, cal, tau, miss = _gen_spread_and_scans(rng, D, spread_mode, scan_mode, tau_tight)
    _pos, _feas, K, _q = diag_feasible_summary(scans, miss, tau)

    organ_blocks = [rng.permutation(12).reshape(3, 4) for _ in range(3)]
    target = np.zeros((3, 24, B), dtype=np.float64)
    organ = np.zeros((3, 3, 12, B), dtype=np.float64)
    cord = np.zeros((3, 4, B), dtype=np.float64)
    bath = np.zeros(B, dtype=np.float64)

    spared_per_lvl = 0.00134 * K * spared_mult
    cols = []

    def make_beam(primary_lvls: list[int], corridor_idx: int, kind: str):
        t_col = np.zeros((3, 24), dtype=np.float64)
        o_col = np.zeros((3, 3, 12), dtype=np.float64)
        c_col = np.zeros((3, 4), dtype=np.float64)
        is_shared = len(primary_lvls) == 2

        for lvl in primary_lvls:
            base_t = rng.uniform(0.98, 1.02, size=3)
            if kind == "setup_trap":
                t_col[0, 3 * lvl:3 * lvl + 3] = base_t * rng.uniform(1.10, 1.15)
                t_col[1, 3 * lvl:3 * lvl + 3] = base_t * rng.uniform(0.60, 0.72)
                t_col[2, 3 * lvl:3 * lvl + 3] = base_t * rng.uniform(0.62, 0.75)
            else:
                drop = 0.35 * setup_amp
                t_col[0, 3 * lvl:3 * lvl + 3] = base_t
                s1 = rng.uniform(-drop, drop * 0.4, size=3)
                s2 = -s1 * rng.uniform(0.5, 0.9)
                t_col[1, 3 * lvl:3 * lvl + 3] = np.clip(base_t * (1.0 - drop + s1), 0.88, 1.08)
                t_col[2, 3 * lvl:3 * lvl + 3] = np.clip(base_t * (1.0 - drop + s2), 0.88, 1.08)

            side_start = 0 if lvl < 4 else 4
            for nb in (lvl - 1, lvl + 1):
                if side_start <= nb < side_start + 4 and nb not in primary_lvls:
                    cd = cross_amp * rng.uniform(0.3, 0.9, size=3)
                    t_col[0, 3 * nb:3 * nb + 3] += cd
                    t_col[1, 3 * nb:3 * nb + 3] += cd * rng.uniform(0.9, 1.12)
                    t_col[2, 3 * nb:3 * nb + 3] += cd * rng.uniform(0.9, 1.12)

        lvl_mult = 1.50 if is_shared else 1.0
        for g in range(3):
            g_scale = (1.00, 1.02, 0.95)[g]
            eps_g = spared_per_lvl * g_scale * lvl_mult
            h_ref = min(0.76 / max(K + 1, 3), max(11.2 * eps_g, 0.052))
            if kind == "corridor":
                sac = organ_blocks[g][corridor_idx]
                c_mult = 1.0 if corridor_idx == 0 else 1.20
                base_o = eps_g * c_mult * rng.uniform(0.84, 1.12, size=12)
                base_o[sac] = h_ref * rng.uniform(0.90, 1.10, size=4)
            elif kind == "diffuse_trap":
                d_mid = min(0.28 * h_ref, max(3.0 * eps_g, 0.014))
                d_mid = max(d_mid, 2.55 * eps_g)
                base_o = np.full(12, d_mid, dtype=np.float64) * rng.uniform(0.95, 1.02, size=12)
                bump = [organ_blocks[g][0, 0], organ_blocks[g][1, 0], organ_blocks[g][2, 0], organ_blocks[g][1, 1]]
                base_o[bump] *= rng.uniform(1.05, 1.12, size=4)
            else:
                base_o = eps_g * rng.uniform(0.5, 0.8, size=12)

            o_col[0, g] = base_o
            o_col[1, g] = base_o * rng.uniform(1.0 - 0.2 * setup_amp, 1.0 + 0.6 * setup_amp, size=12)
            o_col[2, g] = base_o * rng.uniform(1.0 - 0.2 * setup_amp, 1.0 + 0.6 * setup_amp, size=12)

        if kind == "cord_trap":
            base_c = rng.uniform(0.45, 0.70, size=4)
        else:
            base_c = (cord_tight / max(K + 1, 3)) * rng.uniform(0.50, 0.90, size=4) * (1.4 if is_shared else 1.0)
        c_col[0] = base_c
        c_col[1] = base_c * rng.uniform(0.94, 1.0 + 0.5 * setup_amp, size=4)
        c_col[2] = base_c * rng.uniform(0.94, 1.0 + 0.5 * setup_amp, size=4)

        if is_shared:
            if kind == "diffuse_trap":
                b_val = bath_scale * 1.42 * rng.uniform(0.95, 1.03)
            else:
                b_val = bath_scale * 1.50 * rng.uniform(0.94, 1.06)
        elif kind == "diffuse_trap":
            b_val = bath_scale * rng.uniform(0.95, 1.03)
        elif kind == "setup_trap":
            b_val = bath_scale * rng.uniform(0.88, 0.96)
        elif kind == "cord_trap":
            b_val = bath_scale * rng.uniform(0.86, 0.94)
        else:
            c_pen = 1.0 if corridor_idx == 0 else 1.08
            b_val = bath_scale * c_pen * rng.uniform(1.03, 1.13)

        return t_col, o_col, c_col, float(b_val)

    for lvl in range(8):
        cols.append(make_beam([lvl], 0, "corridor"))
        cols.append(make_beam([lvl], 1, "corridor"))
        cols.append(make_beam([lvl], 0, "diffuse_trap"))

    adj_pairs = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
    for pair in adj_pairs:
        cols.append(make_beam(list(pair), 0, "corridor"))
        cols.append(make_beam(list(pair), 0, "diffuse_trap"))

    extra_kinds = ("corridor", "diffuse_trap", "setup_trap", "cord_trap")
    while len(cols) < B:
        if rng.random() < 0.30:
            pair = adj_pairs[int(rng.integers(0, len(adj_pairs)))]
            c_idx = int(rng.integers(0, 2))
            knd = "corridor" if rng.random() < 0.7 else "diffuse_trap"
            cols.append(make_beam(list(pair), c_idx, knd))
        else:
            lvl = int(rng.integers(0, 8))
            c_idx = int(rng.integers(0, 2))
            knd = extra_kinds[int(rng.integers(0, len(extra_kinds)))]
            cols.append(make_beam([lvl], c_idx, knd))

    perm = rng.permutation(B)
    for j, p in enumerate(perm):
        t_c, o_c, c_c, b_v = cols[p]
        target[:, :, j] = t_c
        organ[:, :, :, j] = o_c
        cord[:, :, j] = c_c
        bath[j] = b_v

    return {
        "theta": theta,
        "scans": scans,
        "cal": cal,
        "tau": float(tau),
        "target": target,
        "organ": organ,
        "cord": cord,
        "bath": bath,
    }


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
