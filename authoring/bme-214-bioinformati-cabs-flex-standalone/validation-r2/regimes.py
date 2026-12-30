"""Independent deterministic biophysical ensemble generators for hidden verification."""

import numpy as np


from phantoms import sample, SEED

REGIME_SPECS = [
    dict(id=i, name=name) for i,name in enumerate(
        ('protected_core', 'overlapping_basins', 'population_skew', 'mobile_termini'))
]


def random_proper_rotation(rng):
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0.0] = 1.0
    q = q @ np.diag(diag_sign)
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def make_backbone(n_res):
    pts = np.zeros((n_res, 3), dtype=np.float64)
    h1 = max(n_res // 2 - 2, 3)
    for i in range(h1):
        ang = i * 1.7453
        pts[i] = [2.3 * np.cos(ang), 2.3 * np.sin(ang), 1.5 * i]
    p_end = pts[h1 - 1]
    turn_len = min(4, n_res - h1)
    for j in range(turn_len):
        t = (j + 1) / float(max(turn_len, 1))
        pts[h1 + j] = p_end + np.array(
            [3.2 * np.sin(np.pi * t), 2.5 * t, 2.5 * (1.0 - t)]
        )
    base_p = pts[h1 + turn_len - 1]
    for i in range(h1 + turn_len, n_res):
        k = i - (h1 + turn_len)
        ang = k * 1.7453
        pts[i] = base_p + np.array(
            [6.5 + 2.3 * np.cos(ang), 2.3 * np.sin(ang), -1.5 * k]
        )
    return np.asarray(pts, dtype=np.float64)


def _safe_cutoff(coords_flat, cutoff_init):
    """Ensure no pairwise distance sits within 1e-7 of cutoff to avoid SVD rounding flips."""
    n_res = coords_flat.shape[1]
    iu, ju = np.triu_indices(n_res, 4)
    diffs = coords_flat[:, iu, :] - coords_flat[:, ju, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
    c = float(cutoff_init)
    for _ in range(20):
        if np.min(np.abs(dists - c)) > 1e-6:
            break
        c += 2.3e-5
    # Verify at least one varying contact
    cm = dists < c
    col_var = np.any(cm, axis=0) & np.any(~cm, axis=0)
    if not np.any(col_var):
        c = float(np.median(dists)) + 1.7e-4
    return c


def generate_scored_regime_case(regime_id, case_idx):
    case = sample(regime_id, case_idx, SEED)
    case['name'] = f'r{regime_id}_c{case_idx:03d}'
    return case


def generate_direct_profile_cases():
    """Generate direct Trajectory.profiles verification cases per CONTRACT.md."""
    cases = []
    rng = np.random.default_rng(51001)

    # 1. Basic 4 frames, R=1, single probability row
    c1 = rng.normal(0.0, 3.0, size=(1, 4, 8, 3))
    p1 = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float64)
    cases.append({"name": "direct_basic_4f_1row", "coords": c1, "probs": p1})

    # 2. Multi-replica (R=2, T=5, F=10), 4 probability rows including zero weights and one-hot
    c2 = rng.normal(0.0, 5.0, size=(2, 5, 12, 3))
    p2 = np.array(
        [
            [0.1] * 10,
            [0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.15, 0.0, 0.25, 0.1, 0.05, 0.2, 0.0, 0.15, 0.05],
        ],
        dtype=np.float64,
    )
    cases.append({"name": "direct_multirep_zero_onehot", "coords": c2, "probs": p2})

    # 3. Stationary residues (some residues completely frozen -> A=0, D row/col=0)
    c3 = rng.normal(0.0, 2.5, size=(1, 6, 10, 3))
    c3[:, :, 0, :] = np.array([1.25, -3.5, 7.0])
    c3[:, :, 4, :] = np.array([0.0, 0.0, 0.0])
    c3[:, :, 9, :] = np.array([-4.2, 9.1, 2.3])
    p3 = np.array(
        [
            [0.1, 0.2, 0.15, 0.25, 0.2, 0.1],
            [0.4, 0.0, 0.0, 0.6, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cases.append(
        {
            "name": "direct_stationary_residues",
            "coords": c3,
            "probs": p3,
            "stationary_idx": [0, 4, 9],
        }
    )

    # 4. Rigid translation invariance test (huge translation offset)
    c4_base = rng.normal(0.0, 2.0, size=(2, 4, 9, 3))
    shift = np.array([1234.5, -5678.25, 910.75], dtype=np.float64)
    p4 = np.array(
        [
            [0.125] * 8,
            [0.3, 0.1, 0.05, 0.05, 0.2, 0.15, 0.1, 0.05],
        ],
        dtype=np.float64,
    )
    cases.append(
        {
            "name": "direct_rigid_translation",
            "coords": c4_base + shift,
            "coords_unshifted": c4_base,
            "shift": shift,
            "probs": p4,
        }
    )

    # 5. Rigid rotation invariance test
    c5_base = rng.normal(0.0, 3.0, size=(3, 3, 11, 3))
    rot = random_proper_rotation(rng)
    p5 = np.array(
        [
            np.arange(1, 10, dtype=np.float64) / 45.0,
            np.arange(9, 0, -1, dtype=np.float64) / 45.0,
        ],
        dtype=np.float64,
    )
    cases.append(
        {
            "name": "direct_rigid_rotation",
            "coords": c5_base @ rot,
            "coords_unrotated": c5_base,
            "rot": rot,
            "probs": p5,
        }
    )

    # 6. All residues identical across frames (all zero variance)
    c6_single = rng.normal(0.0, 4.0, size=(1, 1, 8, 3))
    c6 = np.repeat(c6_single, 5, axis=1)
    p6 = np.array([[0.2, 0.1, 0.3, 0.15, 0.25]], dtype=np.float64)
    cases.append(
        {
            "name": "direct_all_stationary",
            "coords": c6,
            "probs": p6,
            "stationary_idx": list(range(8)),
        }
    )

    return cases


def _make_interface_case(
    name,
    seed,
    n_res,
    R,
    T,
    S,
    k,
    ones_row=0,
    aff_minmax=(0.2, 5.0),
    conf_range=(1.0, 1.0),
    rep_weights=None,
    big_rigid=False,
    exact_eq_cutoff=False,
):
    rng = np.random.default_rng(seed)
    F = R * T
    ref = make_backbone(n_res)
    if exact_eq_cutoff:
        # Place residues cleanly so pairwise distance (0, 4) equals exact 6.0 on frame 0
        ref = np.zeros((n_res, 3), dtype=np.float64)
        for i in range(n_res):
            ref[i] = [2.0 * np.cos(0.9 * i), 2.0 * np.sin(0.9 * i), 1.5 * i]
        # Force exact distance between residue 0 and residue 4 to be 6.0
        ref[4] = ref[0] + np.array([0.0, 0.0, 6.0])
        ref -= ref.mean(axis=0)

    if conf_range[0] == conf_range[1]:
        conf = np.ones(n_res, dtype=np.float64) * conf_range[0]
    else:
        conf = np.geomspace(conf_range[0], conf_range[1], n_res)

    t_idx = np.linspace(0.0, 1.0, n_res)
    modes = np.stack(
        [
            np.sin((m + 1) * np.pi * t_idx)[:, None] * rng.normal(0.0, 1.4, size=(1, 3))
            for m in range(3)
        ],
        axis=0,
    )
    z = rng.normal(0.0, 1.0, size=(F, 3))
    coords_pre = np.empty((F, n_res, 3), dtype=np.float64)
    coords = np.empty((R, T, n_res, 3), dtype=np.float64)
    for r in range(R):
        for t in range(T):
            f = r * T + t
            if exact_eq_cutoff and f == 0:
                frame = ref.copy()
                coords_pre[f] = frame
                coords[r, t] = frame.copy()
            else:
                frame = ref + np.tensordot(z[f], modes, axes=(0, 0))
                frame += rng.normal(0.0, 0.2, size=(n_res, 3))
                coords_pre[f] = frame
                rot = random_proper_rotation(rng)
                shift = rng.normal(0.0, 250.0 if big_rigid else 10.0, size=3)
                coords[r, t] = frame @ rot + shift

    if exact_eq_cutoff:
        cutoff = 6.0
    else:
        iu, ju = np.triu_indices(n_res, 4)
        diffs = coords_pre[:, iu, :] - coords_pre[:, ju, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        cutoff = _safe_cutoff(coords_pre, max(float(np.quantile(dists, 0.35)), 4.5))

    if rep_weights is None:
        rm = np.ones(R, dtype=np.float64) / R
    else:
        rm = np.asarray(rep_weights, dtype=np.float64)
        rm = rm / rm.sum()

    base = np.empty(F, dtype=np.float64)
    for r in range(R):
        raw = np.exp(rng.normal(0.0, 0.4, size=T))
        raw /= raw.sum()
        base[r * T : (r + 1) * T] = rm[r] * raw
    base /= base.sum()

    bias = np.ones((S, F), dtype=np.float64)
    lo, hi = aff_minmax
    log_lo, log_hi = np.log(lo), np.log(hi)
    for s in range(S):
        if s == ones_row:
            continue
        vals = rng.uniform(0.0, 1.0, size=F)
        # Ensure extremes hit exact bounds on extreme test
        if F >= 2:
            vals[0] = 0.0
            vals[-1] = 1.0
        bias[s] = np.exp(log_lo + vals * (log_hi - log_lo))
        bias[s] = np.clip(bias[s], 1e-6, 1e6)

    return {
        "name": name,
        "reference": ref,
        "confidence": conf,
        "coordinates": coords,
        "cutoff": cutoff,
        "base": base,
        "bias": bias,
        "k": k,
    }


def generate_interface_edge_cases():
    """Generate 12 boundary and interface stress cases covering the full CONTRACT.md domain."""
    return [
        # 1. Absolute minimum valid dimensions: N=8, R=1, T=6, F=6, S=2, k=3
        _make_interface_case("edge_min_dims", 61001, n_res=8, R=1, T=6, S=2, k=3, ones_row=0),
        # 2. Maximum valid dimensions: N=80, R=4, T=75, F=300, S=6, k=40
        _make_interface_case("edge_max_dims", 61002, n_res=80, R=4, T=75, S=6, k=40, ones_row=3),
        # 3. k = F - 1 (retain all but 1 frame)
        _make_interface_case("edge_k_equals_F_minus_1", 61003, n_res=12, R=2, T=5, S=2, k=9, ones_row=1),
        # 4. k = R (exact 1 frame per replica -> forced exact replica mass)
        _make_interface_case(
            "edge_k_equals_R",
            61004,
            n_res=14,
            R=4,
            T=2,
            S=3,
            k=4,
            ones_row=1,
            rep_weights=[0.4, 0.3, 0.2, 0.1],
        ),
        # 5. R=4, T=2, F=8, k=7
        _make_interface_case("edge_R4_T2_k7", 61005, n_res=10, R=4, T=2, S=2, k=7, ones_row=0),
        # 6. Extreme affinity dynamic range [1e-6, 1e6]
        _make_interface_case(
            "edge_extreme_affinities",
            61006,
            n_res=16,
            R=2,
            T=20,
            S=4,
            k=10,
            ones_row=2,
            aff_minmax=(1e-6, 1e6),
        ),
        # 7. All-ones row at last index (s = S - 1)
        _make_interface_case("edge_ones_row_last", 61007, n_res=18, R=2, T=15, S=4, k=8, ones_row=3),
        # 8. Strong confidence range [1e-3, 1e2] + huge rigid transforms (+/- 500 A)
        _make_interface_case(
            "edge_strong_conf_big_rigid",
            61008,
            n_res=20,
            R=2,
            T=16,
            S=3,
            k=9,
            ones_row=1,
            conf_range=(1e-3, 1e2),
            big_rigid=True,
        ),
        # 9. Exact cutoff equality boundary (dist == cutoff -> contact must be 0.0)
        _make_interface_case(
            "edge_exact_cutoff_eq",
            61009,
            n_res=10,
            R=1,
            T=10,
            S=2,
            k=5,
            ones_row=0,
            exact_eq_cutoff=True,
        ),
        # 10. Severe replica mass skew [0.85, 0.10, 0.04, 0.01]
        _make_interface_case(
            "edge_severe_replica_skew",
            61010,
            n_res=16,
            R=4,
            T=12,
            S=3,
            k=10,
            ones_row=0,
            rep_weights=[0.85, 0.10, 0.04, 0.01],
        ),
        # 11. Single replica max T=100
        _make_interface_case("edge_R1_T100", 61011, n_res=16, R=1, T=100, S=3, k=15, ones_row=1),
        # 12. Max S=6 stages (26 structural rows, 12 activities)
        _make_interface_case("edge_S6_26rows", 61012, n_res=20, R=3, T=25, S=6, k=18, ones_row=5),
    ]
