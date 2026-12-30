"""Independent deterministic biophysical ensemble generators for hidden verification."""

import numpy as np


REGIME_SPECS = [
    {
        "id": 0,
        "name": "single_replica_helix_hinge",
        "motif": "helix_hinge",
        "n_range": (24, 36),
        "R": 1,
        "T": 100,
        "S": 4,
        "k": 24,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.30,
        "cutoff_q": 0.36,
        "conf_mode": "uniform",
        "pop_skew": 0.9,
    },
    {
        "id": 1,
        "name": "beta_sheet_zipping",
        "motif": "beta_sheet",
        "n_range": (28, 42),
        "R": 3,
        "T": 55,
        "S": 4,
        "k": 24,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.30,
        "cutoff_q": 0.34,
        "conf_mode": "core",
        "pop_skew": 1.0,
    },
    {
        "id": 2,
        "name": "two_domain_allostery",
        "motif": "two_domain",
        "n_range": (34, 48),
        "R": 3,
        "T": 60,
        "S": 5,
        "k": 26,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.25,
        "cutoff_q": 0.32,
        "conf_mode": "domain1",
        "pop_skew": 1.0,
    },
    {
        "id": 3,
        "name": "catalytic_loop_gating",
        "motif": "loop_pocket",
        "n_range": (28, 40),
        "R": 2,
        "T": 80,
        "S": 5,
        "k": 26,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.30,
        "cutoff_q": 0.34,
        "conf_mode": "core_low",
        "pop_skew": 1.1,
    },
    {
        "id": 4,
        "name": "coiled_coil_breathing",
        "motif": "coiled_coil",
        "n_range": (30, 44),
        "R": 4,
        "T": 45,
        "S": 5,
        "k": 27,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.25,
        "cutoff_q": 0.32,
        "conf_mode": "mild",
        "pop_skew": 1.0,
    },
    {
        "id": 5,
        "name": "beta_barrel_skewed_pop",
        "motif": "beta_barrel",
        "n_range": (24, 38),
        "R": 3,
        "T": 60,
        "S": 5,
        "k": 26,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.25,
        "cutoff_q": 0.36,
        "conf_mode": "core",
        "pop_skew": 1.25,
    },
    {
        "id": 6,
        "name": "large_chain_multimode",
        "motif": "globular",
        "n_range": (50, 74),
        "R": 2,
        "T": 75,
        "S": 4,
        "k": 26,
        "n_modes": 8,
        "decay": 0.52,
        "noise_amp": 0.06,
        "aff_scale": 2.35,
        "cutoff_q": 0.30,
        "conf_mode": "grad",
        "pop_skew": 1.0,
    },
    {
        "id": 7,
        "name": "four_replica_deep_serial",
        "motif": "helix_hinge",
        "n_range": (22, 34),
        "R": 4,
        "T": 50,
        "S": 6,
        "k": 28,
        "n_modes": 7,
        "decay": 0.50,
        "noise_amp": 0.06,
        "aff_scale": 2.05,
        "cutoff_q": 0.34,
        "conf_mode": "domain1",
        "pop_skew": 1.15,
    },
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


def make_backbone(motif, n_res, rng):
    pts = np.zeros((n_res, 3), dtype=np.float64)
    if motif == "helix_hinge":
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
    elif motif == "beta_sheet":
        s_len = max(n_res // 3, 4)
        for i in range(n_res):
            strand = min(i // s_len, 2)
            pos = i - strand * s_len
            if strand % 2 == 1:
                pos = s_len - 1 - pos
            pleat = 0.9 * ((-1.0) ** i)
            twist = 0.08 * pos * (strand - 1)
            pts[i] = [
                4.7 * strand + 0.5 * np.sin(twist),
                pleat + 0.6 * np.cos(twist),
                3.3 * pos,
            ]
    elif motif == "two_domain":
        n1 = max(int(n_res * 0.45), 4)
        nl = min(4, max(n_res - n1 - 3, 1))
        for i in range(n1):
            t = i / float(max(n1 - 1, 1))
            ang = i * 1.65
            rad = 5.2 + 1.8 * np.sin(2.5 * np.pi * t)
            pts[i] = [rad * np.cos(ang), rad * np.sin(ang), 1.35 * i]
        p0 = pts[n1 - 1]
        for j in range(nl):
            pts[n1 + j] = p0 + np.array([1.2 * (j + 1), 0.6 * np.sin(j), 2.5 * (j + 1)])
        p1 = pts[n1 + nl - 1]
        rem = max(n_res - n1 - nl, 1)
        for i in range(n1 + nl, n_res):
            k = i - (n1 + nl)
            ang = k * 1.65 + 0.7
            rad = 5.0 + 1.6 * np.cos(2.0 * np.pi * k / float(rem))
            pts[i] = p1 + np.array([rad * np.cos(ang), rad * np.sin(ang), 1.35 * k])
    elif motif == "loop_pocket":
        for i in range(n_res):
            t = i / float(max(n_res - 1, 1))
            ang = 2.4 * np.pi * t
            rad = 7.0 + 2.0 * np.sin(4.0 * np.pi * t)
            z = 11.0 * t + 2.2 * np.cos(3.0 * np.pi * t)
            pts[i] = [rad * np.cos(ang), rad * np.sin(ang), z]
    elif motif == "coiled_coil":
        half = n_res // 2
        for i in range(half):
            a = i * 1.72
            sa = 0.05 * i
            cx, cy = 4.4 * np.cos(sa), 4.4 * np.sin(sa)
            pts[i] = [cx + 2.2 * np.cos(a), cy + 2.2 * np.sin(a), 1.48 * i]
        for i in range(half, n_res):
            k = n_res - 1 - i
            a = k * 1.72 + np.pi
            sa = 0.05 * k + np.pi
            cx, cy = 4.4 * np.cos(sa), 4.4 * np.sin(sa)
            pts[i] = [cx + 2.2 * np.cos(a), cy + 2.2 * np.sin(a), 1.48 * k]
    elif motif == "beta_barrel":
        s_len = max(n_res // 4, 2)
        for i in range(n_res):
            strand = min(i // s_len, 3)
            loc = i - strand * s_len
            ang = strand * (np.pi / 2.0) + 0.25 * loc / float(s_len)
            z = loc * 3.1
            if strand % 2 == 1:
                z = (s_len - 1) * 3.1 - z
            pts[i] = [5.8 * np.cos(ang), 5.8 * np.sin(ang), z]
    else:
        for i in range(n_res):
            t = i / float(max(n_res - 1, 1))
            pts[i] = [
                6.5 * np.cos(3.1 * np.pi * t) + 2.3 * np.cos(1.7 * i),
                6.5 * np.sin(3.1 * np.pi * t) + 2.3 * np.sin(1.7 * i),
                13.0 * t + 1.8 * np.sin(5.0 * np.pi * t),
            ]
    pts += rng.normal(0.0, 0.2, size=pts.shape)
    pts -= pts.mean(axis=0)
    return pts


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
    """Generate one deterministic scored trajectory in regime_id (0..7), case_idx (0..63)."""
    spec = REGIME_SPECS[regime_id]
    rng = np.random.default_rng(710000 + regime_id * 10000 + case_idx)

    n_lo, n_hi = spec["n_range"]
    n_res = int(rng.integers(n_lo, n_hi + 1))
    R = int(spec["R"])
    T = int(spec["T"])
    S = int(spec["S"])
    k = int(spec["k"])
    n_modes = int(spec["n_modes"])
    decay = float(spec["decay"])
    noise_amp = float(spec["noise_amp"])
    aff_scale = float(spec["aff_scale"])
    c_q = float(spec["cutoff_q"])
    conf_mode = spec["conf_mode"]
    pop_skew = float(spec["pop_skew"])
    motif = spec["motif"]

    F = R * T
    ref = make_backbone(motif, n_res, rng)

    t_idx = np.linspace(0.0, 1.0, n_res)
    if conf_mode == "uniform":
        conf = np.ones(n_res, dtype=np.float64)
    elif conf_mode == "core":
        conf = 0.2 + 0.8 * np.exp(-((t_idx - 0.5) / 0.28) ** 2)
    elif conf_mode == "domain1":
        conf = np.where(t_idx < 0.45, 1.0, 0.08)
    elif conf_mode == "core_low":
        conf = np.where((t_idx > 0.35) & (t_idx < 0.65), 0.1, 1.0)
    elif conf_mode == "mild":
        conf = 0.5 + 0.5 * np.cos(np.pi * (t_idx - 0.5)) ** 2
    else:
        conf = 0.15 + 0.85 * t_idx
    conf = np.asarray(conf, dtype=np.float64)

    modes = np.zeros((n_modes, n_res, 3), dtype=np.float64)
    for m in range(n_modes):
        freq = (m + 1) * np.pi
        phase = rng.uniform(0.0, 2.0 * np.pi, size=3)
        amp = rng.normal(0.0, 1.0, size=3)
        amp /= np.linalg.norm(amp) + 1e-12
        shape_fn = np.sin(freq * t_idx[:, None] + phase[None, :])
        if m == 0 and motif in ("helix_hinge", "two_domain"):
            hinge = np.clip((t_idx - 0.42) / 0.58, 0.0, 1.0)[:, None]
            modes[m] = hinge * amp[None, :] * 3.4
        elif m == 0 and motif == "loop_pocket":
            loop = np.exp(-((t_idx - 0.5) / 0.16) ** 2)[:, None]
            modes[m] = loop * amp[None, :] * 3.8
        else:
            modes[m] = shape_fn * amp[None, :] * (2.5 / ((m + 1) ** decay))

    z = np.zeros((F, n_modes), dtype=np.float64)
    n_basins = 4
    basin_centers = rng.normal(0.0, 1.2, size=(n_basins, n_modes))
    for r in range(R):
        logits = rng.normal(0.0, 0.85, size=n_basins)
        probs_b = np.exp(logits - logits.max())
        probs_b /= probs_b.sum()
        b_assign = rng.choice(n_basins, size=T, p=probs_b)
        for t in range(T):
            f = r * T + t
            z[f] = basin_centers[b_assign[t]] + rng.normal(0.0, 0.65, size=n_modes)

    coords_aligned_pre = np.empty((F, n_res, 3), dtype=np.float64)
    coords = np.empty((R, T, n_res, 3), dtype=np.float64)
    for r in range(R):
        for t in range(T):
            f = r * T + t
            frame = ref + np.tensordot(z[f], modes, axes=(0, 0))
            raw_n = rng.normal(0.0, noise_amp, size=(n_res, 3))
            sm = raw_n.copy()
            sm[1:-1] = 0.25 * raw_n[:-2] + 0.5 * raw_n[1:-1] + 0.25 * raw_n[2:]
            frame = frame + sm
            coords_aligned_pre[f] = frame
            rot = random_proper_rotation(rng)
            shift = rng.normal(0.0, 12.0, size=3)
            coords[r, t] = frame @ rot + shift

    iu, ju = np.triu_indices(n_res, 4)
    diffs = coords_aligned_pre[:, iu, :] - coords_aligned_pre[:, ju, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
    cutoff = _safe_cutoff(coords_aligned_pre, max(float(np.quantile(dists, c_q)), 4.5))

    if R == 1:
        rep_mass = np.array([1.0], dtype=np.float64)
    else:
        rep_logits = rng.normal(0.0, 0.45 * pop_skew, size=R)
        rep_mass = np.exp(rep_logits - rep_logits.max())
        rep_mass /= rep_mass.sum()

    base = np.empty(F, dtype=np.float64)
    e_dir = rng.normal(0.0, 1.0, size=n_modes)
    e_dir /= np.linalg.norm(e_dir) + 1e-12
    for r in range(R):
        zf = z[r * T : (r + 1) * T]
        raw = np.exp(
            -0.5 * pop_skew * (zf @ e_dir) + rng.normal(0.0, 0.2 * pop_skew, size=T)
        )
        raw /= raw.sum()
        base[r * T : (r + 1) * T] = rep_mass[r] * raw
    base /= base.sum()

    bias = np.ones((S, F), dtype=np.float64)
    ones_row = int(rng.integers(0, S))
    for s in range(S):
        if s == ones_row:
            continue
        w_dir = rng.normal(0.0, 1.0, size=n_modes)
        w_dir /= np.linalg.norm(w_dir) + 1e-12
        score = z @ w_dir + rng.normal(0.0, 0.18, size=F)
        score = (score - score.mean()) / (score.std() + 1e-12)
        bias[s] = np.clip(np.exp(aff_scale * score), 1e-5, 1e5)

    return {
        "name": f"r{regime_id}_c{case_idx:02d}",
        "reference": ref,
        "confidence": conf,
        "coordinates": coords,
        "cutoff": cutoff,
        "base": base,
        "bias": bias,
        "k": k,
    }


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
    ref = make_backbone("helix_hinge", n_res, rng)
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
        # 12. Max S=6 stages (13 structural states, 12 activities)
        _make_interface_case("edge_S6_13states", 61012, n_res=20, R=3, T=25, S=6, k=18, ones_row=5),
    ]
