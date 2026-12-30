"""Independent deterministic biophysical workload generators for hidden verification."""

from __future__ import annotations

import numpy as np

from reference_physics import ref_contacts, ref_superimpose


def random_proper_rotation(rng: np.random.Generator) -> np.ndarray:
    """Draw a proper 3x3 rotation matrix Q in SO(3) with det(Q) = +1."""
    mat = rng.normal(size=(3, 3))
    q_mat, r_mat = np.linalg.qr(mat)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    q_mat = q_mat * signs[None, :]
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] = -q_mat[:, 0]
    return q_mat


def apply_random_rigid_motions(rng: np.random.Generator, coords: np.ndarray) -> np.ndarray:
    """Apply an independent proper rotation and translation to every frame."""
    r_count, t_count, n_res, _ = coords.shape
    out = np.empty_like(coords, dtype=np.float64)
    for r_idx in range(r_count):
        for t_idx in range(t_count):
            rot = random_proper_rotation(rng)
            shift = rng.uniform(-40.0, 40.0, size=(1, 3))
            out[r_idx, t_idx] = coords[r_idx, t_idx] @ rot + shift
    return out


def make_fold_template(rng: np.random.Generator, fold_kind: int, n_res: int) -> np.ndarray:
    """Construct realistic 3D C-alpha backbone templates for four fold architectures."""
    idx = np.arange(n_res, dtype=np.float64)
    if fold_kind == 0:
        # Two-domain helix-turn-helix cleft
        half = n_res // 2
        i1 = np.arange(half, dtype=np.float64)
        i2 = np.arange(n_res - half, dtype=np.float64)
        c1 = np.stack([2.3 * np.cos(i1 * 1.745), 2.3 * np.sin(i1 * 1.745), 1.5 * i1], axis=1)
        cleft = float(rng.uniform(5.8, 7.0))
        c2 = np.stack(
            [cleft + 2.3 * np.cos(i2 * 1.745), 2.3 * np.sin(i2 * 1.745), 1.5 * (half - 1) - 1.5 * i2],
            axis=1,
        )
        ref = np.vstack([c1, c2])
    elif fold_kind == 1:
        # Antiparallel 3-strand beta-sheet + flexible loop
        s1 = n_res // 3
        s2 = n_res // 3
        s3 = n_res - s1 - s2
        sep = float(rng.uniform(4.5, 5.2))
        p1 = np.stack([np.zeros(s1), 0.8 * ((-1.0) ** np.arange(s1)), 3.3 * np.arange(s1)], axis=1)
        p2 = np.stack(
            [sep * np.ones(s2), 0.8 * ((-1.0) ** np.arange(s2)), 3.3 * (s1 - 1) - 3.3 * np.arange(s2)],
            axis=1,
        )
        p3 = np.stack([2.0 * sep * np.ones(s3), 0.8 * ((-1.0) ** np.arange(s3)), 3.3 * np.arange(s3)], axis=1)
        ref = np.vstack([p1, p2, p3])
    elif fold_kind == 2:
        # 3-helix bundle with flexible N/C termini
        s1 = n_res // 3
        s2 = n_res // 3
        s3 = n_res - s1 - s2
        a1 = np.stack([2.3 * np.cos(np.arange(s1) * 1.745), 2.3 * np.sin(np.arange(s1) * 1.745), 1.5 * np.arange(s1)], axis=1)
        a2 = np.stack(
            [6.4 + 2.3 * np.cos(np.arange(s2) * 1.745), 1.4 + 2.3 * np.sin(np.arange(s2) * 1.745), 1.5 * (s1 - 1) - 1.5 * np.arange(s2)],
            axis=1,
        )
        a3 = np.stack(
            [3.2 + 2.3 * np.cos(np.arange(s3) * 1.745), 6.0 + 2.3 * np.sin(np.arange(s3) * 1.745), 1.5 * np.arange(s3)],
            axis=1,
        )
        ref = np.vstack([a1, a2, a3])
    else:
        # Compact beta-alpha-beta fold
        s1 = n_res // 3
        s2 = n_res // 3
        s3 = n_res - s1 - s2
        b1 = np.stack([np.zeros(s1), 0.7 * ((-1.0) ** np.arange(s1)), 3.2 * np.arange(s1)], axis=1)
        h1 = np.stack(
            [5.5 + 2.3 * np.cos(np.arange(s2) * 1.745), 2.3 * np.sin(np.arange(s2) * 1.745), 3.2 * (s1 - 1) - 1.6 * np.arange(s2)],
            axis=1,
        )
        b2 = np.stack([4.9 * np.ones(s3), 5.1 + 0.7 * ((-1.0) ** np.arange(s3)), 3.2 * np.arange(s3)], axis=1)
        ref = np.vstack([b1, h1, b2])

    # Small fold-specific geometric curvature so each trajectory has unique backbone geometry
    curve = rng.normal(0.0, 0.12, size=(1, 3)) * np.sin(np.pi * idx / max(1.0, n_res - 1.0))[:, None]
    ref = ref + curve
    ref -= np.mean(ref, axis=0, keepdims=True)
    return ref.astype(np.float64)


def make_collective_modes(fold_kind: int, n_res: int) -> np.ndarray:
    """Three normalized smooth collective motion modes tailored to fold topology."""
    idx = np.arange(n_res, dtype=np.float64)
    half = n_res // 2
    modes = np.zeros((3, n_res, 3), dtype=np.float64)
    modes[0, half:, 0] = np.linspace(0.0, 1.0, n_res - half)
    modes[0, half:, 2] = -0.4 * np.linspace(0.0, 1.0, n_res - half)

    modes[1, :, 1] = np.sin(np.pi * idx / max(1.0, n_res - 1.0))
    modes[1, half:, 0] = 0.5 * np.cos(np.pi * np.arange(n_res - half) / max(1.0, n_res - half))

    if fold_kind == 2:
        t_len = min(4, n_res // 4)
        modes[2, :t_len, 2] = np.linspace(1.4, 0.2, t_len)
        modes[2, -t_len:, 1] = np.linspace(0.2, 1.4, t_len)
        modes[2, :, 0] = 0.3 * np.cos(2.0 * np.pi * idx / max(1.0, n_res - 1.0))
    else:
        modes[2, :, 0] = 0.7 * np.cos(2.0 * np.pi * idx / max(1.0, n_res - 1.0))
        modes[2, :, 1] = 0.7 * np.sin(2.0 * np.pi * idx / max(1.0, n_res - 1.0))

    for m_idx in range(3):
        rms = np.sqrt(np.mean(np.sum(modes[m_idx] ** 2, axis=1)))
        modes[m_idx] /= rms + 1e-12
    return modes


def make_rich_collective_modes(fold_kind: int, n_res: int) -> np.ndarray:
    """Six normalized smooth collective motion modes tailored to fold topology."""
    idx = np.arange(n_res, dtype=np.float64)
    u = idx / max(1.0, n_res - 1.0)
    half = n_res // 2
    modes = np.zeros((6, n_res, 3), dtype=np.float64)

    # Mode 0: domain hinge / cleft opening
    modes[0, half:, 0] = np.linspace(0.0, 1.0, n_res - half)
    modes[0, half:, 2] = -0.45 * np.linspace(0.0, 1.0, n_res - half)

    # Mode 1: global lateral bend / shear
    modes[1, :, 1] = np.sin(np.pi * u)
    modes[1, half:, 0] = 0.5 * np.cos(np.pi * np.arange(n_res - half) / max(1, n_res - half))

    # Mode 2: torsion / twist (or terminal fraying for bundle fold)
    if fold_kind == 2:
        t_len = min(5, max(2, n_res // 4))
        modes[2, :t_len, 2] = np.linspace(1.5, 0.2, t_len)
        modes[2, -t_len:, 1] = np.linspace(0.2, 1.5, t_len)
        modes[2, :, 0] = 0.3 * np.cos(2.0 * np.pi * u)
    else:
        modes[2, :, 0] = 0.7 * np.cos(2.0 * np.pi * u)
        modes[2, :, 1] = 0.7 * np.sin(2.0 * np.pi * u)

    # Mode 3: longitudinal breathing / compression
    modes[3, :, 2] = np.sin(2.0 * np.pi * u)
    modes[3, :, 0] = 0.4 * np.sin(3.0 * np.pi * u)

    # Mode 4: central loop / allosteric flap
    center = 0.5 if fold_kind != 1 else 0.35
    bump = np.exp(-0.5 * ((u - center) / 0.14) ** 2)
    modes[4, :, 0] = bump * 0.8
    modes[4, :, 1] = -bump * 0.6
    modes[4, :, 2] = 0.35 * np.cos(3.0 * np.pi * u)

    # Mode 5: higher-frequency backbone ripple / secondary-structure undulation
    modes[5, :, 0] = np.sin(4.0 * np.pi * u) * 0.55
    modes[5, :, 1] = np.cos(3.0 * np.pi * u) * 0.55
    modes[5, :, 2] = np.sin(3.0 * np.pi * u) * 0.45

    for m_idx in range(6):
        rms = np.sqrt(np.mean(np.sum(modes[m_idx] ** 2, axis=1)))
        modes[m_idx] /= rms + 1e-12
    return modes


def _generate_scored_case(rng: np.random.Generator, regime_id: int) -> dict:
    """Generate one independent scored trajectory for hidden regime 0..3."""
    if regime_id == 0:
        # Regime 0: Two-domain helix-turn-helix cleft hinge/twist motion
        n_res = int(rng.integers(20, 32))
        r_count = int(rng.integers(2, 4))
        t_count = int(rng.integers(45, 70))
        s_steps = int(rng.integers(3, 5))
        k_rep = int(rng.integers(16, 20))
        cutoff = float(rng.uniform(6.6, 8.0))
        sel_strength = 1.15
        mode_scales = np.array([1.25, 0.90, 0.62, 0.42, 0.28, 0.18])
        within_scales = np.array([0.54, 0.43, 0.33, 0.24, 0.18, 0.14])
        jitter = 0.105
        n_basins = 3
        basin_alpha = 1.4
        skew = 0.45
    elif regime_id == 1:
        # Regime 1: Antiparallel 3-strand beta-sheet + allosteric loop, skewed replicas
        n_res = int(rng.integers(18, 30))
        r_count = int(rng.integers(2, 5))
        t_count = int(rng.integers(38, 60))
        s_steps = int(rng.integers(3, 5))
        k_rep = int(rng.integers(15, 19))
        cutoff = float(rng.uniform(6.0, 7.6))
        sel_strength = 1.18
        mode_scales = np.array([1.22, 0.88, 0.64, 0.44, 0.32, 0.20])
        within_scales = np.array([0.54, 0.43, 0.34, 0.26, 0.20, 0.15])
        jitter = 0.118
        n_basins = 3
        basin_alpha = 0.85
        skew = 0.68
    elif regime_id == 2:
        # Regime 2: 3-helix bundle with frayed termini & uneven fitting confidence
        n_res = int(rng.integers(24, 38))
        r_count = int(rng.integers(2, 4))
        t_count = int(rng.integers(45, 70))
        s_steps = int(rng.integers(3, 6))
        k_rep = int(rng.integers(16, 20))
        cutoff = float(rng.uniform(6.8, 8.4))
        sel_strength = 1.22
        mode_scales = np.array([1.22, 0.88, 0.62, 0.42, 0.28, 0.18])
        within_scales = np.array([0.52, 0.42, 0.33, 0.24, 0.18, 0.14])
        jitter = 0.102
        n_basins = 3
        basin_alpha = 1.3
        skew = 0.50
    else:
        # Regime 3: Compact beta-alpha-beta multi-basin kinetic trap with affinity flip
        n_res = int(rng.integers(20, 34))
        r_count = int(rng.integers(2, 5))
        t_count = int(rng.integers(38, 60))
        s_steps = int(rng.integers(3, 5))
        k_rep = int(rng.integers(16, 20))
        cutoff = float(rng.uniform(6.4, 7.8))
        sel_strength = 1.18
        mode_scales = np.array([1.24, 0.88, 0.62, 0.42, 0.30, 0.18])
        within_scales = np.array([0.52, 0.42, 0.33, 0.24, 0.19, 0.14])
        jitter = 0.105
        n_basins = 4
        basin_alpha = 0.90
        skew = 0.58

    f_count = r_count * t_count
    k_rep = min(k_rep, min(40, f_count - 1))
    k_rep = max(k_rep, max(3, r_count))

    ref = make_fold_template(rng, regime_id, n_res)
    modes = make_rich_collective_modes(regime_id, n_res)
    centers = rng.normal(0.0, mode_scales, size=(n_basins, 6))

    latents = np.zeros((f_count, 6), dtype=np.float64)
    coords_aligned = np.zeros((r_count, t_count, n_res, 3), dtype=np.float64)
    for r_idx in range(r_count):
        b_probs = rng.dirichlet(np.ones(n_basins) * basin_alpha)
        for t_idx in range(t_count):
            f_idx = r_idx * t_count + t_idx
            b_idx = int(rng.choice(n_basins, p=b_probs))
            z_lat = centers[b_idx] + rng.normal(0.0, within_scales)
            latents[f_idx] = z_lat
            coords_aligned[r_idx, t_idx] = (
                ref + np.tensordot(z_lat, modes, axes=1) + rng.normal(0.0, jitter, size=(n_res, 3))
            )

    if regime_id == 2:
        conf = np.ones(n_res, dtype=np.float64)
        t_len = min(5, max(2, n_res // 4))
        conf[:t_len] = 0.15
        conf[-t_len:] = 0.15
        conf *= rng.uniform(0.8, 1.2, size=n_res)
    else:
        conf = rng.uniform(0.35, 1.8, size=n_res)

    # Apply random proper rigid motions so Kabsch superimposition is genuinely required
    coords_raw = apply_random_rigid_motions(rng, coords_aligned)

    # Verify non-degenerate varying contacts after weighted Kabsch fit
    x_fit = ref_superimpose(ref, coords_raw, conf)
    c_mat = ref_contacts(x_fit, cutoff)
    if float(np.sum(c_mat.mean(axis=0) * (1.0 - c_mat.mean(axis=0)))) < 0.8:
        pairs = np.triu_indices(n_res, 4)
        dists = np.linalg.norm(x_fit[:, pairs[0], :] - x_fit[:, pairs[1], :], axis=-1)
        cutoff = float(np.quantile(dists, 0.35))
        c_mat = ref_contacts(x_fit, cutoff)

    rep_mass = rng.dirichlet(np.ones(r_count) * (1.2 if regime_id == 1 else 2.2))
    base = np.zeros(f_count, dtype=np.float64)
    for r_idx in range(r_count):
        w_raw = np.exp(rng.normal(0.0, skew, size=t_count))
        base[r_idx * t_count : (r_idx + 1) * t_count] = rep_mass[r_idx] * w_raw / np.sum(w_raw)
    base /= np.sum(base)

    bias = np.ones((s_steps, f_count), dtype=np.float64)
    ones_row = int(rng.integers(0, s_steps))
    c_tot = np.sum(c_mat, axis=1)
    c_norm = (c_tot - np.mean(c_tot)) / (np.std(c_tot) + 1e-6)
    for s_idx in range(s_steps):
        if s_idx == ones_row:
            continue
        w_lat = rng.normal(0.0, [0.55, 0.45, 0.35, 0.25, 0.20, 0.15])
        score = sel_strength * (latents @ w_lat + 0.50 * rng.normal() * c_norm)
        bias[s_idx] = np.clip(np.exp(score), 1e-4, 1e4)

    return {
        "reference": ref,
        "confidence": conf,
        "coordinates": coords_raw,
        "cutoff": float(cutoff),
        "base": base,
        "bias": bias,
        "k": int(k_rep),
    }


REGIME_SPECS = [
    (0, "F5_regime0_hinge_cleft", 20260101),
    (1, "F6_regime1_beta_allostery", 20260202),
    (2, "F7_regime2_bundle_fraying", 20260303),
    (3, "F8_regime3_multibasin_trap", 20260404),
]


def iter_regime_cases(regime_id: int, seed: int, count: int = 128):
    """Yield `count` deterministic trajectories for a hidden quantitative regime."""
    rng = np.random.default_rng(seed)
    for idx in range(count):
        case = _generate_scored_case(rng, regime_id)
        case["name"] = f"regime{regime_id}_traj{idx:03d}"
        yield case


def build_live_exec_cases():
    """Independent cases for live upstream call-trace and immutability verification."""
    rng = np.random.default_rng(91001)
    cases = []
    specs = [
        ("live_single_rep", 10, 1, 12, 2, 4),
        ("live_multi_rep", 16, 3, 10, 4, 8),
        ("live_four_rep", 14, 4, 8, 3, 6),
    ]
    for name, n_res, r_count, t_count, s_steps, k_rep in specs:
        f_count = r_count * t_count
        ref = make_fold_template(rng, 0, n_res)
        modes = make_collective_modes(0, n_res)
        coords = np.zeros((r_count, t_count, n_res, 3), dtype=np.float64)
        for r_idx in range(r_count):
            for t_idx in range(t_count):
                z = rng.normal(0.0, [0.9, 0.6, 0.4])
                coords[r_idx, t_idx] = ref + np.tensordot(z, modes, axes=1) + rng.normal(0.0, 0.1, (n_res, 3))
        coords = apply_random_rigid_motions(rng, coords)
        conf = rng.uniform(0.2, 2.0, size=n_res)
        base = rng.dirichlet(np.ones(f_count) * 1.5)
        bias = np.ones((s_steps, f_count), dtype=np.float64)
        for s_idx in range(1, s_steps):
            bias[s_idx] = np.clip(np.exp(rng.normal(0.0, 1.0, size=f_count)), 1e-4, 1e4)
        cases.append(
            {
                "name": name,
                "reference": ref,
                "confidence": conf,
                "coordinates": coords,
                "cutoff": 7.0,
                "base": base,
                "bias": bias,
                "k": k_rep,
            }
        )
    return cases


def build_direct_profile_cases():
    """Direct Trajectory.profiles test cases covering contract invariants."""
    rng = np.random.default_rng(92002)
    cases = []

    # Case 1: 4 frames, single replica, includes one-hot and sparse rows + stationary residue
    x1 = rng.normal(0.0, 2.5, size=(1, 4, 10, 3))
    x1[:, :, 3, :] = np.array([1.25, -2.5, 4.75])  # stationary residue 3
    w1 = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.7, 0.0, 0.3],
            [0.1, 0.2, 0.3, 0.4],
        ],
        dtype=np.float64,
    )
    cases.append({"name": "direct_4frames_stationary_sparse", "coords": x1, "weights": w1, "stationary": [3]})

    # Case 2: 6 frames in (2, 3, 12, 3) multi-replica shape, B=1 single row
    x2 = rng.normal(0.0, 3.0, size=(2, 3, 12, 3))
    x2[:, :, 0, :] = np.array([0.0, 0.0, 0.0])
    x2[:, :, 11, :] = np.array([10.0, -5.0, 2.0])
    w2 = np.array([[0.05, 0.15, 0.30, 0.25, 0.0, 0.25]], dtype=np.float64)
    cases.append({"name": "direct_multirep_2x3_single_row", "coords": x2, "weights": w2, "stationary": [0, 11]})

    # Case 3: 10 frames in (2, 5, 16, 3), B=12 skewed and zero-supported rows
    x3 = rng.normal(0.0, 4.0, size=(2, 5, 16, 3))
    w3 = rng.dirichlet(np.ones(10) * 0.5, size=12)
    w3[0] = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    w3[1] = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    cases.append({"name": "direct_10frames_batch12", "coords": x3, "weights": w3, "stationary": []})

    # Case 4: Rigid motion equivariance/invariance with large offset + proper rotation
    x4 = rng.normal(0.0, 2.0, size=(1, 8, 14, 3))
    x4[:, :, 7, :] = np.array([-3.0, 8.0, 1.0])
    w4 = rng.dirichlet(np.ones(8) * 1.2, size=5)
    rot4 = random_proper_rotation(rng)
    shift4 = np.array([175.5, -240.25, 92.75], dtype=np.float64)
    cases.append(
        {
            "name": "direct_rigid_motion_invariance",
            "coords": x4,
            "weights": w4,
            "stationary": [7],
            "rigid_rot": rot4,
            "rigid_shift": shift4,
        }
    )

    return cases


def build_interface_edge_cases():
    """Adversarial interface boundary, inventory, affinity, and cutoff edge cases."""
    rng = np.random.default_rng(93003)
    cases = []

    def _mk(name, n_res, r_count, t_count, s_steps, k_rep, cutoff=7.0, rep_masses=None, extreme_bias=False, ones_row=0):
        f_count = r_count * t_count
        ref = make_fold_template(rng, 0, n_res)
        modes = make_collective_modes(0, n_res)
        coords = np.zeros((r_count, t_count, n_res, 3), dtype=np.float64)
        for r_idx in range(r_count):
            for t_idx in range(t_count):
                z = rng.normal(0.0, [1.0, 0.7, 0.5])
                coords[r_idx, t_idx] = ref + np.tensordot(z, modes, axes=1) + rng.normal(0.0, 0.12, (n_res, 3))
        coords = apply_random_rigid_motions(rng, coords)
        conf = rng.uniform(0.25, 2.5, size=n_res)
        if rep_masses is None:
            rep_masses = rng.dirichlet(np.ones(r_count) * 2.0)
        base = np.zeros(f_count, dtype=np.float64)
        for r_idx in range(r_count):
            w_raw = np.exp(rng.normal(0.0, 0.5, size=t_count))
            base[r_idx * t_count : (r_idx + 1) * t_count] = rep_masses[r_idx] * w_raw / np.sum(w_raw)
        base /= np.sum(base)

        bias = np.ones((s_steps, f_count), dtype=np.float64)
        for s_idx in range(s_steps):
            if s_idx == ones_row:
                continue
            if extreme_bias:
                vals = np.exp(rng.uniform(-13.8, 13.8, size=f_count))
                vals[0] = 1e-6
                vals[-1] = 1e6
                bias[s_idx] = np.clip(vals, 1e-6, 1e6)
            else:
                bias[s_idx] = np.clip(np.exp(rng.normal(0.0, 1.2, size=f_count)), 1e-5, 1e5)

        x_fit = ref_superimpose(ref, coords, conf)
        c_mat = ref_contacts(x_fit, cutoff)
        if float(np.sum(c_mat.mean(axis=0) * (1.0 - c_mat.mean(axis=0)))) < 1e-3:
            pairs = np.triu_indices(n_res, 4)
            dists = np.linalg.norm(x_fit[:, pairs[0], :] - x_fit[:, pairs[1], :], axis=-1)
            cutoff = float(np.median(dists))
        return {
            "name": name,
            "reference": ref,
            "confidence": conf,
            "coordinates": coords,
            "cutoff": float(cutoff),
            "base": base,
            "bias": bias,
            "k": int(k_rep),
        }

    # 1. Minimum valid interface: N=8, R=1, T=6, F=6, S=2, k=3
    cases.append(_mk("edge_min_interface_N8_F6_k3", 8, 1, 6, 2, 3, cutoff=6.5, ones_row=1))

    # 2. Exact k == R == 4 forcing 1 representative per replica
    cases.append(_mk("edge_k_equals_R4", 12, 4, 10, 3, 4, cutoff=7.0, ones_row=0))

    # 3. Extreme replica mass skew
    cases.append(
        _mk(
            "edge_extreme_replica_skew",
            16,
            4,
            15,
            4,
            8,
            cutoff=7.2,
            rep_masses=np.array([0.85, 0.12, 0.025, 0.005]),
            ones_row=2,
        )
    )

    # 4. Extreme affinity bounds [1e-6, 1e6], S=6, all-ones at row 3
    cases.append(
        _mk(
            "edge_extreme_affinity_S6",
            18,
            2,
            20,
            6,
            10,
            cutoff=7.0,
            extreme_bias=True,
            ones_row=3,
        )
    )

    # 5. Maximum chain length N=80, T=100, R=2, F=200, k=30
    cases.append(_mk("edge_max_N80_F200_k30", 80, 2, 100, 3, 30, cutoff=8.0, ones_row=1))

    # 6. Maximum F=300 and maximum k=40 (R=3, T=100)
    cases.append(_mk("edge_max_F300_k40", 20, 3, 100, 3, 40, cutoff=7.2, ones_row=0))

    # 7. Exact cutoff-equality boundary (distance == cutoff must yield contact = 0.0)
    c7 = _mk("edge_cutoff_equality", 12, 1, 10, 2, 5, cutoff=7.0, ones_row=0)
    # Place pair (0, 4) in frame 0 at exact distance 7.0, frame 1 at 7.0 - 1e-7, frame 2 at 7.0 + 1e-7
    ref7 = np.zeros((12, 3), dtype=np.float64)
    for i_idx in range(12):
        ref7[i_idx] = [2.3 * np.cos(i_idx * 1.745), 2.3 * np.sin(i_idx * 1.745), 1.5 * i_idx]
    coords7 = np.tile(ref7[None, None, :, :], (1, 10, 1, 1))
    coords7 += rng.normal(0.0, 0.25, size=coords7.shape)
    # Fix pair (0, 4) exact distances in frames 0, 1, 2
    p0 = coords7[0, 0, 0].copy()
    coords7[0, 0, 4] = p0 + np.array([7.0, 0.0, 0.0])
    p1 = coords7[0, 1, 0].copy()
    coords7[0, 1, 4] = p1 + np.array([7.0 - 1e-7, 0.0, 0.0])
    p2 = coords7[0, 2, 0].copy()
    coords7[0, 2, 4] = p2 + np.array([7.0 + 1e-7, 0.0, 0.0])
    c7["reference"] = ref7
    c7["confidence"] = np.ones(12, dtype=np.float64)
    c7["coordinates"] = coords7
    c7["cutoff"] = 7.0
    cases.append(c7)

    return cases
