import numpy as np

N_CHAINS = 4
CHAIN_LEN = 13
N_SITES = N_CHAINS * CHAIN_LEN
N_TRANSITIONS = 144
N_FRAMES = N_TRANSITIONS + 1
BANK_SIZE = 256
AXIS_WEIGHTS = np.arange(CHAIN_LEN, dtype=np.float64) - 6.0
_PAIR_I, _PAIR_J = np.triu_indices(N_SITES, k=1)


REGIME_CONFIGS = [
    {
        "id": "R0",
        "name": "coupled_baseline_all_hazards",
        "t_mode": "moderate",
        "sigma_range": (0.54, 0.74),
        "p_out_range": (0.016, 0.024),
        "h_blocks": (3, 4),
        "d_blocks": (3, 4),
        "h_eig_min_dev": 0.09,
        "d_rot_range": (0.09, 0.21),
        "h_shift_range": (0.9, 2.3),
        "n_iso": (5, 8),
        "n_pers": (2, 3),
        "pers_spin_prob": 0.85,
        "force_overlap": False,
        "n_gaps": (2, 3),
        "gap_len": (7, 12),
        "site_drop": 0.03,
        "sigma_q": 0.090,
        "mode_scale": 1.04,
        "n_eq_shifts": (2, 3),
        "bank_skew": False,
    },
    {
        "id": "R1",
        "name": "frequent_independent_recalibration",
        "t_mode": "moderate",
        "sigma_range": (0.56, 0.78),
        "p_out_range": (0.018, 0.028),
        "h_blocks": (5, 5),
        "d_blocks": (5, 5),
        "h_eig_min_dev": 0.11,
        "d_rot_range": (0.12, 0.23),
        "h_shift_range": (1.2, 2.6),
        "n_iso": (6, 9),
        "n_pers": (2, 3),
        "pers_spin_prob": 0.88,
        "force_overlap": False,
        "n_gaps": (2, 3),
        "gap_len": (7, 12),
        "site_drop": 0.03,
        "sigma_q": 0.094,
        "mode_scale": 1.04,
        "n_eq_shifts": (2, 3),
        "bank_skew": False,
    },
    {
        "id": "R2",
        "name": "counterfeit_screw_faults",
        "t_mode": "moderate",
        "sigma_range": (0.56, 0.78),
        "p_out_range": (0.020, 0.028),
        "h_blocks": (3, 4),
        "d_blocks": (3, 4),
        "h_eig_min_dev": 0.09,
        "d_rot_range": (0.10, 0.22),
        "h_shift_range": (1.0, 2.4),
        "n_iso": (6, 10),
        "n_pers": (3, 4),
        "pers_spin_prob": 0.94,
        "force_overlap": True,
        "n_gaps": (2, 3),
        "gap_len": (8, 12),
        "site_drop": 0.03,
        "sigma_q": 0.094,
        "mode_scale": 1.04,
        "n_eq_shifts": (2, 3),
        "bank_skew": False,
    },
    {
        "id": "R3",
        "name": "low_t_heavy_outliers",
        "t_mode": "skew_low",
        "sigma_range": (0.58, 0.78),
        "p_out_range": (0.030, 0.040),
        "h_blocks": (4, 4),
        "d_blocks": (4, 4),
        "h_eig_min_dev": 0.09,
        "d_rot_range": (0.10, 0.22),
        "h_shift_range": (1.0, 2.5),
        "n_iso": (6, 9),
        "n_pers": (2, 3),
        "pers_spin_prob": 0.88,
        "force_overlap": False,
        "n_gaps": (2, 3),
        "gap_len": (8, 13),
        "site_drop": 0.04,
        "sigma_q": 0.088,
        "mode_scale": 1.04,
        "n_eq_shifts": (2, 3),
        "bank_skew": False,
    },
    {
        "id": "R4",
        "name": "long_gaps_and_skewed_bank",
        "t_mode": "high_mid",
        "sigma_range": (0.52, 0.72),
        "p_out_range": (0.016, 0.025),
        "h_blocks": (3, 4),
        "d_blocks": (3, 4),
        "h_eig_min_dev": 0.09,
        "d_rot_range": (0.09, 0.21),
        "h_shift_range": (0.9, 2.3),
        "n_iso": (5, 8),
        "n_pers": (2, 3),
        "pers_spin_prob": 0.88,
        "force_overlap": False,
        "n_gaps": (3, 4),
        "gap_len": (11, 16),
        "site_drop": 0.06,
        "sigma_q": 0.086,
        "mode_scale": 1.15,
        "n_eq_shifts": (2, 3),
        "bank_skew": True,
    },
    {
        "id": "R5",
        "name": "nonstationary_kinetics_compound",
        "t_mode": "skew_mild",
        "sigma_range": (0.60, 0.82),
        "p_out_range": (0.026, 0.036),
        "h_blocks": (4, 5),
        "d_blocks": (5, 5),
        "h_eig_min_dev": 0.10,
        "d_rot_range": (0.11, 0.23),
        "h_shift_range": (1.1, 2.6),
        "n_iso": (6, 9),
        "n_pers": (3, 3),
        "pers_spin_prob": 0.92,
        "force_overlap": True,
        "n_gaps": (2, 3),
        "gap_len": (9, 14),
        "site_drop": 0.04,
        "sigma_q": 0.096,
        "mode_scale": 1.08,
        "n_eq_shifts": (3, 4),
        "bank_skew": False,
    },
]


def rodrigues_row(rotvec: np.ndarray) -> np.ndarray:
    """Right-handed rotation matrix R_row acting on row vectors as x @ R_row."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = rotvec / theta
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64
    )
    return (
        np.eye(3, dtype=np.float64)
        - np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )


def rodrigues_row_batch(rotvecs: np.ndarray) -> np.ndarray:
    """Batched right-handed row-vector rotations for shape (..., 3) -> (..., 3, 3)."""
    orig_shape = rotvecs.shape[:-1]
    w = rotvecs.reshape(-1, 3)
    theta = np.linalg.norm(w, axis=-1)
    safe = np.where(theta > 1e-12, theta, 1.0)
    u = w / safe[:, None]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    z = np.zeros_like(ux)
    K = np.stack(
        [
            np.stack([z, -uz, uy], axis=-1),
            np.stack([uz, z, -ux], axis=-1),
            np.stack([-uy, ux, z], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    st = np.sin(theta)[:, None, None]
    omc = (1.0 - np.cos(theta))[:, None, None]
    R = eye - st * K + omc * (K @ K)
    R = np.where((theta > 1e-12)[:, None, None], R, eye)
    return R.reshape(orig_shape + (3, 3))


def random_unit_vec(rng: np.random.Generator) -> np.ndarray:
    while True:
        v = rng.normal(size=3)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            return v / n


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float64)


def kabsch_align_batch_f64(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align batch P (B, N, 3) onto reference Q (N, 3) in float64."""
    pc = P.mean(axis=1, keepdims=True)
    qc = Q.mean(axis=0, keepdims=True)
    up = P - pc
    uq = Q - qc
    cov = np.einsum("bni,nj->bij", up, uq)
    U, _, Vt = np.linalg.svd(cov)
    d = np.where(np.linalg.det(U @ Vt) >= 0.0, 1.0, -1.0)
    U[:, :, 2] *= d[:, None]
    R = U @ Vt
    return np.einsum("bni,bij->bnj", up, R) + qc[None, :, :]


def chain_axis_and_centroid(chain_pts: np.ndarray):
    centroid = chain_pts.mean(axis=0)
    vec = (AXIS_WEIGHTS[:, None] * chain_pts).sum(axis=0)
    u = vec / np.linalg.norm(vec)
    return u, centroid


def min_pairwise_distance_batch(coords: np.ndarray) -> np.ndarray:
    """coords shape (B, N, 3) -> min distinct pair distance per frame (B,)."""
    diff = coords[:, _PAIR_I, :] - coords[:, _PAIR_J, :]
    d2 = np.sum(diff * diff, axis=-1)
    return np.sqrt(np.min(d2, axis=-1))


def build_reference_bundle(rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(CHAIN_LEN, dtype=np.float64)
    orient_choices = [
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ]
    c_ids = np.repeat(np.arange(N_CHAINS), CHAIN_LEN)
    inter_mask = c_ids[:, None] < c_ids[None, :]
    for _ in range(150):
        r_h = rng.uniform(2.24, 2.32)
        twist = rng.uniform(1.735, 1.755)
        rise = rng.uniform(1.49, 1.53)
        r_bundle = rng.uniform(6.9, 7.9)
        aspect = rng.uniform(0.88, 1.14)
        orients = orient_choices[int(rng.integers(0, len(orient_choices)))]
        base_angles = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]) + rng.uniform(
            -0.14, 0.14, size=4
        )
        chains = []
        for c in range(N_CHAINS):
            phi = rng.uniform(0.0, 2.0 * np.pi)
            h = np.stack(
                [
                    r_h * np.cos(idx * twist + phi),
                    r_h * np.sin(idx * twist + phi),
                    rise * (idx - 6.0),
                ],
                axis=-1,
            )
            if orients[c] < 0.0:
                h = h @ rodrigues_row(np.array([np.pi, 0.0, 0.0]))
            ang_t = rng.uniform(0.0, 2.0 * np.pi)
            tilt_axis = np.array([np.cos(ang_t), np.sin(ang_t), 0.0])
            tilt_ang = rng.uniform(0.06, 0.24)
            h = h @ rodrigues_row(tilt_axis * tilt_ang)
            cx = r_bundle * np.cos(base_angles[c]) * aspect
            cy = r_bundle * np.sin(base_angles[c]) / aspect
            cz = rng.uniform(-1.4, 1.4)
            chains.append(h + np.array([cx, cy, cz]))
        ref = np.concatenate(chains, axis=0)
        ref -= ref.mean(axis=0, keepdims=True)
        diff = ref[:, None, :] - ref[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        min_inter = float(np.min(dist[inter_mask]))
        if min_pairwise_distance_batch(ref[None])[0] >= 3.65 and min_inter >= 4.5:
            if int(np.sum(inter_mask & (dist < 10.0))) >= 70:
                return ref
    raise RuntimeError("failed to construct valid reference bundle")


def build_collective_modes(
    ref: np.ndarray, rng: np.random.Generator, mode_scale: float = 1.0
) -> np.ndarray:
    """Build 3 orthonormal collective modes in (4, 6) rigid-body tangent space."""
    ref_chains = ref.reshape(N_CHAINS, CHAIN_LEN, 3)
    ref_means = ref_chains.mean(axis=1)
    ref_rel = ref_chains - ref_means[:, None, :]

    def linearized_disp(mode_4x6: np.ndarray) -> np.ndarray:
        out = np.zeros_like(ref_chains)
        for c in range(N_CHAINS):
            tr = mode_4x6[c, :3]
            w = mode_4x6[c, 3:]
            out[c] = tr[None, :] + np.cross(w[None, :], ref_rel[c])
        out -= out.mean(axis=(0, 1), keepdims=True)
        return out.reshape(-1)

    target_rms = [
        rng.uniform(1.00, 1.25) * mode_scale,
        rng.uniform(0.84, 1.05) * mode_scale,
        rng.uniform(0.70, 0.90) * mode_scale,
    ]
    modes = []
    disps = []
    for m in range(3):
        raw = np.zeros((N_CHAINS, 6), dtype=np.float64)
        raw[:, :3] = rng.normal(0.0, 0.65, size=(N_CHAINS, 3))
        raw[:, 3:] = rng.normal(0.0, 0.14, size=(N_CHAINS, 3))
        raw[:, :3] -= raw[:, :3].mean(axis=0, keepdims=True)
        d = linearized_disp(raw)
        for prev_m, prev_d in zip(modes, disps):
            coeff = float(np.dot(d, prev_d) / (np.dot(prev_d, prev_d) + 1e-12))
            raw = raw - coeff * prev_m
            d = d - coeff * prev_d
        rms = float(np.sqrt(np.mean(d.reshape(N_SITES, 3) ** 2) * 3.0))
        scale = target_rms[m] / max(rms, 1e-6)
        modes.append(raw * scale)
        disps.append(d * scale)
    return np.stack(modes, axis=0)


def apply_chain_poses_batch(ref: np.ndarray, poses_b4x6: np.ndarray) -> np.ndarray:
    """Vectorized rigid-helix pose application: poses (B, 4, 6) -> (B, 52, 3)."""
    ref_chains = ref.reshape(N_CHAINS, CHAIN_LEN, 3)
    m_c = ref_chains.mean(axis=1, keepdims=True)  # (4, 1, 3)
    rel = ref_chains - m_c  # (4, 13, 3)
    R = rodrigues_row_batch(poses_b4x6[:, :, 3:])  # (B, 4, 3, 3)
    tr = poses_b4x6[:, :, :3][:, :, None, :]  # (B, 4, 1, 3)
    rot_rel = np.einsum("cji,bcik->bcjk", rel, R)
    out = (m_c[None, :, :, :] + tr + rot_rel).reshape(-1, N_SITES, 3)
    out -= out.mean(axis=1, keepdims=True)
    return out


def sample_partition(total: int, n_blocks: int, min_len: int, rng: np.random.Generator):
    slack = total - n_blocks * min_len
    cuts = np.sort(rng.integers(0, slack + 1, size=n_blocks - 1))
    parts = np.diff(np.concatenate([[0], cuts, [slack]])) + min_len
    bounds = []
    pos = 0
    for length in parts:
        bounds.append((pos, pos + int(length)))
        pos += int(length)
    return bounds


def sample_spd_matrix(
    rng: np.random.Generator, low: float, high: float, min_dev: float = 0.0
) -> np.ndarray:
    for _ in range(50):
        eigs = rng.uniform(low, high, size=3)
        if np.max(np.abs(eigs - 1.0)) >= min_dev:
            Q = random_so3(rng)
            return Q @ np.diag(eigs) @ Q.T
    Q = random_so3(rng)
    eigs = np.array([low + 0.02, 1.0, high - 0.02])
    return Q @ np.diag(eigs) @ Q.T


def sample_t_values(t_mode: str, rng: np.random.Generator) -> np.ndarray:
    if t_mode == "moderate":
        t = rng.uniform(0.22, 0.84, size=N_TRANSITIONS)
    elif t_mode == "high_mid":
        t = rng.uniform(0.28, 0.85, size=N_TRANSITIONS)
    elif t_mode == "skew_low":
        t = 0.12 + 0.76 * rng.beta(1.35, 2.05, size=N_TRANSITIONS)
    elif t_mode == "skew_mild":
        t = 0.12 + 0.77 * rng.beta(1.45, 1.85, size=N_TRANSITIONS)
    else:
        t = rng.uniform(0.20, 0.82, size=N_TRANSITIONS)
    return np.clip(t, 0.105, 0.895).reshape(N_TRANSITIONS, 1, 1).astype(np.float64)


def schedule_episodes(rng: np.random.Generator):
    """4 non-overlapping episodes (2 single-helix, 2 concerted), len 6-13, gap >= 5."""
    for _ in range(200):
        lens = [int(rng.integers(6, 14)) for _ in range(4)]
        total_occ = sum(lens) + 3 * 5
        slack = 133 - total_occ
        if slack < 0:
            continue
        cuts = np.sort(rng.integers(0, slack + 1, size=4))
        gaps = np.diff(np.concatenate([[0], cuts, [slack]]))
        starts = []
        pos = 6 + int(gaps[0])
        for i in range(4):
            starts.append(pos)
            pos += lens[i] + 5 + int(gaps[i + 1])
        kinds = ["single", "single", "concerted", "concerted"]
        rng.shuffle(kinds)
        episodes = []
        for i in range(4):
            n_start = starts[i]
            n_end = n_start + lens[i] - 1
            if kinds[i] == "single":
                c = int(rng.integers(0, N_CHAINS))
                s = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.15, 3.40))
                p = float(rng.uniform(0.11, 0.175))
                actions = [(c, s, p)]
            else:
                c1, c2 = [int(x) for x in rng.choice(N_CHAINS, size=2, replace=False)]
                sign1 = float(rng.choice([-1.0, 1.0]))
                s1 = sign1 * float(rng.uniform(2.15, 3.40))
                s2 = -sign1 * float(rng.uniform(2.15, 3.40))
                p1 = float(rng.uniform(0.11, 0.175))
                p2 = float(rng.uniform(0.11, 0.175))
                actions = [(c1, s1, p1), (c2, s2, p2)]
            episodes.append(
                {
                    "kind": kinds[i],
                    "n_start": n_start,
                    "n_end": n_end,
                    "actions": actions,
                }
            )
        return episodes
    raise RuntimeError("failed to schedule switch episodes")


def generate_case(regime_idx: int, case_idx: int):
    cfg = REGIME_CONFIGS[regime_idx]
    base_ss = np.random.SeedSequence([20261231, 41709, regime_idx, case_idx])

    for _attempt in range(50):
        rng = np.random.default_rng(base_ss.spawn(1)[0])
        ref = build_reference_bundle(rng)
        modes = build_collective_modes(ref, rng, mode_scale=cfg["mode_scale"])

        # Resting dynamics: inertial + damped + changing stiffness + eq shifts
        q = np.zeros((N_FRAMES, 3), dtype=np.float64)
        v_q = np.zeros(3, dtype=np.float64)
        q[0] = rng.uniform(-0.85, 0.85, size=3)

        n_stiff_seg = int(rng.integers(2, 5))
        stiff_bounds = sample_partition(N_FRAMES, n_stiff_seg, 20, rng)
        k_arr = np.empty(N_FRAMES, dtype=np.float64)
        gam_arr = np.empty(N_FRAMES, dtype=np.float64)
        for lo, hi in stiff_bounds:
            k_arr[lo:hi] = rng.uniform(0.05, 0.20)
            gam_arr[lo:hi] = rng.uniform(0.32, 0.62)

        n_eq = int(rng.integers(cfg["n_eq_shifts"][0], cfg["n_eq_shifts"][1] + 1))
        eq_bounds = sample_partition(N_FRAMES, n_eq + 1, 18, rng)
        q_eq = np.empty((N_FRAMES, 3), dtype=np.float64)
        cur_eq = rng.uniform(-0.6, 0.6, size=3)
        for bi, (lo, hi) in enumerate(eq_bounds):
            if bi > 0:
                delta = random_unit_vec(rng) * rng.uniform(0.55, 1.15)
                cur_eq = np.clip(cur_eq + delta, -1.2, 1.2)
            q_eq[lo:hi] = cur_eq

        sigma_q = cfg["sigma_q"]
        for n in range(N_FRAMES - 1):
            v_q = (
                (1.0 - gam_arr[n]) * v_q
                - k_arr[n] * (q[n] - q_eq[n])
                + rng.normal(0.0, sigma_q, size=3)
            )
            nxt = q[n] + v_q
            over = np.abs(nxt) > 1.95
            if np.any(over):
                nxt = np.clip(nxt, -1.95, 1.95)
                v_q[over] *= -0.3
            q[n + 1] = nxt

        # Small independent per-chain thermal motions (overdamped AR(1))
        rho_th = float(rng.uniform(0.86, 0.91))
        th_trans_std = float(rng.uniform(0.090, 0.112))
        th_rot_std = float(rng.uniform(0.017, 0.022))
        th = np.zeros((N_FRAMES, N_CHAINS, 6), dtype=np.float64)
        th[0, :, :3] = rng.normal(0.0, th_trans_std, size=(N_CHAINS, 3))
        th[0, :, 3:] = rng.normal(0.0, th_rot_std, size=(N_CHAINS, 3))
        innov_scale = np.sqrt(1.0 - rho_th * rho_th)
        th_noise_t = rng.normal(0.0, th_trans_std * innov_scale, size=(N_FRAMES - 1, N_CHAINS, 3))
        th_noise_r = rng.normal(0.0, th_rot_std * innov_scale, size=(N_FRAMES - 1, N_CHAINS, 3))
        for n in range(N_FRAMES - 1):
            th[n + 1, :, :3] = rho_th * th[n, :, :3] + th_noise_t[n]
            th[n + 1, :, 3:] = rho_th * th[n, :, 3:] + th_noise_r[n]

        # Build resting conformations (vectorized)
        poses_rest = np.tensordot(q, modes, axes=(1, 0)) + th  # (145, 4, 6)
        X_rest = apply_chain_poses_batch(ref, poses_rest)

        # Apply 4 reversible switch episodes
        episodes = schedule_episodes(rng)
        X = X_rest.copy()
        for ep in episodes:
            for n in range(ep["n_start"], ep["n_end"] + 1):
                frame = X_rest[n].copy()
                for c, s, p in ep["actions"]:
                    sl = slice(c * CHAIN_LEN, (c + 1) * CHAIN_LEN)
                    pts = frame[sl]
                    u_c, m_c = chain_axis_and_centroid(pts)
                    R_sw = rodrigues_row(u_c * (p * s))
                    frame[sl] = m_c + (pts - m_c) @ R_sw + s * u_c
                frame -= frame.mean(axis=0, keepdims=True)
                X[n] = frame

        # Check steric clearance across entire clean trajectory (vectorized)
        if float(np.min(min_pairwise_distance_batch(X))) < 3.12:
            continue

        # Build static resting bank (B=256) covering trajectory collective range (vectorized)
        q_lo = np.minimum(q.min(axis=0) - 0.20, -1.15)
        q_hi = np.maximum(q.max(axis=0) + 0.20, 1.15)
        c1 = rng.uniform(q_lo * 0.55, q_hi * 0.55, size=3)
        c2 = -c1

        def sample_bank_batch(n_pts: int):
            if cfg["bank_skew"]:
                is_c = rng.random(n_pts) < 0.62
                which = rng.random(n_pts) < 0.5
                centers = np.where(which[:, None], c1[None, :], c2[None, :])
                qb = np.where(
                    is_c[:, None],
                    np.clip(rng.normal(centers, 0.35), q_lo, q_hi),
                    rng.uniform(q_lo, q_hi, size=(n_pts, 3)),
                )
            else:
                qb = rng.uniform(q_lo, q_hi, size=(n_pts, 3))
            th_b = np.empty((n_pts, N_CHAINS, 6), dtype=np.float64)
            th_b[:, :, :3] = rng.normal(0.0, th_trans_std, size=(n_pts, N_CHAINS, 3))
            th_b[:, :, 3:] = rng.normal(0.0, th_rot_std, size=(n_pts, N_CHAINS, 3))
            poses_b = np.tensordot(qb, modes, axes=(1, 0)) + th_b
            return apply_chain_poses_batch(ref, poses_b)

        raw_cand = sample_bank_batch(BANK_SIZE + 64)
        good_idx = np.flatnonzero(min_pairwise_distance_batch(raw_cand) >= 3.12)
        if len(good_idx) < BANK_SIZE:
            extra = sample_bank_batch(BANK_SIZE)
            extra_good = extra[min_pairwise_distance_batch(extra) >= 3.12]
            raw_bank = np.concatenate([raw_cand[good_idx], extra_good], axis=0)
            if len(raw_bank) < BANK_SIZE:
                continue
            raw_bank = raw_bank[:BANK_SIZE]
        else:
            raw_bank = raw_cand[good_idx[:BANK_SIZE]]
        bank = kabsch_align_batch_f64(raw_bank, ref)

        # Record-by-record proper rigid transforms (R_k, b_k)
        R_all = np.stack([random_so3(rng) for _ in range(N_TRANSITIONS)], axis=0)
        b_rec = rng.normal(0.0, 12.0, size=(N_TRANSITIONS, 3))
        S = np.einsum("fni,fij->fnj", X[:-1], R_all) + b_rec[:, None, :]
        G = np.einsum("fni,fij->fnj", X[1:], R_all) + b_rec[:, None, :]

        # Step 1: Encoder Gaussian noise (var=0.5) + sparse outliers on A
        A = S + rng.normal(0.0, np.sqrt(0.5), size=S.shape)
        p_out_A = float(rng.uniform(*cfg["p_out_range"]))
        out_mask_A = rng.random((N_TRANSITIONS, N_SITES)) < p_out_A
        n_out_A = int(np.sum(out_mask_A))
        if n_out_A > 0:
            dirs = rng.normal(size=(n_out_A, 3))
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            mags = rng.uniform(3.5, 13.0, size=(n_out_A, 1))
            A[out_mask_A] += dirs * mags

        # Step 2: Intermediate bridge draw C + sparse outliers on C
        t = sample_t_values(cfg["t_mode"], rng)
        sigma = float(rng.uniform(*cfg["sigma_range"]))
        bridge_std = sigma * np.sqrt(t * (1.0 - t))
        C = (1.0 - t) * A + t * G + rng.normal(0.0, 1.0, size=G.shape) * bridge_std
        p_out_C = float(rng.uniform(*cfg["p_out_range"]))
        out_mask_C = rng.random((N_TRANSITIONS, N_SITES)) < p_out_C
        n_out_C = int(np.sum(out_mask_C))
        if n_out_C > 0:
            dirs = rng.normal(size=(n_out_C, 3))
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            mags = rng.uniform(3.5, 13.0, size=(n_out_C, 1))
            C[out_mask_C] += dirs * mags

        # Step 3: Registration errors (isolated first, then persistent)
        A_p = A.copy()
        C_p = C.copy()
        n_iso = int(rng.integers(cfg["n_iso"][0], cfg["n_iso"][1] + 1))
        iso_recs = rng.choice(N_TRANSITIONS, size=n_iso, replace=False)
        for k in iso_recs:
            c = int(rng.integers(0, N_CHAINS))
            shift = random_unit_vec(rng) * float(rng.uniform(2.5, 6.2))
            sl = slice(c * CHAIN_LEN, (c + 1) * CHAIN_LEN)
            A_p[k, sl] += shift
            C_p[k, sl] += shift

        n_pers = int(rng.integers(cfg["n_pers"][0], cfg["n_pers"][1] + 1))
        for pf_i in range(n_pers):
            pf_len = int(rng.integers(6, 14))
            if pf_i == 0 and cfg["force_overlap"]:
                ep = episodes[int(rng.integers(0, len(episodes)))]
                k0 = int(
                    np.clip(
                        ep["n_start"] - 1 + int(rng.integers(-2, 3)),
                        2,
                        N_TRANSITIONS - pf_len - 2,
                    )
                )
                active_chains = {act[0] for act in ep["actions"]}
                other_chains = [cc for cc in range(N_CHAINS) if cc not in active_chains]
                c = int(rng.choice(other_chains))
            else:
                k0 = int(rng.integers(2, N_TRANSITIONS - pf_len - 2))
                c = int(rng.integers(0, N_CHAINS))
            s_pf = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.15, 3.40))
            if rng.random() < cfg["pers_spin_prob"]:
                p_pf = float(rng.uniform(0.105, 0.18))
            else:
                p_pf = 0.0
            sl = slice(c * CHAIN_LEN, (c + 1) * CHAIN_LEN)
            for k in range(k0, k0 + pf_len):
                u_g, m_g = chain_axis_and_centroid(G[k, sl])
                R_pf = rodrigues_row(u_g * (p_pf * s_pf))
                A_p[k, sl] = m_g + (A_p[k, sl] - m_g) @ R_pf + s_pf * u_g
                C_p[k, sl] = m_g + (C_p[k, sl] - m_g) @ R_pf + s_pf * u_g

        # Step 4: Independent block-piecewise H and (D, h)
        k_h = int(rng.integers(cfg["h_blocks"][0], cfg["h_blocks"][1] + 1))
        k_d = int(rng.integers(cfg["d_blocks"][0], cfg["d_blocks"][1] + 1))
        h_bounds = sample_partition(N_TRANSITIONS, k_h, 18, rng)
        d_bounds = sample_partition(N_TRANSITIONS, k_d, 18, rng)

        H_all = np.empty((N_TRANSITIONS, 3, 3), dtype=np.float64)
        for lo, hi in h_bounds:
            H_all[lo:hi] = sample_spd_matrix(rng, 0.82, 1.18, min_dev=cfg["h_eig_min_dev"])

        D_all = np.empty((N_TRANSITIONS, 3, 3), dtype=np.float64)
        h_all = np.empty((N_TRANSITIONS, 3), dtype=np.float64)
        for lo, hi in d_bounds:
            S_D = sample_spd_matrix(rng, 0.89, 1.11, min_dev=0.05)
            ang_D = float(rng.uniform(*cfg["d_rot_range"]))
            R_D = rodrigues_row(random_unit_vec(rng) * ang_D)
            D_all[lo:hi] = S_D @ R_D
            h_all[lo:hi] = random_unit_vec(rng) * float(rng.uniform(*cfg["h_shift_range"]))

        HD_all = H_all @ D_all
        y0 = b_rec[:, None, :] + np.einsum("fni,fij->fnj", A_p - b_rec[:, None, :], H_all)
        yt = (
            b_rec[:, None, :]
            + np.einsum("fni,fij->fnj", C_p - b_rec[:, None, :], HD_all)
            + h_all[:, None, :]
        )

        # Step 5: Whole-chain gaps (6-16 records, at most 1 chain per record) + partial mask
        forbidden = np.zeros((N_TRANSITIONS, N_CHAINS), dtype=bool)
        ep_interiors = []
        for ep in episodes:
            k_enter = ep["n_start"] - 1
            k_exit = ep["n_end"]
            for c, _, _ in ep["actions"]:
                forbidden[k_enter, c] = True
                forbidden[k_exit, c] = True
                ep_interiors.append((c, ep["n_start"], ep["n_end"] - 1))

        mask = np.ones((N_TRANSITIONS, N_SITES), dtype=bool)
        gap_occ = np.zeros(N_TRANSITIONS, dtype=bool)
        n_gaps_target = int(rng.integers(cfg["n_gaps"][0], cfg["n_gaps"][1] + 1))
        placed_gaps = 0
        for _ in range(200):
            if placed_gaps >= n_gaps_target:
                break
            g_len = int(rng.integers(cfg["gap_len"][0], cfg["gap_len"][1] + 1))
            k0 = int(rng.integers(2, N_TRANSITIONS - g_len - 2))
            if np.any(gap_occ[max(0, k0 - 2) : min(N_TRANSITIONS, k0 + g_len + 2)]):
                continue
            for c in rng.permutation(N_CHAINS):
                c = int(c)
                if np.any(forbidden[k0 : k0 + g_len, c]):
                    continue
                ok_int = True
                for ec, i_lo, i_hi in ep_interiors:
                    if ec != c:
                        continue
                    overlap_lo = max(k0, i_lo)
                    overlap_hi = min(k0 + g_len - 1, i_hi)
                    if overlap_lo <= overlap_hi:
                        rem = (i_hi - i_lo + 1) - (overlap_hi - overlap_lo + 1)
                        if rem < 2:
                            ok_int = False
                            break
                if not ok_int:
                    continue
                gap_occ[k0 : k0 + g_len] = True
                mask[k0 : k0 + g_len, c * CHAIN_LEN : (c + 1) * CHAIN_LEN] = False
                placed_gaps += 1
                break

        if placed_gaps == 0:
            continue

        p_drop = cfg["site_drop"]
        if p_drop > 0.0:
            for k in range(N_TRANSITIONS):
                for c in range(N_CHAINS):
                    sl = slice(c * CHAIN_LEN, (c + 1) * CHAIN_LEN)
                    if not mask[k, sl].any():
                        continue
                    drops = rng.random(CHAIN_LEN) < p_drop
                    if int(np.sum(~drops)) < 9:
                        keep_idx = rng.choice(CHAIN_LEN, size=9, replace=False)
                        drops[:] = True
                        drops[keep_idx] = False
                    mask[k, sl] = ~drops

        y0[~mask] = 0.0
        yt[~mask] = 0.0

        return {
            "regime_idx": regime_idx,
            "regime_id": cfg["id"],
            "regime_name": cfg["name"],
            "case_idx": case_idx,
            "ref": ref,
            "bank": bank,
            "y0": y0,
            "yt": yt,
            "t": t,
            "sigma": sigma,
            "mask": mask,
            "G": G,
        }

    raise RuntimeError(f"failed to generate valid case ({regime_idx}, {case_idx})")
