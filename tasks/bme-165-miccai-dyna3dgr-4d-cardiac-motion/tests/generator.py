"""Deterministic independent hidden test-suite generator (24 cardiac sequences + native probes)."""
import numpy as np
from scipy.linalg import expm
from physics import (
    RefKernel,
    check_continuous_jacobian_safety,
    compute_kinematics,
    compute_sequence_Q,
    simulate_acquisition,
)

REGIMES = ("Exchange", "Interleaving", "Leakage", "Dropout")
SEQUENCES_PER_REGIME = 6
SUITE_SEED = 202612302


def generate_native_probes():
    """Adversarial unit probes for native render & backward per CONTRACT.md."""
    rng = np.random.default_rng(SUITE_SEED + 77)
    probes = []

    # Probe 1: Zero peak + nonsymmetric precision + negative peak + rotated anisotropy
    sp1 = np.array([3.5, 2.1, 2.3], dtype=np.float64)
    sh1 = (6, 10, 10)
    rec1 = np.zeros((5, 16), dtype=np.float64)
    # Nonsymmetric precision
    rec1[0, 0:3] = [9.2, 10.1, 11.4]
    rec1[0, 3] = 0.85
    rec1[0, 4:13] = np.array(
        [[0.09, 0.035, -0.02], [-0.015, 0.14, 0.04], [0.028, -0.012, 0.11]]
    ).ravel()
    rec1[0, 13:16] = [10.0, 8.5, 9.0]
    # Zero peak (must NOT divide by intensity!)
    rec1[1, 0:3] = [7.4, 8.8, 9.3]
    rec1[1, 3] = 0.0
    rec1[1, 4:13] = np.array(
        [[0.12, -0.03, 0.02], [0.04, 0.16, -0.02], [-0.01, 0.025, 0.10]]
    ).ravel()
    rec1[1, 13:16] = [9.0, 7.5, 8.0]
    # Rotated strongly anisotropic element
    th, ph = 0.73, -0.49
    Rz = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    Ry = np.array([[np.cos(ph), 0, np.sin(ph)], [0, 1, 0], [-np.sin(ph), 0, np.cos(ph)]])
    Rrot = Rz @ Ry
    P_rot = Rrot @ np.diag([0.04, 0.28, 0.11]) @ Rrot.T
    rec1[2, 0:3] = [11.5, 11.2, 12.1]
    rec1[2, 3] = -0.62
    rec1[2, 4:13] = P_rot.ravel()
    rec1[2, 13:16] = [11.0, 9.5, 9.5]
    # Empty intersection outside low/high bounds
    rec1[3, 0:3] = [-15.0, 6.0, 6.0]
    rec1[3, 3] = 0.9
    rec1[3, 4:13] = np.eye(3).ravel()
    rec1[3, 13:16] = [3.0, 3.0, 3.0]
    # Empty intersection inside voxel cell (ceil > floor)
    rec1[4, 0:3] = [5.25, 5.25, 5.25]  # 5.25/3.5 = 1.5, expand = 0.1 -> [1.4, 1.6] -> ceil=2, floor=1
    rec1[4, 3] = 0.75
    rec1[4, 4:13] = np.eye(3).ravel()
    rec1[4, 13:16] = [0.35, 0.2, 0.2]
    cot1 = rng.normal(0.0, 1.2, size=sh1)
    probes.append(("zero_peak_nonsym_rotated_empty", sh1, sp1, rec1, cot1))

    # Probe 2: Exact integer support boundaries on all 3 axes (held fixed)
    sp2 = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    sh2 = (6, 8, 8)
    rec2 = np.zeros((4, 16), dtype=np.float64)
    # mean=(2,3,3), expand=(2,2,2) -> exact integer [0..4], [1..5], [1..5]
    rec2[0, 0:3] = [4.0, 6.0, 6.0]
    rec2[0, 3] = 0.92
    rec2[0, 4:13] = np.array(
        [[0.15, 0.04, -0.01], [-0.02, 0.13, 0.03], [0.015, -0.025, 0.14]]
    ).ravel()
    rec2[0, 13:16] = [4.0, 4.0, 4.0]
    # Exact single voxel boundary: mean=(3,4,4), expand=(0,0,0) -> z=3, x=4, y=4
    rec2[1, 0:3] = [6.0, 8.0, 8.0]
    rec2[1, 3] = 0.55
    rec2[1, 4:13] = np.array([[0.2, 0.05, 0.0], [-0.05, 0.2, 0.0], [0.0, 0.0, 0.2]]).ravel()
    rec2[1, 13:16] = [0.0, 0.0, 0.0]
    # Exact boundary clipped at upper grid edge (5, 7, 7)
    rec2[2, 0:3] = [10.0, 14.0, 14.0]
    rec2[2, 3] = 0.77
    rec2[2, 4:13] = np.diag([0.1, 0.12, 0.08]).ravel()
    rec2[2, 13:16] = [4.0, 4.0, 4.0]
    # Zero peak at exact integer boundary
    rec2[3, 0:3] = [6.0, 6.0, 6.0]
    rec2[3, 3] = 0.0
    rec2[3, 4:13] = np.array([[0.1, 0.02, -0.01], [0.03, 0.12, 0.01], [-0.02, 0.02, 0.11]]).ravel()
    rec2[3, 13:16] = [2.0, 2.0, 2.0]
    cot2 = rng.normal(0.0, 0.9, size=sh2)
    probes.append(("exact_integer_boundaries", sh2, sp2, rec2, cot2))

    # Probe 3: Overlapping multi-record stress with graded-like spacing
    sp3 = np.array([3.4, 2.05, 2.05], dtype=np.float64)
    sh3 = (8, 16, 16)
    n3 = 24
    rec3 = np.zeros((n3, 16), dtype=np.float64)
    rec3[:, 0] = rng.uniform(2.0, 22.0, size=n3)
    rec3[:, 1] = rng.uniform(4.0, 27.0, size=n3)
    rec3[:, 2] = rng.uniform(4.0, 27.0, size=n3)
    rec3[:, 3] = rng.uniform(-0.3, 1.0, size=n3)
    rec3[5, 3] = 0.0
    for i in range(n3):
        A = rng.normal(0.0, 0.25, size=(3, 3))
        P = A @ A.T + np.diag(rng.uniform(0.05, 0.20, size=3))
        if i % 3 == 0:
            P += rng.normal(0.0, 0.02, size=(3, 3))  # deliberately nonsymmetric
        rec3[i, 4:13] = P.ravel()
        rec3[i, 13:16] = rng.uniform(5.0, 11.0, size=3)
    cot3 = rng.normal(0.0, 0.8, size=sh3)
    probes.append(("overlapping_multirecord", sh3, sp3, rec3, cot3))

    return probes


def _build_single_sequence(ref_kernel: RefKernel, seq_seed: int, regime: str, seq_id: str):
    """Build one physically realistic 4D short-axis cardiac cine sequence."""
    rng = np.random.default_rng(seq_seed)
    T, D, H, W, N, M = 7, 12, 32, 32, 120, 18

    spacing = np.array([
        rng.uniform(3.20, 3.65),
        rng.uniform(1.95, 2.20),
        rng.uniform(1.95, 2.20),
    ], dtype=np.float64)
    fov = np.array([D - 1, H - 1, W - 1], dtype=np.float64) * spacing
    mid = 0.5 * fov + rng.uniform(-0.7, 0.7, size=3)

    # Frame times in [0, 1), starting at 0
    dt_base = np.array([0.135, 0.140, 0.145, 0.145, 0.145, 0.145], dtype=np.float64)
    dt = dt_base * rng.uniform(0.93, 1.07, size=T - 1)
    if dt.sum() > 0.90:
        dt *= 0.88 / dt.sum()
    time = np.concatenate([[0.0], np.cumsum(dt)])
    power = float(rng.uniform(0.66, 0.79))

    # 18 AHA-like LV control nodes: 3 longitudinal rings x 6 circumferential segments
    z_rings = mid[0] + np.array([-0.28, 0.0, 0.28]) * fov[0]
    r_rings = np.array([16.2, 15.2, 12.8]) * rng.uniform(0.95, 1.05, size=3)
    nodes = np.zeros((M, 3), dtype=np.float64)
    ctrl_angles = np.zeros(M, dtype=np.float64)
    ctrl_level = np.zeros(M, dtype=np.int64)
    idx = 0
    for li, (zr, rr) in enumerate(zip(z_rings, r_rings)):
        theta0 = rng.uniform(0.0, 2.0 * np.pi / 6.0)
        for si in range(6):
            th = theta0 + si * (2.0 * np.pi / 6.0)
            nodes[idx] = [zr, mid[1] + rr * np.cos(th), mid[2] + rr * np.sin(th)]
            ctrl_angles[idx] = th
            ctrl_level[idx] = li
            idx += 1
    radius = rng.uniform(14.5, 17.2, size=M)

    # 120 myocardial Gaussian elements: 6 z-layers x 20 circumferential
    center = np.zeros((N, 3), dtype=np.float64)
    basis = np.zeros((N, 3, 3), dtype=np.float64)
    width = np.zeros((N, 3), dtype=np.float64)
    z_layers = np.linspace(mid[0] - 0.32 * fov[0], mid[0] + 0.32 * fov[0], 6)
    eidx = 0
    for zi, zl in enumerate(z_layers):
        frac = zi / 5.0
        r_nom = (16.5 * (1.0 - frac) + 12.5 * frac) * rng.uniform(0.96, 1.04)
        for ci in range(20):
            th = (ci + 0.5 * (zi % 2)) * (2.0 * np.pi / 20.0) + rng.uniform(-0.04, 0.04)
            rr = r_nom + rng.uniform(-1.30, 1.30)
            zz = zl + rng.uniform(-0.45, 0.45)
            center[eidx] = [zz, mid[1] + rr * np.cos(th), mid[2] + rr * np.sin(th)]
            e_rad = np.array([0.0, np.cos(th), np.sin(th)])
            e_cir = np.array([0.0, -np.sin(th), np.cos(th)])
            e_lon = np.array([1.0, 0.0, 0.0])
            tilt = 0.12 * (frac - 0.5)
            e_r2 = np.cos(tilt) * e_rad + np.sin(tilt) * e_lon
            e_l2 = -np.sin(tilt) * e_rad + np.cos(tilt) * e_lon
            basis[eidx] = np.column_stack([e_r2, e_cir, e_l2])
            width[eidx] = [rng.uniform(2.45, 3.15), rng.uniform(3.05, 3.85), rng.uniform(3.55, 4.45)]
            eidx += 1

    # Normalized RBF weights & exact analytical spatial derivatives
    diff = center[:, None, :] - nodes[None, :, :]
    inv_r2 = 1.0 / (radius[None, :] ** 2)
    phi = np.exp(-0.5 * np.sum(diff ** 2, axis=-1) * inv_r2)
    weights = phi / np.sum(phi, axis=1, keepdims=True)
    g = -diff * inv_r2[:, :, None]
    spatial = weights[:, :, None] * (g - np.sum(weights[:, :, None] * g, axis=1, keepdims=True))

    # Regional activation delay & shape relaxation
    delay_dir = rng.uniform(0.0, 2.0 * np.pi)
    if regime == "Dropout":
        delta = 0.008 + 0.126 * 0.5 * (1.0 + np.cos(ctrl_angles - delay_dir)) + rng.uniform(-0.006, 0.006, size=M)
        delta = np.clip(delta, 0.0, 0.14)
        relax = rng.uniform(0.07, 0.30, size=M)
    else:
        delta = 0.005 + 0.082 * 0.5 * (1.0 + np.cos(ctrl_angles - delay_dir)) + rng.uniform(-0.005, 0.005, size=M)
        delta = np.clip(delta, 0.0, 0.12)
        relax = rng.uniform(0.08, 0.26, size=M)

    u = np.maximum(0.0, time[:, None] - delta[None, :])
    A = np.sin(np.pi * (u ** power)) ** 2
    S = np.zeros((T, M), dtype=np.float64)
    for k in range(1, T):
        e_rel = np.exp(-(time[k] - time[k - 1]) / relax)
        S[k] = A[k] + (S[k - 1] - A[k]) * e_rel

    # Control motion amplitudes (radial contraction w/ regional delayed weakness, torsion, long-axis)
    weak_ang = delay_dir + rng.uniform(-0.35, 0.35)
    d_amp = np.zeros((M, 3), dtype=np.float64)
    s_amp = np.zeros((M, 3), dtype=np.float64)
    for m in range(M):
        th = ctrl_angles[m]
        lv = ctrl_level[m]
        weak = 0.42 + 0.58 * (0.5 * (1.0 - np.cos(th - weak_ang)))
        rad_mag = rng.uniform(2.5, 3.9) * weak
        twist = (1.65 if lv == 0 else (-1.75 if lv == 2 else 0.15)) * rng.uniform(0.85, 1.15)
        lon_mag = (2.9 if lv == 0 else (1.5 if lv == 1 else 0.35)) * rng.uniform(0.85, 1.15)
        e_rad = np.array([0.0, np.cos(th), np.sin(th)])
        e_cir = np.array([0.0, -np.sin(th), np.cos(th)])
        d_amp[m] = np.array([lon_mag, 0.0, 0.0]) - rad_mag * e_rad + twist * e_cir
        s_rad = rng.uniform(0.14, 0.24) * (0.58 + 0.42 * weak)
        s_cir = -rng.uniform(0.45, 0.65) * s_rad
        s_lon = -(s_rad + s_cir)
        s_amp[m] = [s_rad, s_cir, s_lon]

    trans = np.zeros((T, 3), dtype=np.float64)
    trans[1:] = rng.normal(0.0, [0.80, 0.65, 0.65], size=(T - 1, 3))
    d_true = A[:, :, None] * d_amp[None, :, :] + trans[:, None, :]
    d_true[0] = 0.0
    s_true = np.exp(S[:, :, None] * s_amp[None, :, :])
    s_true[0] = 1.0

    # Verify ground truth continuous safety comfortably within [0.40, 1.60]
    safe_ok, j_min, j_max, _ = check_continuous_jacobian_safety(spatial, d_true, 0.50, 1.50)
    assert safe_ok, f"Generated phantom violated margin: J=[{j_min:.3f}, {j_max:.3f}]"
    assert np.all(np.abs(d_true) <= 12.0)
    assert np.all((s_true >= 0.65) & (s_true <= 1.48))

    a_true = rng.uniform(0.40, 0.70, size=N)
    peak = np.clip(a_true * np.exp(rng.normal(0.0, 0.12, size=N)), 0.05, 1.15)

    # Two-pool longitudinal recovery propagator & preparation tag
    t1 = rng.uniform(0.85, 1.25, size=N)
    t1b = rng.uniform(0.32, 0.62, size=N)
    if regime == "Exchange":
        k_fb = rng.uniform(2.2, 3.6, size=N)
        k_bf = rng.uniform(7.0, 12.0, size=N)
        bound = rng.uniform(1.55, 2.0, size=N)
        depth_nom = rng.uniform(0.30, 0.42, size=T - 1)
    else:
        k_fb = rng.uniform(0.8, 1.7, size=N)
        k_bf = rng.uniform(3.0, 6.2, size=N)
        bound = rng.uniform(1.10, 1.75, size=N)
        depth_nom = rng.uniform(0.20, 0.34, size=T - 1)

    recovery = np.zeros((T - 1, N, 2, 2), dtype=np.float64)
    for k in range(T - 1):
        dtk = time[k + 1] - time[k]
        for n in range(N):
            Kmat = np.array([
                [1.0 / t1[n] + k_fb[n], -k_fb[n]],
                [-k_bf[n], 1.0 / t1b[n] + k_bf[n]],
            ])
            recovery[k, n] = expm(-dtk * Kmat)

    tag = np.zeros((T - 1, 5), dtype=np.float64)
    for k in range(T - 1):
        qdir = rng.normal(size=3)
        qdir /= np.linalg.norm(qdir)
        tag[k, 0:3] = rng.uniform(0.14, 0.30) * qdir
        tag[k, 3] = rng.uniform(0.0, 2.0 * np.pi)
        tag[k, 4] = depth_nom[k]
    r_true = rng.uniform(-0.115, 0.115, size=T - 1)

    # Through-plane slice profile
    profile = np.zeros((T, D, D), dtype=np.float64)
    for k in range(T):
        for z in range(D):
            if regime == "Exchange":
                sig_z = rng.uniform(0.72, 0.90)
                shift_z = rng.uniform(-0.18, 0.18)
            else:
                sig_z = rng.uniform(0.50, 0.64)
                shift_z = rng.uniform(-0.10, 0.10)
            w = np.exp(-0.5 * ((np.arange(D) - (z + shift_z)) / sig_z) ** 2)
            profile[k, z] = w / w.sum()

    # Even/odd line-dependent temporal exposures (with cyclic wrap)
    mix = np.zeros((D, T, T), dtype=np.float64)
    alternate = np.zeros((D, T, T), dtype=np.float64)
    for z in range(D):
        for t in range(T):
            idx_k = np.arange(T, dtype=np.float64)
            if regime == "Interleaving":
                s_e = rng.uniform(0.56, 0.76)
                s_o = rng.uniform(0.62, 0.84)
                shift_e = rng.uniform(-0.38, 0.38)
                shift_o = -shift_e + rng.choice([-1.0, 1.0]) * rng.uniform(0.38, 0.68)
            else:
                s_e = rng.uniform(0.42, 0.56)
                s_o = rng.uniform(0.46, 0.60)
                shift_e = rng.uniform(-0.12, 0.12)
                shift_o = rng.uniform(-0.24, 0.24)
            de = ((idx_k - (t + shift_e) + T / 2.0) % T) - T / 2.0
            do = ((idx_k - (t + shift_o) + T / 2.0) % T) - T / 2.0
            we = np.exp(-0.5 * (de / s_e) ** 2)
            wo = np.exp(-0.5 * (do / s_o) ** 2)
            mix[z, t] = we / we.sum()
            alternate[z, t] = wo / wo.sum()

    # Receiver gain & paired-slice SMS leakage
    sensitivity = rng.uniform(-1.0, 1.0, size=D)
    if regime == "Leakage":
        folding = rng.choice([-1.0, 1.0], size=D) * rng.uniform(0.70, 0.98, size=D)
        b_true = rng.choice([-1.0, 1.0], size=T) * rng.uniform(0.08, 0.195, size=T)
        l_true = rng.choice([-1.0, 1.0], size=T) * rng.uniform(0.15, 0.235, size=T)
    else:
        folding = rng.uniform(-0.58, 0.58, size=D)
        b_true = rng.uniform(-0.15, 0.15, size=T)
        l_true = rng.uniform(-0.14, 0.14, size=T)

    # Plane ghosts (roll by 6..14 along row or col, scale in [0.15, 0.25])
    n_ghosts = int(rng.integers(14, 19)) if regime == "Leakage" else int(rng.integers(4, 7))
    ghost_planes = rng.choice(T * D, size=n_ghosts, replace=False)
    ghosts = []
    for p in ghost_planes:
        gt, gz = int(p // D), int(p % D)
        g_axis = int(rng.integers(0, 2))
        g_shift = int(rng.integers(6, 15))
        g_alpha = float(rng.uniform(0.18, 0.25) if regime == "Leakage" else rng.uniform(0.15, 0.22))
        ghosts.append((gt, gz, g_axis, g_shift, g_alpha))

    # Missing data mask (entire planes + spatial blocks)
    valid = np.ones((T, D, H, W), dtype=bool)
    if regime == "Dropout":
        n_planes = int(rng.integers(12, 16))
        for p in rng.choice(T * D, size=n_planes, replace=False):
            valid[int(p // D), int(p % D)] = False
        for _ in range(8):
            t0, z0 = int(rng.integers(0, T)), int(rng.integers(0, D))
            r0, c0 = int(rng.integers(0, H - 8)), int(rng.integers(0, W - 8))
            valid[t0, z0, r0 : r0 + 8, c0 : c0 + 8] = False
    else:
        n_planes = int(rng.integers(2, 4))
        for p in rng.choice(T * D, size=n_planes, replace=False):
            valid[int(p // D), int(p % D)] = False
        for _ in range(4):
            t0, z0 = int(rng.integers(0, T)), int(rng.integers(0, D))
            r0, c0 = int(rng.integers(0, H - 6)), int(rng.integers(0, W - 6))
            valid[t0, z0, r0 : r0 + 6, c0 : c0 + 6] = False

    # Noise & sparse impulses
    noise_std = float(rng.uniform(0.0036, 0.0041))
    noise_field = rng.normal(0.0, noise_std, size=(T, D, H, W))
    impulse_rate = 0.018 if regime == "Leakage" else 0.006
    impulse_mask = rng.random((T, D, H, W)) < impulse_rate
    impulse_signs = rng.choice([-1.0, 1.0], size=(T, D, H, W))
    impulse_mags = rng.uniform(0.35, 1.30, size=(T, D, H, W))
    impulse_field = np.where(impulse_mask, impulse_signs * impulse_mags, 0.0)

    case_params = dict(
        time=time,
        spacing=spacing,
        center=center,
        width=width,
        basis=basis,
        peak=peak,
        nodes=nodes,
        radius=radius,
        weights=weights,
        spatial=spatial,
        power=np.float64(power),
        relax=relax,
        t1=t1,
        recovery=recovery,
        bound=bound,
        tag=tag,
        profile=profile,
        mix=mix,
        alternate=alternate,
        folding=folding,
        sensitivity=sensitivity,
        noise=np.float64(noise_std),
    )

    kin_true = compute_kinematics(case_params, d_true, s_true)
    V_true, cine = simulate_acquisition(
        ref_kernel,
        case_params,
        kin_true,
        a_true,
        r_true,
        b_true,
        l_true,
        ghosts,
        noise_field,
        impulse_field,
        valid,
    )

    case = dict(case_params)
    case["cine"] = cine
    case["valid"] = valid

    Q = compute_sequence_Q(case)
    truth = dict(
        seq_id=seq_id,
        regime=regime,
        Q=Q,
        d_true=d_true,
        s_true=s_true,
        a_true=a_true,
        U_true=kin_true["U"],
        F_true=kin_true["F"],
        J_true=kin_true["J"],
        V_true=V_true,
    )
    return case, truth


def generate_hidden_suite(ref_kernel: RefKernel):
    """Generate 24 hidden sequences (6 per regime) in a deterministic shuffled presentation order."""
    items = []
    for r_idx, regime in enumerate(REGIMES):
        for s_idx in range(SEQUENCES_PER_REGIME):
            seq_seed = SUITE_SEED + 1000 * (r_idx + 1) + 37 * s_idx
            seq_id = f"{regime.lower()}_{s_idx:02d}"
            case, truth = _build_single_sequence(ref_kernel, seq_seed, regime, seq_id)
            items.append((case, truth))

    # Shuffle presentation order deterministically so index leaks no regime label
    perm_rng = np.random.default_rng(SUITE_SEED + 9999)
    order = perm_rng.permutation(len(items)).tolist()
    return [items[i] for i in order]
