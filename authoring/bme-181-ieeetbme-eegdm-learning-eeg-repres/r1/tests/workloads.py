"""Deterministic hidden workload generators for 12 EEG regimes, calibration, and interface tests."""
import numpy as np
from exact_ref import Q_TABLE, build_psi_matrices


REGIME_CONFIGS = [
    dict(id=0, name="alpha_relay_reversals", freqs=[1.8,3.2,5.0,7.0,8.6,10.0,11.4,13.8,17.2,22.2],
         t_range=(565, 635), eig_scale=1.00, drift_s=0.88, cross_u=0.30, flip_r=(0.45, 0.75),
         dur_a=[0.1,0.2,0.3,0.25,0.15], dur_b=[0.22,0.30,0.26,0.15,0.07],
         sigma_r=(1.3, 2.2), rho_r=(0.2, 0.55), art_s=1.2, delay_r=(-3, 4), n_gaps=7, drop_e=0),
    dict(id=1, name="multi_patch_outages", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(565, 635), eig_scale=1.02, drift_s=0.90, cross_u=0.28, flip_r=(0.30, 0.60),
         dur_a=[0.05,0.1,0.2,0.3,0.35], dur_b=[0.05,0.1,0.2,0.35,0.3],
         sigma_r=(1.2, 2.1), rho_r=(0.15, 0.5), art_s=1.1, delay_r=(-2, 3), n_gaps=9, drop_e=0, consec_gap=True),
    dict(id=2, name="ocular_motion_coupling", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.5,25.0],
         t_range=(575, 645), eig_scale=1.02, drift_s=0.89, cross_u=0.55, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.15,0.25,0.3,0.2], dur_b=[0.1,0.2,0.3,0.25,0.15],
         sigma_r=(1.3, 2.2), rho_r=(0.25, 0.6), art_s=2.4, delay_r=(-2, 4), n_gaps=7, drop_e=0),
    dict(id=3, name="colored_ar1_bursts", freqs=[1.8,3.4,5.4,7.4,9.4,11.4,13.8,16.8,20.5,24.8],
         t_range=(590, 660), eig_scale=1.06, drift_s=0.87, cross_u=0.28, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.2,0.3,0.25,0.15], dur_b=[0.1,0.2,0.3,0.25,0.15],
         sigma_r=(1.8, 3.0), rho_r=(0.70, 0.88), neg_rho=True, art_s=1.4, delay_r=(-3, 3), n_gaps=7, drop_e=0, comb_mask=True),
    dict(id=4, name="asymmetric_lead_delays", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(575, 645), eig_scale=1.02, drift_s=0.88, cross_u=0.30, flip_r=(0.35, 0.68),
         dur_a=[0.1,0.2,0.25,0.25,0.2], dur_b=[0.15,0.25,0.3,0.2,0.1],
         sigma_r=(1.3, 2.2), rho_r=(0.2, 0.55), art_s=1.3, delay_r=(-10, 12), n_gaps=7, drop_e=0),
    dict(id=5, name="rapid_dual_clocks", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(560, 630), eig_scale=1.00, drift_s=0.85, cross_u=0.30, flip_r=(0.40, 0.72),
         dur_a=[0.28,0.32,0.24,0.11,0.05], dur_b=[0.28,0.32,0.24,0.11,0.05],
         sigma_r=(1.3, 2.2), rho_r=(0.15, 0.5), art_s=1.2, delay_r=(-4, 5), n_gaps=7, drop_e=0),
    dict(id=6, name="slow_delta_theta_drift", freqs=[1.5,2.8,4.4,6.2,8.2,10.2,12.8,15.8,19.2,23.8],
         t_range=(580, 650), eig_scale=1.02, drift_s=0.89, cross_u=0.30, flip_r=(0.30, 0.60),
         dur_a=[0.05,0.1,0.2,0.3,0.35], dur_b=[0.05,0.15,0.25,0.3,0.25],
         sigma_r=(1.3, 2.2), rho_r=(0.3, 0.65), art_s=1.4, delay_r=(-3, 4), n_gaps=7, drop_e=0),
    dict(id=7, name="high_beta_detail", freqs=[1.8,3.6,5.8,8.0,10.4,12.8,15.4,18.4,21.8,25.5],
         t_range=(575, 645), eig_scale=0.98, drift_s=0.88, cross_u=0.28, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.2,0.3,0.25,0.15], dur_b=[0.1,0.2,0.3,0.25,0.15],
         sigma_r=(1.3, 2.1), rho_r=(0.15, 0.45), art_s=1.2, delay_r=(-3, 4), n_gaps=7, drop_e=0),
    dict(id=8, name="electrode_dropouts_sparse", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(575, 645), eig_scale=1.01, drift_s=0.88, cross_u=0.30, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.2,0.25,0.25,0.2], dur_b=[0.1,0.2,0.25,0.25,0.2],
         sigma_r=(1.2, 2.0), rho_r=(0.2, 0.55), art_s=1.2, delay_r=(-3, 4), n_gaps=7, drop_e=2),
    dict(id=9, name="late_diffusion_target", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(625, 695), eig_scale=0.96, drift_s=0.89, cross_u=0.28, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.15,0.25,0.25,0.25], dur_b=[0.1,0.2,0.25,0.25,0.2],
         sigma_r=(1.0, 1.7), rho_r=(0.2, 0.5), art_s=1.1, delay_r=(-4, 5), n_gaps=6, drop_e=0),
    dict(id=10, name="early_target_noisy_source", freqs=[1.5,3.0,5.0,7.0,9.0,11.0,13.5,16.5,20.0,24.5],
         t_range=(535, 605), eig_scale=1.05, drift_s=0.87, cross_u=0.35, flip_r=(0.35, 0.65),
         dur_a=[0.1,0.2,0.25,0.25,0.2], dur_b=[0.1,0.2,0.25,0.25,0.2],
         sigma_r=(2.0, 3.1), rho_r=(0.25, 0.6), art_s=1.8, delay_r=(-5, 6), n_gaps=7, drop_e=1),
    dict(id=11, name="coupled_adversarial_stress", freqs=[1.6,3.2,5.4,7.6,9.6,11.8,14.5,17.5,21.0,25.0],
         t_range=(585, 655), eig_scale=1.02, drift_s=0.89, cross_u=0.45, flip_r=(0.45, 0.75),
         dur_a=[0.15,0.25,0.25,0.2,0.15], dur_b=[0.15,0.25,0.25,0.2,0.15],
         sigma_r=(1.5, 2.5), rho_r=(0.55, 0.82), neg_rho=True, art_s=1.8, delay_r=(-8, 9), n_gaps=8, drop_e=1, sparse_t=True),
]


def make_eeg_basis(rng, freq_profile):
    t_grid = np.arange(200, dtype=np.float64) / 200.0
    cols = []
    for f in freq_profile:
        env = 1.0 + 0.15 * np.cos(2 * np.pi * (0.5 + rng.uniform(0, 0.5)) * t_grid + rng.uniform(0, 2 * np.pi))
        cols.append(env * np.cos(2 * np.pi * f * t_grid))
        cols.append(env * np.sin(2 * np.pi * f * t_grid))
    Q, _ = np.linalg.qr(np.stack(cols, axis=1))
    return Q.T.copy()


def make_scalp_B(rng, basis_weights):
    C, K, D = 8, 20, 12
    atoms = rng.normal(size=(C, K, D)) * basis_weights[None, :, None]
    atoms -= atoms.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(atoms.reshape(C * K, D))
    B = Q.reshape(C, K, D)
    B -= B.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(B.reshape(C * K, D))
    return Q.reshape(C, K, D).copy()


def sample_record(rng, spec, t_val):
    q = float(Q_TABLE[int(t_val)])
    P = len(spec["pattern"])
    C, K, D = spec["B"].shape
    R = spec["color"].shape[-1]
    V = len(spec["gain"])
    T_s = spec["basis"].shape[1]

    ab = int(rng.choice(16, p=spec["start"].ravel()))
    a, b = divmod(ab, 4)
    ra = int(rng.choice(5, p=spec["duration"][0, a, b])) + 1
    rb = int(rng.choice(5, p=spec["duration"][1, b, a])) + 1
    e = int(rng.choice(2, p=spec["relay"][a, b]))

    states = []
    h = np.zeros((P, 16), dtype=np.float64)
    s = np.zeros((P, D), dtype=np.float64)
    u = np.zeros((P, R), dtype=np.float64)
    C_a = [np.linalg.cholesky(spec["prior"][i]) for i in range(4)]

    age = 0
    reset = True
    a_prev, b_prev = a, b
    for p in range(P):
        states.append((a, b, ra, rb, e))
        if p == 0 or reset:
            age = 0
            h[p] = rng.normal(size=16)
        else:
            A = spec["drift"][a_prev, b_prev, age]
            Q = np.eye(16) - A @ A.T
            Q = 0.5 * (Q + Q.T)
            h[p] = A @ h[p - 1] + np.linalg.cholesky(Q) @ rng.normal(size=16)
            age += 1
        s[p] = C_a[a] @ h[p, :D]
        u[p] = h[p, D:]

        if p < P - 1:
            a_prev, b_prev = a, b
            reset = (ra == 1) or (rb == 1)
            a_new, ra_new = a, ra - 1
            b_new, rb_new = b, rb - 1
            e_new = e
            if ra == 1:
                a_new = int(rng.choice(4, p=spec["jump"][0, a, b]))
                ra_new = int(rng.choice(5, p=spec["duration"][0, a_new, b])) + 1
            if rb == 1:
                b_new = int(rng.choice(4, p=spec["jump"][1, b, a]))
                rb_new = int(rng.choice(5, p=spec["duration"][1, b_new, a])) + 1
                if rng.random() < spec["flip"][a, b, b_new]:
                    e_new = 1 - e
            a, b, ra, rb, e = a_new, b_new, ra_new, rb_new, e_new

    z = np.einsum("ckd,pd->pck", spec["B"], s)
    Y = np.einsum("pck,ki->pci", z, spec["basis"])
    x = np.sqrt(q) * z + np.sqrt(1.0 - q) * rng.normal(size=z.shape)

    Psi = build_psi_matrices(spec)
    views = np.zeros((P, V, C, T_s), dtype=np.float64)
    # Vectorized exact AR(1) noise generation across all (P, V, C) simultaneously
    raw_eps = rng.normal(size=(P, V, C, T_s))
    rho = spec["rho"]      # (V, C)
    sigma = spec["sigma"]  # (V, C)
    step_sd = sigma * np.sqrt(1.0 - rho * rho)
    noise = np.empty((P, V, C, T_s), dtype=np.float64)
    noise[..., 0] = sigma[None, :, :] * raw_eps[..., 0]
    for i in range(1, T_s):
        noise[..., i] = rho[None, :, :] * noise[..., i - 1] + step_sd[None, :, :] * raw_eps[..., i]

    for p in range(P):
        a, b, _, _, e = states[p]
        pat = int(spec["pattern"][p])
        if pat == 3:
            continue
        x_p = np.concatenate([s[p] * ((-1.0) ** e), u[p]])
        sig = np.einsum("vcim,m->vci", Psi[b], x_p)
        valid = spec["masks"][pat]
        views[p] = np.where(valid, sig + noise[p], 0.0)
    return views, x, s, Y


def make_regime_spec(rng, regime_id, P=30):
    cfg = REGIME_CONFIGS[regime_id]
    C, K, D, R, V, T_s = 8, 20, 12, 4, 3, 200

    basis = make_eeg_basis(rng, cfg["freqs"])
    bw = np.repeat(np.linspace(1.15, 0.92, 10), 2)
    B = make_scalp_B(rng, bw)

    base_eigs = np.array([128.0, 56.0, 22.0, 7.0, 2.4, 0.9, 0.35, 0.15, 0.07, 0.03, 0.015, 0.008]) * cfg["eig_scale"]
    prior = np.zeros((4, D, D), dtype=np.float64)
    for a in range(4):
        Q_a, _ = np.linalg.qr(rng.normal(size=(D, D)))
        eigs = base_eigs * rng.uniform(0.84, 1.18, size=D)
        prior[a] = (Q_a * eigs) @ Q_a.T
        prior[a] = 0.5 * (prior[a] + prior[a].T)

    drift = np.zeros((4, 4, 4, 16, 16), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            U_s, _ = np.linalg.qr(rng.normal(size=(D, D)))
            U_u, _ = np.linalg.qr(rng.normal(size=(R, R)))
            for k in range(4):
                rot = np.eye(16)
                rot[:D, :D] = U_s if k % 2 == 0 else U_s.T
                rot[D:, D:] = U_u
                A_raw = np.zeros((16, 16))
                s_diag = np.linspace(cfg["drift_s"], cfg["drift_s"] * 0.70, D) * (0.97 ** k)
                u_diag = np.linspace(0.80, 0.50, R) * (0.97 ** k)
                A_raw[:D, :D] = np.diag(s_diag) @ (np.eye(D) + 0.08 * rng.normal(size=(D, D)))
                A_raw[D:, D:] = np.diag(u_diag)
                A_raw[:D, D:] = cfg["cross_u"] * rng.normal(size=(D, R)) / np.sqrt(R)
                A_raw[D:, :D] = cfg["cross_u"] * rng.normal(size=(R, D)) / np.sqrt(D)
                A = rot @ A_raw @ rot.T
                U_svd, sv, Vt_svd = np.linalg.svd(A)
                cap = min(0.935, cfg["drift_s"] + 0.04)
                drift[a, b, k] = (U_svd * np.minimum(sv, cap)) @ Vt_svd

    start = rng.dirichlet(np.full(16, 1.5)).reshape(4, 4)
    duration = np.zeros((2, 4, 4, 5), dtype=np.float64)
    for x1 in range(4):
        for x2 in range(4):
            pa = np.array(cfg["dur_a"], dtype=np.float64) * rng.uniform(0.6, 1.5, size=5)
            pb = np.array(cfg["dur_b"], dtype=np.float64) * rng.uniform(0.6, 1.5, size=5)
            if (x1 + x2) % 2 == 1:
                pa = pa[::-1] * 0.3 + pa * 0.7
            duration[0, x1, x2] = pa / pa.sum()
            duration[1, x1, x2] = pb / pb.sum()

    jump = np.zeros((2, 4, 4, 4), dtype=np.float64)
    for c_i in range(2):
        for x1 in range(4):
            for x2 in range(4):
                w = rng.uniform(0.15, 1.0, size=4)
                if cfg.get("sparse_t") and (x1 + x2) % 2 == 0:
                    w[(x1 + 2) % 4] = 0.0
                jump[c_i, x1, x2] = w / w.sum()

    relay = np.zeros((4, 4, 2), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            p0 = rng.uniform(0.42, 0.58)
            relay[a, b] = [p0, 1.0 - p0]
    flip = rng.uniform(cfg["flip_r"][0], cfg["flip_r"][1], size=(4, 4, 4))

    gain = np.array([1.0, rng.uniform(0.75, 1.05), rng.uniform(0.6, 1.45)], dtype=np.float64)
    d_lo, d_hi = cfg["delay_r"]
    delay = rng.integers(d_lo, d_hi + 1, size=(4, V)).astype(np.int64)
    for b in range(4):
        delay[b, 0] = int(rng.integers(max(d_lo, -2), min(d_hi, 2) + 1))

    mix = np.zeros((4, V, C, C), dtype=np.float64)
    for b in range(4):
        for v in range(V):
            M_bv = np.eye(C) + rng.normal(scale=0.22, size=(C, C))
            if b > 0:
                perm = np.roll(np.arange(C), b)
                M_bv = 0.7 * M_bv + 0.3 * np.eye(C)[perm]
            mix[b, v] = M_bv

    t_grid = np.arange(T_s, dtype=np.float64) / T_s
    art_templates = np.stack([
        np.exp(-0.5 * ((t_grid - 0.35) / 0.12) ** 2),
        np.exp(-0.5 * ((t_grid - 0.72) / 0.15) ** 2),
        np.sin(2 * np.pi * 1.5 * t_grid),
        np.cos(2 * np.pi * 18.0 * t_grid) * np.exp(-0.5 * ((t_grid - 0.5) / 0.25) ** 2),
    ], axis=-1)
    artifact = np.zeros((V, C, T_s, R), dtype=np.float64)
    for v in range(V):
        for c in range(C):
            artifact[v, c] = art_templates @ rng.normal(scale=cfg["art_s"], size=(R, R))
    color = rng.normal(scale=0.75, size=(4, R, R))
    for b in range(4):
        color[b] += 0.5 * np.eye(R)

    rho = rng.uniform(cfg["rho_r"][0], cfg["rho_r"][1], size=(V, C))
    if cfg.get("neg_rho"):
        rho *= rng.choice([-1.0, 1.0], size=(V, C))
    sigma = rng.uniform(cfg["sigma_r"][0], cfg["sigma_r"][1], size=(V, C))

    masks = np.ones((4, V, C, T_s), dtype=bool)
    masks[0, 1, :, 50:110] = False
    masks[1, 1, :, 20:140] = False
    masks[1, 2, :, 120:190] = False
    masks[2, 0, :, 80:140] = False
    masks[2, 1, :, 0:100] = False
    if cfg.get("comb_mask"):
        masks[2, 2, :, ::2] = False
        masks[1, 0, :, 30:170:3] = False
    drop_e = cfg.get("drop_e", 0)
    if drop_e > 0:
        d1 = rng.choice(C, size=drop_e, replace=False)
        d2 = rng.choice(C, size=drop_e, replace=False)
        masks[1, :, d1, :] = False
        masks[2, :, d2, :] = False
    masks[3] = False

    pattern = rng.integers(0, 3, size=P).astype(np.int64)
    n_gaps = min(cfg["n_gaps"], max(1, P - 2))
    if P <= 2:
        g_idx = np.array([P - 1], dtype=np.int64)
    elif cfg.get("consec_gap") and P >= 25:
        g_idx = [4, 5, 6, 13, 14, 15, 22, 23, 24][:n_gaps]
    else:
        g_idx = rng.choice(np.arange(1, P - 1), size=min(n_gaps, P - 2), replace=False)
    pattern[g_idx] = 3

    t_val = int(rng.integers(cfg["t_range"][0], cfg["t_range"][1] + 1))
    spec = dict(
        B=B, basis=basis, drift=drift, relay=relay, flip=flip,
        start=start, prior=prior, duration=duration, jump=jump,
        gain=gain, delay=delay, mix=mix, artifact=artifact,
        color=color, rho=rho, sigma=sigma, masks=masks, pattern=pattern,
    )
    return spec, t_val, cfg["name"]


def make_calibration_records():
    """Four separate calibration records with P=4, 6, 7, 30 testing sparse tables, repeated labels, sparse obs."""
    rng = np.random.default_rng(7718293)
    records = []
    configs = [
        ("cal_p4", 4, 210, True, False),
        ("cal_p6", 6, 340, True, False),
        ("cal_p7", 7, 460, False, True),
        ("cal_p30", 30, 520, True, True),
    ]
    for name, P, t_val, sparse_tables, sparse_obs in configs:
        spec, _, _ = make_regime_spec(rng, 11 if sparse_tables else 2, P=P)
        if sparse_tables:
            # Structural zeros + forced self-jumps (repeated labels that still trigger reset!)
            start = np.zeros((4, 4), dtype=np.float64)
            start[0, 1] = 0.45
            start[1, 2] = 0.35
            start[3, 0] = 0.20
            spec["start"] = start

            dur = np.zeros((2, 4, 4, 5), dtype=np.float64)
            for c_i in range(2):
                for x1 in range(4):
                    for x2 in range(4):
                        if (x1 + x2) % 2 == 0:
                            dur[c_i, x1, x2, [0, 1, 3]] = [0.45, 0.35, 0.20]
                        else:
                            dur[c_i, x1, x2, [0, 2, 4]] = [0.30, 0.40, 0.30]
            spec["duration"] = dur

            jmp = np.zeros((2, 4, 4, 4), dtype=np.float64)
            for c_i in range(2):
                for x1 in range(4):
                    for x2 in range(4):
                        # Include self-jump x1 -> x1 explicitly!
                        jmp[c_i, x1, x2, x1] = 0.40
                        jmp[c_i, x1, x2, (x1 + 1) % 4] = 0.35
                        jmp[c_i, x1, x2, (x1 + 2) % 4] = 0.25
            spec["jump"] = jmp

            # Include extreme relay/flip probabilities (0.0 and 1.0 edge cases!)
            spec["relay"][0, 1] = [1.0, 0.0]
            spec["relay"][1, 2] = [0.25, 0.75]
            spec["flip"][0, 1, 1] = 1.0
            spec["flip"][1, 2, 2] = 0.0

        if sparse_obs:
            # Very sparse observations + multiple dropped electrodes + comb gaps
            spec["masks"][0, :, [1, 4], :] = False
            spec["masks"][1, 0, :, :] = False
            spec["masks"][1, 1, :, ::3] = False
            spec["masks"][2, :, [0, 2, 5, 7], :] = False
            spec["masks"][2, 2, :, 20:180] = False
            spec["masks"][3] = False
            spec["rho"] = np.clip(spec["rho"] * 1.1, -0.90, 0.90)
            pat = np.array([0, 3, 2, 1, 3, 2, 0] * 5, dtype=np.int64)[:P]
            spec["pattern"] = pat
        else:
            pat = np.arange(P, dtype=np.int64) % 4
            pat[min(2, P - 1)] = 3
            spec["pattern"] = pat

        views, x, s_true, Y_true = sample_record(rng, spec, t_val)
        records.append((name, spec, views, x, t_val, s_true, Y_true))
    return records


def make_interface_records():
    """Unscored interface checks: interleaved determinism, code reuse, dropped electrodes, P=2."""
    rng = np.random.default_rng(9944112)
    out = {}

    # Interleaved determinism pair (P=5 and P=11)
    sA, tA, _ = make_regime_spec(rng, 0, P=5)
    vA, xA, _, _ = sample_record(rng, sA, tA)
    sB, tB, _ = make_regime_spec(rng, 4, P=11)
    vB, xB, _, _ = sample_record(rng, sB, tB)
    out["det_A"] = (sA, vA, xA, tA)
    out["det_B"] = (sB, vB, xB, tB)

    # Code reuse with 3 distinct (x, t)
    sR, _, _ = make_regime_spec(rng, 2, P=8)
    vR, xR1, sR_true, _ = sample_record(rng, sR, 80)
    zR = np.einsum("ckd,pd->pck", sR["B"], sR_true)
    q2, q3 = float(Q_TABLE[320]), float(Q_TABLE[620])
    xR2 = np.sqrt(q2) * zR + np.sqrt(1.0 - q2) * rng.normal(size=zR.shape)
    xR3 = np.sqrt(q3) * zR + np.sqrt(1.0 - q3) * rng.normal(size=zR.shape)
    out["reuse"] = (sR, vR, [(xR1, 80), (xR2, 320), (xR3, 620)])

    # Dropped electrodes + P=2 minimum length
    sD2, tD2, _ = make_regime_spec(rng, 8, P=2)
    sD2["pattern"] = np.array([2, 3], dtype=np.int64)
    sD2["masks"][2, :, [0, 1, 3, 5, 6], :] = False  # 5 of 8 electrodes completely dropped
    vD2, xD2, _, _ = sample_record(rng, sD2, tD2)
    out["drop_p2"] = (sD2, vD2, xD2, tD2)

    # Dropped electrodes P=15 (entire electrodes missing across all patterns)
    sD15, tD15, _ = make_regime_spec(rng, 8, P=15)
    sD15["masks"][:, :, [0, 3, 6, 7], :] = False  # 4 electrodes dropped globally
    vD15, xD15, _, _ = sample_record(rng, sD15, tD15)
    out["drop_p15"] = (sD15, vD15, xD15, tD15)

    return out
