"""Hidden adversarial EEG workload and calibration generators."""
import numpy as np

BETAS = np.linspace(0.0001, 0.02, 1000)
ALPHAS_CUMPROD = np.cumprod(1.0 - BETAS)

REGIME_NAMES = [
    "regime_0_burst_switch",
    "regime_1_motion_drift",
    "regime_2_outage_latency",
    "regime_3_coupled_clocks",
]

POOLED_CEIL = dict(voltage=2.22, detail=0.816, gap=2.38, spectrum=0.462, uncertainty=3.50)
REGIME_CEIL = dict(voltage=2.27, detail=0.837, gap=2.44, spectrum=0.478, uncertainty=3.59)


def simulate_record(rng, spec, t_idx):
    """Exact generative simulator strictly following CONTRACT.md."""
    P = len(spec["pattern"])
    C, K, D = spec["B"].shape
    V, R, T = 3, 4, 200
    q = float(ALPHAS_CUMPROD[int(t_idx)])
    sq = np.sqrt(q)
    somq = np.sqrt(1.0 - q)

    C_a = [np.linalg.cholesky(spec["prior"][a]) for a in range(4)]
    L_innov = {}
    for a in range(4):
        for b in range(4):
            for k in range(4):
                A = spec["drift"][a, b, k]
                Q = np.eye(16) - A @ A.T
                L_innov[(a, b, k)] = np.linalg.cholesky(0.5 * (Q + Q.T))

    ab_flat = int(rng.choice(16, p=spec["start"].ravel()))
    a, b = divmod(ab_flat, 4)
    la = int(rng.choice(5, p=spec["duration"][0, a, b])) + 1
    lb = int(rng.choice(5, p=spec["duration"][1, b, a])) + 1
    e = int(rng.choice(2, p=spec["relay"][a, b]))
    d = 0

    h = np.zeros((P, 16), dtype=np.float64)
    s = np.zeros((P, D), dtype=np.float64)
    u = np.zeros((P, R), dtype=np.float64)
    a_seq = np.zeros(P, dtype=int)
    b_seq = np.zeros(P, dtype=int)
    e_seq = np.zeros(P, dtype=int)
    d_seq = np.zeros(P, dtype=int)
    age_seq = np.zeros(P, dtype=int)

    ep_start = 0
    for p in range(P):
        age = p - ep_start
        a_seq[p] = a
        b_seq[p] = b
        e_seq[p] = e
        d_seq[p] = d
        age_seq[p] = age
        if age == 0:
            h[p] = rng.normal(size=16)
        else:
            A = spec["drift"][a, b, age - 1]
            h[p] = A @ h[p - 1] + L_innov[(a, b, age - 1)] @ rng.normal(size=16)
        s[p] = C_a[a] @ h[p, :D]
        u[p] = h[p, D:]

        if p < P - 1:
            if la > 1 and lb > 1:
                la -= 1
                lb -= 1
            else:
                n = age + 1
                U = np.zeros(2, dtype=np.float64)
                for k in range(n):
                    U += spec["monitor"][a, b, k] @ h[ep_start + k]
                U /= np.sqrt(n)
                U += np.linalg.cholesky(spec["jitter"][a, b]) @ rng.normal(size=2)
                w = (U > spec["threshold"][a, b]).astype(int)
                if rng.random() < 0.02:
                    w = rng.integers(0, 2, size=2)
                old_a, old_b = a, b
                exp_a = (la == 1)
                exp_b = (lb == 1)
                if exp_a:
                    a = int(rng.choice(4, p=spec["jump"][0, old_a, old_b]))
                    la = int(rng.choice(5, p=spec["duration"][0, a, old_b])) + 1
                else:
                    la -= 1
                if exp_b:
                    b = int(rng.choice(4, p=spec["jump"][1, old_b, old_a]))
                    lb = int(rng.choice(5, p=spec["duration"][1, b, old_a])) + 1
                    f = int(rng.random() < spec["flip"][old_a, old_b, b])
                else:
                    lb -= 1
                    f = 0
                e = (e + int(w[0]) + f) % 2
                d = max(d, int(w[1]))
                ep_start = p + 1

    F = spec["B"].reshape(C * K, D)
    z = (s @ F.T).reshape(P, C, K)
    Y = np.einsum("pck,kt->pct", z, spec["basis"])
    x = sq * z + somq * rng.normal(size=(P, C, K))

    views = np.zeros((P, V, C, T), dtype=np.float64)
    sigma = spec["sigma"]
    rho = spec["rho"]
    idx_full = np.arange(T)
    diff_full = np.abs(idx_full[:, None] - idx_full[None, :])
    L_noise = np.empty((V, C, T, T), dtype=np.float64)
    for v in range(V):
        for c in range(C):
            cov = (sigma[v, c] ** 2) * (rho[v, c] ** diff_full)
            L_noise[v, c] = np.linalg.cholesky(cov)

    for p in range(P):
        b_p = b_seq[p]
        e_p = e_seq[p]
        d_p = d_seq[p]
        k_p = age_seq[p]
        act = spec["backup"][b_p] if d_p == 1 else spec["mix"][b_p]
        art_u = spec["color"][b_p] @ u[p]
        for v in range(V):
            scale = ((-1.0) ** e_p) * spec["gain"][v] * spec["settle"][d_p, b_p, k_p, v]
            dl = int(spec["delay"][b_p, v])
            Y_del = np.zeros((C, T), dtype=np.float64)
            if dl == 0:
                Y_del = Y[p]
            elif dl > 0 and dl < T:
                Y_del[:, dl:] = Y[p, :, :T - dl]
            elif dl < 0 and -dl < T:
                Y_del[:, :T + dl] = Y[p, :, -dl:]
            sig_vc = scale * (act[v] @ Y_del)
            art_vc = np.einsum("ctr,r->ct", spec["artifact"][v], art_u)
            eps_vc = np.einsum("cij,cj->ci", L_noise[v], rng.normal(size=(C, T)))
            views[p, v] = sig_vc + art_vc + eps_vc
        views[p] *= spec["masks"][spec["pattern"][p]]

    return dict(views=views, x=x, t=int(t_idx), s=s, Y=Y, d_seq=d_seq, e_seq=e_seq)


def _make_eeg_basis(rng, K=20, T=200, freqs=None):
    t = np.arange(T) / 200.0
    cols = []
    for f in freqs:
        ph = rng.uniform(0, 2 * np.pi)
        env1 = 1.0 + 0.12 * np.cos(2 * np.pi * t + ph)
        env2 = 1.0 + 0.12 * np.sin(2 * np.pi * t + ph)
        cols.append(env1 * np.cos(2 * np.pi * f * t + ph))
        cols.append(env2 * np.sin(2 * np.pi * f * t + ph))
    Q, _ = np.linalg.qr(np.column_stack(cols[:K]))
    return Q.T


def _make_zero_sum_B(rng, C=8, K=20, D=12):
    atoms = np.zeros((C, K, D), dtype=np.float64)
    for d_i in range(D):
        k_w = np.exp(-0.5 * ((np.arange(K) - (5.8 + 0.95 * d_i)) / 5.2) ** 2)
        spat = rng.normal(size=C)
        spat -= spat.mean()
        spat2 = rng.normal(size=C)
        spat2 -= spat2.mean()
        atoms[:, :, d_i] = (
            np.outer(spat, k_w * rng.normal(size=K))
            + 0.4 * np.outer(spat2, k_w * rng.normal(size=K))
        )
    atoms -= atoms.mean(axis=0, keepdims=True)
    Q_B, _ = np.linalg.qr(atoms.reshape(C * K, D))
    B = Q_B.reshape(C, K, D)
    B -= B.mean(axis=0, keepdims=True)
    Q_B, _ = np.linalg.qr(B.reshape(C * K, D))
    return Q_B.reshape(C, K, D)


def build_regime_spec(rng, regime_id, P=30):
    """Build one record's spec for hidden regime_id in {0, 1, 2, 3}."""
    C, K, D, V, R, T = 8, 20, 12, 3, 4, 200

    freq_sets = [
        [2.2, 4.0, 6.2, 8.8, 11.4, 14.2, 17.2, 20.5, 24.5, 29.0],
        [2.4, 4.2, 6.5, 9.0, 11.8, 14.6, 17.8, 21.2, 25.0, 29.2],
        [2.0, 3.8, 6.0, 8.5, 11.2, 14.0, 17.5, 21.0, 25.2, 29.5],
        [2.2, 4.1, 6.4, 8.8, 11.5, 14.4, 17.4, 20.8, 24.8, 29.0],
    ]
    basis = _make_eeg_basis(rng, K=K, T=T, freqs=freq_sets[regime_id])
    B = _make_zero_sum_B(rng, C=C, K=K, D=D)

    base_eigs = np.array([390.0, 150.0, 56.0, 20.0, 7.2, 2.6, 0.95, 0.36, 0.14, 0.06, 0.03, 0.015])
    regime_scale = [1.00, 0.85, 1.00, 1.08][regime_id]
    prior = np.zeros((4, D, D), dtype=np.float64)
    for a in range(4):
        band_tilt = np.ones(D)
        if a == 0:
            band_tilt[:3] *= 1.28
            band_tilt[6:] *= 0.82
        elif a == 1:
            band_tilt[2:6] *= 1.28
            band_tilt[:2] *= 0.86
        elif a == 2:
            band_tilt[4:9] *= 1.32
            band_tilt[:2] *= 0.86
        else:
            band_tilt *= rng.uniform(0.86, 1.22, size=D)
        G_rot = rng.normal(scale=0.12, size=(D, D))
        G_rot = 0.5 * (G_rot - G_rot.T)
        U_rot = np.linalg.qr(np.eye(D) + G_rot)[0]
        eigs = base_eigs * band_tilt * regime_scale
        prior[a] = U_rot @ np.diag(eigs) @ U_rot.T
        prior[a] = 0.5 * (prior[a] + prior[a].T)

    start = rng.dirichlet(np.full(16, 1.5)).reshape(4, 4)
    duration = np.zeros((2, 4, 4, 5), dtype=np.float64)
    jump = np.zeros((2, 4, 4, 4), dtype=np.float64)
    dur_profiles = [
        ([0.12, 0.22, 0.28, 0.24, 0.14], [0.10, 0.20, 0.26, 0.24, 0.20]),
        ([0.18, 0.26, 0.24, 0.18, 0.14], [0.16, 0.24, 0.26, 0.20, 0.14]),
        ([0.10, 0.18, 0.28, 0.26, 0.18], [0.12, 0.22, 0.26, 0.22, 0.18]),
        ([0.22, 0.26, 0.22, 0.18, 0.12], [0.22, 0.26, 0.22, 0.18, 0.12]),
    ]
    pa_base, pb_base = dur_profiles[regime_id]
    for i in range(4):
        for j in range(4):
            duration[0, i, j] = rng.dirichlet(12.0 * np.roll(pa_base, (i + j) % 2))
            duration[1, i, j] = rng.dirichlet(12.0 * np.roll(pb_base, (i - j) % 2))
            alpha_ja = np.full(4, 1.2)
            alpha_jb = np.full(4, 1.2)
            if regime_id == 3:
                alpha_ja[i] = 2.6
                alpha_jb[i] = 2.6
            else:
                alpha_ja[(i + 1 + j) % 4] = 2.8
                alpha_jb[(i + 1 + j) % 4] = 2.4
            jump[0, i, j] = rng.dirichlet(alpha_ja)
            jump[1, i, j] = rng.dirichlet(alpha_jb)

    drift = np.zeros((4, 4, 4, 16, 16), dtype=np.float64)
    rho_s_base = [0.86, 0.84, 0.88, 0.85][regime_id]
    cross_amp = [0.10, 0.22, 0.12, 0.16][regime_id]
    for a in range(4):
        for b in range(4):
            for k in range(4):
                decay = rho_s_base - 0.02 * k
                A = np.zeros((16, 16), dtype=np.float64)
                A[:D, :D] = decay * np.eye(D) + rng.normal(scale=0.04, size=(D, D))
                A[D:, D:] = (0.76 - 0.03 * k) * np.eye(R) + rng.normal(scale=0.05, size=(R, R))
                A[:D, D:] = rng.normal(scale=cross_amp, size=(D, R))
                A[D:, :D] = rng.normal(scale=cross_amp, size=(R, D))
                u_svd, sv, vt = np.linalg.svd(A)
                sv = np.minimum(sv, 0.93)
                drift[a, b, k] = (u_svd * sv) @ vt

    relay = np.zeros((4, 4, 2), dtype=np.float64)
    p0 = rng.uniform(0.35, 0.65, size=(4, 4))
    relay[..., 0] = p0
    relay[..., 1] = 1.0 - p0

    mon_scale = [0.90, 0.75, 0.80, 0.95][regime_id]
    monitor = rng.normal(scale=mon_scale / np.sqrt(16), size=(4, 4, 5, 2, 16))
    for a in range(4):
        for b in range(4):
            w_dir0 = rng.normal(size=16)
            w_dir0 /= np.linalg.norm(w_dir0)
            w_dir1 = rng.normal(size=16)
            w_dir1 /= np.linalg.norm(w_dir1)
            for k in range(5):
                monitor[a, b, k, 0] += mon_scale * (0.9 + 0.08 * k) * w_dir0
                monitor[a, b, k, 1] += mon_scale * (0.85 + 0.08 * k) * w_dir1

    thresh_base = [(0.1, 0.75), (0.0, 0.85), (0.15, 0.65), (-0.1, 0.80)][regime_id]
    threshold = np.zeros((4, 4, 2), dtype=np.float64)
    threshold[..., 0] = thresh_base[0] + rng.normal(scale=0.25, size=(4, 4))
    threshold[..., 1] = thresh_base[1] + rng.normal(scale=0.25, size=(4, 4))

    jitter = np.zeros((4, 4, 2, 2), dtype=np.float64)
    jit_corr = [0.30, 0.45, 0.35, 0.72][regime_id]
    for a in range(4):
        for b in range(4):
            s0 = rng.uniform(0.22, 0.40)
            s1 = rng.uniform(0.22, 0.40)
            c01 = jit_corr * s0 * s1 * rng.choice([-1.0, 1.0])
            jitter[a, b] = np.array([[s0 * s0, c01], [c01, s1 * s1]])

    flip_range = [(0.08, 0.25), (0.22, 0.48), (0.12, 0.32), (0.15, 0.38)][regime_id]
    flip = rng.uniform(flip_range[0], flip_range[1], size=(4, 4, 4))

    gain = np.array([1.0, 0.90, [1.25, 0.80, 1.15, 1.35][regime_id]], dtype=np.float64)
    settle = np.ones((2, 4, 5, V), dtype=np.float64)
    for d_i in range(2):
        for b in range(4):
            for v in range(V):
                tau = rng.uniform(0.7, 1.6) if (d_i == 1 or regime_id == 2) else rng.uniform(0.35, 0.95)
                amp0 = rng.uniform(0.40, 0.70) if d_i == 1 else rng.uniform(0.60, 0.88)
                for k in range(5):
                    settle[d_i, b, k, v] = amp0 + (1.0 - amp0) * (1.0 - np.exp(-(k + 0.5) / tau))

    mix = np.zeros((4, V, C, C), dtype=np.float64)
    backup = np.zeros((4, V, C, C), dtype=np.float64)
    for b in range(4):
        perm = np.roll(np.eye(C), (b + 1) % C, axis=1)
        for v in range(V):
            mix[b, v] = np.eye(C) + rng.normal(scale=0.18, size=(C, C))
            backup[b, v] = 0.75 * perm + rng.normal(scale=0.22, size=(C, C))

    delay_ranges = [(-2, 4), (-3, 4), (-5, 7), (-3, 5)][regime_id]
    delay = rng.integers(delay_ranges[0], delay_ranges[1] + 1, size=(4, V))
    delay[:, 0] = rng.integers(-1, 2, size=4)

    t_ax = np.arange(T) / 200.0
    art_t = np.column_stack([
        np.cos(2 * np.pi * 1.2 * t_ax),
        np.sin(2 * np.pi * 2.3 * t_ax),
        np.exp(-((t_ax - 0.5) / 0.18) ** 2),
        np.cos(2 * np.pi * 15.0 * t_ax) * np.exp(-((t_ax - 0.35) / 0.25) ** 2),
    ])
    art_t /= np.linalg.norm(art_t, axis=0, keepdims=True) / np.sqrt(T)
    art_amp = [1.4, 2.5, 1.7, 1.9][regime_id]
    artifact = np.zeros((V, C, T, R), dtype=np.float64)
    for v in range(V):
        for r_i in range(R):
            sp = rng.normal(size=C)
            artifact[v, :, :, r_i] = art_amp * np.outer(sp, art_t[:, r_i])
    color = np.zeros((4, R, R), dtype=np.float64)
    for b in range(4):
        color[b] = np.eye(R) + rng.normal(scale=0.35, size=(R, R))

    sig_base = [10.0, 7.4, 10.0, 11.2][regime_id]
    sigma = rng.uniform(0.8 * sig_base, 1.25 * sig_base, size=(V, C))
    rho_ranges = [(-0.4, 0.65), (0.45, 0.82), (-0.5, 0.72), (-0.65, 0.75)][regime_id]
    rho = rng.uniform(rho_ranges[0], rho_ranges[1], size=(V, C))

    masks = np.ones((4, V, C, T), dtype=bool)
    masks[3] = False
    for m_i in range(3):
        for c in range(C):
            n_drop = int(rng.integers(35, 85))
            start_d = int(rng.integers(0, T - n_drop))
            masks[m_i, 1, c, start_d:start_d + n_drop] = False
        if m_i == 1:
            drop_c = rng.choice(C, size=2, replace=False)
            masks[m_i, 0, drop_c, :] = False
        elif m_i == 2:
            drop_c = rng.choice(C, size=2 if regime_id != 2 else 3, replace=False)
            masks[m_i, 2, drop_c, :] = False
            s0 = int(rng.integers(10, 110))
            masks[m_i, 0, :, s0:s0 + 60] = False

    p_gap = [0.12, 0.14, 0.18, 0.14][regime_id]
    pattern = rng.choice(
        [0, 1, 2, 3], size=P,
        p=[(1 - p_gap) * 0.45, (1 - p_gap) * 0.30, (1 - p_gap) * 0.25, p_gap],
    ).astype(np.int64)
    if P >= 6 and np.sum(pattern == 3) < 2:
        gap_pos = rng.choice(np.arange(2, P - 2), size=2, replace=False)
        pattern[gap_pos] = 3
    elif P < 6 and np.sum(pattern == 3) < 1:
        pattern[P // 2] = 3

    t_idx = int(rng.integers(480, 540))
    spec = dict(
        B=B, basis=basis, drift=drift, relay=relay, flip=flip,
        monitor=monitor, threshold=threshold, jitter=jitter,
        backup=backup, settle=settle, start=start, prior=prior,
        duration=duration, jump=jump, gain=gain, delay=delay.astype(np.int64),
        mix=mix, artifact=artifact, color=color, rho=rho,
        sigma=sigma, masks=masks, pattern=pattern,
    )
    return spec, t_idx


def build_calibration_cases():
    """Four exact calibration records (P = 4, 6, 7, 30) with sparse tables, repeated labels, sparse obs."""
    cases = []

    # Case 1: P=4 — sparse probability tables (exact zeros), forced repeated labels, simultaneous expiry
    rng = np.random.default_rng(77001)
    spec, _ = build_regime_spec(rng, 3, P=4)
    spec["start"] = np.zeros((4, 4), dtype=np.float64)
    spec["start"][0, 1] = 0.35
    spec["start"][2, 1] = 0.25
    spec["start"][2, 3] = 0.40
    spec["duration"] = np.zeros((2, 4, 4, 5), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            spec["duration"][0, i, j, [0, 1, 3]] = [0.45, 0.35, 0.20]
            spec["duration"][1, i, j, [0, 1, 2]] = [0.50, 0.30, 0.20]
    spec["jump"] = np.zeros((2, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            spec["jump"][0, i, j, i] = 0.55
            spec["jump"][0, i, j, (i + 2) % 4] = 0.45
            spec["jump"][1, i, j, i] = 0.50
            spec["jump"][1, i, j, (i + 2) % 4] = 0.50
    spec["relay"][0, 1] = [1.0, 0.0]
    spec["relay"][2, 3] = [0.0, 1.0]
    spec["pattern"] = np.array([0, 3, 1, 2], dtype=np.int64)
    rec = simulate_record(rng, spec, t_idx=260)
    cases.append(("cal_P4_sparse_repeated", spec, rec))

    # Case 2: P=6 — sparse observations (90% erased + dropped electrodes + 2 gap patches), strong cross-drift & high BVN corr
    rng = np.random.default_rng(77002)
    spec, _ = build_regime_spec(rng, 1, P=6)
    spec["masks"][0] = rng.random((3, 8, 200)) > 0.88
    spec["masks"][1] = rng.random((3, 8, 200)) > 0.90
    spec["masks"][2] = rng.random((3, 8, 200)) > 0.85
    spec["masks"][0, :, [1, 5], :] = False
    spec["masks"][1, :, [0, 3, 6], :] = False
    spec["masks"][2, 2, :, :] = False
    spec["masks"][3] = False
    for m_i in range(3):
        if not np.any(spec["masks"][m_i]):
            spec["masks"][m_i, 0, 2, 10] = True
    for a in range(4):
        for b in range(4):
            spec["jitter"][a, b] = np.array([[0.12, 0.105], [0.105, 0.12]])
    spec["rho"] = rng.uniform(-0.82, 0.86, size=(3, 8))
    spec["pattern"] = np.array([0, 1, 3, 3, 2, 0], dtype=np.int64)
    rec = simulate_record(rng, spec, t_idx=340)
    cases.append(("cal_P6_sparse_obs_high_corr", spec, rec))

    # Case 3: P=7 — aggressive monitor truncation, irreversible backup transfer, strong flip & distinct settling
    rng = np.random.default_rng(77003)
    spec, _ = build_regime_spec(rng, 0, P=7)
    spec["monitor"] *= 1.6
    spec["threshold"][..., 0] = -0.25
    spec["threshold"][..., 1] = 0.20
    spec["flip"] = rng.uniform(0.35, 0.75, size=(4, 4, 4))
    spec["pattern"] = np.array([0, 2, 1, 3, 0, 2, 1], dtype=np.int64)
    rec = simulate_record(rng, spec, t_idx=310)
    cases.append(("cal_P7_monitor_switch_stress", spec, rec))

    # Case 4: P=30 — full-horizon calibration combining sparse zeros, repeated labels, outages, delays, all mechanisms
    rng = np.random.default_rng(77004)
    spec, _ = build_regime_spec(rng, 2, P=30)
    spec["start"][0, 3] = 0.0
    spec["start"][3, 0] = 0.0
    spec["start"] /= spec["start"].sum()
    spec["duration"][0, :, :, 4] = 0.0
    spec["duration"][0] /= spec["duration"][0].sum(axis=-1, keepdims=True)
    spec["jump"][0, 0, 0, 0] = 0.40
    spec["jump"][0, 0, 0, 1:] = 0.20
    spec["pattern"][[4, 5, 14, 23]] = 3
    rec = simulate_record(rng, spec, t_idx=410)
    cases.append(("cal_P30_full_horizon_exact", spec, rec))

    return cases


def build_interface_cases():
    """Unscored interface, determinism, reuse, dropped-electrode, boundary-t, extreme-noise records."""
    # 1) Reuse record (P=10): two completely unrelated targets (x1, t1) and (x2, t2)
    rng = np.random.default_rng(88001)
    spec_reuse, _ = build_regime_spec(rng, 0, P=10)
    spec_reuse["pattern"][[3, 7]] = 3
    rec_reuse = simulate_record(rng, spec_reuse, t_idx=290)
    x_alt = rng.normal(scale=1.8, size=rec_reuse["x"].shape)
    t_alt = 620

    # 2) Dropped-electrode record (P=5): entire electrodes masked across ALL views
    rng2 = np.random.default_rng(88002)
    spec_drop, _ = build_regime_spec(rng2, 1, P=5)
    spec_drop["masks"][:3, :, [0, 4, 7], :] = False
    spec_drop["pattern"] = np.array([0, 1, 3, 2, 0], dtype=np.int64)
    rec_drop = simulate_record(rng2, spec_drop, t_idx=380)

    # 3) Boundary t=0 and t=999 + P=2 minimum horizon + extreme AR(1) |rho|=0.92 + large delays
    rng3 = np.random.default_rng(88003)
    spec_p2, _ = build_regime_spec(rng3, 2, P=2)
    spec_p2["rho"] = np.where(rng3.random((3, 8)) > 0.5, 0.92, -0.92)
    spec_p2["sigma"] = np.array([
        [0.08, 0.15, 25.0, 40.0, 1.0, 5.0, 0.3, 18.0],
        [30.0, 0.12, 0.5, 12.0, 22.0, 0.2, 8.0, 15.0],
        [2.0, 16.0, 0.25, 0.10, 35.0, 9.0, 0.4, 28.0],
    ], dtype=np.float64)
    spec_p2["delay"] = np.array([[-12, 0, 15], [8, -9, 3], [0, 18, -14], [-6, 11, 0]], dtype=np.int64)
    spec_p2["pattern"] = np.array([0, 3], dtype=np.int64)
    rec_p2_t0 = simulate_record(rng3, spec_p2, t_idx=0)
    rec_p2_t999 = simulate_record(rng3, spec_p2, t_idx=999)

    return dict(
        reuse=(spec_reuse, rec_reuse, x_alt, t_alt),
        dropped=(spec_drop, rec_drop),
        boundary_p2=(spec_p2, rec_p2_t0, rec_p2_t999),
    )
