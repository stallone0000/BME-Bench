"""Independent hidden workload generator for gated microvascular dMRI verification."""
import numpy as np

GAMMA_PROTON = 267.522187e6
N_NETS = 15
K_KNOTS = 12
L_SAMPLES = 201
S_SPINS = 384
DT_SEC = 0.0005
A_TOTAL = 84
A_OBS = 60
A_HELD = 24
V_VOXELS = 512
T_PHASES = 8
M_SHOTS = 78

POOLED_CEILINGS = {
    "f": 0.000825,
    "d": 0.00481,
    "U": 0.157,
    "dC": 0.395,
    "R": 0.00385,
    "gain": 0.000603,
}

PEAK_CEILINGS = {
    "f": 0.00105,
    "d": 0.00629,
    "U": 0.231,
    "dC": 0.536,
    "R": 0.00553,
    "gain": 0.00079,
}

REGIME_SPECS = [
    (
        "R01_nominal_liver",
        dict(
            sigma=0.0058,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.04,
            drift_c=0.05,
            step_prob=0.40,
            step_amp=(0.045, 0.16),
            step_w=(26, 175),
            imp_rate=0.005,
            nan_rate=0.02,
            b0_nan_rate=0.02,
        ),
    ),
    (
        "R02_low_snr_thermal",
        dict(
            sigma=0.0082,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(28, 175),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R03_severe_receiver_drift",
        dict(
            sigma=0.0062,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.16,
            drift_c=0.16,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(28, 175),
            imp_rate=0.006,
            nan_rate=0.02,
            b0_nan_rate=0.03,
        ),
    ),
    (
        "R04_heavy_regional_motion",
        dict(
            sigma=0.0062,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.06,
            drift_c=0.06,
            step_prob=0.78,
            step_amp=(0.04, 0.24),
            step_w=(22, 195),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R05_impulsive_spikes",
        dict(
            sigma=0.0062,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.50,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.045,
            imp_lo=0.08,
            imp_hi=0.55,
            nan_rate=0.02,
            b0_nan_rate=0.03,
        ),
    ),
    (
        "R06_severe_dropouts",
        dict(
            sigma=0.0060,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.008,
            nan_rate=0.14,
            b0_nan_rate=0.40,
        ),
    ),
    (
        "R07_hypoperfused_steatosis",
        dict(
            sigma=0.0060,
            f_range=(0.08, 0.18),
            d_range=(0.45, 1.25),
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R08_hyperperfused_cirrhosis",
        dict(
            sigma=0.0062,
            f_range=(0.24, 0.44),
            d_range=(0.35, 2.55),
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R09_pulsatile_saturation",
        dict(
            sigma=0.0062,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            k_mean_lo=1.0,
            k_mean_hi=10.0,
            amp1_lo=2.5,
            amp1_hi=4.5,
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R10_multiharmonic_irregular",
        dict(
            sigma=0.0062,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            amp2_frac_lo=0.25,
            amp2_frac_hi=0.55,
            flow_jitter=0.35,
            drift_a=0.05,
            drift_c=0.06,
            step_prob=0.45,
            step_amp=(0.05, 0.18),
            step_w=(26, 175),
            imp_rate=0.008,
            nan_rate=0.03,
            b0_nan_rate=0.04,
        ),
    ),
    (
        "R11_interleaved_protocol",
        dict(
            sigma=0.0064,
            f_range=(0.12, 0.34),
            d_range=(0.65, 1.75),
            interleave=True,
            n_b0=5,
            b_hi=[150.0, 190.0, 230.0, 280.0, 340.0, 400.0, 470.0, 540.0, 620.0, 700.0, 780.0, 860.0, 940.0],
            drift_a=0.08,
            drift_c=0.08,
            step_prob=0.55,
            step_amp=(0.05, 0.20),
            step_w=(26, 180),
            imp_rate=0.012,
            nan_rate=0.04,
            b0_nan_rate=0.05,
        ),
    ),
    (
        "R12_combined_adversarial",
        dict(
            sigma=0.0076,
            f_range=(0.10, 0.36),
            d_range=(0.55, 1.95),
            drift_a=0.11,
            drift_c=0.11,
            step_prob=0.65,
            step_amp=(0.04, 0.22),
            step_w=(24, 185),
            imp_rate=0.025,
            imp_lo=0.10,
            imp_hi=0.50,
            nan_rate=0.07,
            b0_nan_rate=0.25,
        ),
    ),
]


def ref_encode_vectorized(walk, gradients, dt):
    """Exact vectorized match to syn.Traj2Signal magnitude."""
    g_flat = gradients.reshape(gradients.shape[0], -1)
    w_flat = walk.reshape(-1, walk.shape[2])
    phase = -GAMMA_PROTON * dt * (g_flat @ w_flat)
    sig = np.exp(1j * phase).mean(axis=1)
    return np.sqrt(sig.real * sig.real + sig.imag * sig.imag)


def make_network_specs(pipenet_cls, seed=20260711):
    """Build 15 topologically and geometrically diverse 3D microvascular pipe networks."""
    rng = np.random.default_rng(seed)
    templates = [
        (4, (2, 3), 0.042, (3.5, 5.8), 0.18, (0.0, 0.0, 0.0), 0.35),
        (5, (2, 3), 0.035, (4.0, 7.2), 0.28, (0.6, 0.3, 0.1), 0.45),
        (4, (3, 4), 0.052, (3.2, 5.4), 0.22, (1.2, 0.5, 0.4), 0.40),
        (6, (2, 3), 0.028, (4.5, 8.2), 0.32, (0.3, 1.1, 0.2), 0.50),
        (5, (3, 4), 0.044, (3.8, 6.6), 0.35, (1.5, 0.8, 1.0), 0.35),
        (4, (2, 4), 0.060, (5.0, 9.2), 0.20, (0.8, 1.4, 0.7), 0.40),
        (6, (2, 2), 0.032, (3.0, 5.0), 0.42, (2.1, 0.4, 1.3), 0.50),
        (5, (2, 4), 0.048, (4.2, 7.8), 0.25, (0.2, 0.9, 1.8), 0.45),
        (4, (3, 5), 0.038, (3.5, 6.8), 0.30, (1.1, 1.5, 0.5), 0.55),
        (7, (2, 3), 0.026, (3.8, 6.0), 0.35, (2.5, 0.7, 0.9), 0.40),
        (5, (3, 3), 0.055, (4.8, 8.8), 0.18, (0.5, 2.0, 1.2), 0.30),
        (4, (2, 3), 0.068, (5.4, 10.2), 0.25, (1.8, 0.2, 2.1), 0.35),
        (6, (3, 4), 0.030, (3.3, 6.4), 0.38, (0.9, 1.2, 2.4), 0.50),
        (5, (2, 3), 0.044, (4.0, 7.0), 0.45, (2.8, 1.1, 0.3), 0.45),
        (4, (4, 5), 0.046, (3.6, 8.0), 0.22, (1.4, 2.3, 1.6), 0.60),
    ]
    specs = []
    for n_layers, (wmin, wmax), seg_len, (rmin, rmax), tort, (ax, ay, az), cprob in templates:
        layers = [[0]]
        coords = [[0.0, 0.0, 0.0]]
        nid = 1
        for l in range(1, n_layers):
            w = int(rng.integers(wmin, wmax + 1))
            layer_ids = []
            for j in range(w):
                xv = l * seg_len + rng.uniform(-0.15, 0.15) * seg_len
                angle = 2.0 * np.pi * j / w + 0.4 * l + rng.uniform(-0.25, 0.25)
                rad_lat = seg_len * (0.45 + tort * rng.uniform(0.3, 1.2))
                coords.append([xv, rad_lat * np.cos(angle), rad_lat * np.sin(angle)])
                layer_ids.append(nid)
                nid += 1
            layers.append(layer_ids)
        coords.append([n_layers * seg_len, 0.0, 0.0])
        layers.append([nid])
        n_nodes = nid + 1
        pts = np.array(coords, dtype=np.float64).T
        cx, sx = np.cos(ax), np.sin(ax)
        cy, sy = np.cos(ay), np.sin(ay)
        cz, sz = np.cos(az), np.sin(az)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        pts = (rz @ ry @ rx) @ pts

        radii = np.full((n_nodes, n_nodes), np.nan, dtype=np.float64)

        def add_edge(u, v):
            if u == v or np.isfinite(radii[u, v]):
                return
            radii[u, v] = radii[v, u] = rng.uniform(rmin, rmax) * 1e-3

        for l in range(len(layers) - 1):
            src, dst = layers[l], layers[l + 1]
            for u in src:
                add_edge(u, dst[int(rng.integers(len(dst)))])
            for v in dst:
                if not np.any(np.isfinite(radii[src, v])):
                    add_edge(src[int(rng.integers(len(src)))], v)
            for u in src:
                for v in dst:
                    if rng.random() < cprob:
                        add_edge(u, v)
            if l + 2 < len(layers) and rng.random() < 0.35:
                add_edge(
                    src[int(rng.integers(len(src)))],
                    layers[l + 2][int(rng.integers(len(layers[l + 2])))],
                )
        for l in range(1, len(layers) - 1):
            layer = layers[l]
            if len(layer) >= 2 and rng.random() < 0.6:
                for j in range(len(layer) - 1):
                    if rng.random() < 0.5:
                        add_edge(layer[j], layer[j + 1])

        net0 = pipenet_cls(pts, radii, 1e-4, 0, n_nodes - 1)
        vm0, _ = net0.calcMicroPar()
        u_min = rng.uniform(0.9, 1.9)
        u_max = rng.uniform(15.0, 24.5)
        q_knots = np.linspace(1e-4 * (u_min / vm0), 1e-4 * (u_max / vm0), K_KNOTS)
        specs.append((pts, radii, 0, n_nodes - 1, q_knots))

    perm = rng.permutation(len(specs))
    return [specs[int(i)] for i in perm]


def make_gradient_bank(get_grad_pgse, seed=20260722):
    """Build 84 sampled gradient waveforms (60 observed 0<b<=100 + 24 held-out)."""
    rng = np.random.default_rng(seed)
    grads, bvals = [], []

    def make_fc(bval, gdur, ggap, gdir):
        nd = int(round(gdur / DT_SEC))
        ng = int(round(ggap / DT_SEC))
        wave = np.zeros(L_SAMPLES, dtype=np.float64)
        pos = 2
        segs = [
            (pos, nd, 1.0),
            (pos + nd + ng, 2 * nd, -1.0),
            (pos + 3 * nd + 2 * ng, nd, 1.0),
        ]
        assert pos + 4 * nd + 2 * ng <= L_SAMPLES
        for start, length, sign in segs:
            wave[start : start + length] = sign
        q = GAMMA_PROTON * np.cumsum(wave) * DT_SEC
        b_unit = float(np.sum(q * q) * DT_SEC)
        g_amp = np.sqrt(bval / b_unit)
        gn = gdir / np.linalg.norm(gdir)
        return np.outer(gn, g_amp * wave)

    phi = (1.0 + np.sqrt(5.0)) / 2.0
    dirs = np.array(
        [
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
            [1, 1, 1], [1, -1, 1], [1, 1, -1],
            [1, phi, 0], [0, 1, phi], [phi, 0, 1],
            [-1, phi, 0], [0, -1, phi], [phi, 0, -1],
        ],
        dtype=np.float64,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    pgse_configs = [
        (0.010, 0.022, [8.0, 20.0, 45.0, 85.0]),
        (0.015, 0.040, [6.0, 18.0, 40.0, 75.0]),
        (0.020, 0.062, [5.0, 15.0, 35.0, 95.0]),
    ]
    d_idx = 0
    for gdur, gsep, bs in pgse_configs:
        for bv in bs:
            for _ in range(3):
                gx, gy, gz, _ = get_grad_pgse(bv, gdur, gsep, dirs[d_idx % len(dirs)], DT_SEC, L_SAMPLES)
                d_idx += 1
                grads.append(np.stack([gx, gy, gz], axis=0))
                bvals.append(bv)

    fc_configs = [
        (0.010, 0.008, [10.0, 25.0, 55.0, 90.0]),
        (0.014, 0.012, [12.0, 30.0, 65.0, 100.0]),
    ]
    for gdur, ggap, bs in fc_configs:
        for bv in bs:
            for _ in range(3):
                grads.append(make_fc(bv, gdur, ggap, dirs[d_idx % len(dirs)]))
                d_idx += 1
                bvals.append(bv)
    assert len(grads) == A_OBS

    extra_dirs = rng.normal(size=(A_HELD, 3))
    extra_dirs /= np.linalg.norm(extra_dirs, axis=1, keepdims=True)
    for i in range(14):
        bv = float(rng.choice([10.0, 22.0, 38.0, 60.0, 88.0, 120.0]))
        gdur = float(rng.uniform(0.009, 0.022))
        gsep = float(rng.uniform(gdur + 0.010, min(0.072, 0.092 - gdur)))
        gx, gy, gz, _ = get_grad_pgse(bv, gdur, gsep, extra_dirs[i], DT_SEC, L_SAMPLES)
        grads.append(np.stack([gx, gy, gz], axis=0))
    for i in range(14, A_HELD):
        bv = float(rng.choice([15.0, 35.0, 70.0, 110.0]))
        gdur = float(rng.uniform(0.008, 0.015))
        ggap = float(rng.uniform(0.005, min(0.018, (0.095 - 4.0 * gdur) / 2.0)))
        grads.append(make_fc(bv, gdur, ggap, extra_dirs[i]))

    return np.asarray(grads, dtype=np.float64), np.asarray(bvals, dtype=np.float64)


def make_edge_case_gradients():
    """Adversarial gradient waveforms testing endpoint inclusion, zero gradient, and bipolar oscillations."""
    g = np.zeros((4, 3, L_SAMPLES), dtype=np.float64)
    # 0: identically zero -> magnitude must be 1.0
    # 1: non-zero ONLY at j=0 (tests start endpoint inclusion & no half-weight)
    g[1, 0, 0] = 2.5e-4
    g[1, 1, 0] = -1.8e-4
    # 2: non-zero ONLY at j=L-1 (tests final endpoint inclusion & no truncation)
    g[2, 2, L_SAMPLES - 1] = 2.2e-4
    g[2, 0, L_SAMPLES - 1] = 1.4e-4
    # 3: signed high-frequency alternating waveform with gap and trailing zeros
    t = np.arange(L_SAMPLES)
    wave = np.where((t >= 5) & (t < 85), np.where(t % 2 == 0, 1.0, -1.0), 0.0)
    wave = np.where((t >= 105) & (t < 175), np.where(t % 3 == 0, -1.2, 0.6), wave)
    g[3, 0] = 1.8e-5 * wave
    g[3, 1] = -1.1e-5 * wave
    g[3, 2] = 0.9e-5 * wave
    return g


def generate_acquisition(spectra, props, b_obs, cfg, seed):
    """Synthesize one complete gated microvascular acquisition with exact physical ground truth."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, V_VOXELS, dtype=np.float64)
    n_b0 = int(cfg.get("n_b0", 6))
    b_hi = np.asarray(
        cfg.get(
            "b_hi",
            [150.0, 180.0, 220.0, 260.0, 320.0, 380.0, 450.0, 520.0, 600.0, 680.0, 760.0, 850.0],
        ),
        dtype=np.float64,
    )
    assert n_b0 + len(b_obs) + len(b_hi) == M_SHOTS

    if cfg.get("interleave", False):
        pos_b0 = rng.choice(M_SHOTS, size=n_b0, replace=False)
        rem = np.setdiff1d(np.arange(M_SHOTS), pos_b0)
        pos_hi = rng.choice(rem, size=len(b_hi), replace=False)
        pos_lo = np.sort(np.setdiff1d(rem, pos_hi))
        b = np.empty(M_SHOTS, dtype=np.float64)
        b[pos_b0] = 0.0
        b[pos_lo] = b_obs
        b[pos_hi] = b_hi
    else:
        b = np.concatenate([np.zeros(n_b0, dtype=np.float64), b_obs, b_hi])

    f_lo, f_hi = cfg["f_range"]
    d_lo, d_hi = cfg["d_range"]
    f_true = rng.uniform(f_lo, f_hi, size=V_VOXELS)
    d_true = rng.uniform(d_lo, d_hi, size=V_VOXELS)
    net_idx = rng.integers(0, N_NETS, size=V_VOXELS)

    phases = 2.0 * np.pi * np.arange(T_PHASES) / T_PHASES
    mean_k = rng.uniform(cfg.get("k_mean_lo", 3.0), cfg.get("k_mean_hi", 8.0), size=V_VOXELS)
    amp1 = rng.uniform(cfg.get("amp1_lo", 1.4), cfg.get("amp1_hi", 3.2), size=V_VOXELS)
    phi1 = rng.uniform(0.0, 2.0 * np.pi, size=V_VOXELS)
    amp2 = amp1 * rng.uniform(cfg.get("amp2_frac_lo", 0.10), cfg.get("amp2_frac_hi", 0.32), size=V_VOXELS)
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=V_VOXELS)
    jitter = rng.normal(0.0, cfg.get("flow_jitter", 0.18), size=(V_VOXELS, T_PHASES))

    k_val = (
        mean_k[:, None]
        + amp1[:, None] * np.cos(phases[None, :] - phi1[:, None])
        + amp2[:, None] * np.cos(2.0 * phases[None, :] - phi2[:, None])
        + jitter
    )
    k_val = np.clip(k_val, 0.0, float(K_KNOTS - 1))

    w_true = np.zeros((V_VOXELS, T_PHASES, N_NETS, K_KNOTS), dtype=np.float64)
    k0 = np.minimum(np.floor(k_val).astype(int), K_KNOTS - 2)
    alpha = k_val - k0
    vv = np.arange(V_VOXELS)[:, None]
    tt = np.arange(T_PHASES)[None, :]
    w_true[vv, tt, net_idx[:, None], k0] = 1.0 - alpha
    w_true[vv, tt, net_idx[:, None], k0 + 1] = alpha

    idx_b0 = b == 0.0
    idx_lo = (b > 0.0) & (b <= 100.0)
    b_blood = np.zeros((V_VOXELS, T_PHASES, M_SHOTS), dtype=np.float64)
    b_blood[:, :, idx_b0] = 1.0
    s0 = spectra[net_idx[:, None], k0, :A_OBS]
    s1 = spectra[net_idx[:, None], k0 + 1, :A_OBS]
    b_blood[:, :, idx_lo] = (1.0 - alpha[:, :, None]) * s0 + alpha[:, :, None] * s1

    e_tis = np.exp(-np.outer(d_true, b) / 1000.0)
    s_ideal = (1.0 - f_true[:, None, None]) * e_tis[:, None, :] + f_true[:, None, None] * b_blood

    da = float(cfg["drift_a"])
    dc = float(cfg["drift_c"])
    a_tm = rng.uniform(-da, da, size=(T_PHASES, M_SHOTS))
    a_tm -= a_tm.mean(axis=0, keepdims=True)
    c_tm = rng.uniform(-dc, dc, size=(T_PHASES, M_SHOTS))
    c_tm -= c_tm.mean(axis=0, keepdims=True)
    gain_true = 1.0 + a_tm[None, :, :] + c_tm[None, :, :] * x[:, None, None]

    step_prob = float(cfg["step_prob"])
    step_amp_lo, step_amp_hi = cfg["step_amp"]
    step_w_lo, step_w_hi = cfg["step_w"]
    for t in range(T_PHASES):
        for m in range(M_SHOTS):
            if rng.random() < step_prob:
                w_int = int(rng.integers(step_w_lo, step_w_hi + 1))
                l_int = int(rng.integers(0, V_VOXELS - w_int + 1))
                r_int = l_int + w_int
                amp = float(rng.uniform(step_amp_lo, step_amp_hi) * rng.choice([-1.0, 1.0]))
                cur = gain_true[l_int:r_int, t, m]
                if np.min(cur + amp) < 0.48 or np.max(cur + amp) > 1.52:
                    amp = -amp
                if np.min(cur + amp) >= 0.48 and np.max(cur + amp) <= 1.52:
                    gain_true[l_int:r_int, t, m] += amp
    assert gain_true.min() >= 0.45 and gain_true.max() <= 1.55

    sigma = float(cfg["sigma"])
    y = gain_true * s_ideal + rng.normal(0.0, sigma, size=(V_VOXELS, T_PHASES, M_SHOTS))

    imp_rate = float(cfg.get("imp_rate", 0.0))
    if imp_rate > 0.0:
        imp_mask = rng.random((V_VOXELS, T_PHASES, M_SHOTS)) < imp_rate
        n_imp = int(imp_mask.sum())
        if n_imp > 0:
            imp_amp = rng.uniform(
                cfg.get("imp_lo", 0.10), cfg.get("imp_hi", 0.48), size=n_imp
            ) * rng.choice([-1.0, 1.0], size=n_imp)
            y[imp_mask] += imp_amp

    nan_rate = float(cfg.get("nan_rate", 0.0))
    if nan_rate > 0.0:
        y[rng.random((V_VOXELS, T_PHASES, M_SHOTS)) < nan_rate] = np.nan
    b0_nan_rate = float(cfg.get("b0_nan_rate", 0.0))
    if b0_nan_rate > 0.0:
        for col in np.flatnonzero(idx_b0):
            y[rng.random((V_VOXELS, T_PHASES)) < b0_nan_rate, col] = np.nan

    return {
        "y": y,
        "b": b,
        "x": x,
        "sigma": sigma,
        "f_true": f_true,
        "d_true": d_true,
        "w_true": w_true,
        "gain_true": gain_true,
    }
