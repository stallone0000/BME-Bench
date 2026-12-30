"""Independent deterministic auditory EEG workload generator for blind grading."""
import numpy as np
import scipy.linalg as la


def _make_ar2(freq_hz: float, radius: float, fs: float = 128.0) -> np.ndarray:
    w = 2.0 * np.pi * freq_hz / fs
    return np.array([2.0 * radius * np.cos(w), -(radius ** 2)], dtype=np.float64)


def _ar2_var_gain(a1: float, a2: float) -> float:
    return (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2))


def _make_scalp_leadfield(
    rng: np.random.Generator,
    cortical_scale: float = 1.12,
    ocular_scale: float = 1.25,
    line_scale: float = 0.90,
    atten_range=(0.52, 0.70),
    bridge_strength: float = 0.34,
    asymmetric_banks: bool = False,
) -> np.ndarray:
    ring_counts = [8, 16, 20, 20]
    ring_radii = [0.28, 0.52, 0.76, 0.96]
    raw_coords = []
    for cnt, rad in zip(ring_counts, ring_radii):
        angs = np.linspace(0.0, 2.0 * np.pi, cnt, endpoint=False) + rad * 0.4
        for a in angs:
            raw_coords.append([rad * np.cos(a), rad * np.sin(a)])
    raw_coords = np.array(raw_coords, dtype=np.float64)

    coords = np.zeros((64, 2), dtype=np.float64)
    for b in range(4):
        coords[b * 16 : (b + 1) * 16] = raw_coords[b::4]

    src_centers = np.array(
        [
            [-0.70, 0.15],
            [0.70, 0.15],
            [-0.50, 0.55],
            [0.50, 0.55],
            [-0.30, -0.55],
            [0.30, -0.55],
            [-0.65, -0.35],
            [0.65, -0.35],
        ],
        dtype=np.float64,
    )

    L0 = np.zeros((64, 10), dtype=np.float64)
    for d in range(8):
        dist2 = np.sum((coords - src_centers[d]) ** 2, axis=1)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        proj = (coords[:, 0] - src_centers[d, 0]) * np.cos(theta) + (
            coords[:, 1] - src_centers[d, 1]
        ) * np.sin(theta)
        L0[:, d] = np.exp(-dist2 / 0.80) * (0.65 + 0.70 * proj) + 0.22 * rng.normal(
            size=64
        )

    for d in range(8):
        L0[:, d] *= cortical_scale / (np.sqrt(np.mean(L0[:, d] ** 2)) + 1e-12)

    U, s, Vt = np.linalg.svd(L0[:, :8], full_matrices=False)
    s = np.clip(s, 0.72 * np.mean(s), 1.32 * np.mean(s))
    L0[:, :8] = (U * s) @ Vt

    ocular_topo = np.exp(-((coords[:, 1] - 0.90) ** 2) / 0.55) * (
        1.0 + 0.22 * rng.normal(size=64)
    )
    L0[:, 8] = ocular_scale * ocular_topo / (np.sqrt(np.mean(ocular_topo ** 2)) + 1e-12)

    line_topo = (
        0.65 + 0.40 * coords[:, 0] - 0.25 * coords[:, 1] + 0.18 * rng.normal(size=64)
    )
    L0[:, 9] = line_scale * line_topo / (np.sqrt(np.mean(line_topo ** 2)) + 1e-12)

    lead = np.zeros((8, 64, 10), dtype=np.float64)
    lead[0] = L0

    atten = rng.uniform(atten_range[0], atten_range[1], size=(64, 1))
    lead[1] = L0 * atten

    sector_angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    for k, ang in enumerate(sector_angles):
        s_idx = 2 + k
        dx_dir, dy_dir = np.cos(ang), np.sin(ang)
        reach = 0.22 + 0.08 * (k % 3)
        for c in range(64):
            diff = coords - coords[c]
            dists = np.linalg.norm(diff, axis=1)
            dists[c] = 1e9
            proj = (diff[:, 0] * dx_dir + diff[:, 1] * dy_dir) / (dists + 1e-9)
            score = np.abs(dists - reach) - 0.35 * proj
            nbrs = np.argsort(score)[:2]
            w = bridge_strength * (0.80 + 0.32 * ((k % 3) / 2.0))
            if asymmetric_banks and (c // 16) in (1, 3):
                w = min(0.62, w * 1.12)
            else:
                w = min(0.58, w)
            nbr_mix = 0.72 * L0[nbrs[0]] + 0.28 * L0[nbrs[1]]
            shunt = 0.92 if k < 3 else 1.03
            lead[s_idx, c] = shunt * ((1.0 - w) * L0[c] + w * nbr_mix)
            lead[s_idx, c, 8] *= 1.0 + 0.14 * (1.0 if k % 2 == 0 else -0.60)
            lead[s_idx, c, 9] *= 1.0 + 0.16 * (1.0 if k < 3 else -0.50)

    return lead


def _make_montage(rng: np.random.Generator, mtype: str) -> np.ndarray:
    H = la.hadamard(8).astype(np.float64) / np.sqrt(8.0)
    perm = rng.permutation(8)
    signs = rng.choice([-1.0, 1.0], size=8)
    H_rot = H[:, perm] * signs[None, :]
    if mtype == "hadamard_mix":
        Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        M = 0.85 * H_rot + 0.15 * Q
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        return (M * 0.55).astype(np.float64)
    if mtype == "ortho":
        A = rng.normal(scale=0.18, size=(8, 8))
        A = 0.5 * (A - A.T)
        R = la.expm(A)
        return ((R @ H_rot) * 0.55).astype(np.float64)
    C = np.eye(8, dtype=np.float64)
    for i in range(8):
        C[i, (i + 1) % 8] = 0.24
        C[i, (i - 1) % 8] = -0.16
    M = C @ H_rot
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    return (M * 0.55).astype(np.float64)


def generate_recording(cfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    N = int(cfg["N"])
    assert N % 128 == 0 and 128 <= N <= 4096
    ar = np.array([_make_ar2(f, r) for f, r in cfg["ar_specs"]], dtype=np.float64)

    t_grid = np.linspace(0.0, 1.0, N)
    sd = np.zeros((N, 10), dtype=np.float64)
    for d in range(10):
        base_rms = cfg["rms"][d]
        gain = _ar2_var_gain(ar[d, 0], ar[d, 1])
        base_sd = base_rms / np.sqrt(gain)
        mod = np.ones(N, dtype=np.float64)
        if d in (0, 1) and cfg.get("attn_mod", 0.0) > 0:
            sign = 1.0 if d == 0 else -1.0
            phase = rng.uniform(0.0, 2.0 * np.pi)
            mod = 1.0 + sign * cfg["attn_mod"] * np.sin(
                2.0 * np.pi * cfg.get("attn_cycles", 1.5) * t_grid + phase
            )
        elif d in (2, 3) and cfg.get("speech_mod", 0.0) > 0:
            phase = rng.uniform(0.0, 2.0 * np.pi)
            mod = 1.0 + cfg["speech_mod"] * np.cos(
                2.0 * np.pi * 2.0 * t_grid + phase + (0.0 if d == 2 else np.pi)
            )
        elif d == 8 and cfg.get("blink_burst", 0.0) > 0:
            n_blinks = int(cfg.get("n_blinks", 5))
            centers = np.linspace(0.10, 0.90, n_blinks) + rng.uniform(
                -0.03, 0.03, size=n_blinks
            )
            for bc in centers:
                mod += cfg["blink_burst"] * np.exp(-0.5 * ((t_grid - bc) / 0.016) ** 2)
        elif d == 9 and cfg.get("line_surge", 0.0) > 0:
            c0 = rng.uniform(0.25, 0.75)
            mod += cfg["line_surge"] * np.exp(-0.5 * ((t_grid - c0) / 0.08) ** 2)
        sd[:, d] = base_sd * np.clip(mod, 0.35, 5.0)

    X = np.zeros((N, 10), dtype=np.float64)
    eps = rng.normal(size=(N, 10))
    for t in range(N):
        x_prev1 = X[t - 1] if t >= 1 else 0.0
        x_prev2 = X[t - 2] if t >= 2 else 0.0
        X[t] = ar[:, 0] * x_prev1 + ar[:, 1] * x_prev2 + sd[t] * eps[t]

    lead = _make_scalp_leadfield(
        rng,
        cortical_scale=cfg.get("cortical_scale", 1.12),
        ocular_scale=cfg.get("ocular_scale", 1.25),
        line_scale=cfg.get("line_scale", 0.90),
        atten_range=cfg.get("atten_range", (0.52, 0.70)),
        bridge_strength=cfg.get("bridge_strength", 0.34),
        asymmetric_banks=cfg.get("asymmetric_banks", False),
    )

    h = float(cfg["h"])
    pi = np.array(cfg["pi"], dtype=np.float64)
    pi = pi / pi.sum()
    contact = np.concatenate([[h], pi]).astype(np.float64)

    states = np.zeros((N, 64), dtype=np.int64)
    states[0] = rng.choice(8, size=64, p=pi)
    for t in range(1, N):
        refresh = rng.random(64) < h
        fresh = rng.choice(8, size=64, p=pi)
        states[t] = np.where(refresh, fresh, states[t - 1])

    n_packets = N // 32
    offsets = np.zeros((4, n_packets), dtype=np.int64)
    offsets[1:] = rng.integers(-2, 3, size=(3, n_packets))

    sigma = np.array(cfg["sigma"], dtype=np.float64)

    y = np.full((N, 64), np.nan, dtype=np.float64)
    c_idx_banks = [np.arange(b * 16, (b + 1) * 16) for b in range(4)]
    for t in range(2, N - 2):
        pkt = t // 32
        for b in range(4):
            tau = t + offsets[b, pkt]
            c_idx = c_idx_banks[b]
            s_b = states[t, c_idx]
            clean = np.einsum("ij,j->i", lead[s_b, c_idx, :], X[tau])
            y[t, c_idx] = clean + sigma[s_b] * rng.normal(size=16)

    p_loss = float(cfg["p_loss"])
    if p_loss > 0.0:
        drop = rng.random((N - 4, 64)) < p_loss
        y[2 : N - 2][drop] = np.nan

    montage = _make_montage(rng, cfg.get("montage_type", "hadamard_mix"))

    record = {
        "y": y.astype(np.float64),
        "lead": lead.astype(np.float64),
        "ar": ar.astype(np.float64),
        "sd": sd.astype(np.float64),
        "contact": contact.astype(np.float64),
        "sigma": sigma.astype(np.float64),
        "montage": montage.astype(np.float64),
    }
    truth = {"X": X, "states": states, "offsets": offsets}
    return record, truth


BASE_AR = [
    (9.5, 0.87),
    (11.0, 0.87),
    (5.2, 0.85),
    (6.4, 0.85),
    (2.4, 0.84),
    (3.2, 0.84),
    (20.5, 0.78),
    (36.5, 0.76),
    (1.8, 0.86),
    (50.0, 0.94),
]

BASE_RMS = [1.02, 1.02, 1.00, 1.00, 0.98, 0.98, 1.08, 1.12, 1.50, 1.00]


SCORED_REGIMES = [
    # Family 1: Nominal & lateral attention shift
    dict(
        family="F1_nominal_attention",
        name="R01_nominal_balanced",
        N=1024,
        h=0.018,
        pi=[0.39, 0.07, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.66, 0.80, 0.70, 0.72, 0.74, 0.71, 0.70, 0.76],
        p_loss=0.03,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.30,
        speech_mod=0.22,
        blink_burst=1.3,
        bridge_strength=0.43,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F1_nominal_attention",
        name="R02_lateral_attention",
        N=1024,
        h=0.022,
        pi=[0.38, 0.08, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.68, 0.82, 0.72, 0.74, 0.76, 0.73, 0.72, 0.78],
        p_loss=0.05,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.46,
        attn_cycles=2.5,
        speech_mod=0.34,
        blink_burst=1.5,
        bridge_strength=0.44,
        montage_type="ortho",
    ),
    # Family 2: Heavy & asymmetric electrolyte bridging
    dict(
        family="F2_electrolyte_bridging",
        name="R03_heavy_bridging",
        N=1024,
        h=0.016,
        pi=[0.34, 0.06, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        sigma=[0.65, 0.79, 0.69, 0.71, 0.73, 0.70, 0.69, 0.75],
        p_loss=0.04,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.28,
        speech_mod=0.22,
        blink_burst=1.3,
        bridge_strength=0.46,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F2_electrolyte_bridging",
        name="R04_asym_bank_bridges",
        N=1152,
        h=0.020,
        pi=[0.36, 0.07, 0.095, 0.095, 0.095, 0.095, 0.095, 0.095],
        sigma=[0.67, 0.81, 0.71, 0.73, 0.75, 0.72, 0.71, 0.77],
        p_loss=0.06,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.34,
        speech_mod=0.26,
        blink_burst=1.5,
        bridge_strength=0.44,
        asymmetric_banks=True,
        montage_type="corr",
    ),
    # Family 3: Fast non-stationary contact switching
    dict(
        family="F3_fast_contact_switching",
        name="R05_fast_contact_chatter",
        N=1024,
        h=0.052,
        pi=[0.39, 0.07, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.61, 0.75, 0.65, 0.67, 0.69, 0.66, 0.65, 0.71],
        p_loss=0.03,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.30,
        speech_mod=0.22,
        blink_burst=1.2,
        bridge_strength=0.49,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F3_fast_contact_switching",
        name="R06_rapid_intermittent",
        N=1024,
        h=0.042,
        pi=[0.38, 0.11, 0.085, 0.085, 0.085, 0.085, 0.085, 0.085],
        sigma=[0.65, 0.80, 0.69, 0.71, 0.73, 0.70, 0.69, 0.75],
        p_loss=0.06,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.34,
        speech_mod=0.26,
        blink_burst=1.4,
        bridge_strength=0.48,
        montage_type="ortho",
    ),
    # Family 4: Severe ocular blink storms & line interference surges
    dict(
        family="F4_ocular_line_artifacts",
        name="R07_blink_storm",
        N=1152,
        h=0.018,
        pi=[0.39, 0.07, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.67, 0.81, 0.71, 0.73, 0.75, 0.72, 0.71, 0.77],
        p_loss=0.04,
        ar_specs=BASE_AR,
        rms=[0.96, 0.96, 0.94, 0.94, 0.92, 0.92, 1.02, 1.05, 1.80, 1.05],
        attn_mod=0.30,
        speech_mod=0.24,
        blink_burst=2.4,
        n_blinks=6,
        ocular_scale=1.45,
        bridge_strength=0.44,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F4_ocular_line_artifacts",
        name="R08_line_ocular_surge",
        N=1152,
        h=0.025,
        pi=[0.38, 0.08, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.68, 0.82, 0.72, 0.74, 0.76, 0.73, 0.72, 0.78],
        p_loss=0.05,
        ar_specs=BASE_AR,
        rms=[0.96, 0.96, 0.94, 0.94, 0.92, 0.92, 1.02, 1.05, 1.65, 1.35],
        attn_mod=0.28,
        speech_mod=0.26,
        blink_burst=2.0,
        line_surge=1.8,
        line_scale=1.20,
        bridge_strength=0.44,
        montage_type="corr",
    ),
    # Family 5: High packet loss & low-SNR attenuation
    dict(
        family="F5_dropout_low_snr",
        name="R09_high_packet_loss",
        N=1280,
        h=0.015,
        pi=[0.41, 0.07, 0.086, 0.086, 0.087, 0.087, 0.087, 0.087],
        sigma=[0.65, 0.79, 0.69, 0.71, 0.73, 0.70, 0.69, 0.75],
        p_loss=0.14,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.30,
        speech_mod=0.25,
        blink_burst=1.4,
        bridge_strength=0.44,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F5_dropout_low_snr",
        name="R10_low_snr_attenuated",
        N=1152,
        h=0.014,
        pi=[0.39, 0.10, 0.085, 0.085, 0.085, 0.085, 0.085, 0.085],
        sigma=[0.70, 0.85, 0.74, 0.76, 0.78, 0.75, 0.74, 0.80],
        p_loss=0.08,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.28,
        speech_mod=0.22,
        blink_burst=1.3,
        bridge_strength=0.46,
        montage_type="ortho",
    ),
    # Family 6: Broadband fast gamma & correlated montage
    dict(
        family="F6_broadband_montage",
        name="R11_broadband_fast_gamma",
        N=1152,
        h=0.020,
        pi=[0.39, 0.07, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.66, 0.80, 0.70, 0.72, 0.74, 0.71, 0.70, 0.76],
        p_loss=0.05,
        ar_specs=[
            (10.0, 0.86),
            (11.5, 0.86),
            (5.6, 0.84),
            (6.8, 0.84),
            (2.5, 0.83),
            (3.4, 0.83),
            (23.0, 0.79),
            (38.5, 0.77),
            (2.0, 0.85),
            (50.0, 0.94),
        ],
        rms=[0.95, 0.95, 0.93, 0.93, 0.91, 0.91, 1.08, 1.12, 1.50, 1.00],
        attn_mod=0.36,
        speech_mod=0.26,
        blink_burst=1.4,
        bridge_strength=0.44,
        montage_type="hadamard_mix",
    ),
    dict(
        family="F6_broadband_montage",
        name="R12_correlated_montage",
        N=1408,
        h=0.018,
        pi=[0.38, 0.08, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09],
        sigma=[0.67, 0.81, 0.71, 0.73, 0.75, 0.72, 0.71, 0.77],
        p_loss=0.08,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.36,
        speech_mod=0.30,
        blink_burst=1.5,
        bridge_strength=0.44,
        montage_type="corr",
    ),
]


BOUNDARY_PROBES = [
    dict(
        name="P01_min_len_128_zero_loss",
        N=128,
        h=0.02,
        pi=[0.50, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07],
        sigma=[0.66, 0.80, 0.70, 0.72, 0.74, 0.71, 0.70, 0.76],
        p_loss=0.0,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.25,
        speech_mod=0.20,
        blink_burst=1.2,
        bridge_strength=0.34,
        montage_type="ortho",
    ),
    dict(
        name="P02_max_loss_256",
        N=256,
        h=0.03,
        pi=[0.42, 0.10, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08],
        sigma=[0.68, 0.84, 0.72, 0.74, 0.76, 0.73, 0.72, 0.78],
        p_loss=0.15,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.35,
        speech_mod=0.30,
        blink_burst=1.8,
        bridge_strength=0.35,
        montage_type="corr",
    ),
    dict(
        name="P03_determinism_256",
        N=256,
        h=0.02,
        pi=[0.46, 0.08, 0.076, 0.076, 0.077, 0.077, 0.077, 0.077],
        sigma=[0.66, 0.80, 0.70, 0.72, 0.74, 0.71, 0.70, 0.76],
        p_loss=0.06,
        ar_specs=BASE_AR,
        rms=BASE_RMS,
        attn_mod=0.30,
        speech_mod=0.25,
        blink_burst=1.4,
        bridge_strength=0.34,
        montage_type="hadamard_mix",
    ),
]


def build_scored_suite():
    """Return list of (rec_id, regime_cfg, record, truth) for 12 regimes x 2 recordings."""
    suite = []
    for r_idx, cfg in enumerate(SCORED_REGIMES):
        for rep in range(2):
            seed = 410000 + r_idx * 97 + rep * 13
            rec, truth = generate_recording(cfg, seed)
            assert np.any(truth["states"] == 0) and np.any(truth["states"] != 0)
            rec_id = f"{r_idx:02d}_{cfg['name']}_rep{rep}"
            suite.append((rec_id, cfg, rec, truth))
    return suite


def build_boundary_probes():
    probes = []
    for idx, cfg in enumerate(BOUNDARY_PROBES):
        rec, truth = generate_recording(cfg, seed=520000 + idx * 31)
        probes.append((cfg["name"], cfg, rec, truth))
    return probes
