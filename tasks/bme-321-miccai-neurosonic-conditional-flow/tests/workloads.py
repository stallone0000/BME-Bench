"""Independent hidden biomedical phantom generator strictly from CONTRACT.md."""
from __future__ import annotations

import numpy as np
from scipy import signal

N_REC = 12
N_FRAMES = 3072
N_CH = 28
N_BANDS = 4
N_NUIS = 3
H_LEN = 13

RECORD_FAMILIES = [
    "rapid_drift_spatial_coupling",
    "rapid_drift_spatial_coupling",
    "contact_faults_and_electrode_transients",
    "contact_faults_and_electrode_transients",
    "strong_physiological_interference",
    "strong_physiological_interference",
    "narrow_bandwidth_deconvolution",
    "narrow_bandwidth_deconvolution",
    "long_pauses_edges_and_articulation_shifts",
    "long_pauses_edges_and_articulation_shifts",
    "compound_multi_disturbance",
    "compound_multi_disturbance",
]


def forward_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Exact causal FIR convolution u[b, t] = sum_{k=0}^{12} h[b, k] x[b, t - k]."""
    n_b, n_t = x.shape
    u = np.zeros((n_b, n_t), dtype=np.float64)
    for b in range(n_b):
        u[b] = np.convolve(x[b], h[b], mode="full")[:n_t]
    return u


def forward_warp(u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Exact linear interpolation w[b, t] = u[b](t - d[t]) for 1<=t<=N-2; ends zero."""
    n_b, n_t = u.shape
    w = np.zeros((n_b, n_t), dtype=np.float64)
    if n_t <= 2:
        return w
    t_mid = np.arange(1, n_t - 1, dtype=np.float64)
    s = np.clip(t_mid - d[1:-1], 0.0, float(n_t - 1))
    i0 = np.floor(s).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_t - 1)
    alpha = s - i0
    for b in range(n_b):
        w[b, 1:-1] = (1.0 - alpha) * u[b, i0] + alpha * u[b, i1]
    return w


def _make_vowels(rng: np.random.Generator, mode: str = "standard") -> np.ndarray:
    if mode == "articulation_shift":
        base = np.array([
            [1.00, 0.30, 0.85, 0.95],
            [0.35, 1.00, 0.28, 0.88],
            [0.88, 0.85, 0.32, 0.22],
            [0.22, 0.42, 1.00, 0.92],
            [0.72, 0.55, 0.90, 0.35],
            [0.40, 0.82, 0.62, 1.00],
        ], dtype=np.float64)
    else:
        base = np.array([
            [1.00, 0.72, 0.42, 0.24],
            [0.62, 1.00, 0.70, 0.34],
            [0.34, 0.64, 1.00, 0.62],
            [0.24, 0.44, 0.84, 1.00],
            [0.92, 0.36, 0.86, 0.44],
            [0.48, 0.90, 0.38, 0.86],
        ], dtype=np.float64)
    v = base * rng.uniform(0.90, 1.10, size=base.shape)
    v /= np.max(v, axis=1, keepdims=True)
    return v


def _make_syllabic_x(
    rng: np.random.Generator,
    vowels: np.ndarray,
    n_t: int,
    pause_prob: float = 0.13,
    pause_range: tuple[float, float] = (12.0, 24.0),
    step_range: tuple[float, float] = (5.0, 9.5),
    amp_range: tuple[float, float] = (0.45, 0.95),
    sr_range: tuple[float, float] = (1.1, 2.0),
    sf_range: tuple[float, float] = (1.5, 2.9),
    edge_active: bool = False,
) -> np.ndarray:
    t = np.arange(n_t, dtype=np.float64)
    x = np.zeros((N_BANDS, n_t), dtype=np.float64)
    pos = rng.uniform(3.5, 6.5) if edge_active else rng.uniform(8.0, 16.0)
    end_lim = n_t - 3.5 if edge_active else n_t - 10.0
    while pos < end_lim:
        if (not edge_active or (pos > 22.0 and pos < n_t - 22.0)) and rng.random() < pause_prob:
            pos += rng.uniform(*pause_range)
            continue
        proto = vowels[int(rng.integers(0, len(vowels)))]
        amp = rng.uniform(*amp_range)
        band_var = rng.uniform(0.90, 1.10, size=N_BANDS)
        sr = rng.uniform(*sr_range)
        sf = max(sr + 0.35, rng.uniform(*sf_range))
        dt = t - pos
        env = np.where(dt < 0.0, np.exp(-0.5 * (dt / sr) ** 2), np.exp(-0.5 * (dt / sf) ** 2))
        x += (proto * amp * band_var)[:, None] * env[None, :]
        pos += rng.uniform(*step_range)
    return np.clip(x, 0.0, 1.3)


def _make_impulse_h(rng: np.random.Generator, mode: str = "normal") -> np.ndarray:
    k = np.arange(H_LEN, dtype=np.float64)
    h = np.zeros((N_BANDS, H_LEN), dtype=np.float64)
    for b in range(N_BANDS):
        if mode == "narrow":
            peak = rng.uniform(1.8, 3.0) + 0.22 * b
            width = rng.uniform(0.68, 0.92) + 0.09 * b
            under_lag = peak + rng.uniform(2.2, 3.3)
            under_w = width * rng.uniform(1.15, 1.40)
            under_amp = rng.uniform(0.35, 0.55)
        elif mode == "compound":
            peak = rng.uniform(1.6, 2.8) + 0.18 * b
            width = rng.uniform(0.62, 0.85) + 0.07 * b
            under_lag = peak + rng.uniform(2.1, 3.2)
            under_w = width * rng.uniform(1.10, 1.35)
            under_amp = rng.uniform(0.30, 0.50)
        else:
            peak = rng.uniform(1.3, 2.6) + 0.10 * b
            width = rng.uniform(0.52, 0.76) + 0.05 * b
            under_lag = peak + rng.uniform(1.9, 3.0)
            under_w = width * rng.uniform(1.08, 1.30)
            under_amp = rng.uniform(0.24, 0.44)
        pos_lobe = np.exp(-0.5 * ((k - peak) / width) ** 2)
        neg_lobe = under_amp * np.exp(-0.5 * ((k - under_lag) / under_w) ** 2)
        kern = pos_lobe - neg_lobe
        norm_target = rng.uniform(1.20, 1.55) * (0.88 if (mode == "narrow" and b >= 2) else 1.0)
        h[b] = kern / np.linalg.norm(kern) * norm_target
    return h


def _make_smooth_drift(
    rng: np.random.Generator, n_t: int, amp: float = 0.68, n_modes: int = 5, max_cycles: float = 3.0
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_t)
    d = np.zeros(n_t, dtype=np.float64)
    d += rng.uniform(-0.25, 0.25) * (2.0 * t - 1.0)
    freqs = np.linspace(0.6, max_cycles, n_modes)
    for idx, f in enumerate(freqs):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        w = rng.uniform(0.4, 1.0) / (1.0 + 0.55 * idx)
        d += w * np.sin(2.0 * np.pi * f * t + phase)
    d -= 0.3 * np.mean(d)
    mx = float(np.max(np.abs(d)))
    if mx > 1e-9:
        d = d * (amp / mx)
    return np.clip(d, -0.92, 0.92)


def _make_topographies(
    rng: np.random.Generator, h_ratio: float = 0.26, b_corr: float = 0.35
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, N_CH, endpoint=False)
    radii = np.concatenate([np.full(8, 0.35), np.full(10, 0.65), np.full(10, 0.95)])
    ex = radii * np.cos(angles + np.linspace(0.0, 0.6, N_CH))
    ey = radii * np.sin(angles + np.linspace(0.0, 0.6, N_CH))
    coords = np.stack([ex, ey], axis=1)
    dist2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    K = np.exp(-dist2 / (2.0 * 0.42 ** 2)) + 0.12 * np.eye(N_CH)
    L = np.linalg.cholesky(K)

    raw = L @ rng.standard_normal((N_CH, 11))
    q, _ = np.linalg.qr(raw)
    G_cols = q[:, :4] @ (np.eye(4) + 0.20 * rng.standard_normal((4, 4)))
    G_cols /= np.linalg.norm(G_cols, axis=0, keepdims=True)
    G = G_cols * rng.uniform(9.5, 13.5, size=(1, 4))

    H_orth = q[:, 4:8] @ (np.eye(4) + 0.15 * rng.standard_normal((4, 4)))
    H_orth /= np.linalg.norm(H_orth, axis=0, keepdims=True)
    H_in = G_cols @ rng.standard_normal((4, 4))
    H_in /= np.maximum(np.linalg.norm(H_in, axis=0, keepdims=True), 1e-6)
    H_raw = 0.65 * H_orth + 0.55 * H_in
    H_raw /= np.linalg.norm(H_raw, axis=0, keepdims=True)
    H = H_raw * (h_ratio * np.linalg.norm(G, axis=0, keepdims=True))

    B_orth = q[:, 8:11]
    B_mix = q[:, :4] @ rng.standard_normal((4, 3))
    B_mix /= np.maximum(np.linalg.norm(B_mix, axis=0, keepdims=True), 1e-6)
    B_raw = np.sqrt(1.0 - b_corr ** 2) * B_orth + b_corr * B_mix
    B_raw /= np.linalg.norm(B_raw, axis=0, keepdims=True)
    B = B_raw * rng.uniform(8.0, 14.0, size=(1, 3))
    return G, H, B


def _make_nuisance(
    rng: np.random.Generator,
    n_t: int,
    scale: float = 1.5,
    transient_amp: float = 8.0,
    transient_rate: float = 0.015,
) -> np.ndarray:
    t = np.arange(n_t, dtype=np.float64)
    nuis = np.zeros((N_NUIS, n_t), dtype=np.float64)
    for j in range(N_NUIS):
        rho = rng.uniform(0.85, 0.96)
        eps = rng.standard_normal(n_t)
        bg = signal.lfilter([np.sqrt(1.0 - rho ** 2)], [1.0, -rho], eps)
        f1 = rng.uniform(0.005, 0.04)
        bg += 0.7 * np.sin(2.0 * np.pi * f1 * t + rng.uniform(0.0, 2.0 * np.pi))
        nuis[j] = scale * bg
        n_trans = max(4, int(n_t * transient_rate))
        centers = rng.uniform(5.0, n_t - 5.0, size=n_trans)
        for c in centers:
            w = rng.uniform(1.0, 6.0)
            a = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.4, 1.0) * transient_amp
            nuis[j] += a * np.exp(-0.5 * ((t - c) / w) ** 2)
    return nuis


def _make_sensor_noise_and_faults(
    rng: np.random.Generator,
    n_t: int,
    sigma_range: tuple[float, float] = (0.09, 0.22),
    ar_rho: float = 0.35,
    drop_ch: int = 2,
    drop_bursts: int = 8,
    outlier_prob: float = 0.004,
    outlier_scale: tuple[float, float] = (8.0, 20.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sigma = rng.uniform(*sigma_range, size=N_CH)
    err = np.zeros((N_CH, n_t), dtype=np.float64)
    scale_ar = np.sqrt(1.0 - ar_rho ** 2)
    for c in range(N_CH):
        z = rng.standard_normal(n_t)
        err[c] = sigma[c] * signal.lfilter([scale_ar], [1.0, -ar_rho], z)

    valid = np.ones((N_CH, n_t), dtype=bool)
    if drop_ch > 0 and n_t >= 64:
        bad_chs = rng.choice(N_CH, size=drop_ch, replace=False)
        for c in bad_chs:
            n_blk = int(rng.integers(1, 4))
            for _ in range(n_blk):
                blk_len = int(rng.integers(max(4, n_t // 6), max(8, n_t // 2)))
                s = int(rng.integers(0, max(1, n_t - blk_len)))
                valid[c, s:s + blk_len] = False
    for _ in range(drop_bursts):
        c = int(rng.integers(0, N_CH))
        blk_len = int(rng.integers(4, min(90, max(8, n_t // 4))))
        s = int(rng.integers(0, max(1, n_t - blk_len)))
        valid[c, s:s + blk_len] = False

    n_events = int(N_CH * n_t * outlier_prob)
    if n_events > 0:
        ev_c = rng.integers(0, N_CH, size=n_events)
        ev_t = rng.integers(0, n_t, size=n_events)
        ev_amp = rng.choice([-1.0, 1.0], size=n_events) * rng.uniform(*outlier_scale, size=n_events)
        for c, t0, a in zip(ev_c, ev_t, ev_amp):
            dur = 1 if rng.random() < 0.7 else int(rng.integers(2, 5))
            t1 = min(n_t, int(t0) + dur)
            err[int(c), int(t0):t1] += a * sigma[int(c)]

    return sigma, valid, err


def generate_benchmark_record(rec_idx: int, master_seed: int = 20260321) -> tuple[dict, dict]:
    """Generate one deterministic benchmark recording (N=3072) for rec_idx in 0..11."""
    fam = RECORD_FAMILIES[rec_idx]
    rng = np.random.default_rng(master_seed + 1009 * rec_idx)

    v_mode = "standard"
    h_mode = "normal"
    pause_prob = 0.13
    pause_range = (12.0, 24.0)
    step_range = (5.0, 9.5)
    amp_range = (0.45, 0.95)
    edge_active = False
    d_amp = 0.68
    d_modes = 5
    d_cycles = 3.0
    h_ratio = 0.26
    b_corr = 0.35
    nuis_scale = 1.5
    nuis_trans = 8.0
    sigma_range = (0.09, 0.22)
    ar_rho = 0.35
    drop_ch = 2
    drop_bursts = 8
    outlier_prob = 0.004
    outlier_scale = (8.0, 20.0)

    if fam == "rapid_drift_spatial_coupling":
        d_amp = 0.88
        d_modes = 8
        d_cycles = 6.5
        h_ratio = 0.30
        sigma_range = (0.09, 0.20)
        outlier_prob = 0.004
    elif fam == "contact_faults_and_electrode_transients":
        drop_ch = 4
        drop_bursts = 22
        sigma_range = (0.08, 0.32)
        ar_rho = 0.42
        outlier_prob = 0.015
        outlier_scale = (12.0, 30.0)
        d_amp = 0.72
        h_ratio = 0.24
    elif fam == "strong_physiological_interference":
        nuis_scale = 5.0
        nuis_trans = 30.0
        b_corr = 0.58
        d_amp = 0.74
        h_ratio = 0.26
        outlier_prob = 0.005
    elif fam == "narrow_bandwidth_deconvolution":
        h_mode = "narrow"
        step_range = (4.8, 8.8)
        sigma_range = (0.09, 0.22)
        d_amp = 0.70
        h_ratio = 0.26
        outlier_prob = 0.005
    elif fam == "long_pauses_edges_and_articulation_shifts":
        v_mode = "articulation_shift"
        pause_prob = 0.17
        pause_range = (16.0, 30.0)
        edge_active = True
        d_amp = 0.76
        d_cycles = 2.4
        h_ratio = 0.22
        outlier_prob = 0.005
    elif fam == "compound_multi_disturbance":
        h_mode = "compound"
        d_amp = 0.85
        d_modes = 7
        d_cycles = 4.8
        h_ratio = 0.28
        b_corr = 0.50
        nuis_scale = 3.5
        nuis_trans = 22.0
        sigma_range = (0.09, 0.28)
        ar_rho = 0.40
        drop_ch = 4
        drop_bursts = 16
        outlier_prob = 0.012
        outlier_scale = (10.0, 26.0)
        edge_active = True

    vowels = _make_vowels(rng, mode=v_mode)
    x = _make_syllabic_x(
        rng,
        vowels,
        N_FRAMES,
        pause_prob=pause_prob,
        pause_range=pause_range,
        step_range=step_range,
        amp_range=amp_range,
        edge_active=edge_active,
    )
    h = _make_impulse_h(rng, mode=h_mode)
    u = forward_convolve(x, h)
    max_u = float(np.max(np.abs(u)))
    if max_u > 3.5:
        h = h * (3.3 / max_u)
        u = forward_convolve(x, h)

    d_true = _make_smooth_drift(rng, N_FRAMES, amp=d_amp, n_modes=d_modes, max_cycles=d_cycles)
    w_true = forward_warp(u, d_true)
    G, H, B = _make_topographies(rng, h_ratio=h_ratio, b_corr=b_corr)
    nuis = _make_nuisance(rng, N_FRAMES, scale=nuis_scale, transient_amp=nuis_trans)
    sigma, valid, err = _make_sensor_noise_and_faults(
        rng,
        N_FRAMES,
        sigma_range=sigma_range,
        ar_rho=ar_rho,
        drop_ch=drop_ch,
        drop_bursts=drop_bursts,
        outlier_prob=outlier_prob,
        outlier_scale=outlier_scale,
    )

    eeg = np.einsum("cb,bt->ct", G, w_true) + np.einsum("cb,bt->ct", H, w_true * d_true[None, :])
    eeg += B @ nuis + err
    eeg[~valid] = 0.0

    noise = rng.standard_normal((N_FRAMES // 8, 32))
    p = dict(
        eeg=eeg.astype(np.float64),
        valid=valid.astype(bool),
        G=G.astype(np.float64),
        H=H.astype(np.float64),
        B=B.astype(np.float64),
        sigma=sigma.astype(np.float64),
        h=h.astype(np.float64),
        vowels=vowels.astype(np.float64),
        noise=noise.astype(np.float64),
    )
    truth = dict(
        x=x.astype(np.float64),
        g=(x ** 1.6).astype(np.float64),
        d=d_true.astype(np.float64),
        w=w_true.astype(np.float64),
        family=fam,
    )
    return p, truth


def generate_edge_probes(seed: int = 91827364) -> dict[str, dict]:
    """Generate small boundary, missing-contact, silent-pause, and determinism probes."""
    probes: dict[str, dict] = {}

    # Probe 1: Minimal N=32 record (smoke-scale boundary)
    rng = np.random.default_rng(seed + 1)
    n1 = 32
    vowels = _make_vowels(rng)
    x = _make_syllabic_x(rng, vowels, n1, pause_prob=0.0, edge_active=True)
    h = _make_impulse_h(rng)
    u = forward_convolve(x, h)
    d = _make_smooth_drift(rng, n1, amp=0.90, n_modes=2, max_cycles=1.0)
    w = forward_warp(u, d)
    G, H, B = _make_topographies(rng, h_ratio=0.35, b_corr=0.3)
    nuis = _make_nuisance(rng, n1, scale=1.0, transient_amp=4.0)
    sigma, valid, err = _make_sensor_noise_and_faults(rng, n1, drop_ch=0, drop_bursts=2, outlier_prob=0.01)
    eeg = np.einsum("cb,bt->ct", G, w) + np.einsum("cb,bt->ct", H, w * d[None, :]) + B @ nuis + err
    eeg[~valid] = 0.0
    probes["edge_small_n32"] = dict(
        eeg=eeg, valid=valid, G=G, H=H, B=B, sigma=sigma, h=h, vowels=vowels,
        noise=rng.standard_normal((n1 // 8, 32)),
    )

    # Probe 2: N=128 with heavy dropouts, silent half, extreme drift near +-0.98
    rng = np.random.default_rng(seed + 2)
    n2 = 128
    vowels = _make_vowels(rng, mode="articulation_shift")
    x = _make_syllabic_x(rng, vowels, n2, pause_prob=0.1, edge_active=True)
    x[:, 48:96] = 0.0  # pure pause block
    h = _make_impulse_h(rng, mode="narrow")
    u = forward_convolve(x, h)
    d = np.linspace(-0.98, 0.98, n2)
    w = forward_warp(u, d)
    G, H, B = _make_topographies(rng, h_ratio=0.30, b_corr=0.5)
    nuis = _make_nuisance(rng, n2, scale=3.0, transient_amp=15.0)
    sigma, valid, err = _make_sensor_noise_and_faults(rng, n2, drop_ch=6, drop_bursts=8, outlier_prob=0.02)
    eeg = np.einsum("cb,bt->ct", G, w) + np.einsum("cb,bt->ct", H, w * d[None, :]) + B @ nuis + err
    eeg[~valid] = 0.0
    probes["edge_dropouts_silence_n128"] = dict(
        eeg=eeg, valid=valid, G=G, H=H, B=B, sigma=sigma, h=h, vowels=vowels,
        noise=rng.standard_normal((n2 // 8, 32)),
    )

    # Probes 3 & 4: Determinism & cross-record independence (N=64)
    for tag, s_off in [("det_a", 3), ("det_b", 4)]:
        rng = np.random.default_rng(seed + s_off)
        n3 = 64
        vowels = _make_vowels(rng)
        x = _make_syllabic_x(rng, vowels, n3, pause_prob=0.1, edge_active=True)
        h = _make_impulse_h(rng)
        u = forward_convolve(x, h)
        d = _make_smooth_drift(rng, n3, amp=0.6, n_modes=3, max_cycles=1.5)
        w = forward_warp(u, d)
        G, H, B = _make_topographies(rng, h_ratio=0.3, b_corr=0.4)
        nuis = _make_nuisance(rng, n3, scale=2.0, transient_amp=10.0)
        sigma, valid, err = _make_sensor_noise_and_faults(rng, n3, drop_ch=2, drop_bursts=4, outlier_prob=0.01)
        eeg = np.einsum("cb,bt->ct", G, w) + np.einsum("cb,bt->ct", H, w * d[None, :]) + B @ nuis + err
        eeg[~valid] = 0.0
        probes[tag] = dict(
            eeg=eeg, valid=valid, G=G, H=H, B=B, sigma=sigma, h=h, vowels=vowels,
            noise=rng.standard_normal((n3 // 8, 32)),
        )

    return probes
