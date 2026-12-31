"""Synthetic multi-bank EEG acquisition."""
from __future__ import annotations

import numpy as np

REGIMES = (
    "slow_reference_motion",
    "low_gain",
    "asymmetric_bridges",
    "blink_and_mains_surge",
    "intermittent_link",
    "broadband_pickup",
)

REGIME_LABELS = {
    "slow_reference_motion": "Slow reference motion",
    "low_gain": "Low gain",
    "asymmetric_bridges": "Asymmetric bridges",
    "blink_and_mains_surge": "Blink and mains surge",
    "intermittent_link": "Intermittent link",
    "broadband_pickup": "Broadband pickup",
}

CEILINGS = {
    "pooled": dict(F=0.0339, M=0.0775, C=0.1231, E=0.0292, S=0.0441, U=0.0775),
    "slow_reference_motion": dict(F=0.041, M=0.0836, C=0.1306, E=0.0321, S=0.0459, U=0.084),
    "low_gain": dict(F=0.0302, M=0.0703, C=0.1202, E=0.0279, S=0.0438, U=0.0749),
    "asymmetric_bridges": dict(F=0.0317, M=0.0769, C=0.12, E=0.0276, S=0.0435, U=0.0727),
    "blink_and_mains_surge": dict(F=0.033, M=0.0736, C=0.1211, E=0.0284, S=0.044, U=0.0742),
    "intermittent_link": dict(F=0.0401, M=0.0983, C=0.1381, E=0.0329, S=0.0479, U=0.0891),
    "broadband_pickup": dict(F=0.0297, M=0.0701, C=0.1195, E=0.0275, S=0.0432, U=0.0726),
}


def _ar2_coeffs(f_hz: float, r: float, fs: float = 128.0) -> np.ndarray:
    w = 2.0 * np.pi * f_hz / fs
    return np.array([2.0 * r * np.cos(w), -(r ** 2)], dtype=np.float64)


def _ar2_unit_var_sd(a1: float, a2: float) -> float:
    denom = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2)
    var_unit = (1.0 - a2) / denom
    return float(1.0 / np.sqrt(var_unit))


def _make_montage(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return (q * 0.56).astype(np.float64)


def _make_leadfield(rng: np.random.Generator) -> np.ndarray:
    # Four 4x4 electrode banks over left/right anterior/posterior auditory-temporal regions
    coords = np.zeros((64, 3), dtype=np.float64)
    bank_centers = np.array([
        [-0.72,  0.48, 0.50],
        [ 0.72,  0.48, 0.50],
        [-0.72, -0.48, 0.50],
        [ 0.72, -0.48, 0.50],
    ], dtype=np.float64)
    for b in range(4):
        for k in range(16):
            r, col = divmod(k, 4)
            pos = bank_centers[b] + np.array([(col - 1.5) * 0.28, (r - 1.5) * 0.28, 0.0])
            pos /= np.linalg.norm(pos)
            coords[b * 16 + k] = pos

    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    K = np.exp(-d2 / (2.0 * 0.35 ** 2)) + 0.22 * np.eye(64)
    Lk = np.linalg.cholesky(K)

    raw = Lk @ rng.normal(0.0, 1.0, size=(64, 10))
    bank_gain = np.array([
        [1.30, 0.55, 1.20, 0.65, 1.15, 0.65, 1.05, 0.75, 1.40, 0.90],
        [0.55, 1.30, 0.65, 1.20, 0.65, 1.15, 0.75, 1.05, 1.40, 0.90],
        [1.15, 0.65, 1.25, 0.70, 0.75, 1.05, 1.25, 0.65, 0.55, 1.00],
        [0.65, 1.15, 0.70, 1.25, 1.05, 0.75, 0.65, 1.25, 0.55, 1.00],
    ], dtype=np.float64)
    L0 = raw.copy()
    for b in range(4):
        L0[16 * b : 16 * (b + 1)] *= bank_gain[b][None, :]

    col_norms = np.linalg.norm(L0[:, :8], axis=0, keepdims=True)
    L0[:, :8] = L0[:, :8] / col_norms * np.sqrt(64.0 * 0.56)
    L0[:, 8] = L0[:, 8] / np.linalg.norm(L0[:, 8]) * np.sqrt(64.0 * 0.56)
    L0[:, 9] = L0[:, 9] / np.linalg.norm(L0[:, 9]) * np.sqrt(64.0 * 0.50)

    lead = np.zeros((8, 64, 10), dtype=np.float64)
    lead[0] = L0
    # State 1: attenuated high-impedance contact
    atten = rng.uniform(0.34, 0.46, size=(64, 1))
    lead[1] = L0 * atten

    # States 2..7: 6 bridging states of distinct directions and strengths
    offsets = [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, 1)]
    strengths = [0.33, 0.41, 0.50, 0.37, 0.45, 0.56]
    for s_idx, ((dr, dc), w) in enumerate(zip(offsets, strengths), start=2):
        for b in range(4):
            for k in range(16):
                r, col = divmod(k, 4)
                nr = (r + dr) % 4
                nc = (col + dc) % 4
                nb_c = b * 16 + nr * 4 + nc
                w_loc = float(np.clip(w + rng.uniform(-0.03, 0.03), 0.24, 0.66))
                lead[s_idx, b * 16 + k] = (1.0 - w_loc) * L0[b * 16 + k] + w_loc * L0[nb_c]
    return lead


def generate_recording(
    seed: int,
    regime: str,
    N: int = 1536,
    override_p_loss: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate one independent synthetic recording strictly matching CONTRACT.md."""
    assert N % 128 == 0 and 128 <= N <= 4096
    rng = np.random.default_rng(seed)

    # 8 cortical AR(2) sources covering all 5 spectral bands + ocular (8) + mains (9)
    freqs = [10.0, 10.6, 2.4, 5.6, 17.5, 23.5, 34.0, 40.0, 1.8, 50.0]
    radii = [0.87, 0.87, 0.86, 0.86, 0.85, 0.85, 0.82, 0.82, 0.90, 0.978]
    ar = np.zeros((10, 2), dtype=np.float64)
    base_sd = np.zeros(10, dtype=np.float64)
    for d in range(10):
        f_j = freqs[d] * rng.uniform(0.96, 1.04) if d < 9 else float(rng.choice([50.0, 60.0]))
        r_j = float(np.clip(radii[d] + rng.uniform(-0.01, 0.01), 0.78, 0.985))
        ar[d] = _ar2_coeffs(f_j, r_j)
        base_sd[d] = _ar2_unit_var_sd(ar[d, 0], ar[d, 1])

    sd = np.tile(base_sd, (N, 1))
    t_grid = np.arange(N, dtype=np.float64)
    # Time-varying lateral attention modulation on paired lateral rhythms
    att = 0.24 * np.sin(2.0 * np.pi * t_grid / rng.uniform(450.0, 950.0) + rng.uniform(0.0, 2.0 * np.pi))
    sd[:, 0] *= 0.94 * (1.0 + att)
    sd[:, 1] *= 0.94 * (1.0 - att)
    sd[:, 2:4] *= rng.uniform(0.90, 1.02, size=(1, 2))
    sd[:, 4] *= 0.92 * (1.0 + 0.6 * att)
    sd[:, 5] *= 0.92 * (1.0 - 0.6 * att)
    sd[:, 6:8] *= rng.uniform(0.88, 0.98, size=(1, 2))

    # Additive ocular blink bursts + mains line interference surges
    blink_env = np.full(N, 1.20, dtype=np.float64)
    n_blinks = int(rng.integers(5, 8)) if regime == "blink_and_mains_surge" else int(rng.integers(2, 4))
    n_blinks = max(1, int(round(n_blinks * (N / 1536.0))))
    for _ in range(n_blinks):
        lo = min(32, N // 4)
        hi = max(lo + 1, N - lo)
        c0 = int(rng.integers(lo, hi))
        w = rng.uniform(12.0, 24.0)
        amp = rng.uniform(2.2, 3.4) if regime == "blink_and_mains_surge" else rng.uniform(1.0, 1.8)
        blink_env += amp * np.exp(-0.5 * ((t_grid - c0) / w) ** 2)
    sd[:, 8] *= np.minimum(blink_env, 5.0)

    mains_env = np.full(N, 1.00, dtype=np.float64)
    if regime == "blink_and_mains_surge":
        seg_len = min(256, N)
        for seg in range(N // seg_len):
            if rng.random() < 0.65:
                mains_env[seg * seg_len : (seg + 1) * seg_len] *= rng.uniform(1.8, 2.8)
    sd[:, 9] *= mains_env

    # Simulate X (N, 10), zero before t=0
    X = np.zeros((N, 10), dtype=np.float64)
    eps = rng.normal(size=(N, 10))
    for t in range(N):
        x1 = X[t - 1] if t >= 1 else 0.0
        x2 = X[t - 2] if t >= 2 else 0.0
        X[t] = ar[:, 0] * x1 + ar[:, 1] * x2 + sd[t] * eps[t]

    montage = _make_montage(rng)
    lead = _make_leadfield(rng)

    # Contact Markov chain parameters
    if regime == "asymmetric_bridges":
        h = float(rng.uniform(0.038, 0.040))
        pi = np.array([0.45, 0.08, 0.20, 0.03, 0.13, 0.02, 0.07, 0.02], dtype=np.float64)
    elif regime == "intermittent_link":
        h = float(rng.uniform(0.034, 0.036))
        pi = np.array([0.46, 0.09, 0.08, 0.08, 0.08, 0.07, 0.07, 0.07], dtype=np.float64)
    else:
        h = float(rng.uniform(0.040, 0.042))
        pi = np.array([0.46, 0.09, 0.08, 0.08, 0.08, 0.07, 0.07, 0.07], dtype=np.float64)
    pi /= pi.sum()
    contact = np.concatenate([[h], pi]).astype(np.float64)

    sigma = np.array([0.39, 0.66, 0.42, 0.44, 0.46, 0.42, 0.45, 0.47], dtype=np.float64)

    # Simulate contact state S (N, 64) on observation clock
    S = np.zeros((N, 64), dtype=np.int64)
    S[0] = rng.choice(8, size=64, p=pi)
    for t in range(1, N):
        refresh = rng.random(64) < h
        S[t] = S[t - 1]
        if np.any(refresh):
            S[t, refresh] = rng.choice(8, size=int(refresh.sum()), p=pi)

    # Packet timing offsets: bank 0 always 0, banks 1..3 uniform in {-2,-1,0,1,2}
    n_pkt = N // 32
    delta = np.zeros((n_pkt, 4), dtype=np.int64)
    delta[:, 1:] = rng.integers(-2, 3, size=(n_pkt, 3))

    # Front-end gain g[j, b]: {0.62, 1.0, 1.46} * U[0.98, 1.02], probs in [0.15, 0.55]
    if regime == "low_gain":
        g_probs = np.array([0.55, 0.30, 0.15], dtype=np.float64)
    else:
        p_low = float(rng.uniform(0.20, 0.35))
        p_high = float(rng.uniform(max(0.20, 0.45 - p_low), 0.35))
        g_probs = np.array([p_low, 1.0 - p_low - p_high, p_high], dtype=np.float64)
    g_vals = np.array([0.62, 1.0, 1.46], dtype=np.float64)
    g = rng.choice(g_vals, size=(n_pkt, 4), p=g_probs) * rng.uniform(0.98, 1.02, size=(n_pkt, 4))

    # Independent reference routes, shared contact response to common mode.
    dev = rng.uniform(-0.55, 0.55, size=(2, 4, 16))
    u = (1.0 + dev - dev.mean(axis=2, keepdims=True)).reshape(2, 64)
    beta = rng.uniform(0.6, 1.2, size=64)
    contrast = np.array([0., .48, -.22, -.26, -.31, -.24, -.29, -.35])
    switch_prob = dict(slow_reference_motion=.18, low_gain=.35,
                       asymmetric_bridges=.48, blink_and_mains_surge=.30,
                       intermittent_link=.56, broadband_pickup=.70)[regime]
    route = np.empty((n_pkt, 4), dtype=int)
    route[0] = rng.integers(2, size=4)
    for j in range(1, n_pkt):
        route[j] = route[j-1] ^ (rng.random(4) < switch_prob)

    # Reference pickup R[t, b]: AR(1) rho in [0.1, 0.95], 128-row scale U[3,5] (*1.65 with prob in [0.35, 0.75])
    if regime == "slow_reference_motion":
        rho = float(rng.uniform(0.88, 0.95))
        p_surge = float(rng.uniform(0.60, 0.75))
    elif regime == "broadband_pickup":
        rho = float(rng.uniform(0.10, 0.22))
        p_surge = float(rng.uniform(0.55, 0.75))
    else:
        rho = float(rng.uniform(0.45, 0.75))
        p_surge = float(rng.uniform(0.35, 0.55))

    Z = np.zeros((N, 4), dtype=np.float64)
    Z[0] = rng.normal(size=4)
    s_rho = float(np.sqrt(1.0 - rho ** 2))
    z_innov = rng.normal(size=(N, 4))
    for t in range(1, N):
        Z[t] = rho * Z[t - 1] + s_rho * z_innov[t]

    R = np.zeros((N, 4), dtype=np.float64)
    for seg in range(N // 128):
        sc = rng.uniform(3.0, 5.0, size=4)
        boost = rng.random(4) < p_surge
        sc = np.where(boost, sc * 1.65, sc)
        R[seg * 128 : (seg + 1) * 128] = Z[seg * 128 : (seg + 1) * 128] * sc[None, :]

    # Loss probability in [0, 0.15]
    if override_p_loss is not None:
        p_loss = float(override_p_loss)
    elif regime == "intermittent_link":
        p_loss = float(rng.uniform(0.12, 0.15))
    else:
        p_loss = float(rng.uniform(0.01, 0.05))

    # Observations y (N, 64)
    y = np.full((N, 64), np.nan, dtype=np.float64)
    for t in range(2, N - 2):
        j = t // 32
        for b in range(4):
            src_t = t + int(delta[j, b])
            ch = slice(16 * b, 16 * (b + 1))
            s_ch = S[t, ch]
            L_ch = lead[s_ch, np.arange(16 * b, 16 * (b + 1)), :]
            V = L_ch @ X[src_t]
            e = rng.normal(size=16) * sigma[s_ch]
            y[t, ch] = g[j, b] * (V + e) + (u[route[j,b], ch] + beta[ch]*contrast[s_ch]) * R[t, b]

    if p_loss > 0.0:
        drop = rng.random((N - 4, 64)) < p_loss
        y[2 : N - 2][drop] = np.nan

    # A lost telemetry fragment erases a quartet of adjacent electrode streams.
    if override_p_loss is None:
        drop_rate = .80 if regime == 'intermittent_link' else .60
        groups = rng.integers(0, 4, size=(N//16, 4))
        groups[rng.random(groups.shape) >= drop_rate] = -1
        mask = groups[...,None] == np.arange(4)
        y[mask.repeat(16,axis=0).reshape(N,16).repeat(4,axis=1)] = np.nan

    # Contract self-checks on generated data
    assert np.all(np.isnan(y[:2])) and np.all(np.isnan(y[-2:]))
    assert np.any(S == 0) and np.any(S != 0)
    assert np.all(np.isfinite(X)) and float(np.max(np.abs(X[:, :8]))) < 30.0

    record = dict(
        y=y.astype(np.float64),
        lead=lead.astype(np.float64),
        ar=ar.astype(np.float64),
        sd=sd.astype(np.float64),
        contact=contact.astype(np.float64),
        sigma=sigma.astype(np.float64),
        montage=montage.astype(np.float64),
    )
    truth = dict(X=X, S=S, delta=delta, g=g, u=u, R=R, route=route, beta=beta)
    return record, truth


def build_probe_suite() -> list[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Three short probes (128, 256, 256 with p_loss 0 and 0.15) plus repeat of last."""
    p0_rec, p0_tr = generate_recording(910001, "slow_reference_motion", N=128, override_p_loss=0.0)
    p1_rec, p1_tr = generate_recording(910002, "intermittent_link", N=256, override_p_loss=0.15)
    p2_rec, p2_tr = generate_recording(910003, "asymmetric_bridges", N=256, override_p_loss=0.08)
    p3_rec = {k: v.copy() for k, v in p2_rec.items()}
    p3_tr = {k: v.copy() for k, v in p2_tr.items()}
    return [
        ("probe_0_n128_loss0", p0_rec, p0_tr),
        ("probe_1_n256_loss15", p1_rec, p1_tr),
        ("probe_2_n256_base", p2_rec, p2_tr),
        ("probe_3_n256_repeat", p3_rec, p3_tr),
    ]


def build_scored_suite() -> list[tuple[str, str, dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """60 scored recordings: 6 regimes x 10 independent recordings, N=1536."""
    items = []
    base_seed = 2538000
    for r_idx, reg in enumerate(REGIMES):
        for k in range(10):
            seed = base_seed + r_idx * 100 + k
            rec_id = f"r{r_idx}_{reg}_{k:02d}"
            rec, tr = generate_recording(seed, reg, N=1536)
            items.append((rec_id, reg, rec, tr))
    return items
