"""Independent hidden workload generator strictly following CONTRACT.md."""
import numpy as np

D_CONTRAST = np.array([0.0, 0.48, -0.22, -0.26, -0.31, -0.24, -0.29, -0.35], dtype=np.float64)

REGIMES = [
    "Slow reference motion",
    "Low gain",
    "Asymmetric bridges",
    "Blink and mains surge",
    "Intermittent link",
    "Broadband pickup",
]

CEILINGS = {
    "Pooled":                dict(F=0.0339, M=0.0775, C=0.1231, E=0.0292, S=0.0441, U=0.0775),
    "Slow reference motion": dict(F=0.0410, M=0.0836, C=0.1306, E=0.0321, S=0.0459, U=0.0840),
    "Low gain":              dict(F=0.0302, M=0.0703, C=0.1202, E=0.0279, S=0.0438, U=0.0749),
    "Asymmetric bridges":    dict(F=0.0317, M=0.0769, C=0.1200, E=0.0276, S=0.0435, U=0.0727),
    "Blink and mains surge": dict(F=0.0330, M=0.0736, C=0.1211, E=0.0284, S=0.0440, U=0.0742),
    "Intermittent link":     dict(F=0.0401, M=0.0983, C=0.1381, E=0.0329, S=0.0479, U=0.0891),
    "Broadband pickup":      dict(F=0.0297, M=0.0701, C=0.1195, E=0.0275, S=0.0432, U=0.0726),
}


def _make_ar2(freq_hz: float, radius: float, fs: float = 128.0) -> np.ndarray:
    w = 2.0 * np.pi * freq_hz / fs
    return np.array([2.0 * radius * np.cos(w), -(radius ** 2)], dtype=np.float64)


def _has_all_contact_sets(S_true: np.ndarray) -> bool:
    if not np.any(S_true == 0):
        return False
    if not np.any(S_true != 0):
        return False
    if not np.any((S_true[:-1] == 0) & (S_true[1:] != 0)):
        return False
    return True


def generate_recording(
    rng: np.random.Generator,
    regime: str,
    N: int = 1536,
    is_probe: bool = False,
    probe_drop: float | None = None,
):
    """Generate a single synthetic wearable auditory EEG recording obeying CONTRACT.md."""
    assert N % 128 == 0 and 128 <= N <= 4096
    fs = 128.0

    # Ten latent sources:
    # 0,1: paired lateral alpha rhythms (9.2-11.4 Hz)
    # 2,3: paired lateral beta rhythms (16.0-22.0 Hz)
    # 4,5: slower speech tracking delta/theta (2.0-7.0 Hz)
    # 6,7: faster low-gamma activity (33.0-43.0 Hz)
    # 8: ocular blink activity (1.1-2.1 Hz)
    # 9: mains / line interference (50 or 60 Hz)
    freqs = [
        rng.uniform(9.2, 11.4),
        rng.uniform(9.2, 11.4),
        rng.uniform(16.0, 22.0),
        rng.uniform(16.0, 22.0),
        rng.uniform(2.0, 3.3),
        rng.uniform(5.0, 7.0),
        rng.uniform(33.0, 38.0),
        rng.uniform(38.0, 43.0),
        rng.uniform(1.1, 2.1),
        float(rng.choice([50.0, 60.0])) + rng.uniform(-0.25, 0.25),
    ]
    radii = [
        rng.uniform(0.87, 0.92),
        rng.uniform(0.87, 0.92),
        rng.uniform(0.83, 0.88),
        rng.uniform(0.83, 0.88),
        rng.uniform(0.87, 0.92),
        rng.uniform(0.86, 0.91),
        rng.uniform(0.77, 0.84),
        rng.uniform(0.77, 0.84),
        rng.uniform(0.88, 0.93),
        rng.uniform(0.95, 0.98),
    ]
    ar = np.stack([_make_ar2(f, r, fs) for f, r in zip(freqs, radii)], axis=0)

    t_grid = np.arange(N, dtype=np.float64) / fs
    sd = np.zeros((N, 10), dtype=np.float64)
    for d in range(10):
        a1, a2 = ar[d]
        unit_var = (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2))
        base_std = rng.uniform(1.03, 1.27) if d < 8 else rng.uniform(0.95, 1.25)
        sd[:, d] = base_std / np.sqrt(unit_var)

    # Time-varying lateral attention modulation on paired rhythms (0,1) and (2,3)
    att_phase = rng.uniform(0.0, 2.0 * np.pi)
    att_freq = rng.uniform(0.12, 0.28)
    att = 0.22 * np.sin(2.0 * np.pi * att_freq * t_grid + att_phase)
    sd[:, 0] *= np.exp(att)
    sd[:, 1] *= np.exp(-att)
    sd[:, 2] *= np.exp(0.6 * att)
    sd[:, 3] *= np.exp(-0.6 * att)

    # Ocular blink bursts and mains surges
    blink_env = np.ones(N, dtype=np.float64)
    if is_probe:
        n_blinks = 1
        blink_amp = rng.uniform(1.0, 1.5)
    elif regime == "Blink and mains surge":
        n_blinks = int(rng.integers(5, 8))
        blink_amp = rng.uniform(2.0, 3.0)
    else:
        n_blinks = int(rng.integers(3, 6))
        blink_amp = rng.uniform(1.0, 1.6)
    for _ in range(n_blinks):
        c_t = rng.uniform(0.3, max(0.4, N / fs - 0.3))
        w_t = rng.uniform(0.10, 0.20)
        blink_env = np.maximum(
            blink_env, 1.0 + blink_amp * np.exp(-0.5 * ((t_grid - c_t) / w_t) ** 2)
        )
    sd[:, 8] *= blink_env

    mains_env = np.ones(N, dtype=np.float64)
    if regime == "Blink and mains surge" and not is_probe:
        n_surges = int(rng.integers(2, 4))
        for _ in range(n_surges):
            c_t = rng.uniform(1.0, N / fs - 1.0)
            w_t = rng.uniform(0.45, 0.90)
            mains_env = np.maximum(
                mains_env,
                1.0 + rng.uniform(1.8, 2.8) * np.exp(-0.5 * ((t_grid - c_t) / w_t) ** 2),
            )
    else:
        mains_env += 0.22 * (
            0.5 + 0.5 * np.sin(2.0 * np.pi * 0.25 * t_grid + rng.uniform(0.0, 2.0 * np.pi))
        )
    sd[:, 9] *= mains_env

    # Draw latent source X starting from zero history, guaranteeing cortical range within [-24, 24]
    for _attempt in range(20):
        X = np.zeros((N, 10), dtype=np.float64)
        eps = rng.standard_normal((N, 10))
        for t in range(N):
            v = sd[t] * eps[t]
            if t >= 1:
                v += ar[:, 0] * X[t - 1]
            if t >= 2:
                v += ar[:, 1] * X[t - 2]
            X[t] = v
        if np.max(np.abs(X[:, :8])) < 24.0:
            break

    # Dimensionless spectral montage (8, 8)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    montage = (q * rng.uniform(0.92, 1.08, size=(8, 1))).astype(np.float64)

    # Spatially structured 64-channel leadfield (4 banks x 16)
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False) + rng.uniform(-0.04, 0.04, 64)
    radii_pos = 0.6 + 0.35 * ((np.arange(64) % 4) / 3.0)
    ex = radii_pos * np.cos(angles)
    ey = radii_pos * np.sin(angles)
    L0 = np.zeros((64, 10), dtype=np.float64)
    for d in range(10):
        px, py = rng.uniform(-0.75, 0.75), rng.uniform(-0.75, 0.75)
        dist2 = (ex - px) ** 2 + (ey - py) ** 2 + 0.38
        spatial = (1.0 / dist2) * float(rng.choice([-1.0, 1.0]))
        spatial = (spatial - spatial.mean()) / (spatial.std() + 1e-8)
        L0[:, d] = 0.48 * spatial + 0.56 * rng.standard_normal(64)
    L0 *= 1.01 / np.sqrt(np.mean(L0 ** 2, axis=0, keepdims=True))
    if regime == "Blink and mains surge" and not is_probe:
        L0[:, 8] *= 1.21
        L0[:, 9] *= 1.21

    lead = np.zeros((8, 64, 10), dtype=np.float64)
    lead[0] = L0
    # State 1: attenuated contact
    att_fac = rng.uniform(0.19, 0.35, size=(64, 1))
    lead[1] = att_fac * L0 + 0.05 * rng.standard_normal((64, 10))
    # States 2..7: six distinct electrolyte bridge strengths and directions
    shifts = [1, -1, 2, -2, 4, -4]
    if regime == "Asymmetric bridges":
        weights = [0.69, 0.31, 0.59, 0.27, 0.51, 0.23]
    else:
        weights = [0.59, 0.59, 0.51, 0.51, 0.45, 0.45]
    for idx, (sh, wt) in enumerate(zip(shifts, weights), start=2):
        for b in range(4):
            sl = slice(16 * b, 16 * (b + 1))
            nbr_b = np.roll(L0[sl], sh, axis=0)
            lead[idx, sl] = (1.0 - wt) * L0[sl] + wt * nbr_b + 0.05 * rng.standard_normal((16, 10))

    sigma = np.array(
        [
            rng.uniform(0.54, 0.62),  # state 0 intact
            rng.uniform(1.08, 1.30),  # state 1 attenuated
            rng.uniform(0.65, 0.75),
            rng.uniform(0.65, 0.75),
            rng.uniform(0.67, 0.77),
            rng.uniform(0.67, 0.77),
            rng.uniform(0.71, 0.81),
            rng.uniform(0.71, 0.81),
        ],
        dtype=np.float64,
    )

    # Contact Markov chain parameters
    if regime == "Slow reference motion":
        h = rng.uniform(0.020, 0.028)
        pi0 = rng.uniform(0.50, 0.56)
    elif regime == "Asymmetric bridges":
        h = rng.uniform(0.020, 0.027)
        pi0 = rng.uniform(0.47, 0.53)
    elif regime == "Intermittent link":
        h = rng.uniform(0.020, 0.027)
        pi0 = rng.uniform(0.50, 0.56)
    else:
        h = rng.uniform(0.018, 0.025)
        pi0 = rng.uniform(0.51, 0.57)

    if regime == "Asymmetric bridges":
        pi_rest = np.array([0.16, 0.30, 0.06, 0.22, 0.06, 0.14, 0.06], dtype=np.float64)
    else:
        pi_rest = np.array([0.24, 0.14, 0.14, 0.12, 0.12, 0.12, 0.12], dtype=np.float64)
    pi_rest = pi_rest / pi_rest.sum() * (1.0 - pi0)
    pi = np.concatenate([[pi0], pi_rest])
    pi /= pi.sum()
    contact = np.concatenate([[h], pi]).astype(np.float64)

    # Draw contact state matrix S_true (N, 64), guaranteeing nonempty intact/faulty/onset sets
    for _attempt in range(50):
        S_true = np.zeros((N, 64), dtype=np.int64)
        S_true[0] = rng.choice(8, size=64, p=pi)
        for t in range(1, N):
            refresh = rng.random(64) < h
            S_true[t] = np.where(refresh, rng.choice(8, size=64, p=pi), S_true[t - 1])
        if _has_all_contact_sets(S_true):
            break

    # Packet timing offsets: bank 0 always 0; banks 1..3 uniform in {-2, -1, 0, 1, 2}
    n_packets = N // 32
    offsets = np.zeros((n_packets, 4), dtype=np.int64)
    offsets[:, 1:] = rng.integers(-2, 3, size=(n_packets, 3))

    # Front-end population parameters strictly within CONTRACT.md bounds
    if regime == "Slow reference motion":
        rho = rng.uniform(0.90, 0.95)
        p_burst = rng.uniform(0.50, 0.70)
        p_flip = rng.uniform(0.22, 0.42)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = rng.uniform(0.05, 0.09)
        p_frag = 0.60
    elif regime == "Low gain":
        rho = rng.uniform(0.42, 0.62)
        p_burst = rng.uniform(0.45, 0.65)
        p_flip = rng.uniform(0.30, 0.55)
        gain_probs = np.array([0.55, 0.30, 0.15], dtype=np.float64)
        p_drop = rng.uniform(0.04, 0.08)
        p_frag = 0.60
    elif regime == "Asymmetric bridges":
        rho = rng.uniform(0.42, 0.62)
        p_burst = rng.uniform(0.45, 0.65)
        p_flip = rng.uniform(0.30, 0.55)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = rng.uniform(0.04, 0.08)
        p_frag = 0.60
    elif regime == "Blink and mains surge":
        rho = rng.uniform(0.42, 0.62)
        p_burst = rng.uniform(0.45, 0.65)
        p_flip = rng.uniform(0.30, 0.55)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = rng.uniform(0.04, 0.08)
        p_frag = 0.60
    elif regime == "Intermittent link":
        rho = rng.uniform(0.48, 0.68)
        p_burst = rng.uniform(0.45, 0.65)
        p_flip = rng.uniform(0.35, 0.60)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = rng.uniform(0.11, 0.15)
        p_frag = 0.80
    elif regime == "Broadband pickup":
        rho = rng.uniform(0.12, 0.25)
        p_burst = rng.uniform(0.48, 0.68)
        p_flip = rng.uniform(0.35, 0.60)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = rng.uniform(0.03, 0.07)
        p_frag = 0.60
    else:
        rho = rng.uniform(0.35, 0.65)
        p_burst = rng.uniform(0.40, 0.65)
        p_flip = rng.uniform(0.25, 0.55)
        gain_probs = np.array([0.30, 0.40, 0.30], dtype=np.float64)
        p_drop = 0.08 if probe_drop is None else float(probe_drop)
        p_frag = 0.0

    if is_probe:
        p_drop = 0.0 if probe_drop is None else float(probe_drop)
        p_frag = 0.0

    gain_levels = np.array([0.62, 1.0, 1.46], dtype=np.float64)
    g = rng.choice(gain_levels, size=(n_packets, 4), p=gain_probs) * rng.uniform(
        0.98, 1.02, size=(n_packets, 4)
    )

    path = np.zeros((n_packets, 4), dtype=np.int64)
    path[0] = rng.integers(0, 2, size=4)
    for j in range(1, n_packets):
        flips = rng.random(4) < p_flip
        path[j] = np.where(flips, 1 - path[j - 1], path[j - 1])

    u = np.zeros((2, 64), dtype=np.float64)
    for r in range(2):
        dev = rng.uniform(-0.55, 0.55, size=64)
        for b in range(4):
            sl = slice(16 * b, 16 * (b + 1))
            u[r, sl] = 1.0 + dev[sl] - dev[sl].mean()
    beta = rng.uniform(0.6, 1.2, size=64)

    Z = np.zeros((N, 4), dtype=np.float64)
    Z[0] = rng.standard_normal(4)
    innov_scale = np.sqrt(1.0 - rho ** 2)
    for t in range(1, N):
        Z[t] = rho * Z[t - 1] + innov_scale * rng.standard_normal(4)
    n_blocks = N // 128
    scales = rng.uniform(3.0, 5.0, size=(n_blocks, 4)) * np.where(
        rng.random((n_blocks, 4)) < p_burst, 1.65, 1.0
    )
    R = Z * np.repeat(scales, 128, axis=0)

    # Synthesize observed voltages y[N, 64]
    y = np.full((N, 64), np.nan, dtype=np.float64)
    for j in range(n_packets):
        t0, t1 = 32 * j, 32 * (j + 1)
        ts = np.arange(t0, t1)
        ts_v = ts[(ts >= 2) & (ts < N - 2)]
        for b in range(4):
            c0, c1 = 16 * b, 16 * (b + 1)
            cs = np.arange(c0, c1)
            off = int(offsets[j, b])
            s_blk = S_true[ts_v[:, None], cs[None, :]]
            x_blk = X[ts_v + off]
            L_blk = lead[s_blk, cs[None, :], :]
            V = np.einsum("tcd,td->tc", L_blk, x_blk)
            e = rng.standard_normal((len(ts_v), 16)) * sigma[s_blk]
            pickup = (
                u[path[j, b], cs][None, :] + beta[cs][None, :] * D_CONTRAST[s_blk]
            ) * R[ts_v, b][:, None]
            y[ts_v[:, None], cs[None, :]] = g[j, b] * (V + e) + pickup

    # Independent sample losses
    if p_drop > 0.0:
        y[rng.random((N, 64)) < p_drop] = np.nan

    # Fragment erasures (scored recordings only)
    if p_frag > 0.0:
        for k in range(N // 16):
            for b in range(4):
                if rng.random() < p_frag:
                    f = int(rng.integers(0, 4))
                    c0 = 16 * b + 4 * f
                    y[16 * k : 16 * (k + 1), c0 : c0 + 4] = np.nan

    # Enforce guards
    y[:2, :] = np.nan
    y[-2:, :] = np.nan

    record = {
        "y": np.ascontiguousarray(y, dtype=np.float64),
        "lead": np.ascontiguousarray(lead, dtype=np.float64),
        "ar": np.ascontiguousarray(ar, dtype=np.float64),
        "sd": np.ascontiguousarray(sd, dtype=np.float64),
        "contact": np.ascontiguousarray(contact, dtype=np.float64),
        "sigma": np.ascontiguousarray(sigma, dtype=np.float64),
        "montage": np.ascontiguousarray(montage, dtype=np.float64),
    }
    truth = {
        "X": X,
        "S": S_true,
        "regime": regime,
    }
    return record, truth


def build_probe_suite(seed: int = 211001):
    """Build the 3 interface probes (128/0.0, 256/0.15, 256/0.08) + exact repeat of probe 3."""
    rng = np.random.default_rng(seed)
    p0, _ = generate_recording(rng, "Probe", N=128, is_probe=True, probe_drop=0.0)
    p1, _ = generate_recording(rng, "Probe", N=256, is_probe=True, probe_drop=0.15)
    p2, _ = generate_recording(rng, "Probe", N=256, is_probe=True, probe_drop=0.08)
    p3 = {k: v.copy() for k, v in p2.items()}
    return [
        ("probe_00_n128_d00.npz", 128, p0),
        ("probe_01_n256_d15.npz", 256, p1),
        ("probe_02_n256_d08.npz", 256, p2),
        ("probe_03_n256_d08_rep.npz", 256, p3),
    ]


def build_scored_suite(seed: int = 211777):
    """Build 60 scored recordings (10 per regime, N=1536) in opaque shuffled filename order."""
    rng = np.random.default_rng(seed)
    items = []
    for reg_idx, regime in enumerate(REGIMES):
        sub_rng = np.random.default_rng(seed + 1009 * (reg_idx + 1))
        for rec_i in range(10):
            rec, truth = generate_recording(sub_rng, regime, N=1536, is_probe=False)
            items.append((regime, rec_i, rec, truth))

    perm = rng.permutation(len(items))
    suite = []
    for out_idx, orig_idx in enumerate(perm):
        regime, rec_i, rec, truth = items[int(orig_idx)]
        fname = f"rec_{out_idx:02d}.npz"
        suite.append((fname, regime, rec_i, rec, truth))
    return suite
