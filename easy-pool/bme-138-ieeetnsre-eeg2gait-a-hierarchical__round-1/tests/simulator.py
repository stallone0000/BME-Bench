import numpy as np


REGIME_SPECS = [
    ("R01_nominal_sway",           dict(slips=0, pops=0, hi_imp=0, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R02_abrupt_cap_slips",       dict(slips=4, pops=0, hi_imp=0, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R03_polarization_pops",      dict(slips=0, pops=10, hi_imp=0, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R04_high_impedance",         dict(slips=0, pops=0, hi_imp=3, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R05_scalp_sector_dropouts",  dict(slips=0, pops=0, hi_imp=0, sectors=4, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R06_bank_dropouts",          dict(slips=0, pops=0, hi_imp=0, sectors=0, banks=4, transitions=0, heavy_nuis=False, hetero=False)),
    ("R07_rapid_gait_transitions", dict(slips=0, pops=0, hi_imp=0, sectors=0, banks=0, transitions=5, heavy_nuis=False, hetero=False)),
    ("R08_slip_plus_polarization", dict(slips=4, pops=9, hi_imp=0, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R09_impedance_plus_sector",  dict(slips=0, pops=0, hi_imp=3, sectors=3, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R10_bank_plus_stumble",      dict(slips=0, pops=0, hi_imp=0, sectors=0, banks=3, transitions=3, heavy_nuis=False, hetero=False)),
    ("R11_heavy_nuis_and_hetero",  dict(slips=3, pops=8, hi_imp=0, sectors=0, banks=0, transitions=2, heavy_nuis=True,  hetero=True)),
    ("R12_full_compound_stress",   dict(slips=2, pops=6, hi_imp=2, sectors=2, banks=2, transitions=2, heavy_nuis=True,  hetero=True)),
]


def _smooth_bandlimited(rng, n, dt=0.01, f_max=0.65, n_modes=7):
    t = np.arange(n, dtype=np.float64) * dt
    out = np.zeros(n, dtype=np.float64)
    freqs = rng.uniform(0.08, f_max, size=n_modes)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    amps = rng.normal(0.0, 1.0, size=n_modes) / np.sqrt(n_modes)
    for a, f, p in zip(amps, freqs, phases):
        out += a * np.cos(2.0 * np.pi * f * t + p)
    return out


def _sigmoid_step(t, t0, dur):
    u = np.clip((t - t0) / max(dur, 1e-4), -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-6.0 * u))


def make_cap_xyz(rng):
    rings = [
        (0.0, 1, 0.0),
        (0.25, 6, 0.0),
        (0.52, 12, np.pi / 12.0),
        (0.80, 18, 0.0),
        (1.10, 22, np.pi / 22.0),
    ]
    pts = []
    for theta, count, offset in rings:
        if count == 1:
            pts.append([0.0, 0.0, 1.0])
        else:
            for k in range(count):
                az = offset + 2.0 * np.pi * k / count
                pts.append([np.sin(theta) * np.cos(az), np.sin(theta) * np.sin(az), np.cos(theta)])
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.array([84.0, 92.0, 85.0]) * rng.uniform(0.96, 1.04, size=3)
    xyz = pts * radii[None, :]
    xyz += rng.normal(0.0, 0.85, size=xyz.shape)
    return xyz


def make_atlas(rng):
    # Realistic human walking hip/knee/ankle harmonic atlas (degrees).
    # Guaranteed safely inside ROM, |v|<=720 deg/s, and |acc|<=12500 deg/s^2 across [0.5, 1.7] Hz and r in [0.5, 1.35].
    base = np.array([
        [ 13.5,   33.0,   -2.5],  # row 0: neutral mean
        [ 17.5,  -10.0,   -2.0],  # cos 1
        [ -5.0,  -15.5,    6.0],  # sin 1
        [  2.0,    7.5,   -3.6],  # cos 2
        [  1.5,    4.8,   -3.2],  # sin 2
        [ -0.55,  -1.6,    1.0],  # cos 3
        [  0.45,   1.1,    0.8],  # sin 3
        [  0.14,   0.32,  -0.22], # cos 4
        [ -0.12,  -0.26,   0.19], # sin 4
    ], dtype=np.float64)
    atlas = np.zeros((2, 9, 3), dtype=np.float64)
    for s in range(2):
        sc = rng.uniform(0.92, 1.06, size=(1, 3))
        atlas[s, 0, :] = base[0, :] + rng.uniform(-1.5, 1.5, size=3)
        atlas[s, 1:, :] = base[1:, :] * sc + rng.normal(0.0, 0.12, size=(8, 3))
    return atlas


def make_calibration(rng, lead_col_rms=0.86, k_range=(0.095, 0.132), sigma_range=(0.44, 0.88)):
    xyz = make_cap_xyz(rng)

    # Nuisance maps (59 x 8): col 0 common-mode offset, 1-2 frontal EOG, 3-4 occipital/parietal, 5-7 perimeter motion/EMG
    nuis = np.zeros((59, 8), dtype=np.float64)
    nuis[:, 0] = 1.0
    nuis[:, 1] = np.exp(-((xyz[:, 0] - 28.0) ** 2 + (xyz[:, 1] - 84.0) ** 2) / (2.0 * 24.0 ** 2))
    nuis[:, 2] = np.exp(-((xyz[:, 0] + 28.0) ** 2 + (xyz[:, 1] - 84.0) ** 2) / (2.0 * 24.0 ** 2))
    nuis[:, 3] = np.exp(-((xyz[:, 0] - 30.0) ** 2 + (xyz[:, 1] + 80.0) ** 2) / (2.0 * 26.0 ** 2))
    nuis[:, 4] = np.exp(-((xyz[:, 0] + 30.0) ** 2 + (xyz[:, 1] + 80.0) ** 2) / (2.0 * 26.0 ** 2))
    r_xy = np.hypot(xyz[:, 0], xyz[:, 1])
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    perim = np.exp(-((r_xy - 82.0) ** 2) / (2.0 * 11.0 ** 2))
    nuis[:, 5] = perim * np.cos(az + rng.uniform(-0.15, 0.15))
    nuis[:, 6] = perim * np.sin(az + rng.uniform(-0.15, 0.15))
    nuis[:, 7] = perim * np.cos(2.0 * az + rng.uniform(-0.15, 0.15))
    for j in range(1, 8):
        nuis[:, j] /= np.sqrt(np.mean(nuis[:, j] ** 2))

    # 20 smooth oscillatory scalp basis modes with exact analytical spatial derivatives d/dx, d/dy
    n_basis = 20
    B = np.zeros((59, n_basis), dtype=np.float64)
    dBx = np.zeros_like(B)
    dBy = np.zeros_like(B)
    x, y = xyz[:, 0], xyz[:, 1]
    for k in range(n_basis):
        kmag = rng.uniform(k_range[0], k_range[1])
        ang = (np.pi * k / n_basis) + rng.uniform(-0.12, 0.12)
        kx, ky = kmag * np.cos(ang), kmag * np.sin(ang)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        cx, cy = rng.uniform(-22.0, 22.0), rng.uniform(-22.0, 22.0)
        w = rng.uniform(55.0, 75.0)
        w2 = w * w
        env = np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / w2)
        arg = kx * x + ky * y + ph
        c_val, s_val = np.cos(arg), np.sin(arg)
        B[:, k] = env * c_val
        dBx[:, k] = env * (-(x - cx) / w2 * c_val - kx * s_val)
        dBy[:, k] = env * (-(y - cy) / w2 * c_val - ky * s_val)

    B -= B.mean(axis=0, keepdims=True)
    dBx -= dBx.mean(axis=0, keepdims=True)
    dBy -= dBy.mean(axis=0, keepdims=True)

    Qn, _ = np.linalg.qr(nuis)
    B_perp = B - Qn @ (Qn.T @ B)
    _, _, Vt = np.linalg.svd(B_perp, full_matrices=False)
    V12 = Vt[:12].T
    L0 = B @ V12
    _, sL, VtL = np.linalg.svd(L0, full_matrices=False)
    s_target = np.linspace(1.20, 0.82, 12) * lead_col_rms * np.sqrt(59.0)
    O = np.zeros((12, 12), dtype=np.float64)
    for blk in (slice(0, 6), slice(6, 12)):
        Ob, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        O[blk, blk] = Ob
    M = V12 @ (VtL.T / sL[None, :]) @ np.diag(s_target) @ O

    lead = B @ M
    gradient = np.stack([dBx @ M, dBy @ M], axis=0)
    lead -= lead.mean(axis=0, keepdims=True)
    gradient -= gradient.mean(axis=1, keepdims=True)

    r_norm = (r_xy - r_xy.min()) / (r_xy.max() - r_xy.min() + 1e-12)
    sigma = sigma_range[0] + (sigma_range[1] - sigma_range[0]) * (0.65 * r_norm + 0.35 * rng.uniform(0.0, 1.0, size=59))
    atlas = make_atlas(rng)
    return xyz, lead, gradient, nuis, sigma, atlas


def eval_z_from_state(phi_L, r_L, phi_R, r_R):
    z = np.empty((len(phi_L), 12), dtype=np.float64)
    for k in range(1, 4):
        z[:, 2 * (k - 1)] = r_L * np.cos(k * phi_L)
        z[:, 2 * (k - 1) + 1] = r_L * np.sin(k * phi_L)
        z[:, 6 + 2 * (k - 1)] = r_R * np.cos(k * phi_R)
        z[:, 6 + 2 * (k - 1) + 1] = r_R * np.sin(k * phi_R)
    return z


def eval_angles_from_state(phi_L, r_L, phi_R, r_R, atlas):
    n = len(phi_L)
    Y = np.empty((n, 6), dtype=np.float64)
    for s_idx, (phi, r) in enumerate(((phi_L, r_L), (phi_R, r_R))):
        H = np.column_stack([
            np.cos(phi), np.sin(phi),
            np.cos(2.0 * phi), np.sin(2.0 * phi),
            np.cos(3.0 * phi), np.sin(3.0 * phi),
            np.cos(4.0 * phi), np.sin(4.0 * phi),
        ])
        Y[:, 3 * s_idx : 3 * s_idx + 3] = atlas[s_idx, 0:1, :] + r[:, None] * (H @ atlas[s_idx, 1:, :])
    return Y


def _simulate_signals(rng, spec, xyz, lead, gradient, nuis, sigma, atlas, n=1100):
    dt = 0.01
    t = np.arange(n, dtype=np.float64) * dt

    # 1. Stride cadence, inter-leg opposition offset, and excursions
    base_f = rng.uniform(0.85, 1.25) if spec["transitions"] == 0 else rng.uniform(0.95, 1.32)
    freq = base_f + 0.15 * _smooth_bandlimited(rng, n, dt, f_max=0.45)
    delta_phi = 0.13 * _smooth_bandlimited(rng, n, dt, f_max=0.40)
    r_L = rng.uniform(0.85, 1.05) + 0.13 * _smooth_bandlimited(rng, n, dt, f_max=0.45)
    r_R = rng.uniform(0.85, 1.05) + 0.13 * _smooth_bandlimited(rng, n, dt, f_max=0.45)

    if spec["transitions"] > 0 and n >= 200:
        t_events = np.sort(rng.uniform(1.0, (n - 110) * dt, size=spec["transitions"]))
        for idx_e in range(1, len(t_events)):
            if t_events[idx_e] - t_events[idx_e - 1] < 1.3:
                t_events[idx_e] = min((n - 75) * dt, t_events[idx_e - 1] + 1.3)
        for ev_k, t0 in enumerate(t_events):
            dur = rng.uniform(0.16, 0.28)
            if ev_k % 2 == 0:
                df = rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.34)
                freq += df * _sigmoid_step(t, t0, dur)
                dr = rng.uniform(-0.16, 0.16)
                r_L += dr * _sigmoid_step(t, t0, dur)
                r_R += dr * _sigmoid_step(t, t0, dur)
            else:
                pulse = np.exp(-0.5 * ((t - t0) / rng.uniform(0.15, 0.24)) ** 2)
                side_st = int(rng.choice([0, 1]))
                delta_phi += rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.30) * pulse
                if side_st == 0:
                    r_L -= rng.uniform(0.20, 0.30) * pulse
                else:
                    r_R -= rng.uniform(0.20, 0.30) * pulse

    freq = np.clip(freq, 0.52, 1.65)
    delta_phi = np.clip(delta_phi, -0.46, 0.46)
    r_L = np.clip(r_L, 0.52, 1.32)
    r_R = np.clip(r_R, 0.52, 1.32)

    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    if n > 1:
        phi_L = phi0 + np.concatenate([[0.0], np.cumsum(2.0 * np.pi * 0.5 * (freq[:-1] + freq[1:]) * dt)])
    else:
        phi_L = np.array([phi0], dtype=np.float64)
    phi_R = phi_L + np.pi + delta_phi

    Z_true = eval_z_from_state(phi_L, r_L, phi_R, r_R)
    X_true = Z_true @ lead.T
    Y_true = eval_angles_from_state(phi_L, r_L, phi_R, r_R, atlas)

    # 2. Cap displacement D_true (N x 2, mm): smooth < 1 Hz sway + abrupt mechanical slips (i >= 25)
    d = np.zeros((n, 2), dtype=np.float64)
    d[:, 0] = rng.uniform(-0.8, 0.8) + 0.90 * _smooth_bandlimited(rng, n, dt, f_max=0.60)
    d[:, 1] = rng.uniform(-0.8, 0.8) + 0.90 * _smooth_bandlimited(rng, n, dt, f_max=0.60)
    slip_times = []
    if spec["slips"] > 0 and n >= 220:
        t_slips = np.sort(rng.uniform(0.85, (n - 100) * dt, size=spec["slips"]))
        for idx_s in range(1, len(t_slips)):
            if t_slips[idx_s] - t_slips[idx_s - 1] < 1.6:
                t_slips[idx_s] = min((n - 70) * dt, t_slips[idx_s - 1] + 1.6)
        for ts in t_slips:
            slip_times.append(float(ts))
            dur = rng.uniform(0.012, 0.030)
            mag = rng.uniform(1.5, 3.1)
            ang = rng.uniform(0.0, 2.0 * np.pi)
            step = np.array([mag * np.cos(ang), mag * np.sin(ang)])
            i0 = int(round(ts / dt))
            cur = d[min(i0, n - 1)]
            for ax in range(2):
                if abs(cur[ax] + step[ax]) > 4.2:
                    step[ax] = -step[ax]
            d += _sigmoid_step(t, ts, dur)[:, None] * step[None, :]
    D_true = np.clip(d, -4.45, 4.45)

    # 3. Nuisance amplitudes b (N x 8, uV)
    nuis_mult = 1.7 if spec["heavy_nuis"] else 1.0
    b = np.zeros((n, 8), dtype=np.float64)
    b[:, 0] = nuis_mult * (rng.uniform(-15.0, 15.0) + 24.0 * _smooth_bandlimited(rng, n, dt, f_max=0.25))
    for j in (1, 2):
        b[:, j] = nuis_mult * 7.5 * _smooth_bandlimited(rng, n, dt, f_max=0.35)
    if n >= 60:
        n_blinks = int(rng.integers(8, 15) if spec["heavy_nuis"] else rng.integers(4, 9))
        for _ in range(n_blinks):
            tb = rng.uniform(0.20, (n - 30) * dt)
            wb = rng.uniform(0.07, 0.14)
            ab = nuis_mult * rng.uniform(26.0, 70.0)
            blink = ab * np.exp(-0.5 * ((t - tb) / wb) ** 2)
            b[:, 1] += blink * rng.uniform(0.85, 1.15)
            b[:, 2] += blink * rng.uniform(0.85, 1.15)
    for j in (3, 4):
        f_mu = rng.uniform(9.0, 13.0)
        f_be = rng.uniform(16.0, 23.0)
        env1 = 0.6 + 0.4 * _smooth_bandlimited(rng, n, dt, f_max=0.5)
        env2 = 0.6 + 0.4 * _smooth_bandlimited(rng, n, dt, f_max=0.5)
        b[:, j] = nuis_mult * (
            7.0 * env1 * np.cos(2.0 * np.pi * f_mu * t + rng.uniform(0, 2.0 * np.pi))
            + 4.0 * env2 * np.cos(2.0 * np.pi * f_be * t + rng.uniform(0, 2.0 * np.pi))
        )
    b[:, 5] = nuis_mult * (13.0 * np.cos(phi_L + rng.uniform(0, 2.0 * np.pi)) + 6.5 * np.cos(2.0 * phi_L + rng.uniform(0, 2.0 * np.pi)))
    b[:, 6] = nuis_mult * (13.0 * np.cos(phi_R + rng.uniform(0, 2.0 * np.pi)) + 6.5 * np.cos(2.0 * phi_R + rng.uniform(0, 2.0 * np.pi)))
    b[:, 7] = nuis_mult * (9.5 * np.cos(phi_L + phi_R + rng.uniform(0, 2.0 * np.pi)) + 5.5 * _smooth_bandlimited(rng, n, dt, f_max=0.8))

    # 4. Exact displaced bioelectric potential s_bio
    s_bio = (
        X_true
        + D_true[:, 0:1] * (Z_true @ gradient[0].T)
        + D_true[:, 1:2] * (Z_true @ gradient[1].T)
        + b @ nuis.T
    )

    # 5. Electrode-skin contact model: g, p, m
    g = np.ones((n, 59), dtype=np.float64)
    p = np.zeros((n, 59), dtype=np.float64)
    m = np.ones((n, 59), dtype=np.float64)

    if spec["hetero"]:
        for c in range(59):
            mod = 1.0 + 0.30 * np.clip(_smooth_bandlimited(rng, n, dt, f_max=0.4, n_modes=4), -0.8, 1.4)
            m[:, c] *= mod

    if spec["pops"] > 0 and n >= 120:
        for k_pop in range(spec["pops"]):
            if slip_times and k_pop < len(slip_times):
                t0 = float(np.clip(slip_times[k_pop] + rng.uniform(-0.06, 0.10), 0.35, (n - 50) * dt))
            else:
                t0 = float(rng.uniform(0.35, (n - 50) * dt))
            ch = int(rng.integers(0, 59))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 38.0))
            tau = float(rng.uniform(0.22, 0.95))
            i0 = int(round(t0 / dt))
            p[i0:, ch] += amp * np.exp(-(t[i0:] - t[i0]) / tau)

    if spec["hi_imp"] > 0 and n >= 300:
        for _ in range(spec["hi_imp"]):
            dur_s = int(rng.integers(200, min(460, n - 80)))
            i0 = int(rng.integers(35, max(40, n - dur_s - 25)))
            n_ch = int(rng.integers(5, 9))
            chs = rng.choice(59, size=n_ch, replace=False)
            for ch in chs:
                g[i0 : i0 + dur_s, ch] = rng.uniform(0.12, 0.38)
                m[i0 : i0 + dur_s, ch] *= rng.uniform(1.85, 3.35)

    eps = rng.standard_normal(size=(n, 59))
    eeg = g * s_bio + p + m * sigma[None, :] * eps

    # 6. Dropouts: micro glitches, scalp sectors, acquisition banks (banks strictly i >= 25)
    if n >= 60:
        n_micro = int(rng.integers(3, 7))
        for _ in range(n_micro):
            i0 = int(rng.integers(30, n - 12))
            dur = int(rng.integers(2, 7))
            ch = int(rng.integers(0, 59))
            eeg[i0 : i0 + dur, ch] = np.nan

    if spec["sectors"] > 0 and n >= 200:
        dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        for _ in range(spec["sectors"]):
            dur = int(rng.integers(25, 76))
            hi_start = max(40, n - dur - 20)
            i0 = int(rng.integers(35, hi_start))
            k_nb = int(rng.integers(6, 18))
            seed_ch = int(rng.integers(0, 59))
            sector_chs = np.argsort(dist[seed_ch])[:k_nb]
            eeg[i0 : i0 + dur, sector_chs] = np.nan

    if spec["banks"] > 0 and n >= 200:
        # Place bank dropouts strictly at i >= 60 and avoid overlapping within 0.40 s of an abrupt slip
        chosen = []
        for _ in range(spec["banks"] * 25):
            if len(chosen) >= spec["banks"]:
                break
            cand = int(rng.integers(60, n - 45))
            if any(abs(cand - c0) < 160 for c0 in chosen):
                continue
            if any(abs(cand * dt - ts) < 0.45 for ts in slip_times):
                continue
            chosen.append(cand)
        for i0 in sorted(chosen):
            dur = int(rng.integers(10, 27))
            keep_chs = rng.choice(59, size=11, replace=False)
            mask = np.ones(59, dtype=bool)
            mask[keep_chs] = False
            eeg[i0 : i0 + dur, mask] = np.nan

    return eeg, D_true, X_true, Y_true, Z_true


def generate_bout(regime_idx, bout_idx, seed, n=1100):
    rng = np.random.default_rng(seed)
    name, spec = REGIME_SPECS[regime_idx]
    xyz, lead, gradient, nuis, sigma, atlas = make_calibration(rng)
    eeg, D_true, X_true, Y_true, Z_true = _simulate_signals(
        rng, spec, xyz, lead, gradient, nuis, sigma, atlas, n=n
    )
    return dict(
        regime=name,
        regime_idx=regime_idx,
        bout_idx=bout_idx,
        seed=seed,
        eeg=eeg,
        xyz=xyz,
        lead=lead,
        gradient=gradient,
        nuisance=nuis,
        sigma=sigma,
        atlas=atlas,
        D_true=D_true,
        X_true=X_true,
        Y_true=Y_true,
        Z_true=Z_true,
    )


def make_causality_pair(regime_idx, seed_a, seed_b, cut, n=1100):
    """Return base bout and a same-length future-perturbed bout with bit-identical [:cut] EEG."""
    bout_a = generate_bout(regime_idx, 0, seed_a, n=n)
    rng_b = np.random.default_rng(seed_b)
    _, spec_b = REGIME_SPECS[11]  # Strong adversarial continuation (slips + pops + banks + transitions)
    eeg_b, _, _, _, _ = _simulate_signals(
        rng_b, spec_b,
        bout_a["xyz"], bout_a["lead"], bout_a["gradient"],
        bout_a["nuisance"], bout_a["sigma"], bout_a["atlas"], n=n
    )
    eeg_pert = bout_a["eeg"].copy()
    eeg_pert[cut:] = eeg_b[cut:]
    return bout_a, eeg_pert


def make_edge_case_bouts(base_seed=910000):
    """Short/boundary length bouts (N = 1, 5, 15, 64) including valid NaN channels."""
    out = []
    for k, n in enumerate((1, 5, 15, 64)):
        rng = np.random.default_rng(base_seed + k)
        xyz, lead, gradient, nuis, sigma, atlas = make_calibration(rng)
        _, spec = REGIME_SPECS[0]
        eeg, D_true, X_true, Y_true, Z_true = _simulate_signals(
            rng, spec, xyz, lead, gradient, nuis, sigma, atlas, n=n
        )
        # Inject valid missing channels (not during startup bank dropout, keep >= 50 channels on short bouts)
        if n >= 5:
            eeg[n // 2, [3, 17, 42]] = np.nan
        if n >= 64:
            # Bank dropout at i=40..50
            mask = np.ones(59, dtype=bool)
            mask[rng.choice(59, size=11, replace=False)] = False
            eeg[40:50, mask] = np.nan
        out.append(dict(
            label=f"edge_N{n}",
            eeg=eeg, xyz=xyz, lead=lead, gradient=gradient,
            nuisance=nuis, sigma=sigma, atlas=atlas,
            D_true=D_true, X_true=X_true, Y_true=Y_true, Z_true=Z_true,
        ))
    return out


def make_stage2_probe_bout(seed=920001, n=400):
    """Independent novel calibration + clean Z_true for direct Stage-2 nonlinear graph-inversion check."""
    return generate_bout(6, 0, seed, n=n)
