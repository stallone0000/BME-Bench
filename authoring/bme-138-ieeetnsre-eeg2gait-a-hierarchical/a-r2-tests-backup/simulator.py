import numpy as np

ROOT_SEED = 514150
R_CLIP = 65.0

REGIME_SPECS = [
    ("R01_nominal_sway",                dict(slips=0, bridges=0, pops=0, ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R02_coupled_3dof_slips",          dict(slips=4, bridges=0, pops=0, ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R03_sweat_bridging",              dict(slips=0, bridges=16, pops=0,  ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R04_biphasic_pops_and_ribbon",    dict(slips=0, bridges=0,  pops=18, ribbon=6, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R05_multilevel_impedance_drift",  dict(slips=0, bridges=0,  pops=0,  ribbon=0, hi_imp=4, imp_drift=True,  sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R06_rapid_gait_transitions",      dict(slips=0, bridges=0,  pops=0,  ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=5, heavy_nuis=False, hetero=False)),
    ("R07_sector_loss_plus_twist",      dict(slips=3, bridges=0,  pops=0,  ribbon=0, hi_imp=0, imp_drift=False, sectors=4, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R08_bank_dropouts",               dict(slips=0, bridges=0,  pops=0,  ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=4, transitions=0, heavy_nuis=False, hetero=False)),
    ("R09_slip_plus_bridging",          dict(slips=3, bridges=16, pops=0,  ribbon=0, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=0, heavy_nuis=False, hetero=False)),
    ("R10_biphasic_plus_clipping_nuis", dict(slips=2, bridges=0,  pops=14, ribbon=5, hi_imp=0, imp_drift=False, sectors=0, banks=0, transitions=2, heavy_nuis=True,  hetero=True)),
    ("R11_bank_plus_stumble_impedance", dict(slips=0, bridges=0,  pops=0,  ribbon=0, hi_imp=4, imp_drift=True,  sectors=0, banks=3, transitions=3, heavy_nuis=False, hetero=False)),
    ("R12_full_compound_stress",        dict(slips=2, bridges=7,  pops=7,  ribbon=2, hi_imp=2, imp_drift=True,  sectors=2, banks=2, transitions=2, heavy_nuis=True,  hetero=True)),
]


def _smooth_bandlimited(rng, n, dt=0.01, f_max=0.60, n_modes=7):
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


def make_calibration(rng):
    # Geodesic 59-channel scalp cap (~22 mm neighbor spacing, ~94 mm cranial radius)
    xy = np.array(
        [(x, y) for y in range(-3, 4) for x in range(-4, 5) if abs(x) + abs(y) < 7],
        dtype=np.float64,
    ) * 22.0 + rng.normal(0.0, 1.0, (59, 2))
    rho = np.linalg.norm(xy, axis=1) / 94.0
    xyz = np.c_[xy * np.sinc(rho[:, None] / np.pi), 94.0 * np.cos(rho)]

    # Sharp cortical dipole basis (ell = 17.5 mm) with exact analytical horizontal gradients
    centers = np.array(
        [(x, y) for y in (-40.0, 0.0, 40.0) for x in (-56.0, -18.0, 18.0, 56.0)],
        dtype=np.float64,
    )
    centers = centers + rng.normal(0.0, 2.5, centers.shape)
    delta = xyz[:, None, :2] - centers[None, :, :]
    ell = 17.5
    fields = np.exp(-np.sum(delta ** 2, axis=2) / (2.0 * ell ** 2))
    car = np.eye(59) - np.ones((59, 59)) / 59.0
    _, s, vh = np.linalg.svd(car @ fields, full_matrices=False)
    rot = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    mix = (vh.T / s) @ rot * np.tile([1.32, 1.32, 0.92, 0.92, 0.64, 0.64], 2) * np.sqrt(59.0)
    lead = car @ fields @ mix
    grad = np.stack([car @ (-fields * delta[:, :, k] / (ell ** 2)) @ mix for k in range(2)])

    # Nuisance spatial dictionary (common mode, tilts, frontal ocular, occipital/cortical, scalp EMG)
    xn, yn = xyz[:, 0] / 65.0, xyz[:, 1] / 65.0
    nuisance = np.stack([
        np.ones(59), xn, yn,
        np.exp(1.6 * yn - xn * xn),
        np.exp(-3.8 * ((xn - 0.3) ** 2 + yn * yn)),
        np.exp(-3.8 * ((xn + 0.3) ** 2 + yn * yn)),
        np.sin(2.8 * xn + 1.4 * yn),
        np.cos(2.4 * yn - 1.3 * xn),
    ], axis=1)
    for j in range(1, 8):
        nuisance[:, j] /= np.sqrt(np.mean(nuisance[:, j] ** 2))

    r_xy = np.hypot(xyz[:, 0], xyz[:, 1])
    r_n = (r_xy - r_xy.min()) / (r_xy.max() - r_xy.min() + 1e-12)
    sigma = 0.48 + 0.38 * (0.65 * r_n + 0.35 * rng.uniform(0.0, 1.0, size=59))

    # Realistic bilateral hip/knee/ankle harmonic atlas with strict non-hyperextension knee clearance
    base = np.array([
        [ 13.0,   34.5,   -2.5],
        [ 17.5,  -10.5,   -2.2],
        [ -5.0,  -15.5,    6.2],
        [  2.1,    7.4,   -3.6],
        [  1.5,    4.7,   -3.2],
        [ -0.55,  -1.55,   1.0],
        [  0.45,   1.05,   0.8],
        [  0.14,   0.30,  -0.22],
        [ -0.12,  -0.24,   0.18],
    ], dtype=np.float64)
    atlas = np.zeros((2, 9, 3), dtype=np.float64)
    for side in range(2):
        sc = rng.uniform(0.93, 1.04, size=(1, 3))
        atlas[side, 0, :] = base[0, :] + rng.uniform([-1.4, -1.0, -1.2], [1.4, 1.2, 1.2])
        atlas[side, 1:, :] = base[1:, :] * sc + rng.normal(0.0, 0.09, size=(8, 3))
    return xyz, lead, grad, nuisance, sigma, atlas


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
    base_f = rng.uniform(0.88, 1.24) if spec["transitions"] == 0 else rng.uniform(0.95, 1.30)
    freq = base_f + 0.14 * _smooth_bandlimited(rng, n, dt, f_max=0.45)
    delta_phi = 0.12 * _smooth_bandlimited(rng, n, dt, f_max=0.40)
    r_L = rng.uniform(0.86, 1.05) + 0.13 * _smooth_bandlimited(rng, n, dt, f_max=0.45)
    r_R = rng.uniform(0.86, 1.05) + 0.13 * _smooth_bandlimited(rng, n, dt, f_max=0.45)

    trans_times = []
    if spec["transitions"] > 0 and n >= 200:
        t_events = np.sort(rng.uniform(1.0, (n - 110) * dt, size=spec["transitions"]))
        for idx_e in range(1, len(t_events)):
            if t_events[idx_e] - t_events[idx_e - 1] < 1.3:
                t_events[idx_e] = min((n - 75) * dt, t_events[idx_e - 1] + 1.3)
        for ev_k, t0 in enumerate(t_events):
            trans_times.append(float(t0))
            dur = rng.uniform(0.16, 0.28)
            if ev_k % 2 == 0:
                df = rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.34)
                freq += df * _sigmoid_step(t, t0, dur)
                dr = rng.uniform(-0.14, 0.14)
                r_L += dr * _sigmoid_step(t, t0, dur)
                r_R += dr * _sigmoid_step(t, t0, dur)
            else:
                pulse = np.exp(-0.5 * ((t - t0) / rng.uniform(0.15, 0.24)) ** 2)
                delta_phi += rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.30) * pulse
                if int(rng.integers(0, 2)) == 0:
                    r_L -= rng.uniform(0.20, 0.28) * pulse
                else:
                    r_R -= rng.uniform(0.20, 0.28) * pulse

    freq = np.clip(freq, 0.54, 1.60)
    delta_phi = np.clip(delta_phi, -0.45, 0.45)
    r_L = np.clip(r_L, 0.52, 1.26)
    r_R = np.clip(r_R, 0.52, 1.26)

    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    if n > 1:
        phi_L = phi0 + np.concatenate([[0.0], np.cumsum(2.0 * np.pi * 0.5 * (freq[:-1] + freq[1:]) * dt)])
    else:
        phi_L = np.array([phi0], dtype=np.float64)
    phi_R = phi_L + np.pi + delta_phi

    Z_true = eval_z_from_state(phi_L, r_L, phi_R, r_R)
    X_true = Z_true @ lead.T
    Y_true = eval_angles_from_state(phi_L, r_L, phi_R, r_R, atlas)

    # 2. Coupled 3-DOF Cap Motion: D_true (N x 2, mm) + unobserved in-plane twist theta_true (N, rad)
    d = np.zeros((n, 2), dtype=np.float64)
    d[:, 0] = rng.uniform(-0.8, 0.8) + 0.90 * _smooth_bandlimited(rng, n, dt, f_max=0.58)
    d[:, 1] = rng.uniform(-0.8, 0.8) + 0.90 * _smooth_bandlimited(rng, n, dt, f_max=0.58)
    theta = rng.uniform(-0.015, 0.015) + 0.018 * _smooth_bandlimited(rng, n, dt, f_max=0.55)
    slip_times = []
    if spec["slips"] > 0 and n >= 220:
        t_slips = np.sort(rng.uniform(0.85, (n - 100) * dt, size=spec["slips"]))
        for idx_s in range(1, len(t_slips)):
            if t_slips[idx_s] - t_slips[idx_s - 1] < 1.6:
                t_slips[idx_s] = min((n - 70) * dt, t_slips[idx_s - 1] + 1.6)
        for ts in t_slips:
            slip_times.append(float(ts))
            dur = rng.uniform(0.012, 0.028)
            mag = rng.uniform(1.4, 3.0)
            ang = rng.uniform(0.0, 2.0 * np.pi)
            step_d = np.array([mag * np.cos(ang), mag * np.sin(ang)])
            step_th = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.025, 0.052))
            i0 = int(round(ts / dt))
            cur_d = d[min(i0, n - 1)]
            for ax in range(2):
                if abs(cur_d[ax] + step_d[ax]) > 4.2:
                    step_d[ax] = -step_d[ax]
            if abs(theta[min(i0, n - 1)] + step_th) > 0.078:
                step_th = -step_th
            sig_s = _sigmoid_step(t, ts, dur)
            d += sig_s[:, None] * step_d[None, :]
            theta += sig_s * step_th
    D_true = np.clip(d, -4.45, 4.45)
    theta_true = np.clip(theta, -0.082, 0.082)

    # 3. Nuisance amplitudes b (N x 8, uV)
    nm = 1.65 if spec["heavy_nuis"] else 1.0
    b = np.zeros((n, 8), dtype=np.float64)
    b[:, 0] = nm * (rng.uniform(-7.0, 7.0) + 11.0 * _smooth_bandlimited(rng, n, dt, f_max=0.25))
    b[:, 1] = nm * 5.0 * _smooth_bandlimited(rng, n, dt, f_max=0.35)
    b[:, 2] = nm * 5.0 * _smooth_bandlimited(rng, n, dt, f_max=0.35)
    b[:, 3] = nm * 4.5 * _smooth_bandlimited(rng, n, dt, f_max=0.35)
    if n >= 60:
        n_blinks = int(rng.integers(9, 15) if spec["heavy_nuis"] else rng.integers(4, 8))
        for _ in range(n_blinks):
            tb = rng.uniform(0.25, (n - 30) * dt)
            wb = rng.uniform(0.07, 0.14)
            ab = nm * rng.uniform(16.0, 32.0)
            b[:, 3] += ab * np.exp(-0.5 * ((t - tb) / wb) ** 2)
    for j in (4, 5):
        f_mu = rng.uniform(9.0, 13.0)
        f_be = rng.uniform(16.0, 22.0)
        env1 = 0.6 + 0.4 * _smooth_bandlimited(rng, n, dt, f_max=0.5)
        env2 = 0.6 + 0.4 * _smooth_bandlimited(rng, n, dt, f_max=0.5)
        b[:, j] = nm * (
            5.0 * env1 * np.cos(2.0 * np.pi * f_mu * t + rng.uniform(0, 2.0 * np.pi))
            + 3.0 * env2 * np.cos(2.0 * np.pi * f_be * t + rng.uniform(0, 2.0 * np.pi))
        )
    b[:, 6] = nm * (9.5 * np.cos(phi_L + rng.uniform(0, 2.0 * np.pi)) + 4.5 * np.cos(2.0 * phi_L + rng.uniform(0, 2.0 * np.pi)))
    b[:, 7] = nm * (9.5 * np.cos(phi_R + rng.uniform(0, 2.0 * np.pi)) + 4.5 * np.cos(2.0 * phi_R + rng.uniform(0, 2.0 * np.pi)))

    # 4. Exact 3-DOF displaced bioelectric potential s_bio
    G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]
    s_bio = (
        X_true
        + D_true[:, 0:1] * (Z_true @ gradient[0].T)
        + D_true[:, 1:2] * (Z_true @ gradient[1].T)
        + theta_true[:, None] * (Z_true @ G_theta.T)
        + b @ nuis.T
    )

    # 5. Adjacent-electrode conductive sweat/gel bridging (r < 30 mm, disjoint pairs)
    s_mix = s_bio.copy()
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    edges = np.argwhere((dist < 30.0) & (np.triu(np.ones((59, 59), dtype=bool), k=1)))
    if spec["bridges"] > 0 and n >= 250 and len(edges) > 0:
        used_ch = set()
        chosen_edges = []
        for idx_e in rng.permutation(len(edges)):
            c1, c2 = int(edges[idx_e, 0]), int(edges[idx_e, 1])
            if c1 not in used_ch and c2 not in used_ch:
                used_ch.add(c1)
                used_ch.add(c2)
                chosen_edges.append((c1, c2))
                if len(chosen_edges) >= spec["bridges"]:
                    break
        for c1, c2 in chosen_edges:
            dur_s = int(rng.integers(450, min(820, n - 60)))
            i0 = int(rng.integers(35, max(40, n - dur_s - 20)))
            beta_pk = float(rng.uniform(0.28, 0.47))
            env = np.zeros(n, dtype=np.float64)
            env[i0 : i0 + dur_s] = beta_pk
            ramp = np.linspace(0.0, 1.0, 12)
            env[i0 : i0 + 12] = beta_pk * ramp
            env[i0 + dur_s - 12 : i0 + dur_s] = beta_pk * ramp[::-1]
            v1 = s_mix[:, c1].copy()
            v2 = s_mix[:, c2].copy()
            s_mix[:, c1] = (1.0 - env) * v1 + env * v2
            s_mix[:, c2] = (1.0 - env) * v2 + env * v1

    # 6. Contact gain g, biphasic polarization p, noise multiplier m, and ADC rail clipping
    g = np.ones((n, 59), dtype=np.float64)
    p = np.zeros((n, 59), dtype=np.float64)
    m = np.ones((n, 59), dtype=np.float64)

    if spec["hetero"]:
        for c in range(59):
            mod = 1.0 + 0.28 * np.clip(_smooth_bandlimited(rng, n, dt, f_max=0.4, n_modes=4), -0.7, 1.3)
            m[:, c] *= mod

    if spec["pops"] > 0 and n >= 120:
        for _ in range(spec["pops"]):
            t0 = float(rng.uniform(0.35, (n - 50) * dt))
            ch = int(rng.integers(0, 59))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(16.0, 42.0))
            tau1 = float(rng.uniform(0.055, 0.15))
            tau2 = float(rng.uniform(0.45, 1.40))
            rho_b = float(rng.uniform(0.20, 0.42))
            i0 = int(round(t0 / dt))
            dt_v = t[i0:] - t[i0]
            p[i0:, ch] += amp * (np.exp(-dt_v / tau1) - rho_b * np.exp(-dt_v / tau2))

    if spec["ribbon"] > 0 and n >= 150:
        for _ in range(spec["ribbon"]):
            t0 = float(rng.uniform(0.50, (n - 60) * dt))
            seed_ch = int(rng.integers(0, 59))
            k_nb = int(rng.integers(3, 6))
            chs = np.argsort(dist[seed_ch])[:k_nb]
            sgn = float(rng.choice([-1.0, 1.0]))
            tau1 = float(rng.uniform(0.06, 0.14))
            tau2 = float(rng.uniform(0.50, 1.30))
            rho_b = float(rng.uniform(0.18, 0.40))
            i0 = int(round(t0 / dt))
            dt_v = t[i0:] - t[i0]
            wave = np.exp(-dt_v / tau1) - rho_b * np.exp(-dt_v / tau2)
            for ch in chs:
                p[i0:, ch] += sgn * float(rng.uniform(14.0, 36.0)) * wave

    if spec["hi_imp"] > 0 and n >= 300:
        for _ in range(spec["hi_imp"]):
            dur_s = int(rng.integers(360, min(700, n - 60)))
            i0 = int(rng.integers(35, max(40, n - dur_s - 25)))
            chs = rng.choice(59, size=int(rng.integers(6, 10)), replace=False)
            for idx_c, ch in enumerate(chs):
                if spec["imp_drift"] and (idx_c % 2 == 0):
                    g_min = rng.uniform(0.32, 0.60)
                    m_max = rng.uniform(1.45, 2.30)
                    w_env = np.sin(np.linspace(0.0, np.pi, dur_s)) ** 1.2
                    g[i0 : i0 + dur_s, ch] = np.minimum(g[i0 : i0 + dur_s, ch], 1.0 - (1.0 - g_min) * w_env)
                    m[i0 : i0 + dur_s, ch] *= 1.0 + (m_max - 1.0) * w_env
                else:
                    g_val = rng.uniform(0.12, 0.42) if (idx_c % 3 != 0) else rng.uniform(0.42, 0.65)
                    m_val = rng.uniform(1.85, 3.30) if g_val < 0.42 else rng.uniform(1.35, 2.00)
                    g[i0 : i0 + dur_s, ch] = g_val
                    m[i0 : i0 + dur_s, ch] *= m_val

    eps = rng.standard_normal(size=(n, 59))
    eeg = np.clip(g * s_mix + p + m * sigma[None, :] * eps, -R_CLIP, R_CLIP)

    # 7. Dropouts: micro glitches, scalp sectors, acquisition banks (banks strictly i >= 60)
    if n >= 60:
        for _ in range(int(rng.integers(3, 7))):
            i0 = int(rng.integers(30, n - 12))
            dur = int(rng.integers(2, 7))
            ch = int(rng.integers(0, 59))
            eeg[i0 : i0 + dur, ch] = np.nan

    sector_intervals = []
    if spec["sectors"] > 0 and n >= 200:
        for _ in range(spec["sectors"]):
            dur = int(rng.integers(30, 80))
            hi_start = max(40, n - dur - 20)
            i0 = int(rng.integers(35, hi_start))
            k_nb = int(rng.integers(8, 19))
            seed_ch = int(rng.integers(0, 59))
            eeg[i0 : i0 + dur, np.argsort(dist[seed_ch])[:k_nb]] = np.nan
            sector_intervals.append((i0, i0 + dur))

    if spec["banks"] > 0 and n >= 200:
        chosen = []
        for _ in range(spec["banks"] * 40):
            if len(chosen) >= spec["banks"]:
                break
            cand = int(rng.integers(60, n - 45))
            if any(abs(cand - c0) < 160 for c0 in chosen):
                continue
            if any(abs(cand * dt - ts) < 0.45 for ts in slip_times):
                continue
            if any(abs(cand * dt - tt) < 0.35 for tt in trans_times):
                continue
            if any(not (cand + 30 < s0 or cand > s1 + 10) for s0, s1 in sector_intervals):
                continue
            chosen.append(cand)
        for i0 in sorted(chosen):
            dur = int(rng.integers(10, 27))
            keep_chs = rng.choice(59, size=11, replace=False)
            mask = np.ones(59, dtype=bool)
            mask[keep_chs] = False
            eeg[i0 : i0 + dur, mask] = np.nan

    return eeg, D_true, theta_true, X_true, Y_true, Z_true


def generate_bout(regime_idx, bout_idx, seed=None, n=1100):
    if seed is None:
        seed = ROOT_SEED + 100 * regime_idx + bout_idx
    rng = np.random.default_rng(seed)
    name, spec = REGIME_SPECS[regime_idx]
    xyz, lead, gradient, nuis, sigma, atlas = make_calibration(rng)
    eeg, D_true, theta_true, X_true, Y_true, Z_true = _simulate_signals(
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
        theta_true=theta_true,
        X_true=X_true,
        Y_true=Y_true,
        Z_true=Z_true,
    )


def make_causality_pair(regime_idx, seed_a, seed_b, cut, n=1100):
    bout_a = generate_bout(regime_idx, 0, seed_a, n=n)
    rng_b = np.random.default_rng(seed_b)
    _, spec_b = REGIME_SPECS[11]
    eeg_b, _, _, _, _, _ = _simulate_signals(
        rng_b, spec_b,
        bout_a["xyz"], bout_a["lead"], bout_a["gradient"],
        bout_a["nuisance"], bout_a["sigma"], bout_a["atlas"], n=n,
    )
    eeg_pert = bout_a["eeg"].copy()
    eeg_pert[cut:] = eeg_b[cut:]
    return bout_a, eeg_pert


def make_edge_case_bouts(base_seed=910000):
    out = []
    for k, n in enumerate((1, 5, 15, 64)):
        rng = np.random.default_rng(base_seed + k)
        xyz, lead, gradient, nuis, sigma, atlas = make_calibration(rng)
        _, spec = REGIME_SPECS[0]
        eeg, D_true, _, X_true, Y_true, Z_true = _simulate_signals(
            rng, spec, xyz, lead, gradient, nuis, sigma, atlas, n=n
        )
        if n >= 5:
            eeg[n // 2, [3, 17, 42]] = np.nan
        if n >= 64:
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
    return generate_bout(5, 0, seed, n=n)
