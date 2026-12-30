import numpy as np

names = (
    'slow_drift',
    'fast_impacts',
    'cadence_ramp',
    'asymmetry_stumble',
    'abrupt_slip_x',
    'abrupt_slip_y',
    'ocular_gait_nuisance',
    'rc_contact_pops',
    'impedance_drop',
    'sector_loss',
    'bank_packet_loss',
    'compound_stress',
)

ROOT_SEED = 914827
ROM_MIN = np.array([-28.0, -6.0, -30.0, -28.0, -6.0, -30.0], dtype=np.float64)
ROM_MAX = np.array([ 54.0, 82.0,  24.0,  54.0, 82.0,  24.0], dtype=np.float64)
V_MAX = 720.0
A_MAX = 12500.0
N_SAMPLES = 1100
t = np.arange(N_SAMPLES, dtype=np.float64) / 100.0

def harmonics(p, k):
    x = p[..., None] * np.arange(1, k + 1, dtype=np.float64)
    return np.stack((np.cos(x), np.sin(x)), axis=-1).reshape(len(t), 2, 2 * k)

def bout(j):
    r = j // 4
    g = np.random.default_rng([ROOT_SEED, j])
    def wave(f):
        return np.sin(2.0 * np.pi * f * t + g.uniform(0.0, 2.0 * np.pi))

    # Jittered geodesic 59-channel scalp cap, smooth cortical dipole basis, analytic gradients.
    xy = np.array([(x, y) for y in range(-3, 4) for x in range(-4, 5)
                   if abs(x) + abs(y) < 7], dtype=np.float64) * 22.0 + g.normal(0.0, 1.0, (59, 2))
    rho = np.linalg.norm(xy, axis=1) / 94.0
    xyz = np.c_[xy * np.sinc(rho[:, None] / np.pi), 94.0 * np.cos(rho)]
    centers = np.array([(x, y) for y in (-40.0, 0.0, 40.0) for x in (-56.0, -18.0, 18.0, 56.0)], dtype=np.float64)
    centers = centers + g.normal(0.0, 2.5, centers.shape)
    delta = xy[:, None, :] - centers
    ell = 16.5
    fields = np.exp(-np.sum(delta ** 2, axis=2) / (2.0 * ell ** 2))
    car = np.eye(59) - np.ones((59, 59)) / 59.0
    _, s, vh = np.linalg.svd(car @ fields, full_matrices=False)
    rot = np.linalg.qr(g.normal(size=(12, 12)))[0]
    mix = (vh.T / s) @ rot * np.tile([1.35, 1.35, 0.94, 0.94, 0.65, 0.65], 2) * np.sqrt(59.0)
    lead = car @ fields @ mix
    grad = np.stack([car @ (-fields * delta[:, :, k] / (ell ** 2)) @ mix for k in range(2)])

    # Nuisance spatial dictionary (common mode, tilts, ocular, scalp EMG, cortical rhythms).
    xn, yn = xy.T / 65.0
    nuisance = np.stack([
        np.ones(59), xn, yn,
        np.exp(2.0 * yn - xn * xn),
        np.exp(-4.0 * ((xn - 0.3) ** 2 + yn * yn)),
        np.exp(-4.0 * ((xn + 0.3) ** 2 + yn * yn)),
        np.sin(3.0 * xn + 1.4 * yn),
        np.cos(3.0 * yn - 0.9 * xn),
    ], axis=1)
    nuisance /= np.sqrt(np.mean(nuisance ** 2, axis=0))

    # Bilateral stride phase, cadence ramps, and asymmetry/stumble transitions.
    base_rates = [0.76, 1.34, 1.05, 1.02, 1.06, 1.02, 1.10, 1.08, 1.04, 0.98, 1.08, 1.06]
    rate = np.full(N_SAMPLES, base_rates[r]) + 0.068 * wave(0.23) + 0.028 * wave(0.54)
    if r == 2:
        t1 = g.uniform(2.5, 4.5)
        t2 = g.uniform(6.5, 8.5)
        sgn = g.choice([-1.0, 1.0])
        rate += sgn * 0.28 * np.tanh((t - t1) / 0.22) - sgn * 0.24 * np.tanh((t - t2) / 0.24)
    elif r == 11:
        t1 = g.uniform(3.2, 7.2)
        rate += g.choice([-1.0, 1.0]) * 0.22 * np.tanh((t - t1) / 0.24)
    rate = np.clip(rate, 0.58, 1.50)
    p = g.uniform(-np.pi, np.pi) + 2.0 * np.pi * np.cumsum(rate) / 100.0

    shift = g.uniform(-0.14, 0.14) + 0.075 * wave(0.29) + 0.03 * wave(0.62)
    if r in (3, 11):
        ts = g.uniform(3.2, 7.6)
        shift += g.choice([-1.0, 1.0]) * (0.22 if r == 3 else 0.16) * np.tanh((t - ts) / 0.16)
    shift = np.clip(shift, -0.45, 0.45)
    phase = np.column_stack((p, p + np.pi + shift))

    amp = np.column_stack([
        g.uniform(0.88, 1.04) + 0.08 * wave(0.24) + 0.03 * wave(0.52)
        for _ in range(2)
    ])
    if r == 3:
        ts = g.uniform(3.2, 7.5)
        leg = g.integers(2)
        amp[:, leg] -= 0.30 * (0.5 * (1.0 + np.tanh((t - ts) / 0.15)))
        amp[:, 1 - leg] += 0.10 * (0.5 * (1.0 + np.tanh((t - ts) / 0.18)))
    elif r == 11:
        ts = g.uniform(4.2, 7.5)
        amp[:, 1] -= 0.16 * (0.5 * (1.0 + np.tanh((t - ts) / 0.20)))
    amp = np.clip(amp, 0.54, 1.28)
    z = (amp[..., None] * harmonics(phase, 3)).reshape(N_SAMPLES, 12)

    # Session-specific bilateral hip, knee, ankle kinematic atlas.
    base_atlas = np.array([
        [12.0, 27.5, -1.0],
        [18.0, -15.0,  5.0],
        [ 6.5,  15.5, -5.5],
        [ 2.0,   6.5, -3.0],
        [-3.0,  -8.0,  3.8],
        [ 1.0,  -2.8,  1.0],
        [ 0.9,   2.0, -1.8],
        [ 0.35,  0.9,  0.55],
        [-0.45,  0.9,  0.65],
    ], dtype=np.float64)
    atlas = base_atlas[None, :, :] * g.uniform(0.90, 1.08, (2, 9, 3))
    y = (atlas[:, 0] + amp[..., None] * (harmonics(phase, 4).transpose(1, 0, 2) @ atlas[:, 1:]).transpose(1, 0, 2)).reshape(N_SAMPLES, 6)

    # Cap translation: smooth sway plus crisp mechanical slip jumps.
    slip_amp = 1.9 if r == 0 else 0.90
    d = np.column_stack([
        g.uniform(-0.4, 0.4) + slip_amp * (0.65 * wave(0.13) + 0.25 * wave(0.36) + 0.10 * wave(0.68))
        for _ in range(2)
    ])
    if r == 4:
        for ts, sgn in zip([g.uniform(1.6, 2.8), g.uniform(4.4, 5.8), g.uniform(7.4, 9.2)], [1.0, -1.0, 1.0]):
            step = 0.5 * (1.0 + np.tanh((t - ts) / 0.005))
            d[:, 0] += sgn * g.uniform(2.9, 3.5) * step
            d[:, 1] += g.uniform(-0.6, 0.6) * step
    elif r == 5:
        for ts, sgn in zip([g.uniform(1.6, 2.8), g.uniform(4.4, 5.8), g.uniform(7.4, 9.2)], [1.0, -1.0, 1.0]):
            step = 0.5 * (1.0 + np.tanh((t - ts) / 0.005))
            d[:, 1] += sgn * g.uniform(2.9, 3.5) * step
            d[:, 0] += g.uniform(-0.6, 0.6) * step
    elif r == 9:
        for ts in [g.uniform(2.4, 4.4), g.uniform(6.4, 8.6)]:
            ang = g.uniform(0.0, 2.0 * np.pi)
            mag = g.uniform(2.5, 3.1)
            step = 0.5 * (1.0 + np.tanh((t - ts) / 0.005))
            d[:, 0] += mag * np.cos(ang) * step
            d[:, 1] += mag * np.sin(ang) * step
    elif r == 11:
        for ts in [g.uniform(2.4, 4.4), g.uniform(6.8, 8.8)]:
            ang = g.uniform(0.0, 2.0 * np.pi)
            mag = g.uniform(2.4, 3.0)
            step = 0.5 * (1.0 + np.tanh((t - ts) / 0.005))
            d[:, 0] += mag * np.cos(ang) * step
            d[:, 1] += mag * np.sin(ang) * step
    max_d = float(np.max(np.abs(d)))
    if max_d > 4.25:
        d *= 4.25 / max_d

    # Background and gait-correlated nuisance amplitudes.
    clutter = 2.4 if r == 6 else (1.45 if r in (1, 11) else 1.25)
    blinks = sum(g.uniform(24.0, 38.0) * np.exp(-((t - c) / 0.085) ** 2)
                 for c in g.uniform(0.5, 10.5, 9 if r == 6 else 5))
    if r == 6:
        blinks *= 2.6
    bg = clutter * np.column_stack([
        6.0 * wave(0.28) + 2.2 * wave(2.1),
        2.8 * wave(0.58) + 2.0 * z[:, 0] + 1.4 * z[:, 6],
        2.5 * wave(1.4) + 1.8 * z[:, 2] - 1.3 * z[:, 8],
        blinks,
        (1.6 + 0.8 * np.sin(p)) * wave(10.2),
        1.5 * wave(19.1),
        2.5 * z[:, 1] + 1.5 * z[:, 4],
        2.0 * wave(0.42) + 1.5 * wave(3.7),
    ])

    clean_nom = z @ lead.T
    s_bio = clean_nom + d[:, 0:1] * (z @ grad[0].T) + d[:, 1:2] * (z @ grad[1].T) + bg @ nuisance.T

    base_sigma = [0.52, 0.56, 0.53, 0.54, 0.52, 0.52, 0.54, 0.54, 0.52, 0.55, 0.54, 0.54][r]
    sigma = base_sigma * g.uniform(0.76, 1.26, 59)
    if r == 9:
        sigma[g.choice(59, 10, replace=False)] *= 1.7
    elif r == 11:
        sigma[g.choice(59, 6, replace=False)] *= 1.5

    # Intermittent high-impedance electrode degradation (attenuated gain + elevated noise).
    gain = np.ones((N_SAMPLES, 59), dtype=np.float64)
    noise_mult = np.ones((N_SAMPLES, 59), dtype=np.float64)
    n_imp = 22 if r == 8 else (6 if r == 11 else 2)
    for _ in range(n_imp):
        ch = g.integers(59)
        t0 = g.integers(40, N_SAMPLES - 180)
        dur = g.integers(240, 480)
        gain[t0:t0 + dur, ch] = g.uniform(0.10, 0.35)
        noise_mult[t0:t0 + dur, ch] = g.uniform(1.8, 3.0)

    # Electrode-skin RC polarization pops.
    pops = np.zeros((N_SAMPLES, 59), dtype=np.float64)
    n_pops = 100 if r == 7 else (36 if r == 11 else 18)
    for _ in range(n_pops):
        ch = g.integers(59)
        t0 = g.integers(25, N_SAMPLES - 5)
        amp_p = g.choice([-1.0, 1.0]) * g.uniform(16.0, 38.0)
        tau = g.uniform(0.24, 0.92)
        pops[t0:, ch] += amp_p * np.exp(-(t[t0:] - t[t0]) / tau)

    eeg = gain * s_bio + pops + (noise_mult * sigma[None, :]) * g.normal(size=(N_SAMPLES, 59))

    # Wireless scalp-sector dropouts and acquisition-bank dropouts.
    n_sectors = 14 if r == 9 else (6 if r == 11 else 4)
    for _ in range(n_sectors):
        t0 = g.integers(40, N_SAMPLES - 40)
        dur = g.integers(25, 72)
        center_ch = g.integers(59)
        ids = np.linalg.norm(xyz - xyz[center_ch], axis=1).argsort()
        k_drop = g.integers(10, 18) if r in (9, 11) else g.integers(6, 12)
        eeg[t0:t0 + dur, ids[:k_drop]] = np.nan

    if r == 10:
        anchors = [140, 330, 520, 710, 900]
        w_range = (18, 28)
    elif r in (1, 2, 6, 11):
        anchors = [240, 620] if r == 11 else [220, 560, 860]
        w_range = (13, 20)
    else:
        anchors = [460]
        w_range = (10, 16)
    for anc in anchors:
        t0 = anc + g.integers(-20, 20)
        dur = g.integers(w_range[0], w_range[1])
        keep = g.choice(59, 11, replace=False)
        drop_mask = np.ones(59, dtype=bool)
        drop_mask[keep] = False
        eeg[t0:t0 + dur, drop_mask] = np.nan

    v_true = np.diff(y, axis=0) * 100.0
    a_true = np.diff(v_true, axis=0) * 100.0
    assert np.all(y >= ROM_MIN) and np.all(y <= ROM_MAX)
    assert np.max(np.abs(v_true)) < V_MAX * 0.85
    assert np.max(np.abs(a_true)) < A_MAX * 0.85
    return (eeg, xyz, lead, grad, nuisance, sigma), atlas, (d, clean_nom, y)
