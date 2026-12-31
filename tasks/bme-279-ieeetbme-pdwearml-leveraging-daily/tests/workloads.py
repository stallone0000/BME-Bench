"""Rotating contact vibration under intermittent wrist tremor."""
import math
import numpy as np


def regime(name, **changes):
    settings = dict(name=name, family=name.split("_", 1)[1],
                    f0=(4.65, 5.95), amp=(.38, .96), n_bouts=(2, 3),
                    ramp=(.34, .86), df_max=.54, ang_max_deg=13, ellip=.10,
                    vol_scale=1.12, tilt_scale=1., vib_amp=(.62, 1.10),
                    vib_overtone=(.27, .43), outages=2, sweep=.75,
                    imp_n=(4, 9), imp_amp=(.55, 2.35), ring_n=(2, 5),
                    ring_amp=(.55, 1.45), drift=.12, noise=(.052, .094))
    settings.update(changes)
    return settings


REGIME_SPECS = [
    regime("R1_regrip", sweep=1.15, vib_amp=(.81, 1.22)),
    regime("R2_interruption", outages=5, vib_overtone=(.23, .36), amp=(.32, .74)),
    regime("R3_contact", imp_n=(10, 17), ring_n=(6, 10), vol_scale=1.48),
    regime("R4_combined", sweep=1., outages=4, ang_max_deg=19, ellip=.16,
           imp_n=(6, 12), df_max=.75, amp=(.34, 1.10), ramp=(.22, .62)),
]


def contact_axis(t, rng, u, a, b, azimuth, sweep):
    # Two reorientations during load transfer plus slow, continuous wrist roll.
    az = azimuth + sweep * np.sin(2*np.pi*rng.uniform(.085,.18)*t + rng.uniform(0,6.28))
    polar = rng.uniform(1.04, 1.9) + .32*np.sin(2*np.pi*rng.uniform(.1,.22)*t)
    for start in (rng.uniform(4,9), rng.uniform(12,17)):
        step = .5 + .5*np.tanh((t-start)/rng.uniform(.09,.32))
        az += step * rng.choice([-1,1]) * rng.uniform(.68,1.45)
        polar += step * rng.uniform(-.55,.55)
    polar = np.clip(polar,.74,np.pi-.74)
    lateral = np.cos(az[:,None])*a + np.sin(az[:,None])*b
    return np.cos(polar[:,None])*u + np.sin(polar[:,None])*lateral


def _rand_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _rand_rot(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def _apply_rodrigues(vec_arr, axis, theta):
    c = np.cos(theta)[:, None]
    sn = np.sin(theta)[:, None]
    k = axis[None, :]
    kxv = np.cross(k, vec_arr)
    kdv = np.sum(k * vec_arr, axis=1, keepdims=True)
    return vec_arr * c + kxv * sn + k * kdv * (1.0 - c)


def _smooth_bout_envelope(t, rng, peak_range, n_bouts_range, min_quiet_frac=0.34, ramp_range=(0.55, 1.10)):
    N = len(t)
    T_dur = float(t[-1])
    env = np.zeros(N, dtype=np.float64)
    n_bouts = int(rng.integers(n_bouts_range[0], n_bouts_range[1] + 1))
    total_active = T_dur * rng.uniform(0.32, max(0.38, 1.0 - min_quiet_frac - 0.12))
    bout_durs = rng.dirichlet(np.ones(n_bouts) * 2.5) * total_active
    bout_durs = np.clip(bout_durs, 2.4, 9.0)
    rem = T_dur - float(bout_durs.sum())
    if rem < 5.5:
        bout_durs *= (T_dur - 5.5) / float(bout_durs.sum())
        rem = T_dur - float(bout_durs.sum())
    gaps = rng.dirichlet(np.ones(n_bouts + 1) * 1.8) * rem
    if float(gaps.max()) < 3.0:
        idx = int(np.argmax(gaps))
        need = 3.0 - float(gaps[idx])
        gaps[idx] += need
        other = [i for i in range(len(gaps)) if i != idx]
        gaps[other] = np.maximum(0.3, gaps[other] - need / len(other))
        if float(gaps.sum() + bout_durs.sum()) > T_dur:
            bout_durs *= (T_dur - float(gaps.sum())) / float(bout_durs.sum())

    cur = float(gaps[0])
    for b in range(n_bouts):
        dur = float(bout_durs[b])
        t0 = cur
        t1 = cur + dur
        cur = t1 + float(gaps[b + 1])
        ramp = min(float(rng.uniform(*ramp_range)), 0.32 * dur)
        amp = float(rng.uniform(*peak_range))
        w = np.zeros(N, dtype=np.float64)
        m_up = (t >= t0) & (t < t0 + ramp)
        m_mid = (t >= t0 + ramp) & (t <= t1 - ramp)
        m_dn = (t > t1 - ramp) & (t <= t1)
        w[m_up] = 0.5 * (1.0 - np.cos(np.pi * (t[m_up] - t0) / ramp))
        w[m_mid] = 1.0
        w[m_dn] = 0.5 * (1.0 + np.cos(np.pi * (t[m_dn] - (t1 - ramp)) / ramp))
        mod_f = rng.uniform(0.12, 0.40)
        mod_p = rng.uniform(0.0, 2.0 * np.pi)
        mod_d = rng.uniform(0.04, 0.14)
        w = w * amp * (1.0 + mod_d * np.sin(2.0 * np.pi * mod_f * t + mod_p))
        env = np.maximum(env, w)
    return np.clip(env, 0.0, 1.25)


def generate_triplet(spec, fs, seed):
    """Generate one (raw, latent_tremor) pair of shape (3, 21*fs, 3) float64."""
    rng = np.random.default_rng(seed)
    N = 21 * fs
    t = np.arange(N, dtype=np.float64) / fs

    R_mount = _rand_rot(rng)
    u0 = _rand_unit(rng)
    f0 = rng.uniform(*spec["f0"])
    az0 = rng.uniform(-np.pi, np.pi)
    e1 = _rand_unit(rng)
    e1 = e1 - np.dot(e1, u0) * u0
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u0, e1)

    Q_vol = _rand_rot(rng)
    raw_triplet = np.zeros((3, N, 3), dtype=np.float64)
    trem_triplet = np.zeros((3, N, 3), dtype=np.float64)

    # Walking (slot 0), repeated chair rises (slot 1), repeated drinking (slot 2)
    rep_ranges = [(0.85, 1.45), (0.22, 0.52), (0.28, 0.72)]
    tilt_ranges = [(0.16, 0.36), (0.40, 0.78), (0.50, 0.95)]

    for s in range(3):
        n_bouts = spec.get("n_bouts", (1, 3))
        ramp = spec.get("ramp", (0.55, 1.10))
        env = _smooth_bout_envelope(t, rng, spec["amp"], n_bouts, min_quiet_frac=0.34, ramp_range=ramp)

        df_max = spec["df_max"]
        df_act = rng.uniform(-0.42 * df_max, 0.42 * df_max)
        df_amp = rng.uniform(0.15 * df_max, 0.55 * df_max)
        df_rate = rng.uniform(0.06, 0.17)
        df_phi = rng.uniform(0.0, 2.0 * np.pi)
        f_inst = f0 + df_act + df_amp * np.sin(2.0 * np.pi * df_rate * t + df_phi)
        # Load-induced shift, independent of the contact reorientations.
        f_inst += rng.uniform(-.38,.38)*np.tanh((t-rng.uniform(6,15))/.42)
        f_inst = np.clip(f_inst, f0-.82, f0+.82)
        phase = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_inst) / fs

        ang_max = math.radians(spec["ang_max_deg"])
        th_act = rng.uniform(0.15 * ang_max, 0.65 * ang_max)
        az_act = rng.uniform(0.0, 2.0 * np.pi)
        az_drift = rng.uniform(0.05, 0.14)
        th_wob = rng.uniform(0.0, 0.30 * ang_max)
        th_t = np.clip(
            th_act + th_wob * np.sin(2.0 * np.pi * rng.uniform(0.05, 0.14) * t + rng.uniform(0.0, 2.0 * np.pi)),
            0.0,
            ang_max * 0.98,
        )
        az_t = az_act + 0.55 * np.sin(2.0 * np.pi * az_drift * t + rng.uniform(0.0, 2.0 * np.pi))
        u_t = (
            np.cos(th_t)[:, None] * u0[None, :]
            + (np.sin(th_t) * np.cos(az_t))[:, None] * e1[None, :]
            + (np.sin(th_t) * np.sin(az_t))[:, None] * e2[None, :]
        )
        ell = rng.uniform(0.0, spec["ellip"])
        w_orth = (-np.sin(az_t))[:, None] * e1[None, :] + (np.cos(az_t))[:, None] * e2[None, :]
        trem = (env * np.cos(phase))[:, None] * u_t + (ell * env * np.sin(phase))[:, None] * w_orth
        trem_triplet[s] = trem

        # Gravity under time-varying tilt + voluntary acceleration
        f_rep0 = rng.uniform(*rep_ranges[s])
        f_rep_t = f_rep0 * (1.0 + 0.10 * np.sin(2.0 * np.pi * rng.uniform(0.05, 0.14) * t + rng.uniform(0.0, 2.0 * np.pi)))
        phi_rep = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_rep_t) / fs

        tilt_axis1 = Q_vol[:, s]
        tilt_axis2 = Q_vol[:, (s + 1) % 3]
        tilt_amp = rng.uniform(*tilt_ranges[s]) * spec["tilt_scale"]
        ang1 = tilt_amp * np.sin(phi_rep) + 0.12 * tilt_amp * np.sin(2.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))
        ang2 = 0.28 * tilt_amp * np.sin(phi_rep + rng.uniform(0.0, 2.0 * np.pi))

        g0 = R_mount @ np.array([0.0, 0.0, 9.81])
        g_t = _apply_rodrigues(
            _apply_rodrigues(np.broadcast_to(g0, (N, 3)).copy(), tilt_axis1, ang1),
            tilt_axis2,
            ang2,
        )

        vol_dir1 = Q_vol[:, s]
        vol_dir2 = Q_vol[:, (s + 2) % 3]
        v_scale = spec["vol_scale"]
        a_vol = (
            v_scale * rng.uniform(0.7, 2.0) * np.sin(phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir1[None, :]
            + v_scale * rng.uniform(0.25, 0.75) * np.sin(2.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir2[None, :]
            + v_scale * rng.uniform(0.03, 0.10) * np.sin(3.0 * phi_rep + rng.uniform(0.0, 2.0 * np.pi))[:, None] * vol_dir1[None, :]
        )

        # Task-dependent AM mechanical vibration + weaker overtone in the same direction
        v_dir = contact_axis(t, rng, u0, e1, e2, az0 + 2*np.pi*s/3, spec["sweep"])
        A_vib = rng.uniform(*spec["vib_amp"])
        sweep = rng.choice([-1,1]) * rng.uniform(.52,1.18)
        f_vib_t = np.clip(f0 + sweep*(t/10.5-1)
                          + .32*np.sin(2*np.pi*rng.uniform(.08,.24)*t), 4.12,6.95)
        psi_vib = rng.uniform(0.0, 2.0 * np.pi) + 2.0 * np.pi * np.cumsum(f_vib_t) / fs

        am_env = A_vib * (.69 + .31*np.sin(phi_rep + rng.uniform(0,2*np.pi)))
        rho = np.full(N, rng.uniform(*spec["vib_overtone"]))
        for _ in range(spec["outages"]):
            dt = (t-rng.uniform(.5,20.5))/rng.uniform(.19,.48)
            rho *= 1 - np.exp(-dt**4)
        ov_phi = rng.uniform(0, 2*np.pi)
        drive = np.cos(psi_vib) + rho*np.cos(2*psi_vib+ov_phi)
        vib = (am_env * drive)[:, None] * v_dir

        # Impulsive contacts & damped oscillations in arbitrary directions
        imp = np.zeros((N, 3), dtype=np.float64)
        n_imp = int(rng.integers(spec["imp_n"][0], spec["imp_n"][1] + 1))
        for _ in range(n_imp):
            t_k = rng.uniform(0.5, 20.5)
            w_k = _rand_unit(rng)
            amp_k = rng.uniform(*spec["imp_amp"]) * rng.choice([-1.0, 1.0])
            width = rng.uniform(0.008, 0.018)
            pulse = amp_k * np.exp(-0.5 * ((t - t_k) / width) ** 2)
            imp += pulse[:, None] * w_k[None, :]

        n_ring = int(rng.integers(spec["ring_n"][0], spec["ring_n"][1] + 1))
        ring_f_lo, ring_f_hi = spec.get("ring_f", (6.0, 13.5))
        for _ in range(n_ring):
            t_k = rng.uniform(0.5, 20.2)
            w_k = _rand_unit(rng)
            amp_k = rng.uniform(*spec["ring_amp"])
            f_rk = rng.uniform(ring_f_lo, ring_f_hi)
            tau_k = rng.uniform(0.04, 0.11)
            dt = t - t_k
            m = dt >= 0.0
            ring = np.zeros(N, dtype=np.float64)
            ring[m] = amp_k * np.exp(-dt[m] / tau_k) * np.sin(2.0 * np.pi * f_rk * dt[m])
            tap = 0.6 * amp_k * np.exp(-0.5 * ((t - t_k) / 0.010) ** 2)
            imp += (ring + tap)[:, None] * w_k[None, :]

        # Offsets, slow drift, broadband noise, 0.001 m/s^2 quantization
        offset = rng.uniform(-0.4, 0.4, size=3)
        drift_f = rng.uniform(0.02, 0.09, size=3)
        drift_p = rng.uniform(0.0, 2.0 * np.pi, size=3)
        drift = spec["drift"] * np.sin(2.0 * np.pi * t[:, None] * drift_f[None, :] + drift_p[None, :])
        sigma = rng.uniform(*spec["noise"])
        noise = rng.normal(0.0, sigma, size=(N, 3))

        raw = trem + g_t + a_vol + vib + imp + offset[None, :] + drift + noise
        raw_triplet[s] = np.round(raw, 3)

    return raw_triplet, trem_triplet


def generate_boundary_cases():
    """Return boundary triplets testing range cap, zero-variance channel, and pure-quiet resilience."""
    cases = {}

    fs = 100
    N = 21 * fs
    t = np.arange(N, dtype=np.float64) / fs
    raw_zv = np.zeros((3, N, 3), dtype=np.float64)
    rng = np.random.default_rng(991001)
    env = 0.55 * np.clip(np.sin(np.pi * t / 21.0) ** 2, 0.0, 1.0)
    for s in range(3):
        raw_zv[s, :, 0] = env * np.cos(2.0 * np.pi * 5.0 * t + s) + 0.8 * np.sin(2.0 * np.pi * (0.4 + 0.3 * s) * t) + rng.normal(0, 0.02, N)
        raw_zv[s, :, 1] = 0.3 * env * np.cos(2.0 * np.pi * 5.0 * t + s) + 0.5 * np.cos(2.0 * np.pi * (0.5 + 0.2 * s) * t) + rng.normal(0, 0.02, N)
        raw_zv[s, :, 2] = 9.81
        raw_zv[s] = np.round(raw_zv[s], 3)
    cases["zero_variance_channel"] = (raw_zv, fs)

    raw_hi, _ = generate_triplet(REGIME_SPECS[-1], 200, seed=991002)
    for s in range(3):
        raw_hi[s, 1000:1006, :] += np.array([3.5, -2.8, 2.2])
        raw_hi[s, 2500:2505, :] += np.array([-3.0, 3.2, -2.5])
        raw_hi[s] = np.round(raw_hi[s], 3)
    cases["high_amp_spike_cap"] = (raw_hi, 200)

    raw_q, trem_q = generate_triplet(REGIME_SPECS[0], 100, seed=991003)
    raw_q = np.round(raw_q - trem_q, 3)
    cases["pure_quiet_no_crash"] = (raw_q, 100)

    return cases
