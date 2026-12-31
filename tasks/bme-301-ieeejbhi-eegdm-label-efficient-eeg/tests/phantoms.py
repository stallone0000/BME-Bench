"""Hidden phantom generator (verifier side only).

Synthetic eight-lead recordings with two volume-conducted focal sources.
Everything is deterministic given (master seed, regime, subject).
"""
import numpy as np

FS = 200.0
NS = 1000
T = np.arange(NS) / FS
MASTER = 0x5EED_B301
# electrode coordinates: left leads 0..3 anterior->posterior, right 4..7
POS = np.array([[-1.0, 3.0], [-1.2, 1.0], [-1.2, -1.0], [-1.0, -3.0],
                [1.0, 3.0], [1.2, 1.0], [1.2, -1.0], [1.0, -3.0]])

BASE = dict(
    n_inactive=3, n_weak=5,             # rest strong
    strong_amp=(38.0, 100.0), weak_amp=(14.0, 38.0),
    patterns=dict(single=0.35, bilateral=0.2, burst=0.25, mixed=0.2),
    sync_delay=0.025,                   # bilateral near-synchronous max delay (s)
    burst_gap=(0.13, 0.32),
    morph_jitter=1.0,                   # scale of per-event morphology spread
    edge_prob=0.08,
    leak=(0.0, 0.25),                   # cross-hemisphere volume conduction
    neg_column_prob=0.15,
    map_err=0.05, gain_sd=0.06, gain_drift=0.0,
    bg_rms=(4.0, 9.0), ref_rms=(1.0, 3.0), rhythm_amp=(6.0, 18.0), rhythm_prob=0.6,
    blink_prob=0.12, blink_amp=(60.0, 160.0), saccade_prob=0.08,
    pulse_prob=0.3, pulse_amp=(4.0, 12.0),
    muscle_prob=0.12, muscle_rms=(4.0, 14.0),
    pop_prob=0.06, pop_amp=(30.0, 110.0),
    contact_prob=0.0,
    all_inactive_subject=False,
)

REGIMES = [
    ("R01_baseline_mixed", {}),
    ("R02_faint_discharges", dict(n_inactive=2, n_weak=9, weak_amp=(12.0, 34.0),
                                  strong_amp=(36.0, 70.0))),
    ("R03_quiet_false_alarm", dict(n_inactive=7, n_weak=4, rhythm_prob=0.95,
                                   rhythm_amp=(10.0, 26.0), pulse_prob=0.7,
                                   pulse_amp=(6.0, 14.0), all_inactive_subject=True)),
    ("R04_same_side_bursts", dict(patterns=dict(single=0.05, bilateral=0.1, burst=0.6, mixed=0.25),
                                  burst_gap=(0.11, 0.26))),
    ("R05_bilateral_synchrony", dict(patterns=dict(single=0.05, bilateral=0.6, burst=0.05, mixed=0.3),
                                     sync_delay=0.015, leak=(0.15, 0.4))),
    ("R06_ocular", dict(blink_prob=0.6, saccade_prob=0.4, blink_amp=(80.0, 200.0))),
    ("R07_cardiac_pickup", dict(pulse_prob=1.0, pulse_amp=(8.0, 22.0))),
    ("R08_muscle_bursts", dict(muscle_prob=0.65, muscle_rms=(8.0, 24.0))),
    ("R09_electrode_jumps", dict(pop_prob=0.55, pop_amp=(40.0, 150.0))),
    ("R10_sensor_drift", dict(map_err=0.12, gain_sd=0.15, gain_drift=0.25)),
    ("R11_contact_loss", dict(contact_prob=0.6)),
    ("R12_morphology_lowsnr", dict(morph_jitter=1.6, bg_rms=(7.0, 12.0), ref_rms=(2.0, 5.0),
                                   neg_column_prob=0.35, blink_prob=0.2, muscle_prob=0.2,
                                   pop_prob=0.1)),
]


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


# ---------------------------------------------------------------- morphology
def morph_params(rng):
    return dict(sa=rng.uniform(0.006, 0.010), sb=rng.uniform(0.009, 0.016),
                r=rng.uniform(0.25, 0.6), d=rng.uniform(0.09, 0.17),
                w=rng.uniform(0.045, 0.085))


def jitter_params(p, rng, scale):
    def f(lo, hi):
        lo, hi = 1 + (lo - 1) * scale, 1 + (hi - 1) * scale
        return rng.uniform(lo, hi)
    q = dict(sa=p["sa"] * f(0.82, 1.22), sb=p["sb"] * f(0.82, 1.22),
             r=p["r"] * f(0.7, 1.35), d=p["d"] * f(0.85, 1.18), w=p["w"] * f(0.85, 1.18))
    q["sa"] = max(q["sa"], 0.0055)
    q["sb"] = max(q["sb"], 0.0075)
    q["r"] = float(np.clip(q["r"], 0.12, 0.85))
    return q


def _raw(t, p):
    s = np.where(t < 0, -np.exp(-0.5 * (t / p["sa"]) ** 2), -np.exp(-0.5 * (t / p["sb"]) ** 2))
    rb = p["r"] * np.exp(-0.5 * ((t - p["d"]) / p["w"]) ** 2)
    return s + rb


def _neg_peak(p):
    tt = np.linspace(-0.05, 0.05, 2001)
    return -_raw(tt, p).min()


def waveform(t, p):
    """Unit negative-peak spike-and-slow-wave evaluated at continuous t (s)."""
    return _raw(t, p) / _neg_peak(p)


def prototype_row(p):
    off = (np.arange(101) - 32) / FS
    h = waveform(off, p)
    return h / np.abs(h).max()


# ---------------------------------------------------------------- maps
def nominal_column(rng, side, cfg):
    f = rng.integers(0, 4)
    s = rng.uniform(0.7, 1.5)
    idx = np.arange(4)
    g = np.exp(-0.5 * ((idx - f) / s) ** 2)
    g = g - rng.uniform(0.0, 0.2) * (np.abs(idx - f) >= 2)   # dipolar tail
    col = np.zeros(8)
    leak = rng.uniform(*cfg["leak"])
    own = slice(0, 4) if side == 0 else slice(4, 8)
    oth = slice(4, 8) if side == 0 else slice(0, 4)
    col[own] = g
    col[oth] = leak * g * rng.uniform(0.6, 1.2, 4)
    col /= np.abs(col).max()
    if rng.random() < cfg["neg_column_prob"]:
        col = -col
    return col


# ---------------------------------------------------------------- background
def colored(rng, n_rows, alpha):
    L = 2 * NS
    w = rng.standard_normal((n_rows, L))
    F = np.fft.rfft(w, axis=1)
    f = np.fft.rfftfreq(L, 1 / FS)
    sh = 1.0 / np.maximum(f, 0.4) ** (alpha / 2)
    sh[f > 70] *= np.exp(-(f[f > 70] - 70) / 15)
    x = np.fft.irfft(F * sh, n=L, axis=1)[:, :NS]
    x -= x.mean(axis=1, keepdims=True)
    return x / (x.std(axis=1, keepdims=True) + 1e-12)


def spatial_chol(rng):
    ell = rng.uniform(1.5, 3.2)
    d = np.linalg.norm(POS[:, None] - POS[None], axis=-1)
    C = np.exp(-d / ell) + 1e-6 * np.eye(8)
    return np.linalg.cholesky(C)


def background(rng, cfg, chol, rhythm):
    alpha = rng.uniform(1.0, 1.7)
    x = chol @ colored(rng, 8, alpha) * _u(rng, cfg["bg_rms"])
    x += colored(rng, 1, rng.uniform(0.8, 1.5)) * _u(rng, cfg["ref_rms"])   # shared reference
    if rhythm is not None and rng.random() < cfg["rhythm_prob"]:
        f0, topo = rhythm
        env = np.zeros(NS)
        for _ in range(rng.integers(1, 4)):
            c = rng.uniform(0, 5)
            wdt = rng.uniform(0.5, 2.0)
            env += np.clip(np.cos(np.pi * (T - c) / wdt), 0, None) ** 2 * (np.abs(T - c) < wdt / 2)
        f = f0 + rng.uniform(-0.4, 0.4) + 0.3 * np.sin(2 * np.pi * T / rng.uniform(2, 6))
        ph = 2 * np.pi * np.cumsum(f) / FS + rng.uniform(0, 2 * np.pi)
        x += np.outer(topo, env * np.sin(ph)) * _u(rng, cfg["rhythm_amp"])
    return x


# ---------------------------------------------------------------- artifacts
def artifacts(rng, cfg, pulse):
    a = np.zeros((8, NS))
    if rng.random() < cfg["blink_prob"]:
        for _ in range(rng.integers(1, 3)):
            c = rng.uniform(-0.1, 5.1)
            wd = rng.uniform(0.25, 0.45)
            bump = np.where(np.abs(T - c) < wd / 2, 0.5 * (1 + np.cos(2 * np.pi * (T - c) / wd)), 0.0)
            topo = np.array([1.0, 0.45, 0.15, 0.05] * 2) * rng.uniform(0.85, 1.15, 8)
            a += np.outer(topo, bump) * _u(rng, cfg["blink_amp"])
    if rng.random() < cfg["saccade_prob"]:
        c = rng.uniform(0.2, 4.0)
        dur = rng.uniform(0.3, 1.2)
        st = 1 / (1 + np.exp(-(T - c) / 0.01)) - 1 / (1 + np.exp(-(T - c - dur) / 0.01))
        topo = np.array([1.0, 0.4, 0.1, 0.0, -1.0, -0.4, -0.1, 0.0]) * rng.choice([-1, 1])
        a += np.outer(topo, st) * rng.uniform(20, 70)
    if pulse is not None and rng.random() < cfg["pulse_prob"]:
        period, topo, amp, sq = pulse
        t0 = rng.uniform(0, period)
        beats = np.arange(t0 - period, 5.0 + period, period)
        beats = beats + rng.normal(0, 0.02 * period, beats.shape)
        tr = np.zeros(NS)
        for b in beats:
            u = T - b
            tr += (-0.4 * np.exp(-0.5 * ((u + 0.015) / sq) ** 2) + np.exp(-0.5 * (u / sq) ** 2)
                   - 0.35 * np.exp(-0.5 * ((u - 0.02) / sq) ** 2)
                   + 0.25 * np.exp(-0.5 * ((u - 0.25) / 0.04) ** 2))
        a += np.outer(topo, tr) * amp
    if rng.random() < cfg["muscle_prob"]:
        for _ in range(rng.integers(1, 3)):
            leads = rng.choice([1, 2, 5, 6, 0, 4], size=rng.integers(1, 4), replace=False)
            c = rng.uniform(0, 5)
            wd = rng.uniform(0.2, 1.5)
            env = np.clip(np.cos(np.pi * (T - c) / wd), 0, None) * (np.abs(T - c) < wd / 2)
            w = rng.standard_normal((len(leads), NS))
            F = np.fft.rfft(w, axis=1)
            f = np.fft.rfftfreq(NS, 1 / FS)
            F[:, (f < 25)] = 0
            hf = np.fft.irfft(F, n=NS, axis=1)
            hf /= hf.std(axis=1, keepdims=True) + 1e-12
            a[leads] += hf * env * _u(rng, cfg["muscle_rms"])
    if rng.random() < cfg["pop_prob"]:
        for _ in range(rng.integers(1, 3)):
            ld = rng.integers(0, 8)
            c = rng.uniform(0.1, 4.9)
            amp = _u(rng, cfg["pop_amp"]) * rng.choice([-1, 1])
            if rng.random() < 0.5:   # electrode pop: jump with exponential recovery
                tau = rng.uniform(0.15, 1.5)
                a[ld] += amp * np.where(T >= c, np.exp(-(T - c) / tau), 0.0)
            else:                    # sustained jump
                a[ld] += amp * 0.6 * (T >= c)
    return a


# ---------------------------------------------------------------- targets
def _events_for_epoch(rng, cfg, kind):
    """Return list of (side, center, amp) for an active epoch."""
    pats = cfg["patterns"]
    names = list(pats)
    pr = np.array([pats[k] for k in names], float)
    pat = names[rng.choice(len(names), p=pr / pr.sum())]
    lo, hi = (cfg["weak_amp"] if kind == "weak" else cfg["strong_amp"])

    def center():
        if rng.random() < cfg["edge_prob"]:
            return rng.choice([rng.uniform(-0.12, 0.05), rng.uniform(4.9, 5.03)])
        return rng.uniform(0.15, 4.6)

    def burst(side, c0):
        out = [(side, c0, rng.uniform(lo, hi))]
        for _ in range(rng.integers(1, 3)):
            c0 = c0 + rng.uniform(*cfg["burst_gap"])
            out.append((side, c0, rng.uniform(lo, hi) * rng.uniform(0.6, 1.0)))
        return out

    side = int(rng.integers(0, 2))
    if pat == "single":
        ev = [(side, center(), rng.uniform(lo, hi))]
        if rng.random() < 0.3:
            ev.append((int(rng.integers(0, 2)), center(), rng.uniform(lo, hi)))
    elif pat == "bilateral":
        c = rng.uniform(0.15, 4.6)
        dl = rng.uniform(-cfg["sync_delay"], cfg["sync_delay"])
        ev = [(0, c, rng.uniform(lo, hi)), (1, c + dl, rng.uniform(lo, hi))]
    elif pat == "burst":
        ev = burst(side, rng.uniform(0.15, 4.0))
    else:
        ev = burst(side, rng.uniform(0.15, 4.0)) + [(1 - side, center(), rng.uniform(lo, hi))]
    return ev


def synth_targets(rng, ev, mparams, jscale):
    y = np.zeros((2, NS))
    for side, c, amp in ev:
        p = jitter_params(mparams[side], rng, jscale)
        y[side] += amp * waveform(T - c, p)
    return y


# ---------------------------------------------------------------- subject
def make_subject(regime_idx, subject_idx, B=16, master=MASTER, force_inactive=False):
    name, over = REGIMES[regime_idx]
    cfg = dict(BASE)
    cfg.update(over)
    rng = np.random.default_rng([master, regime_idx, subject_idx])
    mparams = [morph_params(rng), morph_params(rng)]
    proto = np.stack([prototype_row(mparams[0]), prototype_row(mparams[1])])
    maps = np.stack([nominal_column(rng, 0, cfg), nominal_column(rng, 1, cfg)], axis=1)
    # actual sensitivities differ from calibration
    m_act = maps * (1 + rng.normal(0, cfg["map_err"], maps.shape)) + rng.normal(0, cfg["map_err"] * 0.3, maps.shape)
    lead_gain = 1 + rng.normal(0, cfg["gain_sd"], 8)
    chol = spatial_chol(rng)
    rtopo = np.array([0.3, 0.5, 0.85, 1.0] * 2) * rng.uniform(0.7, 1.2, 8)
    rhythm = (rng.uniform(8.0, 12.0), rtopo)
    pulse = (rng.uniform(0.6, 1.05), rng.normal(0, 1, 8), _u(rng, cfg["pulse_amp"]), rng.uniform(0.006, 0.01))
    pulse = (pulse[0], pulse[1] / np.abs(pulse[1]).max(), pulse[2], pulse[3])

    all_inactive = force_inactive or (cfg["all_inactive_subject"] and subject_idx == 7)
    n_in, n_wk = cfg["n_inactive"], cfg["n_weak"]
    kinds = ["inactive"] * n_in + ["weak"] * n_wk + ["strong"] * (B - n_in - n_wk)
    kinds = kinds[:B]
    if all_inactive:
        kinds = ["inactive"] * B
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]

    Y = np.zeros((B, 2, NS))
    X = np.zeros((B, 8, NS))
    for b, kind in enumerate(kinds):
        if kind != "inactive":
            for _ in range(40):
                ev = _events_for_epoch(rng, cfg, kind)
                y = synth_targets(rng, ev, mparams, cfg["morph_jitter"])
                m = np.abs(y).max()
                if m <= 1e-9:
                    continue
                if kind == "weak":
                    if m > 52.0:
                        y *= rng.uniform(0.6, 0.98) * 52.0 / m
                    if np.abs(y).max() < 9.0:
                        continue
                else:
                    if m <= 52.0:
                        y *= rng.uniform(1.08, 1.6) * 52.0 / m
                    if np.abs(y).max() > 115.0:
                        y *= 115.0 / np.abs(y).max()
                break
            Y[b] = y
        drift = 1 + cfg["gain_drift"] * rng.uniform(-1, 1, 8)[:, None] * (T[None] / 5 - 0.5)
        x = m_act @ Y[b] + background(rng, cfg, chol, rhythm) + artifacts(rng, cfg, pulse)
        x = x * lead_gain[:, None] * drift
        if rng.random() < cfg["contact_prob"]:
            for _ in range(rng.integers(1, 3)):
                ld = rng.integers(0, 8)
                a0 = rng.uniform(-0.5, 4.0)
                a1 = a0 + rng.uniform(0.6, 5.5)
                ramp = np.clip(np.minimum(T - a0, a1 - T) / 0.03, 0, 1)
                k = rng.uniform(0.0, 0.25)
                x[ld] = x[ld] * (1 - ramp * (1 - k)) + ramp * rng.normal(0, 1.0, NS)
        X[b] = np.clip(x, -240.0, 240.0)
    return dict(name=name, X=X, Y=Y, maps=maps.astype(np.float64),
                proto=proto.astype(np.float64), kinds=kinds)
