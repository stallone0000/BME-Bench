"""Independent hidden phantom: two-scan EEG/BOLD subjects for the fixed instrument.

All generation is float64 numpy with explicit PCG64 seeds; outputs are float32.
"""
import math
import numpy as np

FS = 200
N_EL = 26
N_SRC = 8
HRF_LEN = 16
N_CAL = 375
N_QRY = 435

BASE = dict(
    white=1.2, pink=2.0,                       # background noise (uV)
    mains=4.0, mains_df=0.03,                  # mains amplitude (uV), freq jitter (Hz)
    pops_per_min=0.6, pop_amp=(80., 250.),     # electrode pops
    muscle_per_min=0.8, muscle_amp=(6., 18.),  # localized muscle bursts
    contact_per_min=0.3, contact_amp=(4., 10.),
    sev_prob=0.0, sev_k=(2, 3), sev_amp=(40., 120.),
    lost_prob=0.01, lost_runs_per_min=0.5, lost_cap=4,
    ref_band=3.0, front_band=1.5, pulse_amp=6.0, blink_amp=(60., 120.),
    place=0.015, gain_drift=0.04,
    phase_sigma=0.035, k_rest=0.35, k_task=0.05,
    task_frac_cal=0.35, task_frac_qry=0.35,
    alpha_db=0.0,                              # source alpha level shift (log units)
    bold_noise=0.035, bold_rho=0.6,
    query_artifact_scale=1.0,
)

REGIMES = [
    ("nominal", {}),
    ("lost_channels", dict(lost_prob=0.05, lost_runs_per_min=3.0, lost_cap=6)),
    ("severe_multi_electrode", dict(sev_prob=0.30, sev_k=(2, 4))),
    ("inband_nuisance", dict(ref_band=12.0, front_band=6.0, pulse_amp=18.0, blink_amp=(120., 250.))),
    ("muscle_beta", dict(muscle_per_min=5.0, muscle_amp=(10., 30.))),
    ("drift_placement", dict(place=0.035, gain_drift=0.15)),
    ("low_snr", dict(white=3.0, pink=5.0, alpha_db=-0.35)),
    ("fast_coupling", dict(phase_sigma=0.07, k_rest=0.5, k_task=0.0)),
    ("state_shift", dict(task_frac_cal=0.12, task_frac_qry=0.65)),
    ("interference_shift", dict(query_artifact_scale=2.2, sev_prob=0.0, lost_prob=0.02)),
    ("mains_transients", dict(mains=40.0, mains_df=0.12, pops_per_min=6.0)),
    ("combined", dict(lost_prob=0.025, sev_prob=0.12, ref_band=7.0, muscle_per_min=2.5,
                      gain_drift=0.08, place=0.025, white=2.0, mains=12.0, pops_per_min=2.0)),
]
SUBJECTS_PER_REGIME = 5
MASTER_SEED = 0x5EED_B333


def _smooth(rng, n, tau_samples, unit=True):
    """Gaussian-correlated noise on n samples with correlation length tau_samples."""
    m = 1 << int(math.ceil(math.log2(n + 6 * tau_samples + 8)))
    w = rng.standard_normal(m)
    f = np.fft.rfftfreq(m)
    k = np.exp(-0.5 * (2 * np.pi * f * tau_samples) ** 2)
    x = np.fft.irfft(np.fft.rfft(w) * k, m)[:n]
    if unit:
        x = (x - x.mean()) / (x.std() + 1e-12)
    return x


def _bandnoise(rng, n, lo, hi, fs=FS):
    m = 1 << int(math.ceil(math.log2(n + 16)))
    spec = np.fft.rfft(rng.standard_normal(m))
    f = np.fft.rfftfreq(m, 1.0 / fs)
    # smooth (raised-cosine) edges, 1 Hz
    g = np.clip((f - (lo - 0.5)) / 1.0, 0, 1) * np.clip(((hi + 0.5) - f) / 1.0, 0, 1)
    g = np.sin(0.5 * np.pi * g) ** 2
    x = np.fft.irfft(spec * g, m)[:n]
    return x / (x.std() + 1e-12)


def _pink(rng, n, shape):
    m = 1 << int(math.ceil(math.log2(n + 16)))
    spec = np.fft.rfft(rng.standard_normal(shape + (m,)), axis=-1)
    f = np.fft.rfftfreq(m, 1.0 / FS)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), m, axis=-1)[..., :n]
    return x / (x.std(axis=-1, keepdims=True) + 1e-12)


def _electrodes():
    """Deterministic 26-site upper-hemisphere montage (unit sphere)."""
    pts = []
    i = 0
    golden = math.pi * (3 - math.sqrt(5))
    n_tot = 60
    while len(pts) < N_EL:
        z = 1 - (i + 0.5) / n_tot * 2
        r = math.sqrt(max(0.0, 1 - z * z))
        th = golden * i
        if z > 0.08:
            pts.append((r * math.cos(th), r * math.sin(th), z))
        i += 1
    return np.array(pts)


EL0 = _electrodes()


def _lead(el, src_pos, src_ori, pol):
    d = el[:, None, :] - src_pos[None, :, :]
    r = np.linalg.norm(d, axis=-1)
    v = np.einsum("csk,sk->cs", d, src_ori) / r ** 3
    return v * pol[None, :]


def _nuisance_patterns(el, ref_jit):
    ref = 1.0 + ref_jit
    front = np.exp(-np.sum((el - np.array([0.95, 0.0, 0.25])) ** 2, 1) / 0.35)
    front /= np.abs(front).max()
    hp = np.array([-0.35, 0.05, -0.9])
    d = el - hp
    pulse = (d @ np.array([0.2, 0.3, 1.0])) / np.linalg.norm(d, axis=1) ** 3
    pulse = pulse - pulse.mean()
    pulse /= np.abs(pulse).max()
    return np.stack([ref, front, pulse], 1)


def _hrf(peak, under_ratio, under_lag, disp):
    lags = np.arange(1, HRF_LEN + 1) - 0.5
    def g(t, pk, sc):
        a = pk / sc + 1.0
        return np.where(t > 0, (t / pk) ** (a - 1) * np.exp(-(t - pk) / sc), 0.0)
    pos = g(lags, peak, disp)
    neg = g(lags, peak + under_lag, disp * 1.3)
    pos /= pos.sum()
    neg /= neg.sum()
    h = pos - under_ratio * neg
    return h


def _blocks(rng, n_sec, frac):
    s = np.zeros(n_sec)
    t = int(rng.integers(5, 25))
    on = rng.random() < frac
    while t < n_sec:
        L = int(rng.integers(18, 42)) if on else int(rng.integers(int(18 * (1 - frac) / max(frac, 0.05)) // 2 + 8,
                                                                    int(42 * (1 - frac) / max(frac, 0.05)) // 2 + 20))
        if on:
            s[t:t + L] = 1
        t += L
        on = not on
    return s


def subject_params(rng):
    el = EL0 + 0.02 * rng.standard_normal(EL0.shape)
    el /= np.linalg.norm(el, axis=1, keepdims=True)
    ang = 2 * np.pi * np.arange(N_SRC) / N_SRC + rng.uniform(0, 2 * np.pi)
    src = np.stack([0.55 * np.cos(ang), 0.55 * np.sin(ang), 0.35 + 0.0 * ang], 1)
    src += 0.03 * rng.standard_normal(src.shape)
    ori = src / np.linalg.norm(src, axis=1, keepdims=True) + 0.25 * rng.standard_normal(src.shape)
    ori /= np.linalg.norm(ori, axis=1, keepdims=True)
    pol = np.array([1, -1, 1, 1, -1, 1, -1, -1], float)
    L = _lead(el, src, ori, pol)
    scale = 0.9 / np.abs(L).mean(0)
    L = L * scale
    ref_jit = 0.04 * rng.standard_normal(N_EL)
    Nn = _nuisance_patterns(el, ref_jit)
    p = dict(el=el, src=src, ori=ori, pol=pol, lscale=scale, L=L, N=Nn, ref_jit=ref_jit)
    p["hrf"] = np.stack([_hrf(rng.uniform(4.2, 6.3), rng.uniform(0.2, 0.45), rng.uniform(5.5, 8.0),
                              rng.uniform(0.8, 1.2)) for _ in range(N_SRC)])
    p["kp"] = rng.uniform(1.1, 1.9, N_SRC)
    p["ks"] = rng.uniform(0.9, 1.6, N_SRC)
    p["bp"] = rng.uniform(-0.45, 0.35, N_SRC)
    p["bs"] = rng.uniform(-0.35, 0.45, N_SRC)
    p["mua"] = np.log(rng.uniform(9.0, 15.0, N_SRC))
    p["mub"] = np.log(rng.uniform(3.5, 6.5, N_SRC))
    p["fa"] = rng.uniform(9.0, 11.6)
    p["wa"] = rng.uniform(0.4, 1.0, N_SRC)
    p["wb"] = rng.uniform(0.3, 0.9, N_SRC)
    return p


def _true_geometry(rng, p, cfg):
    el = p["el"] + cfg["place"] * rng.standard_normal(p["el"].shape)
    el /= np.linalg.norm(el, axis=1, keepdims=True)
    L = _lead(el, p["src"], p["ori"], p["pol"]) * p["lscale"][None, :]
    Nn = _nuisance_patterns(el, p["ref_jit"])
    return L, Nn, el


def _scan(rng, p, cfg, n_sec, task_frac, art_scale):
    n = n_sec * FS
    t = np.arange(n) / FS
    state = _blocks(rng, n_sec, task_frac)
    st10 = np.repeat(state, 10)
    st10 = np.convolve(st10, np.ones(15) / 15, mode="same")     # ~1.5 s transitions
    # --- latent source dynamics on a 10 Hz grid
    n10 = n_sec * 10
    la = np.zeros((N_SRC, n10))
    lb = np.zeros((N_SRC, n10))
    for j in range(N_SRC):
        la[j] = p["mua"][j] + cfg["alpha_db"] + 0.33 * _smooth(rng, n10, 25) - 0.75 * p["wa"][j] * st10
        lb[j] = p["mub"][j] + 0.30 * _smooth(rng, n10, 20) + 0.6 * p["wb"][j] * st10
    dfreq = np.stack([cfg["phase_sigma"] * _smooth(rng, n10, 35) for _ in range(N_SRC)])
    theta = np.zeros((N_SRC, n10))
    th = rng.uniform(-np.pi, np.pi, N_SRC)
    dt = 0.1
    for k in range(n10):
        K = cfg["k_rest"] * (1 - st10[k]) + cfg["k_task"] * st10[k]
        coup = np.sin(np.roll(th, -1) - th) + np.sin(np.roll(th, 1) - th)
        th = th + dt * (2 * np.pi * dfreq[:, k] + K * coup)
        theta[:, k] = th
    t10 = np.arange(n10) / 10.0
    A = np.exp(np.stack([np.interp(t, t10, la[j]) for j in range(N_SRC)]))
    B = np.exp(np.stack([np.interp(t, t10, lb[j]) for j in range(N_SRC)]))
    TH = np.stack([np.interp(t, t10, theta[j]) for j in range(N_SRC)])
    alpha = A * np.cos(2 * np.pi * p["fa"] * t[None, :] + TH)
    beta = B * np.stack([_bandnoise(rng, n, 15.0, 26.0) for _ in range(N_SRC)])
    S = alpha + beta
    # --- neural inputs per second (before mixing / contamination)
    seg = lambda x: x.reshape(x.shape[0], n_sec, FS)
    up = seg(np.cos(TH - np.roll(TH, -1, axis=0))).mean(-1)
    ra = np.sqrt((seg(alpha) ** 2).mean(-1))
    rb = np.sqrt((seg(beta) ** 2).mean(-1))
    us = (np.log(rb) - p["mub"][:, None]) - (np.log(ra) - p["mua"][:, None] + 0.5 * math.log(2.0))
    # --- drives for frames i = 0..n_sec-16 (windows patches i..i+15)
    nf = n_sec - (HRF_LEN - 1)
    dp = np.zeros((nf, N_SRC))
    ds = np.zeros((nf, N_SRC))
    for j in range(N_SRC):
        hrev = p["hrf"][j][::-1]        # weight for patch i+m is h[16-m]
        Wp = np.lib.stride_tricks.sliding_window_view(up[j], HRF_LEN)
        Ws = np.lib.stride_tricks.sliding_window_view(us[j], HRF_LEN)
        dp[:, j] = p["kp"][j] * (Wp @ hrev) + p["bp"][j]
        ds[:, j] = p["ks"][j] * (Ws @ hrev) + p["bs"][j]
    # --- scalp mixing
    Lt, Nt, el = _true_geometry(rng, p, cfg)
    X = Lt @ S
    # nuisance fields
    a_s = art_scale
    ref = 10.0 * _smooth(rng, n, 20 * FS) + cfg["ref_band"] * a_s * (0.6 + 0.4 * _smooth(rng, n, 3 * FS)) * \
        np.cos(2 * np.pi * rng.uniform(8.5, 12.5) * t + 0.3 * np.cumsum(_smooth(rng, n, FS)) / FS)
    front = np.zeros(n)
    for _ in range(int(n_sec / 60 * 14)):
        c = rng.uniform(0, n_sec)
        front += rng.uniform(*cfg["blink_amp"]) * np.exp(-0.5 * ((t - c) / 0.12) ** 2)
    front += cfg["front_band"] * a_s * _bandnoise(rng, n, 17.0, 23.0) * (0.5 + 0.5 * np.abs(_smooth(rng, n, 2 * FS)))
    hr = rng.uniform(1.0, 1.35)
    beat_phase = 2 * np.pi * hr * t + 0.4 * np.cumsum(_smooth(rng, n, 5 * FS)) / FS
    tb = np.mod(beat_phase, 2 * np.pi) / (2 * np.pi * hr)
    pulse = cfg["pulse_amp"] * a_s * (np.exp(-0.5 * ((tb - 0.05) / 0.012) ** 2) - 0.35 * np.exp(-0.5 * ((tb - 0.09) / 0.02) ** 2))
    F = np.stack([ref, front, pulse])
    X = X + Nt @ F
    # channel gain drift
    G = 1.0 + cfg["gain_drift"] * np.stack([_smooth(rng, n, 40 * FS) for _ in range(N_EL)])
    X = X * G
    # background noise
    X = X + cfg["white"] * a_s * rng.standard_normal((N_EL, n)) + cfg["pink"] * a_s * _pink(rng, n, (N_EL,))
    # mains
    fm = (50.0 if rng.random() < 0.5 else 60.0) + rng.uniform(-cfg["mains_df"], cfg["mains_df"])
    mamp = cfg["mains"] * a_s * rng.uniform(0.2, 1.0, N_EL)[:, None] * (1 + 0.3 * _smooth(rng, n, 30 * FS))[None, :]
    X = X + mamp * np.sin(2 * np.pi * fm * t + rng.uniform(0, 2 * np.pi, N_EL)[:, None])
    # pops (transients)
    for _ in range(int(rng.poisson(cfg["pops_per_min"] * a_s * n_sec / 60))):
        c = int(rng.integers(N_EL)); s0 = int(rng.integers(n))
        tau = rng.uniform(0.15, 0.8) * FS
        L_ = min(n - s0, int(6 * tau))
        X[c, s0:s0 + L_] += rng.choice([-1, 1]) * rng.uniform(*cfg["pop_amp"]) * np.exp(-np.arange(L_) / tau)
    # localized muscle bursts (temporal sites)
    lateral = np.argsort(np.abs(el[:, 2]))[:12]
    for _ in range(int(rng.poisson(cfg["muscle_per_min"] * a_s * n_sec / 60))):
        c0 = int(rng.choice(lateral))
        d = np.linalg.norm(el - el[c0], axis=1)
        nb = np.argsort(d)[:int(rng.integers(1, 4))]
        dur = int(rng.uniform(0.8, 4.0) * FS); s0 = int(rng.integers(0, n - dur))
        env = np.sin(np.pi * np.arange(dur) / dur) ** 0.5
        amp = rng.uniform(*cfg["muscle_amp"])
        for c in nb:
            X[c, s0:s0 + dur] += amp * env * _bandnoise(rng, dur, 20.0, 90.0)
    # contact interference
    for _ in range(int(rng.poisson(cfg["contact_per_min"] * a_s * n_sec / 60))):
        c = int(rng.integers(N_EL))
        dur = int(rng.uniform(4.0, 15.0) * FS); s0 = int(rng.integers(0, n - dur))
        X[c, s0:s0 + dur] += 150.0 * _smooth(rng, dur, FS // 2) + rng.uniform(*cfg["contact_amp"]) * rng.standard_normal(dur)
    # severe simultaneous corruption of a minority of electrodes in whole patches
    P = X.reshape(N_EL, n_sec, FS).transpose(1, 0, 2).copy()
    sev = cfg["sev_prob"] * min(a_s, 1.5)
    for s in range(n_sec):
        if rng.random() < sev:
            k = int(rng.integers(cfg["sev_k"][0], cfg["sev_k"][1] + 1))
            cs = rng.choice(N_EL, k, replace=False)
            for c in cs:
                amp = rng.uniform(*cfg["sev_amp"])
                P[s, c] += amp * (0.6 * rng.standard_normal(FS) + 0.8 * np.sin(2 * np.pi * rng.uniform(7, 27) * np.arange(FS) / FS
                                                                          + rng.uniform(0, 6.3)))
    # lost channels
    lost = rng.random((n_sec, N_EL)) < cfg["lost_prob"] * a_s
    for _ in range(int(rng.poisson(cfg["lost_runs_per_min"] * a_s * n_sec / 60))):
        c = int(rng.integers(N_EL)); s0 = int(rng.integers(n_sec)); L_ = int(rng.integers(2, 12))
        lost[s0:s0 + L_, c] = True
    for s in range(n_sec):
        idx = np.flatnonzero(lost[s])
        if len(idx) > cfg["lost_cap"]:
            keep = rng.choice(idx, cfg["lost_cap"], replace=False)
            lost[s] = False
            lost[s, keep] = True
    P[lost] = 0.0
    return P.astype(np.float32), dp, ds, dict(state=state, lost=lost)


def make_case(regime_idx, subj_idx):
    name, over = REGIMES[regime_idx]
    cfg = dict(BASE); cfg.update(over)
    ss = np.random.SeedSequence([MASTER_SEED, regime_idx, subj_idx])
    r_subj, r_cal, r_qry, r_noise = [np.random.default_rng(s) for s in ss.spawn(4)]
    p = subject_params(r_subj)
    cal_scale = 1.0
    qry_scale = cfg["query_artifact_scale"]
    if name == "interference_shift":
        cal_scale = 0.6
    cal, dp_c, ds_c, _ = _scan(r_cal, p, cfg, N_CAL, cfg["task_frac_cal"], cal_scale)
    qry, dp_q, ds_q, _ = _scan(r_qry, p, cfg, N_QRY, cfg["task_frac_qry"], qry_scale)
    def ar_noise(nf):
        e = r_noise.standard_normal((nf, 32))
        z = np.zeros_like(e)
        z[0] = e[0]
        rho = cfg["bold_rho"]
        for i in range(1, nf):
            z[i] = rho * z[i - 1] + math.sqrt(1 - rho * rho) * e[i]
        return cfg["bold_noise"] * z
    return dict(name=name, cal=cal, qry=qry, lead=p["L"].astype(np.float32), nuisance=p["N"].astype(np.float32),
                drives_cal=(dp_c, ds_c), drives_qry=(dp_q, ds_q), noise_cal=ar_noise(N_CAL - 15), noise_qry=ar_noise(N_QRY - 15))
