"""Independent hidden 12-regime paced twelve-lead ECG workload generator."""
import numpy as np
from scipy.signal import lfilter
from utils import plant

FS = plant.FS
SUBJECTS_PER_REGIME = 24
BASE_SEED = 7102026

# Twelve distinct clinical/physical regimes calibrated strictly within CONTRACT.md.
REGIME_SPECS = [
    dict(
        name="nominal_paced_reference",
        rho=(0.955, 0.970), sigma=(0.0235, 0.0310), hetero=1.35, jitter=0.075,
        step_p=0.14, step_amp=(0.15, 0.45), burst_p=0.45, drop_limb=1, drop_prec=1,
        bpm=(58.0, 88.0), nonstat=2.0, d_scale=0.25, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.20, prior_w=0.10,
    ),
    dict(
        name="high_rho_baseline_drift",
        rho=(0.980, 0.988), sigma=(0.0270, 0.0355), hetero=1.40, jitter=0.085,
        step_p=0.16, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(56.0, 90.0), nonstat=3.0, d_scale=0.28, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.22, prior_w=0.12,
    ),
    dict(
        name="low_rho_broadband",
        rho=(0.905, 0.935), sigma=(0.0175, 0.0230), hetero=1.35, jitter=0.085,
        step_p=0.14, step_amp=(0.15, 0.45), burst_p=0.40, drop_limb=1, drop_prec=1,
        bpm=(58.0, 92.0), nonstat=2.0, d_scale=0.26, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.22, prior_w=0.12,
    ),
    dict(
        name="large_trigger_jitter",
        rho=(0.960, 0.975), sigma=(0.0235, 0.0310), hetero=1.35, jitter=0.152,
        step_p=0.16, step_amp=(0.15, 0.45), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(56.0, 94.0), nonstat=3.0, d_scale=0.28, w_qrs=0.88, p_scale=0.90,
        t_scale=0.90, prior_c=0.25, prior_w=0.12,
    ),
    dict(
        name="abrupt_steps_and_bursts",
        rho=(0.960, 0.978), sigma=(0.0220, 0.0295), hetero=1.35, jitter=0.095,
        step_p=0.36, step_amp=(0.20, 0.68), burst_p=0.70, drop_limb=1, drop_prec=1,
        bpm=(56.0, 92.0), nonstat=3.0, d_scale=0.28, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.22, prior_w=0.12,
    ),
    dict(
        name="limb_lead_heavy_dropout",
        rho=(0.960, 0.976), sigma=(0.0230, 0.0305), hetero=1.80, jitter=0.095,
        step_p=0.16, step_amp=(0.15, 0.45), burst_p=0.50, drop_limb=2, drop_prec=1,
        bpm=(56.0, 92.0), nonstat=3.0, d_scale=0.28, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.22, prior_w=0.12,
    ),
    dict(
        name="precordial_heteroscedastic",
        rho=(0.960, 0.978), sigma=(0.0220, 0.0295), hetero=3.00, jitter=0.095,
        step_p=0.16, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=2,
        bpm=(56.0, 92.0), nonstat=3.0, d_scale=0.28, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.22, prior_w=0.12,
    ),
    dict(
        name="wide_nonstationary_hr",
        rho=(0.960, 0.976), sigma=(0.0230, 0.0305), hetero=1.40, jitter=0.105,
        step_p=0.16, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(48.0, 102.0), nonstat=12.0, d_scale=0.30, w_qrs=0.92, p_scale=0.90,
        t_scale=0.90, prior_c=0.24, prior_w=0.12,
    ),
    dict(
        name="strong_challenge_remodeling",
        rho=(0.960, 0.976), sigma=(0.0235, 0.0310), hetero=1.40, jitter=0.105,
        step_p=0.16, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(56.0, 92.0), nonstat=4.0, d_scale=0.44, w_qrs=0.92, p_scale=0.90,
        t_scale=1.00, prior_c=0.24, prior_w=0.13,
    ),
    dict(
        name="sharp_ventricular_slew",
        rho=(0.960, 0.976), sigma=(0.0235, 0.0310), hetero=1.40, jitter=0.105,
        step_p=0.16, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(56.0, 94.0), nonstat=4.0, d_scale=0.30, w_qrs=0.68, p_scale=0.90,
        t_scale=0.90, prior_c=0.24, prior_w=0.13,
    ),
    dict(
        name="weak_atrial_prominent_t",
        rho=(0.962, 0.978), sigma=(0.0235, 0.0310), hetero=1.45, jitter=0.095,
        step_p=0.18, step_amp=(0.15, 0.50), burst_p=0.50, drop_limb=1, drop_prec=1,
        bpm=(56.0, 92.0), nonstat=4.0, d_scale=0.28, w_qrs=0.92, p_scale=0.50,
        t_scale=1.18, prior_c=0.24, prior_w=0.13,
    ),
    dict(
        name="compound_biased_prior",
        rho=(0.968, 0.982), sigma=(0.0220, 0.0295), hetero=2.20, jitter=0.135,
        step_p=0.26, step_amp=(0.18, 0.60), burst_p=0.60, drop_limb=2, drop_prec=2,
        bpm=(50.0, 100.0), nonstat=9.0, d_scale=0.38, w_qrs=0.84, p_scale=0.80,
        t_scale=1.00, prior_c=0.36, prior_w=0.17,
    ),
]


def _make_u(rng):
    u_pos = np.sort(rng.uniform(0.14, 0.96, 5))
    for k in range(1, 5):
        if u_pos[k] - u_pos[k - 1] < 0.06:
            u_pos[k] = min(0.99, u_pos[k - 1] + 0.06)
    u_neg = np.sort(-rng.uniform(0.14, 0.96, 5))
    for k in range(1, 5):
        if u_neg[k] - u_neg[k - 1] < 0.06:
            u_neg[k] = min(-0.04, u_neg[k - 1] + 0.06)
    sp, sn = float(u_pos.sum()), float(-u_neg.sum())
    if sp > sn:
        u_pos = u_pos * (sn / sp)
    else:
        u_neg = u_neg * (sp / sn)
    u = np.concatenate([u_neg, u_pos]).astype(np.float64)
    u -= u.mean()
    mx = float(np.max(np.abs(u)))
    if mx > 0.99:
        u *= 0.98 / mx
    rng.shuffle(u)
    assert np.sum(u < 0.0) == 5 and np.sum(u > 0.0) == 5
    assert abs(float(u.mean())) < 1e-12
    assert float(np.max(np.abs(u))) <= 1.0
    assert len(np.unique(np.round(u, 10))) == 10
    return u


def _make_phase(rng, n_beats, bpm_range, nonstat):
    dt = 1.0 / float(FS)
    t_idx = np.arange(300, dtype=np.float64)
    phases = np.zeros((n_beats, 300), dtype=np.float64)
    for i in range(n_beats):
        bpm0 = rng.uniform(bpm_range[0], bpm_range[1])
        tau = (t_idx[:-1] - 100.0) / 200.0
        slope = rng.uniform(-nonstat, nonstat)
        amp = rng.uniform(-0.5 * nonstat, 0.5 * nonstat)
        freq = rng.uniform(0.6, 1.8)
        ph0 = rng.uniform(0.0, 2.0 * np.pi)
        bpm_t = np.clip(
            bpm0 + slope * tau + amp * np.sin(2.0 * np.pi * freq * tau + ph0),
            46.5, 103.5,
        )
        dphi = (2.0 * np.pi * bpm_t / 60.0) * dt
        p = np.zeros(300, dtype=np.float64)
        p[1:] = np.cumsum(dphi)
        p -= p[100]
        phases[i] = p
    rates_bpm = np.diff(phases, axis=-1) * FS * 60.0 / (2.0 * np.pi)
    assert np.all(rates_bpm >= 45.0) and np.all(rates_bpm <= 105.0)
    assert np.all(phases[:, 100] == 0.0)
    return phases


def _make_jitter(rng, u, max_j):
    j = rng.normal(0.0, max_j * 0.72, len(u))
    X = np.column_stack([np.ones(len(u)), u])
    j -= X @ np.linalg.lstsq(X, j, rcond=None)[0]
    mx = float(np.max(np.abs(j)))
    if mx > max_j:
        j *= (max_j * 0.96) / mx
    j -= X @ np.linalg.lstsq(X, j, rcond=None)[0]
    if float(np.max(np.abs(j))) > 0.158:
        j *= 0.155 / float(np.max(np.abs(j)))
    assert abs(float(j.sum())) < 1e-12
    assert abs(float(np.dot(j, u))) < 1e-12
    assert float(np.max(np.abs(j))) <= 0.16
    return j.astype(np.float64)


def generate_subject(regime_idx, subject_idx):
    """Deterministically generate one hidden subject strictly complying with CONTRACT.md."""
    spec = REGIME_SPECS[regime_idx]
    seed = BASE_SEED + regime_idx * 1009 + subject_idx * 37
    probe_seed = 900000 + regime_idx * 1009 + subject_idx * 37
    rng = np.random.default_rng(seed)

    nom_w = np.array([0.185, 0.078, 0.092, 0.078, 0.305], dtype=np.float64)
    nom_w *= rng.uniform(0.92, 1.08, 5)
    nom_w[1:4] *= spec["w_qrs"]
    if spec["t_scale"] > 1.12:
        nom_w[4] *= 1.14
    nom_w = np.clip(nom_w, 0.048, 0.41)

    nom_c = np.array([-0.98, -0.24, 0.0, 0.25, 1.52], dtype=np.float64)
    nom_c += rng.uniform(-0.06, 0.06, 5)
    nom_c[2] = rng.uniform(-0.03, 0.03)
    if nom_c[2] - nom_c[1] < 0.20:
        nom_c[1] = nom_c[2] - 0.20
    if nom_c[3] - nom_c[2] < 0.20:
        nom_c[3] = nom_c[2] + 0.20

    pw = spec["prior_w"]
    w = np.clip(nom_w * rng.uniform(1.0 - pw, 1.0 + pw, 5), 0.038, 0.48)
    pc = spec["prior_c"]
    c = nom_c + rng.uniform(-pc, pc, 5) * nom_w
    ds = spec["d_scale"]
    d = rng.uniform(-ds, ds, 5) * nom_w

    for k in range(4):
        gap = (c[k + 1] - c[k]) - abs(d[k + 1] - d[k])
        if gap < 0.065:
            scale = max(0.0, (c[k + 1] - c[k] - 0.070) / (abs(d[k + 1] - d[k]) + 1e-12))
            d[k] *= min(1.0, scale)
            d[k + 1] *= min(1.0, scale)

    assert np.all(np.abs(c - nom_c) <= 0.40 * nom_w + 1e-12)
    assert np.all(np.abs(d) <= 0.50 * nom_w + 1e-12)
    assert np.all(np.abs(w - nom_w) <= 0.20 * nom_w + 1e-12)
    assert np.all((c[1:] - c[:-1]) - np.abs(d[1:] - d[:-1]) >= 0.045)
    assert np.all(np.abs(c) + np.abs(d) <= 2.95)
    assert np.all((w >= 0.035) & (w <= 0.50))

    base_v = np.array([
        [0.10, -0.08, 0.62, -0.13, 0.20],
        [0.13, -0.10, 0.92, -0.17, 0.27],
        [0.06, -0.04, 0.25, -0.82, -0.11],
        [0.08, -0.06, 0.52, -0.96, 0.26],
        [0.09, -0.08, 0.90, -0.64, 0.37],
        [0.10, -0.10, 1.12, -0.32, 0.34],
        [0.09, -0.11, 0.98, -0.16, 0.28],
        [0.08, -0.09, 0.80, -0.09, 0.21],
    ], dtype=np.float64)
    v_peak = base_v * rng.uniform(0.74, 1.26, (8, 5))
    v_peak[:, 0] *= spec["p_scale"]
    v_peak[:, 4] *= spec["t_scale"]
    if rng.random() < 0.35:
        v_peak[2, 4] *= -1.0

    omega0 = 7.5
    A = v_peak * omega0 / (w[None, :] ** 2)
    b_rel = 0.40 if spec["d_scale"] > 0.35 else 0.25
    B = A * rng.uniform(-b_rel, b_rel, (8, 5))
    if spec["d_scale"] > 0.35:
        B[:, 4] = A[:, 4] * rng.uniform(-1.25, 1.25, 8)
    ab_sum = np.abs(A) + np.abs(B)
    over = ab_sum > 4800.0
    if np.any(over):
        sc = 4800.0 / ab_sum[over]
        A[over] *= sc
        B[over] *= sc
    assert np.all(np.abs(A) + np.abs(B) <= 6000.0)

    eta_true = (c.copy(), d.copy(), w.copy(), A.copy(), B.copy())
    u_cal = _make_u(rng)
    phase_cal = _make_phase(rng, 10, spec["bpm"], spec["nonstat"])
    jitter = _make_jitter(rng, u_cal, spec["jitter"])

    u_q = np.array([
        rng.uniform(-0.96, -0.52),
        rng.uniform(-0.46, -0.08),
        rng.uniform(0.08, 0.46),
        rng.uniform(0.52, 0.96),
    ], dtype=np.float64)
    rng.shuffle(u_q)
    phase_q = _make_phase(rng, 4, spec["bpm"], spec["nonstat"])

    T_q = plant.render(eta_true, u_q, phase_q)
    mx_v = float(np.max(np.abs(T_q)))
    if mx_v > 3.6:
        sc = 3.4 / mx_v
        A = A * sc
        B = B * sc
        eta_true = (c.copy(), d.copy(), w.copy(), A.copy(), B.copy())
        T_q = plant.render(eta_true, u_q, phase_q)
    assert float(np.max(np.abs(T_q))) <= 5.0

    clean_cal = plant.render(eta_true, u_cal, phase_cal - jitter[:, None])
    rho = float(rng.uniform(spec["rho"][0], spec["rho"][1]))
    sig_base = rng.uniform(spec["sigma"][0], spec["sigma"][1])
    log_spread = np.log(spec["hetero"]) * 0.5
    sigma = (sig_base * np.exp(rng.uniform(-log_spread, log_spread, (10, 12)))).astype(np.float64)

    y = clean_cal.copy()
    t_norm = np.linspace(-1.0, 1.0, 300)
    s_rho = np.sqrt(1.0 - rho ** 2)
    for i in range(10):
        for l in range(12):
            off = rng.uniform(-1.2, 1.2)
            drift = rng.uniform(-0.7, 0.7)
            z = rng.normal(0.0, 1.0, 300)
            ar_innov = sigma[i, l] * s_rho * z
            ar_innov[0] = sigma[i, l] * z[0]
            ar = lfilter([1.0], [1.0, -rho], ar_innov)
            y[i, l] += off + drift * t_norm + ar
            if rng.random() < spec["step_p"]:
                tau = int(rng.integers(20, 280))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                amp = sign * rng.uniform(spec["step_amp"][0], spec["step_amp"][1])
                y[i, l, tau:] += amp
                if rng.random() < spec["burst_p"]:
                    L_b = int(rng.integers(4, 14))
                    end_b = min(300, tau + L_b)
                    b_sig = rng.uniform(0.05, 0.22)
                    y[i, l, tau:end_b] += rng.normal(0.0, b_sig, end_b - tau)

    pos_idx = np.where(u_cal > 0.0)[0]
    neg_idx = np.where(u_cal < 0.0)[0]
    for l in range(12):
        max_drop = spec["drop_limb"] if l < 6 else spec["drop_prec"]
        nd_p = int(rng.integers(0, max_drop + 1)) if max_drop < 2 else int(rng.integers(1, 3))
        nd_n = int(rng.integers(0, max_drop + 1)) if max_drop < 2 else int(rng.integers(1, 3))
        if nd_p > 0:
            y[rng.choice(pos_idx, nd_p, replace=False), l, :] = np.nan
        if nd_n > 0:
            y[rng.choice(neg_idx, nd_n, replace=False), l, :] = np.nan
        obs_l = np.isfinite(y[:, l, 0])
        assert int(np.sum(obs_l & (u_cal > 0.0))) >= 3
        assert int(np.sum(obs_l & (u_cal < 0.0))) >= 3
        for i in range(10):
            if obs_l[i]:
                assert np.all(np.isfinite(y[i, l]))
            else:
                assert np.all(np.isnan(y[i, l]))

    data = dict(
        y=y.astype(np.float64),
        phase=phase_cal.astype(np.float64),
        u=u_cal.astype(np.float64),
        center=nom_c.astype(np.float64),
        width=nom_w.astype(np.float64),
        sigma=sigma.astype(np.float64),
        rho=float(rho),
    )
    return dict(
        regime_idx=regime_idx,
        regime_name=spec["name"],
        subject_idx=subject_idx,
        data=data,
        eta_true=eta_true,
        u_q=u_q,
        phase_q=phase_q,
        T_q=T_q,
        probe_seed=probe_seed,
    )
