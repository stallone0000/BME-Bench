"""Deterministic hidden workload generator for repeat-beat epicardial imaging."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist


# 12 distinct clinical/physical adversarial regimes (10 records each = 120 records).
# Each regime pairs realistic multi-factor repeat-beat physiology and volume-conductor
# physics with a distinct primary stress axis from CONTRACT.md.
REGIME_SPECS = [
    (
        "R01_global_shift_scale",
        dict(
            dt_global=(-10.0, 10.0),
            stretch=(0.94, 1.06),
            dt_reg=3.8,
            amp_global=(0.74, 1.30),
            amp_reg=0.14,
            morph=0.08,
            op_w=(0.18, 0.34),
            drift=0.25,
            noise=0.050,
            spikes=10,
        ),
    ),
    (
        "R02_conduction_stretch",
        dict(
            dt_global=(-6.0, 6.0),
            stretch=(0.85, 1.15),
            dt_reg=3.8,
            amp_global=(0.84, 1.16),
            amp_reg=0.12,
            morph=0.08,
            op_w=(0.18, 0.34),
            drift=0.25,
            noise=0.052,
            noise_rho=0.60,
            spikes=8,
        ),
    ),
    (
        "R03_regional_timing",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.95, 1.05),
            dt_reg=5.8,
            amp_global=(0.86, 1.14),
            amp_reg=0.18,
            morph=0.07,
            op_w=(0.15, 0.30),
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R04_focal_slowing",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.95, 1.05),
            dt_reg=3.0,
            dt_focal=7.2,
            amp_focal=-0.26,
            amp_global=(0.88, 1.12),
            morph=0.07,
            op_w=(0.15, 0.30),
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R05_within_beat_warp",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.94, 1.06),
            dt_reg=3.0,
            nl_warp=2.3,
            amp_global=(0.88, 1.12),
            morph=0.07,
            op_w=(0.15, 0.30),
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R06_waveform_morph",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.95, 1.05),
            dt_reg=3.5,
            amp_reg=0.14,
            morph=0.115,
            amp_global=(0.85, 1.15),
            op_w=(0.15, 0.30),
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R07_static_conductor",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.95, 1.05),
            dt_reg=3.8,
            amp_reg=0.12,
            morph=0.08,
            amp_global=(0.88, 1.12),
            op_w=(0.40, 0.62),
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R08_timevar_conductor",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.95, 1.05),
            dt_reg=3.8,
            amp_reg=0.12,
            morph=0.08,
            amp_global=(0.88, 1.12),
            op_w=(0.10, 0.62),
            op_tv=True,
            drift=0.25,
            noise=0.050,
            spikes=8,
        ),
    ),
    (
        "R09_heavy_drift_cm",
        dict(
            dt_global=(-6.0, 6.0),
            stretch=(0.94, 1.06),
            dt_reg=4.0,
            amp_reg=0.12,
            morph=0.08,
            amp_global=(0.88, 1.12),
            op_w=(0.18, 0.32),
            drift=0.95,
            drift_quad=0.08,
            common_mode=1.6,
            noise=0.050,
            spikes=12,
        ),
    ),
    (
        "R10_spikes_bursts",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.94, 1.06),
            dt_reg=4.0,
            amp_reg=0.12,
            morph=0.08,
            amp_global=(0.88, 1.12),
            op_w=(0.18, 0.32),
            drift=0.30,
            noise=0.050,
            spikes=50,
            bursts=12,
        ),
    ),
    (
        "R11_bad_leads_noise",
        dict(
            dt_global=(-5.0, 5.0),
            stretch=(0.94, 1.06),
            dt_reg=4.0,
            amp_reg=0.12,
            morph=0.08,
            amp_global=(0.88, 1.12),
            op_w=(0.18, 0.32),
            drift=0.25,
            noise=0.060,
            noise_rho=0.45,
            bad_leads=6,
            step_range=(1.0, 2.2),
            spikes=14,
        ),
    ),
    (
        "R12_coupled_stress",
        dict(
            dt_global=(-6.0, 6.0),
            stretch=(0.93, 1.07),
            dt_reg=3.0,
            dt_focal=3.8,
            amp_focal=-0.16,
            nl_warp=1.5,
            morph=0.080,
            op_w=(0.12, 0.42),
            op_tv=True,
            drift=0.45,
            drift_quad=0.06,
            common_mode=0.7,
            noise=0.052,
            spikes=20,
            bursts=5,
            bad_leads=4,
            step_range=(1.0, 2.0),
        ),
    ),
]


def _precompute_cubic(arr: np.ndarray) -> np.ndarray:
    t = np.arange(arr.shape[1], dtype=np.float64)
    cs = CubicSpline(t, arr.T, axis=0, bc_type="clamped", extrapolate=False)
    return np.transpose(cs.c, (0, 2, 1)).copy()


def _eval_cubic_vec(c: np.ndarray, t_src: np.ndarray) -> np.ndarray:
    n_nodes, tm1 = c.shape[1], c.shape[2]
    valid = (t_src >= 0.0) & (t_src <= tm1)
    ts = np.clip(t_src, 0.0, tm1 - 1e-12)
    idx = np.clip(np.floor(ts).astype(np.int64), 0, tm1 - 1)
    dx = ts - idx
    rows = np.arange(n_nodes)[:, None]
    val = ((c[0, rows, idx] * dx + c[1, rows, idx]) * dx + c[2, rows, idx]) * dx + c[3, rows, idx]
    return np.where(valid, val, 0.0)


def _warp_beat(
    ref: np.ndarray,
    pts: np.ndarray,
    rng: np.random.Generator,
    cfg: dict,
    k_spatial: np.ndarray,
) -> np.ndarray:
    n_nodes, n_t = ref.shape
    t = np.arange(n_t, dtype=np.float64)
    t_mid = 0.5 * (n_t - 1)
    p_c = pts - pts.mean(axis=0, keepdims=True)
    p_rad = float(np.max(np.linalg.norm(p_c, axis=1)))
    p_norm = p_c / p_rad

    dt_global = float(rng.uniform(*cfg.get("dt_global", (-6.0, 6.0))))
    stretch = float(rng.uniform(*cfg.get("stretch", (0.94, 1.06))))
    amp_global = float(rng.uniform(*cfg.get("amp_global", (0.85, 1.15))))

    reg_std = float(cfg.get("dt_reg", 0.0))
    if reg_std > 0.0:
        u1 = rng.normal(size=3)
        u1 /= np.linalg.norm(u1)
        u2 = rng.normal(size=3)
        u2 /= np.linalg.norm(u2)
        dt_reg = reg_std * (0.75 * (p_norm @ u1) + 0.25 * ((p_norm @ u2) ** 2 - 1.0 / 3.0))
    else:
        dt_reg = np.zeros(n_nodes, dtype=np.float64)

    focal_dt = float(cfg.get("dt_focal", 0.0))
    focal_amp = float(cfg.get("amp_focal", 0.0))
    if focal_dt != 0.0 or focal_amp != 0.0:
        center = pts[int(rng.integers(0, n_nodes))]
        sigma = float(rng.uniform(15.0, 22.0))
        d2 = np.sum((pts - center) ** 2, axis=1)
        patch = np.exp(-0.5 * d2 / (sigma ** 2))
        dt_foc = focal_dt * patch
        amp_foc = 1.0 + focal_amp * patch
    else:
        dt_foc = np.zeros(n_nodes, dtype=np.float64)
        amp_foc = np.ones(n_nodes, dtype=np.float64)

    reg_amp = float(cfg.get("amp_reg", 0.0))
    if reg_amp > 0.0:
        ua = rng.normal(size=3)
        ua /= np.linalg.norm(ua)
        amp_r = 1.0 + reg_amp * (p_norm @ ua)
    else:
        amp_r = np.ones(n_nodes, dtype=np.float64)

    nl_warp = float(cfg.get("nl_warp", 0.0))
    if nl_warp > 0.0:
        sign = float(rng.choice([-1.0, 1.0]))
        s_norm = (t - t_mid) / (0.5 * (n_t - 52))
        dt_nl = sign * nl_warp * np.sin(np.pi * np.clip(s_norm, -1.0, 1.0)) * np.exp(-0.25 * s_norm ** 2)
    else:
        dt_nl = np.zeros(n_t, dtype=np.float64)

    total_shift = dt_global + dt_reg[:, None] + dt_foc[:, None] + dt_nl[None, :]
    t_src = t_mid + (t[None, :] - t_mid - total_shift) / stretch
    c_ref = _precompute_cubic(ref)
    vals = _eval_cubic_vec(c_ref, t_src)
    x_mat = (amp_global * amp_r * amp_foc)[:, None] * vals

    morph_level = float(cfg.get("morph", 0.0))
    if morph_level > 0.0:
        d1 = np.gradient(x_mat, axis=1)
        um2 = rng.normal(size=3)
        um2 /= np.linalg.norm(um2)
        w2 = p_norm @ um2
        env = np.linalg.norm(x_mat, axis=0)
        env = env / (float(env.max()) + 1e-12)
        env_smooth = np.convolve(env, np.ones(9) / 9.0, mode="same")
        env_smooth[:8] = 0.0
        env_smooth[-8:] = 0.0
        u_sp = k_spatial @ rng.normal(size=(n_nodes, 4))
        u_sp -= u_sp.mean(axis=0, keepdims=True)
        u_sp /= np.linalg.norm(u_sp, axis=0, keepdims=True)
        tt = np.linspace(-1.0, 1.0, n_t)
        v_tm = np.vstack(
            [
                np.sin(2.0 * np.pi * tt + rng.uniform(0.0, 2.0 * np.pi)),
                np.cos(3.0 * np.pi * tt + rng.uniform(0.0, 2.0 * np.pi)),
                np.sin(4.0 * np.pi * tt + rng.uniform(0.0, 2.0 * np.pi)),
                tt * np.exp(-2.0 * tt ** 2),
            ]
        ) * env_smooth[None, :]
        pert = u_sp @ (rng.normal(size=(4, 4)) @ v_tm)
        x_norm = float(np.linalg.norm(x_mat))
        pert = pert / (float(np.linalg.norm(pert)) + 1e-12) * x_norm
        d1_part = w2[:, None] * d1
        d1_part = d1_part / (float(np.linalg.norm(d1_part)) + 1e-12) * x_norm
        x_mat = x_mat + morph_level * (0.65 * pert + 0.35 * d1_part)

    taper = np.ones(n_t, dtype=np.float64)
    taper[:6] = 0.0
    taper[-6:] = 0.0
    taper[6:10] = np.linspace(0.2, 1.0, 4)
    taper[-10:-6] = np.linspace(1.0, 0.2, 4)
    x_mat *= taper[None, :]
    x_mat -= x_mat.mean(axis=0, keepdims=True)
    mx = float(np.max(np.abs(x_mat)))
    if mx > 80.0:
        x_mat *= 80.0 / mx
    return np.ascontiguousarray(x_mat, dtype=np.float64)


def _corrupt_torso(y_clean: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    n_leads, n_t = y_clean.shape
    y = y_clean.copy()
    sig_rms = float(np.sqrt(np.mean(y_clean ** 2)))
    t = np.linspace(-1.0, 1.0, n_t)

    drift_lvl = float(cfg.get("drift", 0.20))
    quad_frac = float(cfg.get("drift_quad", 0.05))
    if drift_lvl > 0.0:
        dc = rng.normal(0.0, drift_lvl * sig_rms, size=(n_leads, 1))
        lin = rng.normal(0.0, 0.7 * drift_lvl * sig_rms, size=(n_leads, 1)) * t[None, :]
        quad = rng.normal(0.0, quad_frac * drift_lvl * sig_rms, size=(n_leads, 1)) * (t[None, :] ** 2 - 1.0)
        y += dc + lin + quad

    cm_lvl = float(cfg.get("common_mode", 0.25))
    if cm_lvl > 0.0:
        cm = cm_lvl * sig_rms * (
            rng.normal(0.0, 1.0)
            + rng.normal(0.0, 0.8) * t
            + 0.5 * np.sin(2.0 * np.pi * t + rng.uniform(0.0, 2.0 * np.pi))
        )
        y += cm[None, :]

    noise_lvl = float(cfg.get("noise", 0.05))
    if noise_lvl > 0.0:
        lead_scale = np.exp(rng.normal(0.0, 0.35, size=(n_leads, 1)))
        lead_scale /= float(np.mean(lead_scale))
        w = rng.normal(0.0, 1.0, size=(n_leads, n_t))
        rho = float(cfg.get("noise_rho", 0.35))
        c = np.zeros_like(w)
        c[:, 0] = w[:, 0]
        s_rho = float(np.sqrt(1.0 - rho ** 2))
        for k in range(1, n_t):
            c[:, k] = rho * c[:, k - 1] + s_rho * w[:, k]
        y += (noise_lvl * sig_rms) * lead_scale * c

    n_spikes = int(cfg.get("spikes", 0))
    for _ in range(n_spikes):
        ch = int(rng.integers(0, n_leads))
        t0 = int(rng.integers(0, n_t))
        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 8.0) * sig_rms)
        y[ch, t0] += amp

    n_bursts = int(cfg.get("bursts", 0))
    for _ in range(n_bursts):
        ch = int(rng.integers(0, n_leads))
        dur = int(rng.integers(3, 8))
        t0 = int(rng.integers(0, n_t - dur))
        amp = float(rng.uniform(1.5, 4.0) * sig_rms)
        y[ch, t0 : t0 + dur] += rng.normal(0.0, amp, size=dur)

    n_bad = int(cfg.get("bad_leads", 0))
    if n_bad > 0:
        step_lo, step_hi = cfg.get("step_range", (1.2, 2.5))
        bad_chs = rng.choice(n_leads, size=n_bad, replace=False)
        for idx, ch in enumerate(bad_chs):
            mode = idx % 3
            if mode == 0:
                # Intermittent electrode dropout window (15-35 ms flat/disconnected)
                dur = int(rng.integers(15, 36))
                t0 = int(rng.integers(8, n_t - 8 - dur))
                y[ch, t0 : t0 + dur] = rng.normal(0.0, 0.15 * sig_rms) + rng.normal(
                    0.0, 0.02 * sig_rms, size=dur
                )
            elif mode == 1:
                # Abrupt step discontinuity mid-beat
                t_step = int(rng.integers(15, n_t - 15))
                y[ch, t_step:] += float(rng.choice([-1.0, 1.0]) * rng.uniform(step_lo, step_hi) * sig_rms)
            else:
                # Loose electrode high-noise channel
                y[ch] += rng.normal(0.0, float(rng.uniform(0.9, 2.2) * sig_rms), size=n_t)

    return np.ascontiguousarray(y, dtype=np.float64)


def load_experimental_assets(data_dir: Path):
    pts = np.ascontiguousarray(np.load(data_dir / "points.npy", allow_pickle=False), dtype=np.float64)
    beats = [
        np.ascontiguousarray(np.load(data_dir / f"beat{i:02d}.npy", allow_pickle=False), dtype=np.float64)
        for i in range(17)
    ]
    ops = [
        [
            np.ascontiguousarray(np.load(data_dir / f"op{g}0.npy", allow_pickle=False), dtype=np.float64),
            np.ascontiguousarray(np.load(data_dir / f"op{g}1.npy", allow_pickle=False), dtype=np.float64),
        ]
        for g in range(4)
    ]
    return pts, beats, ops


def generate_hidden_records(data_dir: Path, records_per_regime: int = 10):
    pts, beats, ops = load_experimental_assets(data_dir)
    dist = cdist(pts, pts)
    k_spatial = np.exp(-0.5 * (dist / 22.0) ** 2)
    records = []
    case_idx = 0
    for r_idx, (r_name, cfg) in enumerate(REGIME_SPECS):
        for k in range(records_per_regime):
            rng = np.random.default_rng(731000 + r_idx * 100 + k)
            b_idx = (r_idx * records_per_regime + k) % len(beats)
            g_idx = (r_idx + k) % 4
            s_idx = (r_idx + k) % 2
            ref = beats[b_idx].copy()
            a_nom = ops[g_idx][s_idx].copy()
            a_alt = ops[g_idx][1 - s_idx].copy()
            x_true = _warp_beat(ref, pts, rng, cfg, k_spatial)
            n_t = x_true.shape[1]
            w_lo, w_hi = cfg.get("op_w", (0.12, 0.25))
            if cfg.get("op_tv", False):
                t_u = np.linspace(0.0, 1.0, n_t)
                if rng.random() < 0.5:
                    w_t = w_lo + (w_hi - w_lo) * t_u
                else:
                    w_t = w_lo + (w_hi - w_lo) * np.sin(np.pi * t_u)
                y_clean = (1.0 - w_t[None, :]) * (a_nom @ x_true) + w_t[None, :] * (a_alt @ x_true)
            else:
                w = float(rng.uniform(w_lo, w_hi))
                y_clean = ((1.0 - w) * a_nom + w * a_alt) @ x_true
            y_clean[:, :6] = 0.0
            y_clean[:, -6:] = 0.0
            y_clean -= y_clean.mean(axis=0, keepdims=True)
            y_obs = _corrupt_torso(y_clean, rng, cfg)
            records.append(
                {
                    "index": case_idx,
                    "regime": r_name,
                    "record_id": f"{r_name}_{k:02d}",
                    "A": a_nom,
                    "y": y_obs,
                    "reference": ref,
                    "points": pts.copy(),
                    "X": x_true,
                    "Y": np.ascontiguousarray(y_clean, dtype=np.float64),
                }
            )
            case_idx += 1
    return records
