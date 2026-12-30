"""Independent hidden EEG forward phantom generator for 12 evaluation regimes."""
import math
import numpy as np
import torch

from channels import predefined_channels
from spatial import SpatialLearner
from window import MaskedWindow, layout, select


def _channel_coords():
    y_map = {
        "FP": 0.95, "AF": 0.78, "F": 0.58, "FT": 0.35, "FC": 0.32,
        "T": 0.0, "C": 0.0, "TP": -0.35, "CP": -0.32, "P": -0.58,
        "PO": -0.78, "O": -0.95,
    }
    coords = np.zeros((60, 2), dtype=np.float64)
    for idx, ch in enumerate(predefined_channels):
        prefix = "".join(c for c in ch if c.isalpha() and c != "Z")
        if ch.endswith("Z"):
            x = 0.0
        else:
            num = int("".join(c for c in ch if c.isdigit()))
            sign = -1.0 if (num % 2 == 1) else 1.0
            x = sign * min(0.95, 0.14 * ((num + 1) // 2))
        coords[idx] = [x, y_map.get(prefix, 0.0)]
    return coords


COORDS = _channel_coords()


def reference_linear_fields(model, channel_idx, region_idx):
    """Exact analytic linear pre-activation adjoint of SpatialLearner."""
    w_fine = model.fine_grade_spatial_filters.detach().cpu().numpy()
    w_coarse = model.coarse_grade_spatial_filters.detach().cpu().numpy()
    ch = channel_idx.detach().cpu().numpy()
    reg = region_idx.detach().cpu().numpy()
    fields = w_fine[ch - 1].copy()
    mask = reg != 0
    if np.any(mask):
        uniq, inv, counts = np.unique(reg[mask], return_inverse=True, return_counts=True)
        fields[mask] += w_coarse[uniq[inv] - 1] / counts[inv, None]
    return np.asarray(fields, dtype=np.float64)


def basis_hook_fields(model, channel_idx, region_idx):
    """Black-box electrode basis response measured via hooks before activations."""
    c_len = int(channel_idx.numel())
    captured = {}

    def _hook(name):
        def fn(_mod, inputs):
            captured[name] = inputs[0].detach().cpu().numpy()
        return fn

    h_f = model.activation_fine.register_forward_pre_hook(_hook("fine"))
    h_c = model.activation_coarse.register_forward_pre_hook(_hook("coarse"))
    out = np.zeros((c_len, 8), dtype=np.float64)
    try:
        with torch.no_grad():
            eye = torch.eye(c_len, dtype=torch.float64)
            for c in range(c_len):
                v = eye[c].view(1, 1, c_len, 1)
                captured.clear()
                _ = model(v, channel_idx, region_idx)
                out[c] = captured["fine"][0, :, 0] + captured["coarse"][0, :, 0]
    finally:
        h_f.remove()
        h_c.remove()
    return out


def make_banks(rng, overlap=0.40, coarse_scale=0.68, fine_scale=0.46):
    centers = rng.uniform(-0.85, 0.85, size=(12, 2))
    widths = rng.uniform(0.35, 0.75, size=(12, 1))
    d2 = ((COORDS[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    smooth = np.exp(-d2 / (2.0 * widths.T ** 2))
    smooth = smooth - smooth.mean(axis=0, keepdims=True)
    smooth /= (np.linalg.norm(smooth, axis=0, keepdims=True) + 1e-12)
    smooth *= math.sqrt(60.0)

    sh_fine = smooth[:, :4] @ rng.normal(0.0, 0.55, size=(4, 4)) + rng.normal(0.0, 0.50, size=(60, 4))
    sh_fine = sh_fine / (np.std(sh_fine, axis=0, keepdims=True) + 1e-12) * fine_scale
    sh_coarse = rng.normal(0.0, coarse_scale, size=(24, 4))

    banks = [None, None, None, (sh_fine, sh_coarse)]
    for cue in (0, 1, 2):
        mix_mat = rng.normal(0.0, 1.0, size=(4, 4))
        mix_mat /= (np.linalg.norm(mix_mat, axis=0, keepdims=True) + 1e-12)
        indep_fine = smooth[:, 4:10] @ rng.normal(0.0, 0.55, size=(6, 4)) + rng.normal(0.0, 0.50, size=(60, 4))
        indep_fine = indep_fine / (np.std(indep_fine, axis=0, keepdims=True) + 1e-12) * fine_scale
        fine = overlap * (sh_fine @ mix_mat) + math.sqrt(max(0.05, 1.0 - overlap ** 2)) * indep_fine
        if cue == 0:
            emph = np.array([1.22 if any(k in ch for k in ("F", "T", "C")) else 0.70 for ch in predefined_channels])
        elif cue == 1:
            emph = np.array([1.26 if (any(k in ch for k in ("C", "P")) and not ch.startswith("FP")) else 0.70 for ch in predefined_channels])
        else:
            emph = np.ones(60, dtype=np.float64)
        fine = fine * emph[:, None]
        fine = fine / (np.std(fine, axis=0, keepdims=True) + 1e-12) * fine_scale

        indep_coarse = rng.normal(0.0, coarse_scale, size=(24, 4))
        coarse = overlap * (sh_coarse @ mix_mat) + math.sqrt(max(0.05, 1.0 - overlap ** 2)) * indep_coarse
        banks[cue] = (fine, coarse)
    return banks


def sample_dynamics_and_modes(rng, t_len, cfg):
    fs = 200.0
    t_grid = np.linspace(0.0, 1.0, t_len)
    dynamics = np.zeros((3, 8, t_len), dtype=np.float64)
    modes = np.zeros((8, t_len), dtype=np.float64)

    base_sh = cfg.get("freq_sh", [2.8, 5.5, 9.2, 13.8])
    base_sel = cfg.get("freq_sel", [4.2, 7.6, 11.8, 17.5])
    freqs_base = list(base_sh) + list(base_sel)

    r_lo, r_hi = cfg.get("r_range", (0.962, 0.986))
    f_drift = cfg.get("f_drift", 1.0)
    env_depth = cfg.get("env_depth", 0.35)
    z_std_sh = cfg.get("z_std_sh", 7.0)
    z_std_sel = cfg.get("z_std_sel", 7.6)

    for k in range(8):
        f0 = freqs_base[k] + rng.uniform(-0.45, 0.45)
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        ph2 = rng.uniform(0.0, 2.0 * np.pi)
        n_cyc = rng.uniform(0.6, 2.0)
        f_t = np.clip(f0 + f_drift * np.sin(2.0 * np.pi * n_cyc * t_grid + ph1), 1.5, 34.0)
        r0 = rng.uniform(r_lo, r_hi)
        r_t = np.clip(r0 + 0.008 * np.cos(2.0 * np.pi * rng.uniform(0.5, 1.8) * t_grid + ph2), 0.92, 0.990)
        w_t = 2.0 * np.pi * f_t / fs
        a1 = 2.0 * r_t * np.cos(w_t)
        a2 = -(r_t ** 2)

        ratio = np.sqrt(
            (1.0 + r_t ** 2)
            / ((1.0 - r_t ** 2) * ((1.0 - r_t ** 2) ** 2 + 4.0 * (r_t ** 2) * (np.sin(w_t) ** 2)))
        )
        t_std = (z_std_sh if k < 4 else z_std_sel) * rng.uniform(0.88, 1.12)
        env = 1.0 + env_depth * np.sin(2.0 * np.pi * rng.uniform(0.7, 2.4) * t_grid + rng.uniform(0.0, 2.0 * np.pi))
        q_t = (t_std / np.maximum(ratio, 1.0)) * np.clip(env, 0.45, 1.75)

        dynamics[0, k] = a1
        dynamics[1, k] = a2
        dynamics[2, k] = q_t

        eps = rng.normal(0.0, 1.0, size=t_len) * q_t
        z_m2 = 0.0
        z_m1 = 0.0
        for t in range(t_len):
            zt = a1[t] * z_m1 + a2[t] * z_m2 + eps[t]
            modes[k, t] = zt
            z_m2 = z_m1
            z_m1 = zt

    return dynamics, modes


def sample_reference(rng, t_len, cfg):
    t_sec = np.arange(t_len, dtype=np.float64) / 200.0
    drift_amp = cfg.get("ref_drift", 24.0)
    w = rng.normal(0.0, 1.0, size=t_len)
    drift = np.zeros(t_len, dtype=np.float64)
    alpha = 0.992
    for t in range(1, t_len):
        drift[t] = alpha * drift[t - 1] + w[t]
    drift = drift / (np.std(drift) + 1e-12) * drift_amp

    blink = np.zeros(t_len, dtype=np.float64)
    n_blinks = int(rng.integers(2, 6))
    blink_amp = cfg.get("ref_blink", 48.0)
    for _ in range(n_blinks):
        t0 = rng.uniform(0.4, 9.6)
        width = rng.uniform(0.08, 0.18)
        amp = blink_amp * rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
        blink += amp * np.exp(-0.5 * ((t_sec - t0) / width) ** 2)

    f_line = float(rng.choice([50.0, 60.0]))
    line_amp = cfg.get("ref_line", 14.0) * rng.uniform(0.7, 1.3)
    ph = rng.uniform(0.0, 2.0 * np.pi)
    line = line_amp * np.sin(2.0 * np.pi * f_line * t_sec + ph)
    return drift + blink + line


def sample_gains(rng, c_len, n_frames, cfg):
    u_std = cfg.get("u_std", 0.16)
    v_std = cfg.get("v_std", 0.14)
    tau = 2.0 * np.arange(n_frames, dtype=np.float64) / (n_frames - 1) - 1.0
    for _ in range(64):
        u = rng.normal(0.0, u_std, size=c_len)
        u -= u.mean()
        v = rng.normal(0.0, v_std, size=c_len)
        v -= v.mean()
        if np.max(np.abs(u)) < 0.45 and np.max(np.abs(v)) < 0.45:
            g = 1.0 + u[:, None] + v[:, None] * tau[None, :]
            if np.min(g) > 0.25:
                return g, u, v
    u = np.clip(u, -0.35, 0.35)
    u -= u.mean()
    v = np.clip(v, -0.35, 0.35)
    v -= v.mean()
    g = 1.0 + u[:, None] + v[:, None] * tau[None, :]
    return g, u, v


def sample_visibility(rng, c_len, n_frames, cfg):
    p_base = cfg.get("vis_prob", 0.50)
    ch_bias = rng.uniform(-0.10, 0.10, size=(c_len, 1))
    t_grid = np.linspace(0.0, 2.0 * np.pi, n_frames)
    t_bias = 0.08 * np.sin(rng.uniform(1.0, 3.0) * t_grid + rng.uniform(0.0, 2.0 * np.pi))[None, :]
    probs = np.clip(p_base + ch_bias + t_bias, 0.28, 0.78)
    vis = rng.random((c_len, n_frames)) < probs
    min_vis = max(12, c_len // 3)
    for j in range(n_frames):
        cnt = int(vis[:, j].sum())
        if cnt < min_vis:
            off = np.where(~vis[:, j])[0]
            pick = rng.choice(off, size=min_vis - cnt, replace=False)
            vis[pick, j] = True
    min_ch_vis = min(12, max(2, n_frames // 2))
    for c in range(c_len):
        cnt = int(vis[c].sum())
        if cnt < min_ch_vis:
            off = np.where(~vis[c])[0]
            pick = rng.choice(off, size=min_ch_vis - cnt, replace=False)
            vis[c, pick] = True
    return vis


def generate_window(rng, cue, cfg, t_len=2000):
    n_frames = t_len // 20
    c_len = int(rng.integers(cfg.get("c_lo", 34), cfg.get("c_hi", 47) + 1))
    idx_pick = rng.choice(60, size=c_len, replace=False)
    names = [predefined_channels[i] for i in idx_pick]
    ch_idx, reg_idx, imp = layout(names, cue)
    if int((reg_idx != 0).sum().item()) == 0:
        names[0] = "C3"
        ch_idx, reg_idx, imp = layout(names, cue)

    banks = make_banks(
        rng,
        overlap=cfg.get("overlap", 0.42),
        coarse_scale=cfg.get("coarse_scale", 0.68),
        fine_scale=cfg.get("fine_scale", 0.46),
    )
    model = select(SpatialLearner(60, 24, 8, 8, t_len).double(), banks, ch_idx, reg_idx, cue)
    model.eval()
    fields = reference_linear_fields(model, ch_idx, reg_idx)

    dynamics, modes = sample_dynamics_and_modes(rng, t_len, cfg)
    shared = fields[:, :4] @ modes[:4]
    selected = fields[:, 4:] @ modes[4:]
    total = shared + selected

    ref = sample_reference(rng, t_len, cfg)
    gain, _, _ = sample_gains(rng, c_len, n_frames, cfg)
    visible = sample_visibility(rng, c_len, n_frames, cfg)

    sig_lo, sig_hi = cfg.get("sigma_range", (1.20, 1.98))
    sigma = rng.uniform(sig_lo, sig_hi, size=c_len)

    g_rep = np.repeat(gain, 20, axis=1)
    y_dev = g_rep * (total + ref[None, :])
    y_obs = y_dev.copy()

    fault_rate = cfg.get("fault_rate", 0.08)
    fault_probs = cfg.get("fault_weights", [0.35, 0.30, 0.35])
    t_pkt = np.arange(20, dtype=np.float64)
    for j in range(n_frames):
        vis_c = np.where(visible[:, j])[0]
        n_vis = len(vis_c)
        if n_vis <= 10:
            continue
        max_f = max(1, min(int(0.28 * n_vis), n_vis - 10))
        f_idx = np.where(rng.random(n_vis) < fault_rate)[0]
        if len(f_idx) > max_f:
            f_idx = rng.choice(f_idx, size=max_f, replace=False)
        for ii in f_idx:
            c = vis_c[ii]
            sl = slice(20 * j, 20 * j + 20)
            ftype = int(rng.choice(3, p=fault_probs))
            if ftype == 0:
                amp = float(rng.choice([-1.0, 1.0])) * rng.uniform(22.0, 65.0)
                tau_d = rng.uniform(4.0, 18.0)
                y_obs[c, sl] += amp * np.exp(-t_pkt / tau_d) + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)
            elif ftype == 1:
                att = rng.uniform(0.05, 0.45)
                y_obs[c, sl] = att * y_dev[c, sl] + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)
            else:
                other = int(rng.choice([cc for cc in range(c_len) if cc != c]))
                mix = rng.uniform(0.35, 0.75)
                y_obs[c, sl] = (1.0 - mix) * y_dev[c, sl] + mix * y_dev[other, sl] + rng.normal(0.0, rng.uniform(3.0, 8.0), size=20)

    y_obs += rng.normal(0.0, 1.0, size=(c_len, t_len)) * sigma[:, None]
    with torch.no_grad():
        mw = MaskedWindow().double()
        eeg = mw(torch.from_numpy(y_obs[None, :, :]), torch.from_numpy(~visible.reshape(1, -1)))[0].numpy()

    return {
        "model": model,
        "ch_idx": ch_idx,
        "reg_idx": reg_idx,
        "imp": imp.numpy(),
        "fields": fields,
        "dynamics": dynamics,
        "sigma": sigma,
        "eeg": eeg,
        "visible": visible,
        "Z": modes,
        "S": shared,
        "D": selected,
        "X": total,
        "cue": cue,
    }


REGIMES = [
    # Family: sla_affective_regimes (cue=0)
    ("aff_01_nominal",       "sla_affective_regimes", 0, dict(c_lo=36, c_hi=48, overlap=0.38, sigma_range=(1.10, 1.82), u_std=0.14, v_std=0.12, ref_drift=22.0, ref_blink=42.0, ref_line=12.0, fault_rate=0.07, vis_prob=0.52, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_02_gain_ref",      "sla_affective_regimes", 0, dict(c_lo=34, c_hi=44, overlap=0.40, sigma_range=(1.14, 1.86), u_std=0.17, v_std=0.16, ref_drift=30.0, ref_blink=58.0, ref_line=18.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_03_collinear",     "sla_affective_regimes", 0, dict(c_lo=34, c_hi=44, overlap=0.70, sigma_range=(1.10, 1.82), u_std=0.15, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("aff_04_heavy_faults",  "sla_affective_regimes", 0, dict(c_lo=36, c_hi=46, overlap=0.42, sigma_range=(1.10, 1.82), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=14.0, fault_rate=0.15, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    # Family: sla_motor_regimes (cue=1)
    ("mot_05_sparse_vis",    "sla_motor_regimes",     1, dict(c_lo=34, c_hi=42, overlap=0.44, sigma_range=(1.10, 1.82), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.45, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_06_nonstat_chirp", "sla_motor_regimes",     1, dict(c_lo=36, c_hi=46, overlap=0.45, sigma_range=(1.16, 1.88), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50, f_drift=2.6, env_depth=0.55, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_07_bridge_offset", "sla_motor_regimes",     1, dict(c_lo=34, c_hi=44, overlap=0.42, sigma_range=(1.10, 1.86), u_std=0.17, v_std=0.16, ref_drift=26.0, ref_blink=56.0, ref_line=16.0, fault_rate=0.14, fault_weights=[0.45, 0.10, 0.45], vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("mot_08_low_channels",  "sla_motor_regimes",     1, dict(c_lo=30, c_hi=34, overlap=0.44, sigma_range=(1.08, 1.76), u_std=0.16, v_std=0.14, ref_drift=24.0, ref_blink=46.0, ref_line=13.0, fault_rate=0.08, vis_prob=0.52, z_std_sh=7.0, z_std_sel=7.6)),
    # Family: sla_residual_regimes (cue=2)
    ("res_09_full_weight",   "sla_residual_regimes",  2, dict(c_lo=36, c_hi=48, overlap=0.42, sigma_range=(1.12, 1.86), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=50.0, ref_line=14.0, fault_rate=0.08, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("res_10_heterosced",    "sla_residual_regimes",  2, dict(c_lo=34, c_hi=44, overlap=0.42, sigma_range=(0.75, 2.65), u_std=0.17, v_std=0.15, ref_drift=25.0, ref_blink=52.0, ref_line=15.0, fault_rate=0.09, vis_prob=0.50, z_std_sh=7.0, z_std_sel=7.6)),
    ("res_11_highfreq_inc",  "sla_residual_regimes",  2, dict(c_lo=36, c_hi=46, overlap=0.42, sigma_range=(1.10, 1.82), u_std=0.16, v_std=0.15, ref_drift=25.0, ref_blink=55.0, ref_line=18.0, fault_rate=0.09, vis_prob=0.50, freq_sh=[3.6, 6.8, 10.8, 15.8], freq_sel=[5.2, 9.0, 13.5, 19.8], z_std_sh=6.8, z_std_sel=7.4)),
    ("res_12_compound",      "sla_residual_regimes",  2, dict(c_lo=32, c_hi=42, overlap=0.56, sigma_range=(1.16, 1.92), u_std=0.18, v_std=0.17, ref_drift=28.0, ref_blink=60.0, ref_line=17.0, fault_rate=0.12, vis_prob=0.48, z_std_sh=7.0, z_std_sel=7.6)),
]
