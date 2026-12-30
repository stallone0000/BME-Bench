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

    base_sh = cfg.get("freq_sh", [1.5, 4.2, 9.2, 13.8])
    base_sel = cfg.get("freq_sel", [2.2, 5.4, 11.8, 17.5])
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
        f_t = np.clip(f0 + f_drift * np.sin(2.0 * np.pi * n_cyc * t_grid + ph1), .6, 34.0)
        r0 = rng.uniform(r_lo, r_hi)
        r_t = np.clip(r0 + 0.008 * np.cos(2.0 * np.pi * rng.uniform(0.5, 1.8) * t_grid + ph2), 0.92, 0.990)
        w_t = 2.0 * np.pi * f_t / fs
        a1 = 2.0 * r_t * np.cos(w_t)
        a2 = -(r_t ** 2)

        ratio = np.sqrt(
            (1.0 + r_t ** 2)
            / ((1.0 - r_t ** 2) * ((1.0 - r_t ** 2) ** 2 + 4.0 * (r_t ** 2) * (np.sin(w_t) ** 2)))
        )
        t_std = (1.55 if k in (0,4) else 1.) * (z_std_sh if k < 4 else z_std_sel) * rng.uniform(0.88, 1.12)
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
    # Smooth additive common potential, including ocular pickup.
    drift = np.zeros(t_len)
    eps = rng.normal(0, cfg.get("ref_q", .72), t_len)
    for t in range(t_len):
        drift[t] = 1.85*drift[t-1] - .855*drift[t-2] + eps[t]

    blink = np.zeros(t_len, dtype=np.float64)
    n_blinks = int(rng.integers(2, 6))
    blink_amp = cfg.get("ref_blink", 48.0)
    for _ in range(n_blinks):
        t0 = rng.uniform(0.4, 9.6)
        width = rng.uniform(0.08, 0.18)
        amp = blink_amp * rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
        blink += amp * np.exp(-0.5 * ((t_sec - t0) / width) ** 2)

    return drift + blink


def record(rng, total, cfg, sigma):
    c, t = total.shape
    frames = t//20
    ref = sample_reference(rng, t, cfg)
    # Free-running test excitation is already on at acquisition start.
    clock = np.arange(-2, t) / 200
    pilot = 22*np.cos(2*np.pi*50*clock) + 18*np.sin(2*np.pi*80*clock)
    u = np.pad(total + ref, ((0,0),(2,0))) + pilot
    gain = rng.uniform(.72, 1.28, size=c)
    delay = rng.uniform(.05, 1.95, size=c)
    offset = rng.normal(0., 32., c)
    y = np.empty_like(total)
    visible = np.zeros((c, frames), bool)
    bias = rng.uniform(-.12, .12, c)
    lead = np.arange(c)[:, None]
    shocks = rng.choice(np.arange(5, frames-3), cfg.get('shocks',4), replace=False)
    for j in range(frames):
        if j:
            gain = np.clip(gain + rng.normal(0, .005, c), .65, 1.35)
            delay = np.clip(delay + rng.normal(0, .009, c), 0., 2.)
            offset = .999*offset + rng.normal(0, cfg.get('q',.64), c)
            if j in shocks:
                idx = rng.choice(c, size=c//3, replace=False)
                gain[idx] = rng.uniform(.72, 1.28, len(idx))
                delay[idx] = rng.uniform(.05, 1.95, len(idx))
        # Source time precedes digitization. Taps never reset on erasure.
        k = np.minimum(1, delay.astype(int))
        f = (delay-k)[:,None]
        ix = 20*j + 2 + np.arange(20) - k[:,None]
        clean = gain[:,None]*((1-f)*u[lead,ix] + f*u[lead,ix-1]) + offset[:,None]
        packet = clean.copy()
        count = round(c*cfg.get("vis", .53)) + int(rng.integers(-2,3))
        if j < 5:
            count = 8 + j*2
        chosen = np.argsort(rng.random(c) + bias)[:count]
        visible[chosen,j] = True
        num = min(count//5, rng.binomial(count, cfg.get("fault",.085)))
        for i in rng.choice(chosen, num, replace=False):
            typ = rng.integers(3)
            if typ == 0:
                packet[i] += rng.choice([-1,1])*rng.uniform(25,65)*np.exp(-np.arange(20)/rng.uniform(4,14))
            elif typ == 1:
                other = (i+rng.integers(1,c))%c
                packet[i] += rng.uniform(.35,.75)*(clean[other]-clean[i])
            else:
                packet[i] *= rng.uniform(.12,.48)
            packet[i] += rng.normal(0, rng.uniform(5,10),20)
        y[:,20*j:20*j+20] = packet + rng.normal(size=(c,20))*sigma[:,None]
    return y, visible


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

    sigma = rng.uniform(*cfg.get("sigma_range", (1.10,1.80)), size=c_len)
    y_obs, visible = record(rng, total, cfg, sigma)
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
    ("variable_montage", "affective", 0, dict(c_lo=38,c_hi=48)),
    ("blink", "affective", 0, dict(ref_q=.95,ref_blink=75.,shocks=6)),
    ("overlap", "affective", 0, dict(overlap=.73,c_lo=36,c_hi=44)),
    ("bad_contacts", "affective", 0, dict(fault=.155,q=.82)),
    ("low_duty", "motor", 1, dict(vis=.47,c_lo=38,c_hi=46)),
    ("sweeps", "motor", 1, dict(f_drift=2.8,env_depth=.55)),
    ("resync", "motor", 1, dict(shocks=8,fault=.12)),
    ("small_montage", "motor", 1, dict(c_lo=32,c_hi=36,vis=.58)),
    ("polarization", "residual", 2, dict(q=.95,ref_q=.9)),
    ("mixed_noise", "residual", 2, dict(sigma_range=(.8,2.15),shocks=6)),
    ("fast", "residual", 2, dict(freq_sh=[1.8,5.6,10.8,15.8],freq_sel=[2.8,6.5,13.5,20.])),
    ("compound", "residual", 2, dict(c_lo=34,c_hi=40,overlap=.58,fault=.13,q=.82,shocks=7)),
]
