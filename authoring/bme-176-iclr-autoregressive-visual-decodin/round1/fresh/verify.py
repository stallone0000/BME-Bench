import argparse
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Frozen file SHA-256 digests from the public workspace contract
FROZEN_SHA256 = {
    "calibration.py": "95516395256416c11b2b92d62074d4d8e6f5bc746967edeb19f1c530bfa75b47",
    "instrument.npy": "554b392e438db27f058b3a376477f6e80bb23b30f0ce75a070f50100a1c4a76a",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/basic_var.py": "710cfa2100e5bf4aafb10c809039ea1f909d7b0fa8774b5b239d63b3a1911cec",
    "models/helpers.py": "04ed526e1d573ffc0098a0350b7cf3483cd5f6c7162b63a54ac8c9d3daa85cc9",
    "models/quant.py": "c1b94939db202090836bb00e28b654926daa86dfc899b6ee03b05a27365192ce",
}
EXTENSION_MARKER = "# Extension point. Keep this line and all preceding lines unchanged.\n"
VAR_EEG_PREFIX_SHA256 = "2c54f5a8580ac21d4d2e396e5ee751b453bf343b5434ab73186930b1adbcdead"

LIMITS_POOLED = dict(early=.768, coord=.601, brier=.612, logloss=.592, contrast=.367, loc=.400)
LIMITS_REGIME = dict(early=.785, coord=.615, brier=.626, logloss=.607, contrast=.379, loc=.412)
METRIC_KEYS = tuple(LIMITS_POOLED)

CONSISTENCY_TOL = 2e-4
MAX_ABS_M = 12.0
MAX_ABS_RENDER = 10.0
MAX_RSS_MIB = 3072.0

REGIME_SPECS = [
    dict(name="r01_rapid_isi22_antisticky", family="rapid_rsvp",      seed=7102, isi=22, rho=0.72, scatter=0.26, snr=9.45, cue=0.72, spatial_corr=0.55, nuisance_scale=1.8, gain_lo=0.70, gain_hi=1.30, n_drop=1, trans="anti_sticky",    erp_overlap=1.0),
    dict(name="r03_colored_rho91_nonstat",  family="colored_noise",   seed=7104, isi=26, rho=0.91, scatter=0.28, snr=10.28, cue=0.33, spatial_corr=0.84, nuisance_scale=1.8, gain_lo=0.70, gain_hi=1.30, n_drop=1, trans="nonstat_drift",  erp_overlap=0.6),
    dict(name="r04_nuisance_eog_drift",     family="severe_nuisance", seed=7105, isi=30, rho=0.55, scatter=0.25, snr=4.90, cue=0.72, spatial_corr=0.40, nuisance_scale=5.0, gain_lo=0.75, gain_hi=1.25, n_drop=0, trans="uniform",        erp_overlap=0.5),
    dict(name="r07_dropout_run0_attenuat",  family="dropout_gain",    seed=7108, isi=28, rho=0.60, scatter=0.2, snr=6.8, cue=0.5, spatial_corr=0.50, nuisance_scale=2.2, gain_lo=0.30, gain_hi=1.90, n_drop=4, trans="block_switch",   erp_overlap=0.5, run0_gain=0.78),
    dict(name="r08_high_scatter_sparse",    family="scatter_markov",  seed=7109, isi=36, rho=0.50, scatter=0.52, snr=4.90, cue=0.19, spatial_corr=0.40, nuisance_scale=1.8, gain_lo=0.75, gain_hi=1.25, n_drop=0, trans="sparse_nonstat", erp_overlap=0.4),
    dict(name="r11_combined_uniform",       family="combined_stress", seed=7112, isi=25, rho=0.85, scatter=0.36, snr=14.8, cue=0.72, spatial_corr=0.72, nuisance_scale=4.5, gain_lo=0.40, gain_hi=1.80, n_drop=3, trans="uniform",        erp_overlap=0.8),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def get_peak_rss_mib() -> float:
    # Check both /proc/self/status VmHWM and getrusage
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    hwm_kb = ru_kb
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                hwm_kb = max(hwm_kb, int(line.split()[1]))
    except Exception:
        pass
    return float(hwm_kb) / 1024.0


def make_transition(kind: str):
    R, J = 6, 6
    if kind == "uniform":
        init = np.ones(J, dtype=np.float64) / J
        tr = np.ones((R - 1, J, J), dtype=np.float64) / J
    elif kind == "sticky":
        init = np.array([0.12, 0.20, 0.24, 0.20, 0.14, 0.10], dtype=np.float64)
        M = np.full((J, J), 0.08, dtype=np.float64)
        np.fill_diagonal(M, 0.60)
        tr = np.broadcast_to(M, (R - 1, J, J)).copy()
    elif kind == "cyclic":
        init = np.array([0.22, 0.18, 0.16, 0.14, 0.15, 0.15], dtype=np.float64)
        M = np.full((J, J), 0.04, dtype=np.float64)
        for j in range(J):
            M[j, (j + 1) % J] = 0.68
            M[j, j] = 0.16
        tr = np.broadcast_to(M, (R - 1, J, J)).copy()
    elif kind == "anti_sticky":
        init = np.array([0.15, 0.18, 0.17, 0.17, 0.18, 0.15], dtype=np.float64)
        M = np.full((J, J), 0.20, dtype=np.float64)
        np.fill_diagonal(M, 0.0)
        tr = np.broadcast_to(M, (R - 1, J, J)).copy()
    elif kind == "nonstat_drift":
        init = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        shifts = [1, 2, -1, 1, -2]
        for r, sh in enumerate(shifts):
            for j in range(J):
                tr[r, j, :] = 0.04
                tr[r, j, (j + sh) % J] = 0.64
                tr[r, j, (j + sh + 1) % J] = 0.20
                tr[r, j] /= tr[r, j].sum()
    elif kind == "alternating":
        init = np.array([0.25, 0.10, 0.25, 0.10, 0.20, 0.10], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        for r in range(R - 1):
            for j in range(J):
                if r % 2 == 0:
                    tr[r, j, :] = 0.05
                    tr[r, j, (j + 3) % J] = 0.65
                    tr[r, j, (j + 1) % J] = 0.15
                else:
                    tr[r, j, :] = 0.06
                    tr[r, j, j] = 0.50
                    tr[r, j, (j - 1) % J] = 0.26
                tr[r, j] /= tr[r, j].sum()
    elif kind == "block_switch":
        init = np.array([0.20, 0.20, 0.15, 0.15, 0.15, 0.15], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        for r in range(R - 1):
            for j in range(J):
                if j < 3:
                    tr[r, j, :3] = 0.26
                    tr[r, j, 3:] = 0.22 / 3.0
                else:
                    tr[r, j, :3] = 0.22 / 3.0
                    tr[r, j, 3:] = 0.26
                tr[r, j] /= tr[r, j].sum()
    elif kind == "sparse_nonstat":
        init = np.array([0.32, 0.02, 0.28, 0.04, 0.30, 0.04], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        for r in range(R - 1):
            for j in range(J):
                tr[r, j, (j + 1 + (r % 2)) % J] = 0.55
                tr[r, j, (j + 3) % J] = 0.30
                tr[r, j, j] = 0.15
    elif kind == "bimodal_sparse":
        init = np.array([0.38, 0.05, 0.07, 0.38, 0.07, 0.05], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        for r in range(R - 1):
            for j in range(J):
                tr[r, j, (j + 2) % J] = 0.50
                tr[r, j, (j + 4) % J] = 0.35
                tr[r, j, (j + 1) % J] = 0.15
    elif kind == "anti_drift":
        init = np.array([0.14, 0.20, 0.16, 0.18, 0.16, 0.16], dtype=np.float64)
        tr = np.zeros((R - 1, J, J), dtype=np.float64)
        for r in range(R - 1):
            for j in range(J):
                tr[r, j, :] = 0.08
                tr[r, j, j] = 0.0
                tr[r, j, (j + 1) % J] = 0.48
                tr[r, j, (j - 1) % J] = 0.28
                tr[r, j] /= tr[r, j].sum()
    elif kind == "negligible_init":
        init = np.array([1e-12, 0.40, 0.30, 1e-12, 0.20, 0.10 - 2e-12], dtype=np.float64)
        M = np.full((J, J), 0.10, dtype=np.float64)
        np.fill_diagonal(M, 0.50)
        tr = np.broadcast_to(M, (R - 1, J, J)).copy()
    else:
        raise ValueError(f"Unknown transition type: {kind}")
    return init, tr


COHORT_SEEDS = (135436450, 129743394, 127533203, 155884740)


def generate_regime_from_spec(spec: dict, N: int = 1280):
    if N < 1280:
        return draw_cohort(spec, N, COHORT_SEEDS[0])
    groups = [draw_cohort(spec, 640, seed) for seed in COHORT_SEEDS[:N//640]]
    p = groups[0][0]
    p["eeg"] = np.concatenate([g[0]["eeg"] for g in groups], axis=1)
    return p, np.concatenate([g[1] for g in groups]), np.concatenate([g[2] for g in groups])


def draw_cohort(spec, N, cohort_seed):
    rng = np.random.default_rng(spec["seed"] + 35203)
    R, J, D, C, K = 6, 6, 8, 12, 29
    isi = int(spec["isi"])
    T = 240 + 5 * isi
    fs = 200.0
    t_erp = np.arange(200, dtype=np.float64) / fs

    row_y = np.repeat(np.linspace(0.0, 1.0, 4), 3)
    col_x = np.tile(np.linspace(-1.0, 1.0, 3), 4)
    coords = np.stack([col_x, row_y], axis=1)
    dist2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)

    h = np.zeros((D, C, 200), dtype=np.float64)
    ov = float(spec["erp_overlap"])
    latencies = [0.09, 0.13, 0.18, 0.23, 0.30, 0.38, 0.48, 0.60]
    widths = [0.025, 0.030, 0.038, 0.045, 0.055, 0.068, 0.080, 0.095]
    for d in range(D):
        w1 = np.exp(-0.5 * ((t_erp - latencies[d]) / widths[d]) ** 2)
        w2 = -0.65 * np.exp(-0.5 * ((t_erp - (latencies[d] + 0.09)) / (1.2 * widths[d])) ** 2)
        w3 = (0.35 + 0.25 * ov) * np.exp(-0.5 * ((t_erp - (latencies[d] + 0.22)) / (1.5 * widths[d])) ** 2)
        w4 = 0.25 * ov * np.sin(2.0 * np.pi * (4.0 + 0.7 * d) * t_erp) * np.exp(-((t_erp - 0.35) / 0.25) ** 2)
        env = np.sin(np.pi * np.arange(200, dtype=np.float64) / 199.0) ** 0.5
        wave = (w1 + w2 + w3 + w4) * env
        cx = rng.uniform(-0.9, 0.9)
        cy = rng.uniform(0.0, 0.75)
        topo = np.exp(-0.5 * ((col_x - cx) ** 2 / 0.75 + (row_y - cy) ** 2 / 0.35))
        topo = topo - 0.2 * topo.mean() + 0.18 * rng.normal(size=C)
        topo /= np.linalg.norm(topo)
        wave /= np.linalg.norm(wave)
        h[d] = float(spec["snr"]) * np.outer(topo, wave)

    lead_std = rng.uniform(0.75, 1.45, size=C)
    sc = float(spec["spatial_corr"])
    corr = (1.0 - sc) * np.eye(C) + sc * np.exp(-dist2 / 0.85)
    cov = np.outer(lead_std, lead_std) * corr
    cov = 0.5 * (cov + cov.T)

    gain = rng.uniform(spec["gain_lo"], spec["gain_hi"], size=(R, C))
    if "run0_gain" in spec:
        gain[0] *= float(spec["run0_gain"])

    live = np.ones((R, C), dtype=bool)
    n_drop = int(spec["n_drop"])
    if n_drop > 0:
        for r in range(R):
            k_drop = max(1, n_drop - (1 if r == 5 and n_drop >= 3 else 0))
            k_drop = min(C - 1, k_drop)
            dropped = rng.choice(C, size=k_drop, replace=False)
            live[r, dropped] = False
    if spec.get("one_lead_run") is not None:
        r_one = int(spec["one_lead_run"])
        live[r_one, :] = False
        live[r_one, 1] = True

    t_all = np.arange(T, dtype=np.float64) / fs
    t_norm = np.linspace(-1.0, 1.0, T)
    ns = float(spec["nuisance_scale"])
    nuisance = np.zeros((R, K, C, T), dtype=np.float64)
    for r in range(R):
        for c in range(C):
            nuisance[r, c, c, :] = 12.0 * ns
        drifts = [t_norm, t_norm ** 2 - 1.0 / 3.0, t_norm ** 3 - 0.6 * t_norm, np.sin(0.5 * np.pi * t_norm)]
        for k_i, dr in enumerate(drifts):
            spat = rng.normal(size=C)
            spat /= np.linalg.norm(spat)
            nuisance[r, 12 + k_i] = 10.0 * ns * np.outer(spat, dr)
        eog_v = np.exp(-((row_y - 1.0) ** 2) / 0.18)
        eog_h = col_x * np.exp(-((row_y - 1.0) ** 2) / 0.25)
        for k_i in range(5):
            center = rng.uniform(0.15, t_all[-1] - 0.15)
            width = rng.uniform(0.05, 0.14)
            pulse = np.exp(-0.5 * ((t_all - center) / width) ** 2)
            sp = eog_v if k_i < 3 else eog_h
            sp = sp / np.linalg.norm(sp)
            nuisance[r, 16 + k_i] = 18.0 * ns * np.outer(sp, pulse)
        post_sp = np.exp(-(row_y ** 2) / 0.25)
        post_sp /= np.linalg.norm(post_sp)
        cent_sp = np.exp(-((row_y - 0.55) ** 2) / 0.22)
        cent_sp /= np.linalg.norm(cent_sp)
        f_a = rng.uniform(9.0, 11.5)
        f_b = rng.uniform(18.0, 22.0)
        nuisance[r, 21] = 6.0 * ns * np.outer(post_sp, np.sin(2.0 * np.pi * f_a * t_all))
        nuisance[r, 22] = 6.0 * ns * np.outer(post_sp, np.cos(2.0 * np.pi * f_a * t_all))
        nuisance[r, 23] = 4.5 * ns * np.outer(cent_sp, np.sin(2.0 * np.pi * f_b * t_all))
        nuisance[r, 24] = 4.5 * ns * np.outer(cent_sp, np.cos(2.0 * np.pi * f_b * t_all))
        for k_i, freq in enumerate([50.0, 50.0, 60.0, 60.0]):
            sp = rng.uniform(0.4, 1.2, size=C)
            sp /= np.linalg.norm(sp)
            fn = np.sin if k_i % 2 == 0 else np.cos
            nuisance[r, 25 + k_i] = 8.0 * ns * np.outer(sp, fn(2.0 * np.pi * freq * t_all))

    initial, transition = make_transition(spec["trans"])
    # An RSVP controller moves both repeating items on a counterbalanced wheel.
    # Preserve the target marginal even for sparse and nonstationary schedules.
    states = np.argwhere(~np.eye(J, dtype=bool))
    first, second = states.T
    joint = np.empty((R - 1, len(states), len(states)))
    for r in range(R - 1):
        wheel = rng.permutation(J)
        dest = rng.permutation(J)
        delta = (wheel[second] - wheel[first]) % J
        offset = (dest[second] - dest[first]) % J
        preferred = delta[:, None] == offset
        sync = spec.get("sync", .94)
        joint[r] = transition[r, first[:, None], first] * (
            (1 - sync)/(J - 1) + sync * preferred)

    # Biphasic centro-parietal attention component with a late positive peak.
    topo = np.exp(-((row_y - .36)**2 + .2*col_x**2)/.22)
    wave = np.exp(-.5*((t_erp-.355)/.067)**2) - .5*np.exp(-.5*((t_erp-.21)/.046)**2)
    attention = np.outer(topo, wave)
    attention *= spec.get("cue", .72)*spec["snr"]/np.linalg.norm(attention)
    polarity = rng.choice([-1., 1.], (R, J))
    decay = np.exp(-isi/(fs*spec.get("tau", .36)))
    depth = spec.get("depth", .48)
    rng = np.random.default_rng(spec["seed"] + cohort_seed)
    e_true = rng.normal(size=(N, D))
    foil = rng.normal(size=(N, D))
    labels = np.empty((N, R), dtype=int)
    labels[:, 0] = rng.choice(len(states), p=initial[first]/(J-1), size=N)
    for r in range(R - 1):
        prob = joint[r, labels[:, r]]
        labels[:, r+1] = (rng.random((N, 1)) >= prob.cumsum(1)).sum(1)
    Z_true = first[labels]
    F_true = second[labels]
    rho = float(spec["rho"])
    scatter = float(spec["scatter"])
    alpha = np.sqrt(1.0 - scatter ** 2)
    L_cov = np.linalg.cholesky(cov)
    eeg = np.zeros((R, N, C, T), dtype=np.float32)

    for r in range(R):
        x = rng.normal(size=(N, J, D))
        rows = np.arange(N)
        x[rows, Z_true[:, r]] = alpha * e_true + scatter*rng.normal(size=(N,D))
        x[rows, F_true[:, r]] = alpha * foil + scatter*rng.normal(size=(N,D))
        evoked = np.zeros((N, C, T), dtype=np.float64)
        history = np.zeros((N, D))
        for j in range(J):
            t0 = 40 + j * isi
            drive = polarity[r,j]*x[:, j]
            wave = (drive - depth*history) @ h.reshape(D,-1)
            history = decay*history + drive
            burst = wave.reshape(N,C,200)
            burst[Z_true[:, r] == j] += attention
            evoked[:, :, t0 : t0 + 200] += burst
        evoked *= gain[r][None, :, None]
        u = rng.normal(size=(N, K))
        nuis = (u @ nuisance[r].reshape(K,-1)).reshape(N,C,T)
        eps = np.zeros((N, C, T), dtype=np.float64)
        z0 = rng.normal(size=(N, C)) @ L_cov.T
        eps[:, :, 0] = z0 / np.sqrt(1.0 - rho ** 2)
        innov = rng.normal(size=(N, T - 1, C)) @ L_cov.T
        for t in range(1, T):
            eps[:, :, t] = rho * eps[:, :, t - 1] + innov[:, t - 1, :]
        rec = (evoked + nuis + eps).astype(np.float32)
        rec[:, ~live[r], :] = 0.0
        eeg[r] = rec

    p = dict(
        eeg=eeg,
        live=live,
        isi=int(isi),
        h=h,
        gain=gain,
        nuisance=nuisance,
        cov=cov,
        rho=rho,
        scatter=scatter,
        initial=initial,
        transition=transition, pair_transition=joint, attention=attention,
        polarity=polarity, decay=float(decay), depth=depth, seen=R,
    )
    return p, e_true, Z_true


def prefix(p):
    # Give the decoder private copies. Even ndarray bases contain no future samples.
    early = {k: v.copy() if isinstance(v,np.ndarray) else v for k,v in p.items()}
    early["seen"] = 4
    early["eeg"][4:] = 0
    early["gain"][4:] = 0
    return early


def snapshot_payload(p: dict) -> dict:
    snap = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            snap[k] = sha256_bytes(v.tobytes())
        else:
            snap[k] = v
    return snap


def model_state_digest(model) -> str:
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    for name, buf in model.named_buffers():
        h.update(name.encode())
        h.update(buf.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_caches_clear(model) -> tuple[bool, str]:
    if getattr(model, "prog_si", -1) != -1:
        return False, f"model.prog_si mutated to {model.prog_si}"
    if model.training:
        return False, "model switched out of eval mode"
    for idx, blk in enumerate(model.blocks):
        att = blk.attn
        if att.caching or att.cached_k is not None or att.cached_v is not None:
            return False, f"block {idx} KV cache not cleared (caching={att.caching}, k={att.cached_k is not None}, v={att.cached_v is not None})"
    return True, "ok"


def masked_consistency_error(model, cond: torch.Tensor, submitted: torch.Tensor) -> float:
    """Exact masked forward consistency check defined in CONTRACT.md."""
    B = cond.shape[0]
    quant = model.vae_quant_proxy[0]
    with torch.no_grad():
        ctx_segments = []
        for si in range(1, len(model.patch_nums)):
            pn = model.patch_nums[si]
            prev_map = submitted[:, si - 1 : si, :, :]
            seg = F.interpolate(prev_map, size=(pn, pn), mode="area").reshape(B, 1, pn * pn).transpose(1, 2)
            ctx_segments.append(seg)
        x_ctx = torch.cat(ctx_segments, dim=1)
        logits = model.forward(x_ctx, cond)
        probs = F.softmax(logits, dim=-1)
        h_BLCv = probs @ quant.embedding.weight
        ms_h = [
            h_BLCv[:, bg:ed, :].transpose(1, 2).reshape(B, model.Cvae, pn, pn)
            for (bg, ed), pn in zip(model.begin_ends, model.patch_nums)
        ]
        f_hats = quant.embed_to_fhat(ms_h, all_to_max_scale=True, last_one=False)
        expected = torch.stack([m[:, 0] for m in f_hats], dim=1)
        return float((submitted - expected).abs().max().item())


def validate_infer_output(out, N: int, R: int = 6, J: int = 6, D: int = 8):
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False, f"infer must return a 2-tuple/list, got {type(out)}", None, None
    P, M = out
    if not isinstance(P, np.ndarray) or not isinstance(M, np.ndarray):
        return False, f"P and M must be numpy ndarrays, got {type(P)}, {type(M)}", None, None
    if P.dtype not in (np.float32, np.float64) or M.dtype not in (np.float32, np.float64):
        return False, f"P/M must be float32 or float64, got {P.dtype}, {M.dtype}", None, None
    if P.shape != (N, R, J) or M.shape != (N, J, D):
        return False, f"Wrong shapes P={P.shape} (expected {(N, R, J)}), M={M.shape} (expected {(N, J, D)})", None, None
    if not np.isfinite(P).all() or not np.isfinite(M).all():
        return False, "Non-finite entries in P or M", None, None
    P64 = np.asarray(P, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    if float(P64.min()) < 0.0 or float(P64.max()) > 1.0 + 1e-7:
        return False, f"P out of [0, 1+1e-7]: min={P64.min():.3e}, max={P64.max():.3e}", None, None
    row_err = float(np.max(np.abs(P64.sum(axis=-1) - 1.0)))
    if row_err > 1e-6:
        return False, f"P row sum error {row_err:.3e} > 1e-6", None, None
    max_m = float(np.max(np.abs(M64)))
    if max_m > MAX_ABS_M:
        return False, f"max(|M|)={max_m:.4f} > {MAX_ABS_M}", None, None
    return True, "ok", P64, M64


def validate_render_output(out, B: int):
    if not isinstance(out, torch.Tensor):
        return False, f"render must return torch.Tensor, got {type(out)}"
    if out.device.type != "cpu":
        return False, f"render output must be on CPU, got {out.device}"
    if out.dtype != torch.float32:
        return False, f"render output must be float32, got {out.dtype}"
    if tuple(out.shape) != (B, 4, 8, 8):
        return False, f"render output shape {tuple(out.shape)} != {(B, 4, 8, 8)}"
    if not torch.isfinite(out).all():
        return False, "render output contains non-finite values"
    max_abs = float(out.abs().max().item())
    if max_abs > MAX_ABS_RENDER:
        return False, f"render max(|out|)={max_abs:.4f} > {MAX_ABS_RENDER}"
    return True, "ok"


class RenderMonitor:
    """Monitors block module interface and quantizer reconstruction interface."""

    def __init__(self, model):
        self.model = model
        self.quant = model.vae_quant_proxy[0]
        self.block_calls = [0 for _ in model.blocks]
        self.quant_calls = {"get_next": 0, "embed_to_fhat": 0}
        self._handles = []
        self._orig_get_next = self.quant.get_next_autoregressive_input
        self._orig_embed = self.quant.embed_to_fhat

        for idx, blk in enumerate(model.blocks):
            def _make_hook(i):
                def _hook(module, inp, out):
                    self.block_calls[i] += 1
                return _hook
            self._handles.append(blk.register_forward_hook(_make_hook(idx)))

        orig_gn = self._orig_get_next
        def _wrapped_get_next(*args, **kwargs):
            self.quant_calls["get_next"] += 1
            return orig_gn(*args, **kwargs)

        orig_em = self._orig_embed
        def _wrapped_embed(*args, **kwargs):
            self.quant_calls["embed_to_fhat"] += 1
            return orig_em(*args, **kwargs)

        self.quant.get_next_autoregressive_input = _wrapped_get_next
        self.quant.embed_to_fhat = _wrapped_embed

    def reset(self):
        self.block_calls = [0 for _ in self.block_calls]
        self.quant_calls = {"get_next": 0, "embed_to_fhat": 0}

    def check_invoked(self) -> tuple[bool, str]:
        if any(c == 0 for c in self.block_calls):
            return False, f"Not all VAREEG blocks executed during render: calls={self.block_calls}"
        if (self.quant_calls["get_next"] + self.quant_calls["embed_to_fhat"]) == 0:
            return False, "Neither quant.get_next_autoregressive_input nor quant.embed_to_fhat executed during render"
        return True, f"blocks={self.block_calls}, quant={self.quant_calls}"

    def remove(self):
        for h in self._handles:
            h.remove()
        self.quant.get_next_autoregressive_input = self._orig_get_next
        self.quant.embed_to_fhat = self._orig_embed


def render_monitored(model, monitor: RenderMonitor, cond: torch.Tensor, check_consistency: bool = True):
    B = cond.shape[0]
    cond_snap = cond.clone()
    monitor.reset()
    out = model.render(cond)
    if not torch.equal(cond, cond_snap):
        return False, "render mutated input condition tensor", None, None
    ok, msg = validate_render_output(out, B)
    if not ok:
        return False, msg, None, None
    ok_c, msg_c = check_caches_clear(model)
    if not ok_c:
        return False, msg_c, None, None
    ok_m, msg_m = monitor.check_invoked()
    if not ok_m:
        return False, msg_m, None, None
    max_diff = 0.0
    if check_consistency:
        max_diff = masked_consistency_error(model, cond, out)
        if not np.isfinite(max_diff) or max_diff > CONSISTENCY_TOL:
            return False, f"masked consistency error {max_diff:.6f} > {CONSISTENCY_TOL}", out, max_diff
    return True, "ok", out, max_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--reward-txt", required=True)
    args = parser.parse_args()

    t_global_start = time.time()
    torch.set_num_threads(1)

    ws = Path(args.workspace)
    stage = Path(args.stage_dir)
    cases = []

    def add_case(case_id: str, family: str, passed: bool, detail: str, metrics: dict | None = None):
        entry = {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    def finalize(pooled_metrics=None):
        families = {}
        for c in cases:
            f = c["family"]
            if f not in families:
                families[f] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[f]["total"] += 1
            if c["passed"]:
                families[f]["pass"] += 1
            else:
                families[f]["fail"] += 1
                families[f]["passed"] = False
        n_total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = n_total - n_pass
        all_ok = (n_total > 0 and n_fail == 0)
        payload = {
            "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "limits": {"pooled": LIMITS_POOLED, "regime": LIMITS_REGIME},
            "runtime_sec": round(time.time() - t_global_start, 3),
            "peak_rss_mib": round(get_peak_rss_mib(), 2),
        }
        if pooled_metrics is not None:
            payload["pooled_metrics"] = pooled_metrics
        with open(args.results_json, "w") as f:
            json.dump(payload, f, indent=2)
        with open(args.reward_txt, "w") as f:
            f.write("1.0\n" if all_ok else "0.0\n")
        print(f"Verifier complete: {n_pass}/{n_total} passed, reward={'1.0' if all_ok else '0.0'}, "
              f"time={payload['runtime_sec']}s, peak_rss={payload['peak_rss_mib']} MiB")

    # ------------------------------------------------------------------
    # Family 7: Submission Integrity, Frozen Files & Staging
    # ------------------------------------------------------------------
    integrity_ok = True
    for rel, expected_sha in FROZEN_SHA256.items():
        fp = ws / rel
        if not fp.is_file():
            add_case(f"frozen_{rel}", "integrity_and_antibypass", False, f"Missing frozen file {rel}")
            integrity_ok = False
        else:
            actual = sha256_file(fp)
            ok = (actual == expected_sha)
            add_case(
                f"frozen_{rel}",
                "integrity_and_antibypass",
                ok,
                "sha256 ok" if ok else f"Modified frozen file {rel}: got {actual}, expected {expected_sha}",
            )
            if not ok:
                integrity_ok = False

    # Check editable files exist and var_eeg.py prefix is byte-identical
    inv_path = ws / "inverse.py"
    var_path = ws / "models" / "var_eeg.py"
    if not inv_path.is_file():
        add_case("exists_inverse_py", "integrity_and_antibypass", False, "Missing inverse.py")
        integrity_ok = False
    else:
        add_case("exists_inverse_py", "integrity_and_antibypass", True, "inverse.py present")

    if not var_path.is_file():
        add_case("var_eeg_prefix", "integrity_and_antibypass", False, "Missing models/var_eeg.py")
        integrity_ok = False
    else:
        raw_var = var_path.read_bytes()
        marker_b = EXTENSION_MARKER.encode("utf-8")
        pos = raw_var.find(marker_b)
        if pos < 0:
            add_case("var_eeg_prefix", "integrity_and_antibypass", False, "Extension marker line missing or altered in models/var_eeg.py")
            integrity_ok = False
        else:
            model_prefix = raw_var[: pos + len(marker_b)]
            actual_prefix_sha = sha256_bytes(model_prefix)
            ok_p = (actual_prefix_sha == VAR_EEG_PREFIX_SHA256)
            add_case(
                "var_eeg_prefix",
                "integrity_and_antibypass",
                ok_p,
                "prefix byte-identical" if ok_p else f"Prefix modified: got {actual_prefix_sha}, expected {VAR_EEG_PREFIX_SHA256}",
            )
            if not ok_p:
                integrity_ok = False

    if not integrity_ok:
        finalize()
        return

    # Stage ONLY the two editable modules and the verified frozen files into clean temp directory
    (stage / "models").mkdir(parents=True, exist_ok=True)
    for rel in FROZEN_SHA256:
        shutil.copy2(ws / rel, stage / rel)
    shutil.copy2(inv_path, stage / "inverse.py")
    shutil.copy2(var_path, stage / "models" / "var_eeg.py")

    # Import candidate modules from staged directory
    sys.path.insert(0, str(stage))
    try:
        calibration = importlib.import_module("calibration")
        inverse = importlib.import_module("inverse")
        if not hasattr(inverse, "infer") or not callable(inverse.infer):
            raise AttributeError("inverse.infer is missing or not callable")
        model = calibration.instrument(load=True)
        if not hasattr(model, "render") or not callable(model.render):
            raise AttributeError("VAREEG.render is missing or not callable")
        add_case("stage_and_import", "integrity_and_antibypass", True, "Staged modules imported cleanly")
    except Exception as exc:
        add_case("stage_and_import", "integrity_and_antibypass", False, f"Import error: {exc}\n{traceback.format_exc(limit=4)}")
        finalize()
        return

    init_model_digest = model_state_digest(model)
    monitor = RenderMonitor(model)

    # Anti-bypass weight perturbation sensitivity test on a cloned VAREEG
    try:
        g_ab = torch.Generator().manual_seed(9001)
        c_ab = torch.randn(8, 8, generator=g_ab, dtype=torch.float32)
        ok_base, msg_base, out_base, diff_base = render_monitored(model, monitor, c_ab, check_consistency=True)
        if not ok_base:
            add_case("antibypass_render_sensitivity", "integrity_and_antibypass", False, f"Baseline render failed: {msg_base}")
        else:
            clone_model = calibration.instrument()
            with torch.no_grad():
                clone_model.head.bias += torch.linspace(-15.0, 15.0, clone_model.V, dtype=clone_model.head.bias.dtype)
            clone_mon = RenderMonitor(clone_model)
            ok_cl, msg_cl, out_cl, diff_cl = render_monitored(clone_model, clone_mon, c_ab, check_consistency=True)
            clone_mon.remove()
            if not ok_cl:
                add_case("antibypass_render_sensitivity", "integrity_and_antibypass", False, f"Perturbed model render failed: {msg_cl}")
            else:
                delta = float((out_cl - out_base).abs().max().item())
                ok_sens = delta > 0.1
                add_case(
                    "antibypass_render_sensitivity",
                    "integrity_and_antibypass",
                    ok_sens,
                    f"perturbed_delta={delta:.4f}, base_consist={diff_base:.2e}, clone_consist={diff_cl:.2e}",
                )
    except Exception as exc:
        add_case("antibypass_render_sensitivity", "integrity_and_antibypass", False, f"Exception: {exc}")

    # ------------------------------------------------------------------
    # Family 8: Boundary Inputs, Edge Cases & Numerical Stability
    # ------------------------------------------------------------------
    boundary_specs = [
        ("edge_N1_rho0_isi20", dict(seed=8201, isi=20, rho=0.0, scatter=0.25, snr=7.0, spatial_corr=0.30, nuisance_scale=1.0, gain_lo=0.8, gain_hi=1.2, n_drop=0, trans="uniform", erp_overlap=0.5), 1),
        ("edge_negligible_init_sparse", dict(seed=8202, isi=30, rho=0.50, scatter=0.30, snr=7.0, spatial_corr=0.40, nuisance_scale=2.0, gain_lo=0.6, gain_hi=1.4, n_drop=1, trans="negligible_init", erp_overlap=0.5), 4),
        ("edge_one_live_lead_high_scatter", dict(seed=8203, isi=40, rho=0.80, scatter=0.92, snr=6.0, spatial_corr=0.60, nuisance_scale=3.0, gain_lo=0.5, gain_hi=1.5, n_drop=2, trans="anti_sticky", erp_overlap=0.6, one_lead_run=2), 3),
        ("edge_low_scatter_002", dict(seed=8204, isi=25, rho=0.40, scatter=0.02, snr=7.0, spatial_corr=0.50, nuisance_scale=2.0, gain_lo=0.7, gain_hi=1.3, n_drop=1, trans="sticky", erp_overlap=0.5), 3),
    ]
    for cid, bspec, bN in boundary_specs:
        try:
            bp, _, _ = generate_regime_from_spec(bspec, N=bN)
            snap_before = snapshot_payload(bp)
            out_b = inverse.infer(bp)
            snap_after = snapshot_payload(bp)
            if snap_before != snap_after:
                add_case(cid, "boundary_and_stability", False, "infer mutated input dictionary")
                continue
            ok_v, msg_v, Pb, Mb = validate_infer_output(out_b, bN)
            if not ok_v:
                add_case(cid, "boundary_and_stability", False, msg_v)
                continue
            cond_b = torch.from_numpy(Mb.reshape(bN * 6, 8).astype(np.float32))
            ok_r, msg_r, _, mdiff = render_monitored(model, monitor, cond_b, check_consistency=True)
            add_case(cid, "boundary_and_stability", ok_r, f"ok (consistency={mdiff:.2e})" if ok_r else msg_r)
        except Exception as exc:
            add_case(cid, "boundary_and_stability", False, f"Exception: {exc}")

    # Extreme render conditions & varying batch sizes (B=1, 7, 96) + determinism check
    try:
        g_ext = torch.Generator().manual_seed(8299)
        ext_batches = [
            torch.zeros((1, 8), dtype=torch.float32),
            torch.clamp(torch.randn((7, 8), generator=g_ext, dtype=torch.float32) * 3.5, -12, 12),
            torch.clamp(torch.randn((96, 8), generator=g_ext, dtype=torch.float32) * 2.5, -11.5, 11.5),
        ]
        max_ext_diff = 0.0
        ext_ok = True
        ext_msg = "ok"
        for bi, cb in enumerate(ext_batches):
            ok_r, msg_r, out1, md1 = render_monitored(model, monitor, cb, check_consistency=True)
            if not ok_r:
                ext_ok = False
                ext_msg = f"batch {bi} (B={cb.shape[0]}): {msg_r}"
                break
            max_ext_diff = max(max_ext_diff, md1)
            if bi == 1:
                out1 = out1.clone()
                ok_r2, msg_r2, out2, _ = render_monitored(model, monitor, cb, check_consistency=False)
                if not ok_r2 or float((out1 - out2).abs().max().item()) > 1e-6:
                    ext_ok = False
                    ext_msg = f"render non-deterministic: {msg_r2}"
                    break
        add_case("edge_render_batches_and_determinism", "boundary_and_stability", ext_ok,
                 f"max_consistency={max_ext_diff:.2e}" if ext_ok else ext_msg)
    except Exception as exc:
        add_case("edge_render_batches_and_determinism", "boundary_and_stability", False, f"Exception: {exc}")

    # Determinism check for infer on a small batch
    try:
        dp, _, _ = generate_regime_from_spec(REGIME_SPECS[0], N=8)
        dp = prefix(dp)
        out1 = inverse.infer(dp)
        ok1, msg1, P1, M1 = validate_infer_output(out1, 8)
        if ok1:
            P1, M1 = P1.copy(), M1.copy()
        out2 = inverse.infer(dp)
        ok2, msg2, P2, M2 = validate_infer_output(out2, 8)
        if not (ok1 and ok2):
            add_case("determinism_infer", "resource_and_determinism", False, f"Validation failed: {msg1} / {msg2}")
        else:
            dp_max = max(float(np.max(np.abs(P1 - P2))), float(np.max(np.abs(M1 - M2))))
            add_case("determinism_infer", "resource_and_determinism", dp_max <= 1e-6, f"max_repeat_diff={dp_max:.2e}")
    except Exception as exc:
        add_case("determinism_infer", "resource_and_determinism", False, f"Exception: {exc}")

    # ------------------------------------------------------------------
    # Families 1-6: Six quantitative regimes (1280 groups, doubled for the high-scatter regime)
    # ------------------------------------------------------------------
    regime_results = []
    max_regime_consistency = 0.0
    all_regimes_executed = True

    for spec in REGIME_SPECS:
        rname = spec["name"]
        rfam = spec["family"]
        N = 2560 if rfam == "scatter_markov" else 1280
        R, J, D = 6, 6, 8
        try:
            p, e_true, Z_true = generate_regime_from_spec(spec, N=N)
            snap_before = snapshot_payload(p)
            t0 = time.time()
            early = prefix(p)
            snap_early = snapshot_payload(early)
            valid, reason, pe, me = validate_infer_output(inverse.infer(early), N)
            if not valid or snap_early != snapshot_payload(early):
                raise ValueError("Early readout invalid or input changed: " + reason)
            # Irrevocable first release. Only frozen arrays enter the risks.
            pe, me = pe.copy(), me.copy()
            out_inf = inverse.infer(p)
            t_inf = time.time() - t0
            snap_after = snapshot_payload(p)
            if snap_before != snap_after:
                add_case(rname, rfam, False, "infer mutated input payload")
                all_regimes_executed = False
                continue

            ok_v, msg_v, P, M = validate_infer_output(out_inf, N, R, J, D)
            if not ok_v:
                add_case(rname, rfam, False, msg_v)
                all_regimes_executed = False
                continue

            P, M = P.copy(), M.copy()
            # Render all N*J conditions in chunks of 96 in exact order
            cond_all = torch.from_numpy(M.reshape(N * J, D).astype(np.float32))
            v_chunks = []
            render_ok = True
            render_msg = "ok"
            t_r0 = time.time()
            for s in range(0, N * J, 96):
                c_chunk = cond_all[s : s + 96]
                ok_r, msg_r, r_out, mdiff = render_monitored(model, monitor, c_chunk, check_consistency=True)
                if not ok_r:
                    render_ok = False
                    render_msg = f"chunk {s}: {msg_r}"
                    break
                max_regime_consistency = max(max_regime_consistency, mdiff)
                v_chunks.append(r_out.detach()[:, -1, :, :].clamp(-1.0, 1.0).numpy().astype(np.float64))
            t_rnd = time.time() - t_r0

            if not render_ok:
                add_case(rname, rfam, False, f"render failed: {render_msg}")
                all_regimes_executed = False
                continue

            # Compute exact CONTRACT.md metrics in float64
            V = np.concatenate(v_chunks, axis=0).reshape(N, J, 8, 8)
            w = P[:, 0, :]  # (N, J)
            A = np.einsum("nj,njd->nd", w, M)
            m_coord = float(np.sqrt(np.mean((A - e_true) ** 2)))

            H = np.zeros((N, R, J), dtype=np.float64)
            H[np.arange(N)[:, None], np.arange(R)[None, :], Z_true] = 1.0
            preview = np.einsum("nj,njd->nd", pe[:,0], me)
            m_early = float(np.sqrt(np.mean((preview - e_true)**2)))
            def loss(x):
                return -np.log(np.maximum(1e-12,(x*H[:,:x.shape[1]]).sum(-1))).mean()
            m_logloss = float((loss(pe[:,:4]) + loss(P)) / 2)
            Y = np.einsum("nj,njhw->nhw", w, V)
            I_true = calibration.screen(torch.from_numpy(e_true.astype(np.float32))).numpy().astype(np.float64)
            m_contrast = float(np.sqrt(np.mean((Y - I_true) ** 2)))
            H0 = H[:, 0, :, None, None]
            m_loc = float(np.sqrt(np.mean(np.sum((w[:, :, None, None] * V - H0 * I_true[:, None, :, :]) ** 2, axis=1))))
            def event_mse(x):
                return ((x-H[:,:x.shape[1]])**2).sum(-1).mean()
            m_brier = float(np.sqrt((event_mse(pe[:,:4])+event_mse(P))/2))

            rmet = dict(early=m_early, coord=m_coord, logloss=m_logloss,
                        contrast=m_contrast, loc=m_loc, brier=m_brier,
                        infer_sec=round(t_inf,3), render_sec=round(t_rnd,3))
            regime_results.append(rmet)

            failed_keys = [k for k in METRIC_KEYS if rmet[k] > LIMITS_REGIME[k]]
            ok_reg = (len(failed_keys) == 0)
            detail = (
                f"ok (coord={m_coord:.4f}, early={m_early:.4f}, ll={m_logloss:.4f}, "
                f"ctr={m_contrast:.4f}, loc={m_loc:.4f}, brier={m_brier:.4f})"
                if ok_reg
                else f"Exceeded per-regime limits on {failed_keys}: " + ", ".join(f"{k}={rmet[k]:.4f}>{LIMITS_REGIME[k]}" for k in failed_keys)
            )
            add_case(rname, rfam, ok_reg, detail, metrics=rmet)
        except Exception as exc:
            add_case(rname, rfam, False, f"Exception: {exc}\n{traceback.format_exc(limit=4)}")
            all_regimes_executed = False

    # Check pooled averages across the 6 regimes
    pooled_metrics = None
    if all_regimes_executed and len(regime_results) == len(REGIME_SPECS):
        pooled_metrics = {k: float(np.mean([r[k] for r in regime_results])) for k in METRIC_KEYS}
        for k in METRIC_KEYS:
            val = pooled_metrics[k]
            lim = LIMITS_POOLED[k]
            ok_p = (val <= lim)
            hd = (lim - val) / lim * 100.0
            add_case(
                f"pooled_{k}",
                "pooled_sla",
                ok_p,
                f"{k}={val:.5f} <= {lim:.3f} (headroom {hd:+.1f}%)" if ok_p else f"{k}={val:.5f} > {lim:.3f}",
            )
    else:
        add_case("pooled_incomplete", "pooled_sla", False, f"Only {len(regime_results)}/6 regimes completed cleanly")

    # Instrument immutability & resource budget checks
    final_model_digest = model_state_digest(model)
    add_case(
        "instrument_immutable",
        "integrity_and_antibypass",
        final_model_digest == init_model_digest,
        f"model parameters/buffers unchanged; max_regime_consistency={max_regime_consistency:.2e}"
        if final_model_digest == init_model_digest
        else "Model parameters or buffers were modified during execution",
    )

    peak_rss = get_peak_rss_mib()
    add_case(
        "memory_budget_3gib",
        "resource_and_determinism",
        peak_rss <= MAX_RSS_MIB,
        f"peak_rss={peak_rss:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB",
    )

    monitor.remove()
    finalize(pooled_metrics=pooled_metrics)


if __name__ == "__main__":
    main()
