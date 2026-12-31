#!/usr/bin/env python3
"""Independent hidden verifier for two-lane split-panel single-cell reconstruction."""

import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

EXPECTED_UNCHANGED_SHA256 = {
    "CONTRACT.md": "462e8db1cf93a47ed5554f542bdfd72cff72a8b06673961d742e0772ac85ad66",
    "LICENSE.md": "aaf473b176a223eeccd843bad7d5453501d826f6f939d44f8957b8f6f2e5cc81",
    "counts.py": "b843ff3633dc1f301cc82042ba669555875171a67779b7bacc1c4ea1fb72665f",
    "layers.py": "e0edb64187046e02964824745916972ea8a6ce4fa475ea7295c4d18c818afe96",
    "panel.py": "13a77dfd27485adbdab8bbac07abcbd03f564c8f63d99da3f9570a889d1bb80f",
    "smoke.py": "5865ebb2c5fa7c62d78cff55f72c50ffb2dab55c86c6db5cf553ff710be2fee6",
}
NNETS_PREFIX_LEN = 1825
NNETS_PREFIX_SHA256 = "cb648ca2289a7fe2dffe82f7ff196639bfc74a56269346e53a9ca752d5d675d8"
NNETS_MARKER = b"    def reconstruct("

METRICS = ("lineage", "active", "resting", "ambient", "split", "boundary")
REGIMES = (
    "Index dropout",
    "Rapid reversals",
    "Lot contrast",
    "Partial panel",
    "Short islands",
    "Depth and prevalence skew",
)
CEILINGS = {
    "Index dropout":             (0.0397, 0.0354, 0.0403, 0.1224, 62.8, 160.2),
    "Rapid reversals":           (0.0333, 0.0380, 0.0430, 0.1214, 59.9, 154.3),
    "Lot contrast":              (0.0364, 0.0334, 0.0381, 0.1237, 58.4, 148.6),
    "Partial panel":             (0.0391, 0.0345, 0.0380, 0.1238, 60.4, 165.3),
    "Short islands":             (0.0433, 0.0394, 0.0439, 0.1084, 64.7, 128.8),
    "Depth and prevalence skew": (0.0334, 0.0477, 0.0364, 0.1223, 60.7, 148.8),
    "Pooled":                    (0.0366, 0.0371, 0.0390, 0.1174, 59.7, 147.4),
}

FIELDS_PER_REGIME = 72
MAX_RSS_MIB = 3072.0
MASTER_SEED = 71924600


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sample_markov_tracks(rng, B, L, K, pi, p_stay, short_island_rate=0.0):
    states = np.empty((B, L), dtype=np.int64)
    for b in range(B):
        s = int(rng.choice(K, p=pi))
        states[b, 0] = s
        t = 1
        while t < L:
            if short_island_rate > 0.0 and rng.random() < short_island_rate and t + 2 < L:
                other_p = pi.copy()
                other_p[s] = 0.0
                other_p /= other_p.sum()
                isl = int(rng.choice(K, p=other_p))
                isl_len = int(rng.choice([1, 2], p=[0.55, 0.45]))
                for d in range(min(isl_len, L - t)):
                    states[b, t + d] = isl
                t += isl_len
                if t < L:
                    states[b, t] = s
                    t += 1
            else:
                if rng.random() >= p_stay:
                    other_p = pi.copy()
                    other_p[s] = 0.0
                    other_p /= other_p.sum()
                    s = int(rng.choice(K, p=other_p))
                states[b, t] = s
                t += 1
    return states


def sample_ambient_tracks(rng, B, L, mean_logit=-1.0, std_logit=1.0, rho=0.91, jump_prob=0.07, drift_std=0.045):
    f = np.empty((B, L), dtype=np.float64)
    innov_std = std_logit * math.sqrt(max(1e-4, 1.0 - rho * rho))
    for b in range(B):
        cur = float(rng.normal(mean_logit, std_logit))
        drift = float(rng.normal(0.0, drift_std))
        for t in range(L):
            if t > 0:
                if rng.random() < jump_prob:
                    cur = float(rng.normal(mean_logit, std_logit))
                else:
                    cur = mean_logit + rho * (cur - mean_logit) + drift + float(rng.normal(0.0, innov_std))
            val = 1.0 / (1.0 + math.exp(-float(np.clip(cur, -5.0, 4.0))))
            f[b, t] = float(np.clip(val, 0.01, 0.90))
    return f


def make_synthetic_field(
    panel_mod,
    rng,
    C,
    L,
    *,
    lin_stay=0.92,
    resp_stay=0.905,
    short_isl=0.0,
    lin_pi=None,
    resp_pi=None,
    amb_mean_logit=-1.00,
    amb_std_logit=1.02,
    amb_rho=0.91,
    amb_jump=0.070,
    amb_drift=0.045,
    amb_like_active=0.60,
    depth_levels=(42.0, 74.0, 122.0),
    depth_probs=(0.32, 0.44, 0.24),
    sigma_e=0.36,
    exposure=22.0,
    sigma_m=0.38,
    n_unmeasured=24,
    tag_lambda=1.8,
    flip_base=0.06,
    flip_burst_prob=0.06,
    flip_burst_rate=0.30,
    require_populations=True,
):
    G = 96
    B = 2 * C
    N = B * L
    panel_seed = int(rng.integers(1000, 10_000_000))

    if lin_pi is None:
        lin_pi = np.ones(5, dtype=np.float64) / 5.0
    if resp_pi is None:
        resp_pi = np.array([0.45, 0.275, 0.275], dtype=np.float64)
    depth_levels = np.asarray(depth_levels, dtype=np.float64)
    depth_probs = np.asarray(depth_probs, dtype=np.float64)

    genes_np = rng.permutation(np.arange(1, G + 1, dtype=np.int64))
    genes = torch.from_numpy(genes_np)
    with torch.no_grad():
        dec, head, latent = panel_mod.checkpoint(panel_seed)
        P_t, theta_t = panel_mod.profiles(dec, head, latent, genes)
        P = P_t.numpy().copy()
        theta = theta_t[0].numpy().copy()

    band = np.array([0] * 48 + [1] * 48, dtype=np.int64)
    rng.shuffle(band)
    paths = np.stack([rng.permutation(N).reshape(B, L) for _ in range(3)], axis=0)
    pairs = rng.permutation(N).reshape(C, L, 2)

    for _attempt in range(64):
        l_tracks = sample_markov_tracks(rng, B, L, 5, lin_pi, lin_stay, short_isl)
        r_tracks = sample_markov_tracks(rng, B, L, 3, resp_pi, resp_stay, short_isl)
        l_true = np.empty(N, dtype=np.int64)
        r_true = np.empty(N, dtype=np.int64)
        l_true[paths[0].ravel()] = l_tracks.ravel()
        r_true[paths[1].ravel()] = r_tracks.ravel()
        if not require_populations:
            break
        has_act = bool((r_true > 0).any())
        has_rest = bool((r_true == 0).any())
        has_bnd = bool((l_tracks[:, 1:] != l_tracks[:, :-1]).any() or (r_tracks[:, 1:] != r_tracks[:, :-1]).any())
        if has_act and has_rest and has_bnd:
            break

    f_tracks = sample_ambient_tracks(rng, B, L, amb_mean_logit, amb_std_logit, amb_rho, amb_jump, amb_drift)
    f_true = np.empty(N, dtype=np.float64)
    f_true[paths[2].ravel()] = f_tracks.ravel()
    k_true = 3 * l_true + r_true

    act_r = int(rng.choice([1, 2]))
    lin_w = rng.dirichlet(np.ones(5) * 1.5)
    active_mix = (lin_w[:, None] * P[act_r::3, :]).sum(axis=0)
    bg = rng.dirichlet(np.ones(G) * 1.5)
    ambient = amb_like_active * active_mix + (1.0 - amb_like_active) * bg
    ambient = ambient / ambient.sum()

    pair_depth = rng.choice(depth_levels, size=(C, L), p=depth_probs)
    depth = np.empty(N, dtype=np.float64)
    depth[pairs[:, :, 0]] = pair_depth
    depth[pairs[:, :, 1]] = pair_depth

    log_e = rng.normal(0.0, sigma_e, size=G)
    e = np.exp(log_e)
    spike = rng.poisson(exposure * e).astype(np.int64)

    z_cart = np.array([0, 1, 2] * (C // 3) + list(rng.integers(0, 3, size=C % 3)), dtype=np.int64)
    rng.shuffle(z_cart)
    log_m = rng.normal(0.0, sigma_m, size=(3, G))
    for _ in range(3):
        log_m -= log_m.mean(axis=0, keepdims=True)
        log_m -= log_m.mean(axis=1, keepdims=True)
    m = np.exp(log_m)

    cell_cart = np.empty(N, dtype=np.int64)
    for c in range(C):
        cell_cart[pairs[c].ravel()] = c
    cell_lot = z_cart[cell_cart]

    comp = (1.0 - f_true[:, None]) * P[k_true] + f_true[:, None] * ambient[None, :]
    mu = depth[:, None] * e[None, :] * m[cell_lot] * comp
    gamma_rate = rng.gamma(shape=theta[None, :], scale=np.maximum(mu, 1e-12) / theta[None, :])
    X = rng.poisson(gamma_rate).astype(np.int64)

    for _attempt in range(64):
        s = np.empty((C, L, 2), dtype=np.int64)
        for c in range(C):
            for b_idx in range(2):
                s[c, 0, b_idx] = int(rng.integers(0, 2))
                in_burst = False
                for t in range(1, L):
                    if rng.random() < flip_burst_prob:
                        in_burst = not in_burst
                    q = flip_burst_rate if in_burst else flip_base
                    s[c, t, b_idx] = s[c, t - 1, b_idx] ^ (1 if rng.random() < q else 0)
        if (not require_populations) or bool((s[:, :, 0] != s[:, :, 1]).any()):
            break

    counts = np.empty_like(X)
    b0_mask = band == 0
    b1_mask = band == 1
    p0_idx = pairs[:, :, 0]
    p1_idx = pairs[:, :, 1]
    s0_swap = s[:, :, 0] == 1
    s1_swap = s[:, :, 1] == 1

    # Vectorized band-wise lane swaps
    x0_b0 = X[p0_idx][:, :, b0_mask]
    x1_b0 = X[p1_idx][:, :, b0_mask]
    x0_b1 = X[p0_idx][:, :, b1_mask]
    x1_b1 = X[p1_idx][:, :, b1_mask]

    b0_cols = np.where(b0_mask)[0]
    b1_cols = np.where(b1_mask)[0]
    counts[p0_idx[:, :, None], b0_cols[None, None, :]] = np.where(s0_swap[:, :, None], x1_b0, x0_b0)
    counts[p1_idx[:, :, None], b0_cols[None, None, :]] = np.where(s0_swap[:, :, None], x0_b0, x1_b0)
    counts[p0_idx[:, :, None], b1_cols[None, None, :]] = np.where(s1_swap[:, :, None], x1_b1, x0_b1)
    counts[p1_idx[:, :, None], b1_cols[None, None, :]] = np.where(s1_swap[:, :, None], x0_b1, x1_b1)

    if n_unmeasured == 1:
        unmeas = rng.choice(G, size=1, replace=False)
    elif n_unmeasured >= 64:
        u0 = n_unmeasured // 2
        u1 = n_unmeasured - u0
        unmeas = np.concatenate([
            rng.choice(b0_cols, size=u0, replace=False),
            rng.choice(b1_cols, size=u1, replace=False),
        ])
    else:
        u0 = n_unmeasured // 2 + int(rng.integers(-3, 4))
        u0 = int(np.clip(u0, 1, min(32, n_unmeasured - 1)))
        u1 = n_unmeasured - u0
        unmeas = np.concatenate([
            rng.choice(b0_cols, size=u0, replace=False),
            rng.choice(b1_cols, size=u1, replace=False),
        ])
    counts[:, unmeas] = -1

    tags = np.empty((C, L, 2, 2), dtype=np.int64)
    p_match = tag_lambda * 0.84
    p_miss = tag_lambda * 0.16
    tags[:, :, :, 0] = rng.poisson(np.where(s == 0, p_match, p_miss))
    tags[:, :, :, 1] = rng.poisson(np.where(s == 1, p_match, p_miss))

    assay = {
        "counts": torch.from_numpy(counts),
        "depth": torch.from_numpy(depth),
        "ambient": torch.from_numpy(ambient),
        "spike": torch.from_numpy(spike),
        "exposure": float(exposure),
        "paths": torch.from_numpy(paths),
        "pairs": torch.from_numpy(pairs),
        "band": torch.from_numpy(band),
        "tags": torch.from_numpy(tags),
    }
    truth = {
        "P": P,
        "l": l_true,
        "r": r_true,
        "f": f_true,
        "s": s,
        "unmeas": unmeas,
        "paths": paths,
        "pairs": pairs,
    }
    return panel_seed, genes, assay, truth


def generate_regime_field(panel_mod, regime_name, field_idx):
    r_idx = REGIMES.index(regime_name)
    rng = np.random.default_rng(MASTER_SEED + r_idx * 10000 + field_idx * 53 + 17)

    shapes = [(6, 20), (6, 24), (6, 28), (8, 20)]
    C, L = shapes[field_idx % len(shapes)]
    kwargs = dict(
        lin_stay=0.92,
        resp_stay=0.905,
        short_isl=0.0,
        lin_pi=np.ones(5, dtype=np.float64) / 5.0,
        resp_pi=np.array([0.45, 0.275, 0.275], dtype=np.float64),
        amb_mean_logit=-1.00,
        amb_std_logit=0.96,
        amb_rho=0.925,
        amb_jump=0.048,
        amb_drift=0.040,
        amb_like_active=0.60,
        depth_levels=(42.0, 74.0, 122.0),
        depth_probs=(0.32, 0.44, 0.24),
        sigma_e=0.36,
        exposure=22.0,
        sigma_m=0.38,
        n_unmeasured=24,
        tag_lambda=1.8,
        flip_base=0.06,
        flip_burst_prob=0.06,
        flip_burst_rate=0.30,
    )

    if regime_name == "Index dropout":
        kwargs.update(
            tag_lambda=float(rng.uniform(0.05, 0.20)),
            flip_base=0.09,
            flip_burst_prob=0.08,
            depth_levels=(41.0, 71.0, 118.0),
        )
    elif regime_name == "Rapid reversals":
        kwargs.update(
            tag_lambda=float(rng.uniform(0.55, 1.10)),
            flip_base=0.21,
            flip_burst_prob=0.20,
            flip_burst_rate=0.48,
            depth_levels=(44.0, 76.0, 124.0),
        )
    elif regime_name == "Lot contrast":
        C, L = [(6, 24), (8, 20), (8, 24), (6, 28)][field_idx % 4]
        kwargs.update(
            sigma_m=0.88,
            exposure=18.0,
            depth_levels=(40.0, 70.0, 114.0),
        )
    elif regime_name == "Partial panel":
        kwargs.update(
            n_unmeasured=int(rng.integers(32, 39)),
            amb_like_active=0.56,
            depth_levels=(54.0, 92.0, 148.0),
        )
    elif regime_name == "Short islands":
        kwargs.update(
            lin_stay=0.875,
            resp_stay=0.860,
            short_isl=0.020,
            amb_std_logit=0.72,
            amb_rho=0.945,
            amb_jump=0.020,
            depth_levels=(66.0, 112.0, 174.0),
        )
    elif regime_name == "Depth and prevalence skew":
        lin_pi = rng.dirichlet([0.9, 1.5, 2.2, 2.8, 3.6])
        rng.shuffle(lin_pi)
        kwargs.update(
            depth_levels=(37.0, 78.0, 162.0),
            depth_probs=(0.45, 0.35, 0.20),
            lin_pi=lin_pi,
            resp_pi=np.array([0.66, 0.18, 0.16], dtype=np.float64),
            amb_like_active=0.48,
        )
    else:
        raise ValueError(f"Unknown regime: {regime_name}")

    return make_synthetic_field(panel_mod, rng, C, L, **kwargs)


def validate_outputs(result, N):
    if not isinstance(result, tuple) or len(result) != 2:
        return f"expected tuple of length 2, got {type(result).__name__}"
    w, f = result
    if not isinstance(w, torch.Tensor) or not isinstance(f, torch.Tensor):
        return f"outputs must be torch.Tensor, got ({type(w).__name__}, {type(f).__name__})"
    if w.is_sparse or f.is_sparse:
        return "outputs must be dense tensors"
    if w.device.type != "cpu" or f.device.type != "cpu":
        return f"outputs must be on CPU, got ({w.device}, {f.device})"
    if w.dtype != torch.float64 or f.dtype != torch.float64:
        return f"outputs must be torch.float64, got ({w.dtype}, {f.dtype})"
    if tuple(w.shape) != (N, 15) or tuple(f.shape) != (N,):
        return f"bad shapes: weights={tuple(w.shape)}, fraction={tuple(f.shape)}, expected ({N}, 15) and ({N},)"
    if not torch.isfinite(w).all() or not torch.isfinite(f).all():
        return "non-finite values in outputs"
    if float(w.min()) < 0.0 or float(w.max()) > 1.0:
        return f"weights out of [0,1]: [{float(w.min())}, {float(w.max())}]"
    if float(f.min()) < 0.0 or float(f.max()) > 1.0:
        return f"fraction out of [0,1]: [{float(f.min())}, {float(f.max())}]"
    row_err = float((w.sum(dim=1) - 1.0).abs().max())
    if row_err > 1e-7:
        return f"weights row sum error {row_err:.3e} > 1e-7"
    return None


def snapshot_inputs(dec, head, latent, genes, assay):
    snap = {
        "dec_params": [(k, v.detach().clone()) for k, v in dec.named_parameters()],
        "dec_bufs": [(k, v.detach().clone()) for k, v in dec.named_buffers()],
        "head_params": [(k, v.detach().clone()) for k, v in head.named_parameters()],
        "head_bufs": [(k, v.detach().clone()) for k, v in head.named_buffers()],
        "latent": latent.detach().clone(),
        "genes": genes.detach().clone(),
        "assay_keys": set(assay.keys()),
        "assay": {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in assay.items()
        },
    }
    return snap


def check_immutability(snap, dec, head, latent, genes, assay):
    if dec.training or head.training:
        return "model left in training mode"
    for (k, orig), (k2, cur) in zip(snap["dec_params"], dec.named_parameters()):
        if k != k2 or not torch.equal(orig, cur):
            return f"decoder parameter mutated: {k}"
    for (k, orig), (k2, cur) in zip(snap["dec_bufs"], dec.named_buffers()):
        if k != k2 or not torch.equal(orig, cur):
            return f"decoder buffer mutated: {k}"
    for (k, orig), (k2, cur) in zip(snap["head_params"], head.named_parameters()):
        if k != k2 or not torch.equal(orig, cur):
            return f"head parameter mutated: {k}"
    for (k, orig), (k2, cur) in zip(snap["head_bufs"], head.named_buffers()):
        if k != k2 or not torch.equal(orig, cur):
            return f"head buffer mutated: {k}"
    if not torch.equal(snap["latent"], latent):
        return "latent tensor mutated"
    if not torch.equal(snap["genes"], genes):
        return "genes tensor mutated"
    if set(assay.keys()) != snap["assay_keys"]:
        return "assay dict keys mutated"
    for k, orig in snap["assay"].items():
        cur = assay[k]
        if isinstance(orig, torch.Tensor):
            if not isinstance(cur, torch.Tensor) or not torch.equal(orig, cur):
                return f"assay[{k!r}] tensor mutated"
        elif cur != orig:
            return f"assay[{k!r}] value mutated"
    return None


def run_with_hooks(dec, head, latent, genes, assay):
    dec_calls = 0
    xattn_calls = 0
    head_calls = 0
    seen_latent_rows = np.zeros(latent.shape[0], dtype=bool)
    seen_dec_genes = set()
    seen_head_genes = set()

    def dec_hook(_mod, args, kwargs):
        nonlocal dec_calls
        dec_calls += 1
        x = args[0] if len(args) >= 1 else kwargs.get("x")
        g = args[1] if len(args) >= 2 else kwargs.get("genes")
        if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1:] == latent.shape[1:]:
            for k in range(latent.shape[0]):
                if not seen_latent_rows[k]:
                    diff = (x - latent[k].unsqueeze(0)).abs().amax(dim=(1, 2))
                    if bool((diff <= 1e-12).any()):
                        seen_latent_rows[k] = True
        if isinstance(g, torch.Tensor):
            seen_dec_genes.update(g.detach().cpu().reshape(-1).tolist())

    def xattn_hook(_mod, args, kwargs):
        nonlocal xattn_calls
        xattn_calls += 1

    def head_hook(_mod, args, kwargs):
        nonlocal head_calls
        head_calls += 1
        g = args[1] if len(args) >= 2 else kwargs.get("genes")
        if isinstance(g, torch.Tensor):
            seen_head_genes.update(g.detach().cpu().reshape(-1).tolist())

    h1 = dec.register_forward_pre_hook(dec_hook, with_kwargs=True)
    h2 = dec.decoder_cross_attention.register_forward_pre_hook(xattn_hook, with_kwargs=True)
    h3 = head.register_forward_pre_hook(head_hook, with_kwargs=True)
    snap = snapshot_inputs(dec, head, latent, genes, assay)
    try:
        with torch.no_grad():
            res = dec.reconstruct(head, latent, genes, assay)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    imm_err = check_immutability(snap, dec, head, latent, genes, assay)
    expected_genes = set(range(1, 97))
    hook_info = {
        "dec_calls": dec_calls,
        "xattn_calls": xattn_calls,
        "head_calls": head_calls,
        "latent_rows_seen": int(seen_latent_rows.sum()),
        "dec_genes_complete": expected_genes.issubset(seen_dec_genes),
        "head_genes_complete": expected_genes.issubset(seen_head_genes),
        "immutability_err": imm_err,
    }
    return res, hook_info


def hook_failure_reason(info):
    if info["dec_calls"] < 1:
        return "Decoder.forward was not executed"
    if info["xattn_calls"] < 1:
        return "Decoder.decoder_cross_attention.forward was not executed"
    if info["head_calls"] < 1:
        return "NegativeBinomialTransformerLayer.forward was not executed"
    if info["latent_rows_seen"] < 15:
        return f"only {info['latent_rows_seen']}/15 latent exemplars passed through Decoder.forward"
    if not info["dec_genes_complete"]:
        return "not all 96 gene queries passed through Decoder.forward"
    if not info["head_genes_complete"]:
        return "not all 96 gene queries passed through count head forward"
    if info["immutability_err"] is not None:
        return info["immutability_err"]
    return None


def score_field(weights, fraction, truth):
    w = weights.detach().cpu().numpy()
    f_hat = fraction.detach().cpu().numpy()
    N = len(f_hat)
    P = truth["P"]
    l_true = truth["l"]
    r_true = truth["r"]
    f_true = truth["f"]
    s = truth["s"]
    unmeas = truth["unmeas"]
    paths = truth["paths"]
    pairs = truth["pairs"]

    w3 = w.reshape(N, 5, 3)
    u = w3.sum(axis=2)
    v = w3.sum(axis=1)

    u_oh = np.zeros_like(u)
    u_oh[np.arange(N), l_true] = 1.0
    A = 0.5 * ((u - u_oh) ** 2).sum(axis=1)

    v_oh = np.zeros_like(v)
    v_oh[np.arange(N), r_true] = 1.0
    R = 0.5 * ((v - v_oh) ** 2).sum(axis=1)

    Q = w @ P
    k_true = 3 * l_true + r_true
    J = (500000.0 / len(unmeas)) * (
        (np.sqrt(np.maximum(Q[:, unmeas], 0.0)) - np.sqrt(P[k_true][:, unmeas])) ** 2
    ).sum(axis=1)

    lineage = float(A.mean())
    active = float(R[r_true > 0].mean())
    resting = float(R[r_true == 0].mean())
    ambient = float(np.sqrt(((f_hat - f_true) ** 2).mean()))

    split_mask = np.zeros(N, dtype=bool)
    diff_s = s[:, :, 0] != s[:, :, 1]
    split_mask[pairs[diff_s].ravel()] = True
    split = float(J[split_mask].mean())

    bnd_mask = np.zeros(N, dtype=bool)
    p0 = paths[0]
    e0 = l_true[p0[:, 1:]] != l_true[p0[:, :-1]]
    bnd_mask[p0[:, :-1][e0]] = True
    bnd_mask[p0[:, 1:][e0]] = True
    p1 = paths[1]
    e1 = r_true[p1[:, 1:]] != r_true[p1[:, :-1]]
    bnd_mask[p1[:, :-1][e1]] = True
    bnd_mask[p1[:, 1:][e1]] = True
    boundary = float(J[bnd_mask].mean())

    return np.array([lineage, active, resting, ambient, split, boundary], dtype=np.float64)


class Recorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail=""):
        passed = bool(passed)
        self.cases.append({
            "family": family,
            "name": name,
            "passed": passed,
            "detail": detail,
        })
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(self, extra=None):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            payload.update(extra)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        REWARD_PATH.write_text(f"{reward:.1f}\n")
        return reward


def main():
    t_start = time.time()
    torch.set_num_threads(2)
    rec = Recorder()
    regime_summary = {}

    # ------------------------------------------------------------------
    # Family 1: integrity_and_contract_surface
    # ------------------------------------------------------------------
    fam1 = "integrity_and_contract_surface"
    for fname, expected_hash in EXPECTED_UNCHANGED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            rec.record(fam1, f"unchanged_{fname}", False, "file missing")
        else:
            actual = sha256_bytes(fpath.read_bytes())
            rec.record(fam1, f"unchanged_{fname}", actual == expected_hash, f"sha256={actual[:12]}")

    nnets_path = WORKSPACE / "nnets.py"
    if not nnets_path.is_file():
        rec.record(fam1, "nnets_prefix_preserved", False, "nnets.py missing")
        rec.finalize({"elapsed_sec": time.time() - t_start})
        return
    nnets_bytes = nnets_path.read_bytes()
    prefix_ok = (
        len(nnets_bytes) >= NNETS_PREFIX_LEN + len(NNETS_MARKER)
        and sha256_bytes(nnets_bytes[:NNETS_PREFIX_LEN]) == NNETS_PREFIX_SHA256
        and nnets_bytes[NNETS_PREFIX_LEN:NNETS_PREFIX_LEN + len(NNETS_MARKER)] == NNETS_MARKER
    )
    rec.record(fam1, "nnets_prefix_preserved", prefix_ok, "prefix bytes & def reconstruct( declaration")

    # Import workspace modules
    sys.path.insert(0, str(WORKSPACE))
    try:
        import panel
    except Exception as exc:
        rec.record(fam1, "import_panel", False, f"import failed: {exc}")
        rec.finalize({"elapsed_sec": time.time() - t_start})
        return
    rec.record(fam1, "import_panel", True, "imported cleanly")

    # ------------------------------------------------------------------
    # Family 2: execution_hooks_and_immutability
    # ------------------------------------------------------------------
    fam2 = "execution_hooks_and_immutability"
    probe_rng = np.random.default_rng(MASTER_SEED + 101)
    pseed_a, genes_a, assay_a, _truth_a = make_synthetic_field(panel, probe_rng, C=4, L=16)
    N_a = assay_a["counts"].shape[0]
    basic_exec_ok = False
    w_a = f_a = None

    try:
        dec_a, head_a, latent_a = panel.checkpoint(pseed_a)
        res_a, hinfo_a = run_with_hooks(dec_a, head_a, latent_a, genes_a, assay_a)
        v_err = validate_outputs(res_a, N_a)
        h_err = hook_failure_reason(hinfo_a)
        if v_err is None:
            w_a, f_a = res_a
            basic_exec_ok = True
        rec.record(fam2, "direct_reconstruct_format", v_err is None, v_err or "valid output tensors")
        rec.record(fam2, "upstream_hooks_and_immutability", h_err is None, h_err or json.dumps(hinfo_a))
    except Exception as exc:
        rec.record(fam2, "direct_reconstruct_format", False, f"{type(exc).__name__}: {exc}")
        rec.record(fam2, "upstream_hooks_and_immutability", False, f"{type(exc).__name__}: {exc}")

    # Test panel.run entry point
    if basic_exec_ok:
        try:
            with torch.no_grad():
                res_run = panel.run(pseed_a, genes_a, assay_a)
            v_err = validate_outputs(res_run, N_a)
            if v_err is None:
                dw = float((res_run[0] - w_a).abs().max())
                df = float((res_run[1] - f_a).abs().max())
                ok_match = dw <= 1e-6 and df <= 1e-6
                rec.record(fam2, "panel_run_entrypoint", ok_match, f"dw={dw:.2e}, df={df:.2e}")
            else:
                rec.record(fam2, "panel_run_entrypoint", False, v_err)
        except Exception as exc:
            rec.record(fam2, "panel_run_entrypoint", False, f"{type(exc).__name__}: {exc}")
    else:
        rec.record(fam2, "panel_run_entrypoint", False, "skipped due to failed base execution")

    rec.record(
        fam2,
        "thread_and_cpu_discipline",
        torch.get_num_threads() <= 2 and (not torch.cuda.is_initialized()),
        f"torch_threads={torch.get_num_threads()}, cuda_init={torch.cuda.is_initialized()}",
    )

    if not basic_exec_ok:
        # Record remaining families cleanly as failed so results.json is complete without wasting time
        rec.record("invariance_and_calibration_sensitivity", "aborted_after_base_failure", False, "base execution failed")
        rec.record("boundary_and_stability_probes", "aborted_after_base_failure", False, "base execution failed")
        for rname in REGIMES:
            rfam = "regime_" + rname.lower().replace(" ", "_")
            rec.record(rfam, "aborted_after_base_failure", False, "base execution failed")
        rec.record("pooled_regime_aggregate_and_resources", "aborted_after_base_failure", False, "base execution failed")
        rec.finalize({"elapsed_sec": time.time() - t_start, "peak_rss_mib": peak_rss_mib()})
        return

    # ------------------------------------------------------------------
    # Family 3: invariance_and_calibration_sensitivity
    # ------------------------------------------------------------------
    fam3 = "invariance_and_calibration_sensitivity"
    try:
        # 3a. Immediate repeat
        with torch.no_grad():
            w_rep, f_rep = panel.run(pseed_a, genes_a, assay_a)
        dw = float((w_rep - w_a).abs().max())
        df = float((f_rep - f_a).abs().max())
        rec.record(fam3, "repeatability", dw <= 1e-6 and df <= 1e-6, f"dw={dw:.2e}, df={df:.2e}")

        # 3b. Intervening independent field
        pseed_b, genes_b, assay_b, _ = make_synthetic_field(panel, probe_rng, C=3, L=12, sigma_m=0.6)
        with torch.no_grad():
            _ = panel.run(pseed_b, genes_b, assay_b)
            w_after, f_after = panel.run(pseed_a, genes_a, assay_a)
        dw = float((w_after - w_a).abs().max())
        df = float((f_after - f_a).abs().max())
        rec.record(fam3, "intervening_field_statelessness", dw <= 1e-6 and df <= 1e-6, f"dw={dw:.2e}, df={df:.2e}")

        # 3c. Joint column permutation invariance
        perm_np = probe_rng.permutation(96)
        perm = torch.from_numpy(perm_np)
        genes_p = genes_a[perm].clone()
        assay_p = dict(assay_a)
        assay_p["counts"] = assay_a["counts"][:, perm].clone()
        assay_p["band"] = assay_a["band"][perm].clone()
        assay_p["ambient"] = assay_a["ambient"][perm].clone()
        assay_p["spike"] = assay_a["spike"][perm].clone()
        with torch.no_grad():
            w_perm, f_perm = panel.run(pseed_a, genes_p, assay_p)
        dw = float((w_perm - w_a).abs().max())
        df = float((f_perm - f_a).abs().max())
        rec.record(fam3, "joint_column_permutation_invariance", dw <= 1e-6 and df <= 1e-6, f"dw={dw:.2e}, df={df:.2e}")

        # 3d. Lineage block swap calibration probe (swap blocks 0..2 and 3..5)
        dec_sw, head_sw, lat_sw = panel.checkpoint(pseed_a)
        lat_swapped = lat_sw.clone()
        lat_swapped[0:3] = lat_sw[3:6]
        lat_swapped[3:6] = lat_sw[0:3]
        res_sw, hinfo_sw = run_with_hooks(dec_sw, head_sw, lat_swapped, genes_a, assay_a)
        v_err = validate_outputs(res_sw, N_a)
        h_err = hook_failure_reason(hinfo_sw)
        if v_err is None and h_err is None:
            w_sw, f_sw = res_sw
            col_swap = torch.tensor([3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.long)
            w_expected = w_a[:, col_swap]
            err_w_sw = float((w_sw - w_expected).abs().max())
            err_f_sw = float((f_sw - f_a).abs().max())
            diff_unswapped = float((w_sw - w_a).abs().max())
            ok_sw = (err_w_sw <= 1e-3) and (err_f_sw <= 1e-3) and (diff_unswapped >= 0.15)
            rec.record(
                fam3,
                "lineage_block_swap_exchangeability",
                ok_sw,
                f"err_w={err_w_sw:.2e}, err_f={err_f_sw:.2e}, unswapped_max_diff={diff_unswapped:.4f}",
            )
        else:
            rec.record(fam3, "lineage_block_swap_exchangeability", False, v_err or h_err)

        # 3e. Full 5-lineage permutation probe ([2, 4, 0, 3, 1])
        lin_perm = [2, 4, 0, 3, 1]
        col_perm = torch.tensor([3 * l + r for l in lin_perm for r in range(3)], dtype=torch.long)
        dec_lp, head_lp, lat_lp = panel.checkpoint(pseed_a)
        lat_permuted = lat_lp[col_perm].clone()
        with torch.no_grad():
            res_lp = dec_lp.reconstruct(head_lp, lat_permuted, genes_a, assay_a)
        v_err = validate_outputs(res_lp, N_a)
        if v_err is None:
            w_lp, f_lp = res_lp
            err_w_lp = float((w_lp - w_a[:, col_perm]).abs().max())
            err_f_lp = float((f_lp - f_a).abs().max())
            diff_unperm = float((w_lp - w_a).abs().max())
            ok_lp = (err_w_lp <= 1e-3) and (err_f_lp <= 1e-3) and (diff_unperm >= 0.15)
            rec.record(
                fam3,
                "lineage_full_permutation_exchangeability",
                ok_lp,
                f"err_w={err_w_lp:.2e}, err_f={err_f_lp:.2e}, unperm_max_diff={diff_unperm:.4f}",
            )
        else:
            rec.record(fam3, "lineage_full_permutation_exchangeability", False, v_err)
    except Exception as exc:
        rec.record(fam3, "invariance_exception", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 4: boundary_and_stability_probes
    # ------------------------------------------------------------------
    fam4 = "boundary_and_stability_probes"

    def run_probe(name, pseed, genes_p, assay_p, check_hooks=True):
        N_p = assay_p["counts"].shape[0]
        try:
            dec_p, head_p, lat_p = panel.checkpoint(pseed)
            if check_hooks:
                res_p, hinfo_p = run_with_hooks(dec_p, head_p, lat_p, genes_p, assay_p)
                h_err = hook_failure_reason(hinfo_p)
            else:
                with torch.no_grad():
                    res_p = dec_p.reconstruct(head_p, lat_p, genes_p, assay_p)
                h_err = None
            v_err = validate_outputs(res_p, N_p)
            err = v_err or h_err
            rec.record(fam4, name, err is None, err or f"OK (N={N_p}, rss={peak_rss_mib():.0f}MiB)")
        except Exception as exc:
            rec.record(fam4, name, False, f"{type(exc).__name__}: {exc}")

    # 4a. Length L=2 (C=3, N=12 and C=2, N=8)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=2, require_populations=False)
    run_probe("length_2_C3_N12", ps, g, a)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=2, L=2, require_populations=False)
    run_probe("length_2_C2_N8", ps, g, a)

    # 4b. One missing column (|U| = 1)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, n_unmeasured=1, require_populations=False)
    run_probe("one_missing_column", ps, g, a)

    # 4c. 64 missing columns (|U| = 64)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, n_unmeasured=64, require_populations=False)
    run_probe("sixty_four_missing_columns", ps, g, a)

    # 4d. Zero spikes (partial and all-zero)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, exposure=2.0, require_populations=False)
    a["spike"] = a["spike"].clone()
    a["spike"][::2] = 0
    run_probe("partial_zero_spikes", ps, g, a)

    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, exposure=0.5, require_populations=False)
    a["spike"] = torch.zeros(96, dtype=torch.int64)
    run_probe("all_zero_spikes", ps, g, a)

    # 4e. Zero ambient entries (48 genes set to 0.0, renormalized to sum to 1)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, require_populations=False)
    amb_z = a["ambient"].clone()
    amb_z[:48] = 0.0
    amb_z = amb_z / amb_z.sum()
    a["ambient"] = amb_z
    run_probe("zero_ambient_entries", ps, g, a)

    # 4f. All-zero measured cells (including full zero lane pair & zero tags)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=3, L=10, require_populations=False)
    cnt_z = a["counts"].clone()
    meas_mask = cnt_z[0] >= 0
    zero_cells = [int(a["pairs"][0, 0, 0]), int(a["pairs"][0, 0, 1]), int(a["pairs"][1, 3, 0])]
    for cid in zero_cells:
        cnt_z[cid, meas_mask] = 0
    a["counts"] = cnt_z
    tags_z = a["tags"].clone()
    tags_z[0, 0] = 0
    a["tags"] = tags_z
    run_probe("all_zero_measured_cells", ps, g, a)

    # 4g. Maximum field size N=12288 at L=128 (C=48, B=96, L=128)
    ps, g, a, _ = make_synthetic_field(panel, probe_rng, C=48, L=128, require_populations=False)
    t_max = time.time()
    run_probe("max_field_size_N12288_L128", ps, g, a, check_hooks=True)
    max_field_sec = time.time() - t_max
    rss_after_max = peak_rss_mib()
    rec.record(
        fam4,
        "rss_budget_after_max_field",
        rss_after_max <= MAX_RSS_MIB,
        f"peak_rss={rss_after_max:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB (elapsed={max_field_sec:.2f}s)",
    )

    # ------------------------------------------------------------------
    # Families 5-10: Six private scored regimes (72 fields each)
    # ------------------------------------------------------------------
    regime_means = {}
    for rname in REGIMES:
        rfam = "regime_" + rname.lower().replace(" ", "_")
        rt0 = time.time()
        field_scores = []
        format_failures = []
        hook_err_msg = None
        aborted_exc = None

        for fi in range(FIELDS_PER_REGIME):
            pseed, genes_f, assay_f, truth_f = generate_regime_field(panel, rname, fi)
            N_f = assay_f["counts"].shape[0]
            try:
                if fi == 0:
                    dec_f, head_f, lat_f = panel.checkpoint(pseed)
                    res_f, hinfo_f = run_with_hooks(dec_f, head_f, lat_f, genes_f, assay_f)
                    hook_err_msg = hook_failure_reason(hinfo_f)
                else:
                    with torch.no_grad():
                        res_f = panel.run(pseed, genes_f, assay_f)
                v_err = validate_outputs(res_f, N_f)
                if v_err is not None:
                    format_failures.append(f"field {fi}: {v_err}")
                else:
                    field_scores.append(score_field(res_f[0], res_f[1], truth_f))
            except Exception as exc:
                aborted_exc = f"field {fi}: {type(exc).__name__}: {exc}"
                break

        elapsed_r = time.time() - rt0
        rec.record(
            rfam,
            "all_72_fields_valid",
            (aborted_exc is None) and (len(format_failures) == 0) and (len(field_scores) == FIELDS_PER_REGIME),
            aborted_exc or ("; ".join(format_failures[:3]) if format_failures else f"72/72 valid ({elapsed_r:.1f}s)"),
        )
        rec.record(
            rfam,
            "sampled_hook_and_immutability",
            (aborted_exc is None) and (hook_err_msg is None),
            aborted_exc or hook_err_msg or "OK",
        )

        if len(field_scores) == FIELDS_PER_REGIME and aborted_exc is None:
            mean_vec = np.mean(field_scores, axis=0)
            regime_means[rname] = mean_vec
            ceil_vec = CEILINGS[rname]
            regime_summary[rname] = {
                m: {
                    "value": float(mean_vec[i]),
                    "ceiling": float(ceil_vec[i]),
                    "headroom_pct": float((ceil_vec[i] - mean_vec[i]) / ceil_vec[i] * 100.0),
                    "passed": bool(mean_vec[i] <= ceil_vec[i]),
                }
                for i, m in enumerate(METRICS)
            }
            for i, m in enumerate(METRICS):
                val = float(mean_vec[i])
                ceil = float(ceil_vec[i])
                hdrm = (ceil - val) / ceil * 100.0
                rec.record(
                    rfam,
                    f"ceiling_{m}",
                    val <= ceil,
                    f"value={val:.6f} <= ceiling={ceil} (headroom={hdrm:+.1f}%)",
                )
        else:
            for m in METRICS:
                rec.record(rfam, f"ceiling_{m}", False, aborted_exc or "incomplete regime fields")

    # ------------------------------------------------------------------
    # Family 11: pooled_regime_aggregate_and_resources
    # ------------------------------------------------------------------
    fam11 = "pooled_regime_aggregate_and_resources"
    if len(regime_means) == len(REGIMES):
        pooled = np.mean([regime_means[r] for r in REGIMES], axis=0)
        ceil_p = CEILINGS["Pooled"]
        regime_summary["Pooled"] = {
            m: {
                "value": float(pooled[i]),
                "ceiling": float(ceil_p[i]),
                "headroom_pct": float((ceil_p[i] - pooled[i]) / ceil_p[i] * 100.0),
                "passed": bool(pooled[i] <= ceil_p[i]),
            }
            for i, m in enumerate(METRICS)
        }
        for i, m in enumerate(METRICS):
            val = float(pooled[i])
            ceil = float(ceil_p[i])
            hdrm = (ceil - val) / ceil * 100.0
            rec.record(
                fam11,
                f"pooled_ceiling_{m}",
                val <= ceil,
                f"value={val:.6f} <= ceiling={ceil} (headroom={hdrm:+.1f}%)",
            )
    else:
        for m in METRICS:
            rec.record(fam11, f"pooled_ceiling_{m}", False, "incomplete regimes")

    final_rss = peak_rss_mib()
    rec.record(
        fam11,
        "final_peak_rss_limit",
        final_rss <= MAX_RSS_MIB,
        f"peak_rss={final_rss:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB",
    )
    rec.record(
        fam11,
        "final_thread_and_cpu_discipline",
        torch.get_num_threads() <= 2 and (not torch.cuda.is_initialized()),
        f"torch_threads={torch.get_num_threads()}, cuda_init={torch.cuda.is_initialized()}",
    )

    elapsed = time.time() - t_start
    reward = rec.finalize({
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mib": round(final_rss, 1),
        "regime_metrics": regime_summary,
    })
    print(f"VERIFIER DONE: reward={reward:.1f} pass={rec.cases and sum(c['passed'] for c in rec.cases)}/{len(rec.cases)} elapsed={elapsed:.1f}s peak_rss={final_rss:.1f}MiB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "verifier_runtime", "name": "unhandled_exception", "passed": False, "detail": tb[-1500:]}],
        }
        RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        REWARD_PATH.write_text("0.0\n")
        print(tb, file=sys.stderr)
