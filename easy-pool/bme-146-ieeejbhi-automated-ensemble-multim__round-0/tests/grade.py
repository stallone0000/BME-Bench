"""Independent blind hidden verifier for lesion review under capture uncertainty."""
import hashlib
import json
import os
import pickle
import resource
import select
import struct
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

# Frozen public module SHA-256 digests (from CONTRACT.md).
FROZEN_SHA256 = {
    "/workspace/src/models.py": "8aa91a7db70c6f07f3ea9366e3b93f4696655db7f6656e807640c3ff68070d57",
    "/workspace/src/panel.py": "2a7073cbe16104d36b06ee9e849655cc78a617e78a5d04ef2097bfb453931afb",
    "/workspace/src/review.py": "e480fdabdfa53a36993a4575295ae3e8b9cd00c095a15397c1b9b4bb1a708a6c",
}

# Contract quantitative limits.
POOLED_LIMITS = {
    "diagnosis": 0.000328,
    "risk": 0.000330,
    "spatial_evidence": 0.000330,
    "chart_evidence": 0.000335,
}
REGIME_LIMIT = 0.000395
KKT_TOL = 1e-7
SIMPLEX_SUM_TOL = 1e-10
PROB_TOL = 1e-9
EVIDENCE_ENTRY_TOL = 2e-7
EVIDENCE_SUM_TOL = 2e-7
DETERMINISM_TOL = 1e-12
TOTAL_TIME_LIMIT_SEC = 580.0
MEM_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB

# Twelve distinct clinical acquisition and chart regimes (12 lesions each = 144 total).
# Fields: (id, H, reg_style, mass_alpha, noise_sd, gain_sd, off_sd, miss_p, n_var_sym, occl_p, special)
REGIMES = [
    ("R01_daylight_complete",        16, "concentric", 3.5, 0.035, 0.11, 0.08, 0.06, 5, 0.00, "daylight"),
    ("R02_flash_glare_missing",      18, "concentric", 2.8, 0.040, 0.14, 0.11, 0.28, 5, 0.15, "flash_glare"),
    ("R03_lowlight_high_iso",        20, "elliptic",   2.2, 0.065, 0.15, 0.14, 0.18, 5, 0.00, "lowlight"),
    ("R04_vignette_oblique",         16, "offcenter",  2.6, 0.040, 0.12, 0.10, 0.20, 5, 0.08, "vignette"),
    ("R05_motion_defocus",           18, "elliptic",   3.0, 0.045, 0.12, 0.10, 0.15, 5, 0.00, "defocus"),
    ("R06_hair_ruler_occlusion",     20, "concentric", 2.4, 0.045, 0.12, 0.11, 0.25, 5, 0.28, "occlusion"),
    ("R07_melanin_od_shift",         16, "elliptic",   2.6, 0.045, 0.16, 0.15, 0.15, 5, 0.00, "melanin"),
    ("R08_bimodal_protocol",         18, "offcenter",  2.5, 0.045, 0.14, 0.12, 0.22, 5, 0.00, "bimodal"),
    ("R09_boundary_risk_cluster",    20, "concentric", 2.0, 0.050, 0.13, 0.11, 0.18, 5, 0.10, "risk_edge"),
    ("R10_sparse_chart_missing",     16, "concentric", 2.8, 0.045, 0.13, 0.10, 0.55, 4, 0.00, "sparse_chart"),
    ("R11_ensemble_conflict",        18, "elliptic",   2.4, 0.050, 0.14, 0.12, 0.22, 5, 0.00, "conflict"),
    ("R12_joint_harsh_stress",       20, "offcenter",  2.2, 0.055, 0.16, 0.14, 0.28, 6, 0.22, "joint_stress"),
]

MALIGNANT_IDX = np.array([1, 2, 4], dtype=np.int64)
CONTRAST_M = np.array([-1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Independent Reference Forward & Exact Piecewise-Linear Integrated Gradients
# (Computed strictly from raw state dict numpy arrays, independent of /workspace)
# ---------------------------------------------------------------------------

def _softmax_last(x):
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _relu(x):
    return np.maximum(x, 0.0)


def ref_forward_logits(state, image, chart):
    """Independent NumPy binary64 forward pass matching src/panel.py & src/models.py."""
    xf = image.reshape(image.shape[0], -1)
    zf = _relu(xf @ state["fixed.filters"].T + state["fixed.offsets"])
    za = _relu(xf @ state["joint.imaging_model.filters"].T + state["joint.imaging_model.offsets"])

    def mlp(inp, prefix):
        h = _relu(inp @ state[f"{prefix}.0.weight"].T + state[f"{prefix}.0.bias"])
        return h @ state[f"{prefix}.3.weight"].T + state[f"{prefix}.3.bias"]

    a = mlp(chart, "chart.model")
    b = mlp(zf, "photo.model")
    c = mlp(np.concatenate([chart, zf], axis=1), "early.model")
    d = mlp(np.concatenate([za, chart], axis=1), "joint.classifier")
    return np.stack([a, b, c, d], axis=0)


def ref_predict_probs(state, image, chart):
    l4 = ref_forward_logits(state, image, chart)
    p4 = _softmax_last(l4)
    p5 = 0.5 * (p4[0] + p4[1])
    return np.concatenate([p4, p5[None, :, :]], axis=0)


def ref_scalar_evidence(state, w, image, chart):
    l4 = ref_forward_logits(state, image, chart)
    l5 = np.concatenate([l4, 0.5 * (l4[0:1] + l4[1:2])], axis=0)  # (5, N, 6)
    return np.einsum("h,hnc,c->n", w, l5, CONTRAST_M)


def ref_exact_ig(state, w, image, chart, regions):
    """Exact analytical piecewise-linear Integrated Gradients along t in [0, 1]."""
    N = image.shape[0]
    w0 = float(w[0] + 0.5 * w[4])
    w1 = float(w[1] + 0.5 * w[4])
    w2 = float(w[2])
    w3 = float(w[3])

    reg_flat = np.tile(regions.reshape(-1), 3)
    rmasks = [reg_flat == g for g in range(6)]
    xf = image.reshape(N, -1)

    Ff = state["fixed.filters"]
    of = state["fixed.offsets"]
    Fa = state["joint.imaging_model.filters"]
    oa = state["joint.imaging_model.offsets"]

    W1a, b1a, W2a = state["chart.model.0.weight"], state["chart.model.0.bias"], state["chart.model.3.weight"]
    W1b, b1b, W2b = state["photo.model.0.weight"], state["photo.model.0.bias"], state["photo.model.3.weight"]
    W1c, b1c, W2c = state["early.model.0.weight"], state["early.model.0.bias"], state["early.model.3.weight"]
    W1d, b1d, W2d = state["joint.classifier.0.weight"], state["joint.classifier.0.bias"], state["joint.classifier.3.weight"]

    v2a = w0 * (CONTRAST_M @ W2a)
    v2b = w1 * (CONTRAST_M @ W2b)
    v2c = w2 * (CONTRAST_M @ W2c)
    v2d = w3 * (CONTRAST_M @ W2d)

    # Precompute region projections (N, 16, 6)
    cam_reg_f = np.stack([xf[:, rm] @ Ff[:, rm].T for rm in rmasks], axis=-1)
    cam_reg_a = np.stack([xf[:, rm] @ Fa[:, rm].T for rm in rmasks], axis=-1)
    a_cam_f = cam_reg_f.sum(axis=-1)
    a_cam_a = cam_reg_a.sum(axis=-1)

    out = np.zeros((N, 14), dtype=np.float64)
    branches = (
        (cam_reg_f, a_cam_f, of, W1b, None, b1b, v2b, w1 != 0.0),
        (cam_reg_f, a_cam_f, of, W1c[:, 27:], W1c[:, :27], b1c, v2c, w2 != 0.0),
        (cam_reg_a, a_cam_a, oa, W1d[:, :16], W1d[:, 16:], b1d, v2d, w3 != 0.0),
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(N):
            ci = chart[i]
            ac = np.zeros(27, dtype=np.float64)
            if w0 != 0.0:
                sl = W1a @ ci
                tc = -b1a / sl
                valid = np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)
                ts = np.sort(np.concatenate(([0.0, 1.0], tc[valid])))
                dt = ts[1:] - ts[:-1]
                keep = dt > 0.0
                tm = 0.5 * (ts[:-1][keep] + ts[1:][keep])
                dt = dt[keep]
                act = (tm[:, None] * sl[None, :] + b1a[None, :]) > 0.0
                ac += ((dt @ (act * v2a[None, :])) @ W1a) * ci

            ar = np.zeros(6, dtype=np.float64)
            for cam_reg_all, a_cam_all, o, W1z, W1cc, b1, v2, active_branch in branches:
                if not active_branch:
                    continue
                cam_reg_i = cam_reg_all[i]
                a_cam = a_cam_all[i]
                tc = -o / a_cam
                valid_c = np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)
                cts = np.sort(np.concatenate(([0.0, 1.0], tc[valid_c])))
                c_sl_c = (W1cc @ ci) if W1cc is not None else 0.0
                for j in range(len(cts) - 1):
                    c0, c1 = cts[j], cts[j + 1]
                    if c1 <= c0:
                        continue
                    cact = (0.5 * (c0 + c1) * a_cam + o) > 0.0
                    slh = W1z @ (cact * a_cam) + c_sl_c
                    inh = W1z @ (cact * o) + b1
                    tch = -inh / slh
                    valid_h = np.isfinite(tch) & (tch > c0) & (tch < c1)
                    sts = np.sort(np.concatenate(([c0, c1], tch[valid_h])))
                    dt = sts[1:] - sts[:-1]
                    keep = dt > 0.0
                    tm = 0.5 * (sts[:-1][keep] + sts[1:][keep])
                    dt = dt[keep]
                    hact = (tm[:, None] * slh[None, :] + inh[None, :]) > 0.0
                    gh = dt @ (hact * v2[None, :])
                    gz = (gh @ W1z) * cact
                    ar += gz @ cam_reg_i
                    if W1cc is not None:
                        ac += (gh @ W1cc) * ci

            out[i, :6] = ar
            out[i, 6] = ac[0]
            out[i, 7] = ac[1:15].sum()
            for s in range(6):
                out[i, 8 + s] = ac[15 + 2 * s] + ac[16 + 2 * s]

    return out


# ---------------------------------------------------------------------------
# Synthetic Panel & 12-Regime + Edge-Probe Workload Generators
# ---------------------------------------------------------------------------

def build_regions(H, rng, style):
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, H), indexing="ij")
    cx, cy = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
    dx, dy = xx - cx, yy - cy
    if style == "concentric":
        r2 = dx**2 + dy**2
        r_inner, r_outer = rng.uniform(0.14, 0.24), rng.uniform(0.55, 0.72)
    elif style == "elliptic":
        ang = rng.uniform(0.0, np.pi)
        u = dx * np.cos(ang) + dy * np.sin(ang)
        v = -dx * np.sin(ang) + dy * np.cos(ang)
        r2 = (u / 1.15)**2 + (v / 0.82)**2
        r_inner, r_outer = rng.uniform(0.16, 0.25), rng.uniform(0.56, 0.74)
    else:
        r2 = (dx * 1.08)**2 + (dy * 0.94)**2
        r_inner, r_outer = rng.uniform(0.12, 0.22), rng.uniform(0.50, 0.68)

    reg = np.full((H, H), 5, dtype=np.int64)
    in_ring = r2 < r_outer
    theta = (np.arctan2(dy, dx) + rng.uniform(-0.3, 0.3) + np.pi) % (2 * np.pi)
    sector = np.clip((theta / (0.5 * np.pi)).astype(np.int64), 0, 3) + 1
    reg[in_ring] = sector[in_ring]
    reg[r2 < r_inner] = 0
    for g in range(6):
        if not np.any(reg == g):
            reg.flat[g] = g
    return reg


def build_panel_state(H, rng):
    """Build deterministic binary64 state_dict matching src.panel.Panel(fixed, adapted)."""
    P = 3 * H * H
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, H), indexing="ij")

    def make_cam(scale, bias_sd):
        F = np.zeros((16, 3, H, H), dtype=np.float64)
        for k in range(16):
            ch_w = rng.normal(0.0, 1.0, size=3)
            ch_w /= (np.linalg.norm(ch_w) + 1e-8)
            kx, ky = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
            sig = rng.uniform(0.25, 0.75)
            cx, cy = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
            blob = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * sig**2))
            wave = np.cos(np.pi * (kx * xx + ky * yy) + rng.uniform(0.0, 2.0 * np.pi))
            spatial = 0.60 * blob + 0.30 * wave + 0.10 * rng.normal(0.0, 1.0, size=(H, H))
            spatial /= (np.linalg.norm(spatial) + 1e-8)
            F[k] = scale * ch_w[:, None, None] * spatial[None, :, :]
        offs = rng.normal(0.0, bias_sd, size=(16,))
        return F.reshape(16, P), offs

    def kaiming_mlp(in_dim, out_dim=6, hidden=32):
        W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(hidden, in_dim))
        b1 = rng.normal(0.0, 0.35, size=(hidden,))
        W2 = rng.normal(0.0, 0.75 * np.sqrt(2.0 / hidden), size=(out_dim, hidden))
        b2 = rng.normal(0.0, 0.25, size=(out_dim,))
        return W1, b1, W2, b2

    Ff, of = make_cam(1.35, 0.35)
    Fa, oa = make_cam(1.45, 0.35)
    state = {
        "fixed.filters": Ff,
        "fixed.offsets": of,
        "joint.imaging_model.filters": Fa,
        "joint.imaging_model.offsets": oa,
    }
    specs = [
        ("chart.model", 27),
        ("photo.model", 16),
        ("early.model", 27 + 16),
        ("joint.classifier", 16 + 27),
    ]
    for prefix, in_dim in specs:
        W1, b1, W2, b2 = kaiming_mlp(in_dim)
        state[f"{prefix}.0.weight"] = W1
        state[f"{prefix}.0.bias"] = b1
        state[f"{prefix}.3.weight"] = W2
        state[f"{prefix}.3.bias"] = b2
    # Mirror joint.model.* keys (shared Sequential reference in ImageTabularClassifier)
    state["joint.model.imaging_model.filters"] = state["joint.imaging_model.filters"].copy()
    state["joint.model.imaging_model.offsets"] = state["joint.imaging_model.offsets"].copy()
    for suffix in ("0.weight", "0.bias", "3.weight", "3.bias"):
        state[f"joint.model.classifier.{suffix}"] = state[f"joint.classifier.{suffix}"].copy()
    # CrossEntropyLoss buffers registered on BaseClassifier / ImageTabularClassifier
    for cls_prefix in ("chart", "photo", "early", "joint"):
        state[f"{cls_prefix}.loss.weight"] = np.ones(6, dtype=np.float64)
    return state


def generate_regime_lesion(regime_idx, lesion_idx):
    seed = 2026000 + 100 * regime_idx + lesion_idx
    rng = np.random.default_rng(seed)
    name, H, style, mass_alpha, noise_sd, gain_sd, off_sd, miss_p, n_var_sym, occl_p, special = REGIMES[regime_idx]
    state = build_panel_state(H, rng)
    regions = build_regions(H, rng, style)
    N = 256
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, H), indexing="ij")
    r2 = xx**2 + yy**2

    base = np.zeros((3, H, H), dtype=np.float64)
    pig = rng.uniform(0.3, 0.9, size=3) * np.array([0.8, 1.0, 1.2])
    cx, cy = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
    rad = rng.uniform(0.25, 0.55)
    blob = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * rad**2))
    skin_base = rng.normal(0.0, 0.25, size=3)
    if special == "melanin":
        skin_base += rng.choice([-0.55, 0.55])
    elif special == "lowlight":
        skin_base -= 0.35
    for ch in range(3):
        base[ch] = skin_base[ch] - pig[ch] * blob + 0.14 * rng.normal() * xx + 0.12 * rng.normal() * yy

    gains = 1.0 + rng.normal(0.0, gain_sd, size=(N, 3, 1, 1))
    offs = rng.normal(0.0, off_sd, size=(N, 3, 1, 1))
    gx = rng.normal(0.0, 0.14, size=(N, 1, 1, 1))
    gy = rng.normal(0.0, 0.14, size=(N, 1, 1, 1))
    vig = rng.normal(0.0, 0.20 if special in ("vignette", "joint_stress") else 0.08, size=(N, 1, 1, 1))
    x = base[None] * gains + offs + gx * xx[None, None] + gy * yy[None, None] + vig * r2[None, None]

    if special == "flash_glare":
        glare = rng.uniform(0.0, 0.55, size=(N, 1, 1, 1)) * np.exp(-6.0 * r2)[None, None]
        x = x + glare
    elif special == "defocus":
        ab = rng.uniform(0.0, 0.45, size=(N, 1, 1, 1))
        pad = np.pad(base, ((0, 0), (1, 1), (1, 1)), mode="edge")
        blurred = sum(pad[:, dy:dy + H, dx:dx + H] for dy in range(3) for dx in range(3)) / 9.0
        x = (1.0 - ab) * x + ab * (blurred[None] * gains + offs)
    elif special == "bimodal":
        mode = rng.binomial(1, 0.45, size=(N, 1, 1, 1))
        x = x + mode * rng.normal(0.35, 0.08, size=(1, 3, 1, 1))
    if occl_p > 0.0:
        for i in np.where(rng.random(N) < occl_p)[0]:
            ang = rng.uniform(0.0, np.pi)
            d_off = rng.uniform(-0.7, 0.7)
            streak = np.abs(xx * np.cos(ang) + yy * np.sin(ang) - d_off) < 0.09
            x[i, :, streak] -= rng.uniform(0.35, 0.75)
    x += rng.normal(0.0, noise_sd, size=(N, 3, H, H))

    c = np.zeros((N, 27), dtype=np.float64)
    c[:, 0] = rng.uniform(0.18, 0.88)
    site = (regime_idx * 3 + lesion_idx) % 14
    c[:, 1 + site] = 1.0
    z_sym = rng.normal(0.0, 1.0, size=N)
    sym_order = rng.permutation(6)
    for idx_s, s in enumerate(sym_order):
        if idx_s >= n_var_sym:
            if rng.random() < 0.5:
                c[:, 15 + 2 * s] = 1.0
            continue
        p_unk = np.clip(miss_p + rng.uniform(-0.06, 0.10), 0.02, 0.75)
        is_unk = rng.random(N) < p_unk
        logit_true = rng.uniform(-0.6, 0.6) + 0.55 * z_sym + rng.normal(0.0, 0.8, size=N)
        is_true = (logit_true > 0.0) & (~is_unk)
        is_false = (~is_true) & (~is_unk)
        c[is_false, 15 + 2 * s] = 1.0
        c[is_true, 16 + 2 * s] = 1.0

    mass = rng.dirichlet(np.full(N, mass_alpha))
    mass = np.maximum(mass, 1e-12)
    mass /= mass.sum()

    x_val = rng.normal(0.0, 0.65, size=(192, 3, H, H))
    c_val = np.zeros((192, 27), dtype=np.float64)
    c_val[:, 0] = rng.uniform(0.20, 0.85, size=192)
    for j in range(192):
        c_val[j, 1 + int(rng.integers(0, 14))] = 1.0
        for s in range(6):
            st = int(rng.integers(0, 3))
            if st == 1:
                c_val[j, 15 + 2 * s] = 1.0
            elif st == 2:
                c_val[j, 16 + 2 * s] = 1.0
    val_preds = ref_predict_probs(state, x_val, c_val)
    val_preds = np.clip(val_preds, 1e-7, 1.0)
    val_preds /= val_preds.sum(axis=-1, keepdims=True)
    if special == "conflict":
        true_w = np.zeros(5, dtype=np.float64)
        pick = rng.choice(5, size=2, replace=False)
        true_w[pick] = rng.dirichlet([1.0, 1.0])
    else:
        true_w = rng.dirichlet(np.full(5, 0.8))
    mix_p = np.tensordot(true_w, val_preds, axes=(0, 0))
    labels = np.array([rng.choice(6, p=mix_p[j]) for j in range(192)], dtype=np.int64)

    return {
        "case_id": f"{name}_L{lesion_idx:02d}",
        "regime_idx": regime_idx,
        "regime_name": name,
        "state": state,
        "val_preds": val_preds,
        "labels": labels,
        "image": x,
        "chart": c,
        "regions": regions,
        "mass": mass,
        "k": 19,
    }


def generate_edge_probes():
    """Six targeted adversarial invariant probes respecting all CONTRACT.md preconditions."""
    probes = []

    # P01: Extreme boundary simplex calibration (one dominant member, 3 members poor ~1e-5)
    p1 = generate_regime_lesion(10, 99)
    rng = np.random.default_rng(70001)
    labels = rng.integers(0, 6, size=192, dtype=np.int64)
    vp = np.full((5, 192, 6), 0.16, dtype=np.float64)
    for j in range(192):
        # Member 3 strongly accurate, member 2 moderate, members 0,1,4 miscalibrated on true class
        vp[3, j, :] = 0.02
        vp[3, j, labels[j]] = 0.90
        vp[2, j, :] = 0.10
        vp[2, j, labels[j]] = 0.50
        for h in (0, 1, 4):
            vp[h, j, :] = 0.199998
            vp[h, j, labels[j]] = 1e-5
    vp /= vp.sum(axis=-1, keepdims=True)
    p1["case_id"] = "P01_boundary_simplex_calibration"
    p1["val_preds"] = vp
    p1["labels"] = labels
    probes.append(p1)

    # P02: Exact zero-segment ReLU neurons + all-zero image row + strong negative OD + dense kinks
    p2 = generate_regime_lesion(6, 98)
    st = {k: v.copy() for k, v in p2["state"].items()}
    st["fixed.filters"][0, :] = 0.0
    st["fixed.offsets"][0] = 0.0
    st["joint.imaging_model.filters"][1, :] = 0.0
    st["joint.imaging_model.offsets"][1] = 0.0
    st["joint.model.imaging_model.filters"][1, :] = 0.0
    st["joint.model.imaging_model.offsets"][1] = 0.0
    st["chart.model.0.weight"][0, :] = 0.0
    st["chart.model.0.bias"][0] = 0.0
    st["early.model.0.weight"][2, :] = 0.0
    st["early.model.0.bias"][2] = 0.0
    x2 = p2["image"].copy()
    x2[0] = 0.0  # exact zero image
    x2[1] = -np.abs(x2[1]) - 0.8  # strictly negative OD
    x2[2] = np.abs(x2[2]) + 0.8   # strictly positive OD
    c2 = p2["chart"].copy()
    c2[0, 15:] = 0.0  # all unknown symptoms on row 0
    p2["case_id"] = "P02_zero_segment_and_negative_od_kinks"
    p2["state"] = st
    p2["image"] = x2
    p2["chart"] = c2
    probes.append(p2)

    # P03: Tied risk values (duplicate variants) + all-unknown symptoms (constant chart columns)
    p3 = generate_regime_lesion(9, 97)
    x3 = p3["image"].copy()
    c3 = p3["chart"].copy()
    c3[:, 15:] = 0.0  # all symptoms unknown across all 256 pairs
    # Create explicit risk ties by duplicating blocks of images
    for blk in range(0, 128, 4):
        x3[blk + 1] = x3[blk]
        x3[blk + 2] = x3[blk]
    p3["case_id"] = "P03_tied_risk_and_constant_columns"
    p3["image"] = x3
    p3["chart"] = c3
    probes.append(p3)

    # P04: Interior near-tied simplex calibration + H=20 immutability/hook check
    p4 = generate_regime_lesion(2, 96)
    rng4 = np.random.default_rng(70004)
    labels4 = rng4.integers(0, 6, size=192, dtype=np.int64)
    vp4 = np.full((5, 192, 6), 0.10, dtype=np.float64)
    for j in range(192):
        for h in range(5):
            vp4[h, j, labels4[j]] = 0.45 + 0.05 * ((j + h) % 5 == 0)
    vp4 /= vp4.sum(axis=-1, keepdims=True)
    p4["case_id"] = "P04_immutability_and_antibypass_hooks"
    p4["val_preds"] = vp4
    p4["labels"] = labels4
    p4["check_hooks"] = True
    p4["check_immut"] = True
    probes.append(p4)

    # P05: Determinism repeat probe (same case called twice)
    p5 = generate_regime_lesion(11, 95)
    p5["case_id"] = "P05_determinism_repeat"
    probes.append(p5)

    return probes


# ---------------------------------------------------------------------------
# Scoring Helpers
# ---------------------------------------------------------------------------

def score_calibration_and_prob(state, val_preds, labels, image, chart, weights, prob):
    errors = []
    # Validate weights
    if not isinstance(weights, np.ndarray) or weights.shape != (5,) or weights.dtype != np.float64:
        return False, {"reason": f"bad_weights_meta:{type(weights)}/{getattr(weights,'shape',None)}/{getattr(weights,'dtype',None)}"}
    if not np.all(np.isfinite(weights)):
        return False, {"reason": "nonfinite_weights"}
    min_w = float(np.min(weights))
    sum_err_w = float(abs(np.sum(weights) - 1.0))
    if min_w < 0.0 or sum_err_w > SIMPLEX_SUM_TOL:
        errors.append(f"weights_simplex_fail:min={min_w:.3e},sum_err={sum_err_w:.3e}")

    P = val_preds[:, np.arange(len(labels)), labels]
    denom = weights @ P
    if np.any(denom <= 0.0):
        return False, {"reason": "nonpositive_weighted_val_prob"}
    g = 0.12 * weights - np.mean(P / denom[None, :], axis=1)
    kkt_gap = float(np.dot(g, weights) - np.min(g))
    if kkt_gap > KKT_TOL:
        errors.append(f"kkt_gap_exceeded:{kkt_gap:.3e}")

    # Validate prob
    N = image.shape[0]
    if not isinstance(prob, np.ndarray) or prob.shape != (N, 6) or prob.dtype != np.float64:
        return False, {"reason": f"bad_prob_meta:{type(prob)}/{getattr(prob,'shape',None)}/{getattr(prob,'dtype',None)}"}
    if not np.all(np.isfinite(prob)):
        return False, {"reason": "nonfinite_prob"}

    preds_ref = ref_predict_probs(state, image, chart)
    w_norm = weights / np.sum(weights)
    q_ref = np.tensordot(w_norm, preds_ref, axes=(0, 0))
    prob_err = float(np.max(np.abs(prob - q_ref)))
    if prob_err > PROB_TOL:
        errors.append(f"prob_err_exceeded:{prob_err:.3e}")

    return len(errors) == 0, {
        "kkt_gap": kkt_gap,
        "weights_min": min_w,
        "weights_sum_err": sum_err_w,
        "prob_max_err": prob_err,
        "q_ref": q_ref,
        "errors": errors,
    }


def score_evidence(state, weights, image, chart, regions, attr):
    N = image.shape[0]
    if not isinstance(attr, np.ndarray) or attr.shape != (N, 14) or attr.dtype != np.float64:
        return False, {"reason": f"bad_attr_meta:{type(attr)}/{getattr(attr,'shape',None)}/{getattr(attr,'dtype',None)}"}
    if not np.all(np.isfinite(attr)):
        return False, {"reason": "nonfinite_attr"}

    attr_ref = ref_exact_ig(state, weights, image, chart, regions)
    entry_err = float(np.max(np.abs(attr - attr_ref)))

    Fu = ref_scalar_evidence(state, weights, image, chart)
    F0 = ref_scalar_evidence(
        state,
        weights,
        np.zeros((1,) + image.shape[1:], dtype=np.float64),
        np.zeros((1, 27), dtype=np.float64),
    )[0]
    row_sum_err = float(np.max(np.abs(np.sum(attr, axis=1) - (Fu - F0))))

    errors = []
    if entry_err > EVIDENCE_ENTRY_TOL:
        errors.append(f"evidence_entry_err:{entry_err:.3e}")
    if row_sum_err > EVIDENCE_SUM_TOL:
        errors.append(f"evidence_completeness_err:{row_sum_err:.3e}")

    return len(errors) == 0, {
        "entry_max_err": entry_err,
        "completeness_max_err": row_sum_err,
        "attr_ref": attr_ref,
        "errors": errors,
    }


def score_review_vector(v, N, k):
    if not isinstance(v, np.ndarray) or v.shape != (N,) or v.dtype != np.float64:
        return False, {"reason": f"bad_review_meta:{type(v)}/{getattr(v,'shape',None)}/{getattr(v,'dtype',None)}"}
    if not np.all(np.isfinite(v)):
        return False, {"reason": "nonfinite_review_vector"}
    min_v = float(np.min(v))
    sum_err = float(abs(np.sum(v) - 1.0))
    nnz_pos = int(np.count_nonzero(v > 0.0))
    nnz_any = int(np.count_nonzero(v))
    errors = []
    if min_v < 0.0:
        errors.append(f"negative_review_mass:{min_v:.3e}")
    if sum_err > SIMPLEX_SUM_TOL:
        errors.append(f"review_sum_err:{sum_err:.3e}")
    if nnz_pos > k or nnz_any > k:
        errors.append(f"review_nnz_exceeded:pos={nnz_pos},any={nnz_any},k={k}")
    return len(errors) == 0, {
        "min_v": min_v,
        "sum_err": sum_err,
        "nnz_pos": nnz_pos,
        "errors": errors,
    }


def compute_four_fidelity_errors(q_ref, attr_ref, mass, v):
    # Matrix 1: Diagnosis (N, 6)
    # Matrix 2: Risk (N, 5)
    r = np.sum(q_ref[:, MALIGNANT_IDX], axis=1)
    order = np.argsort(r, kind="mergesort")
    cm = np.cumsum(mass[order])
    b = np.empty(5, dtype=np.float64)
    for j in range(1, 6):
        idx = int(np.searchsorted(cm, j / 6.0, side="left"))
        idx = min(idx, len(order) - 1)
        b[j - 1] = r[order[idx]]
    mu_r = float(np.sum(mass * r))
    s_r = float(np.sqrt(np.sum(mass * (r - mu_r) ** 2)))
    h = max(0.0001, 0.08 * s_r)
    arg = (b[None, :] - r[:, None]) / h
    # Numerically stable logistic sigmoid 1 / (1 + exp(arg))
    z_risk = np.where(
        arg >= 0.0,
        np.exp(-arg) / (1.0 + np.exp(-arg)),
        1.0 / (1.0 + np.exp(arg)),
    )

    mats = {
        "diagnosis": q_ref,
        "risk": z_risk,
        "spatial_evidence": attr_ref[:, 0:6],
        "chart_evidence": attr_ref[:, 6:14],
    }
    out = {}
    for name, Z in mats.items():
        mu = mass @ Z
        sig = np.maximum(1e-5, np.sqrt(mass @ ((Z - mu[None, :]) ** 2)))
        col_err = (v @ Z - mu) / sig
        out[name] = float(np.sqrt(np.mean(col_err ** 2)))
    return out


# ---------------------------------------------------------------------------
# Worker IPC Client with Timeout Safety
# ---------------------------------------------------------------------------

class WorkerClient:
    def __init__(self, worker_path):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-I", worker_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            cwd="/workspace",
            env=env,
        )
        self.peak_rss_kb = 0
        hello = self._recv(timeout=30.0)
        if not hello or not hello.get("ok"):
            raise RuntimeError(f"Worker failed to start: {hello}")
        self.hello = hello

    def _read_exact_timeout(self, n, deadline):
        fd = self.proc.stdout.fileno()
        buf = bytearray()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Worker timed out waiting for response")
            rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not rlist:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Worker exited prematurely with code {self.proc.returncode}")
                continue
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise RuntimeError(f"Worker closed stdout (code={self.proc.poll()})")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self, timeout):
        deadline = time.monotonic() + timeout
        hdr = self._read_exact_timeout(8, deadline)
        (size,) = struct.unpack("!Q", hdr)
        payload = self._read_exact_timeout(size, deadline)
        return pickle.loads(payload)

    def call_review(self, case, timeout):
        req = {
            "cmd": "review",
            "state": case["state"],
            "val_preds": case["val_preds"],
            "labels": case["labels"],
            "image": case["image"],
            "chart": case["chart"],
            "regions": case["regions"],
            "mass": case["mass"],
            "k": case["k"],
            "check_hooks": bool(case.get("check_hooks", False)),
            "check_immut": bool(case.get("check_immut", False)),
        }
        data = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack("!Q", len(data)))
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        resp = self._recv(timeout=timeout)
        if resp.get("ok") and "rss_kb" in resp:
            self.peak_rss_kb = max(self.peak_rss_kb, int(resp["rss_kb"]))
        return resp

    def close(self):
        try:
            if self.proc.poll() is None:
                data = pickle.dumps({"cmd": "quit"}, protocol=pickle.HIGHEST_PROTOCOL)
                self.proc.stdin.write(struct.pack("!Q", len(data)))
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
                self.proc.wait(timeout=5.0)
        except Exception:
            pass
        finally:
            try:
                self.proc.kill()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main Verification Pipeline
# ---------------------------------------------------------------------------

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    t_start = time.monotonic()
    os.makedirs("/logs/verifier", exist_ok=True)
    cases_log = []
    families = {}

    def record(family, case_id, passed, details=None):
        entry = {"family": family, "id": case_id, "pass": bool(passed)}
        if details:
            entry["details"] = details
        cases_log.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Frozen file byte-integrity checks
    frozen_ok = True
    for fpath, expected in FROZEN_SHA256.items():
        if not os.path.isfile(fpath):
            record("frozen_integrity_and_antibypass", f"sha256:{os.path.basename(fpath)}", False, {"reason": "missing"})
            frozen_ok = False
        else:
            actual = file_sha256(fpath)
            ok = (actual == expected)
            if not ok:
                frozen_ok = False
            record(
                "frozen_integrity_and_antibypass",
                f"sha256:{os.path.basename(fpath)}",
                ok,
                {"expected": expected, "actual": actual},
            )

    worker = None
    fatal_error = None
    try:
        worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        worker = WorkerClient(worker_path)

        # Verify worker imported the exact /workspace frozen modules
        paths_ok = (
            worker.hello.get("review_file") == "/workspace/src/review.py"
            and worker.hello.get("panel_file") == "/workspace/src/panel.py"
            and worker.hello.get("models_file") == "/workspace/src/models.py"
        )
        record("frozen_integrity_and_antibypass", "worker_module_paths", paths_ok, worker.hello)

        # 2. Edge-case adversarial probes (P01..P05)
        probes = generate_edge_probes()
        probe_outputs = {}
        for pr in probes:
            rem = TOTAL_TIME_LIMIT_SEC - (time.monotonic() - t_start)
            if rem <= 5.0:
                raise TimeoutError("Global verifier time budget exhausted during probes")
            resp = worker.call_review(pr, timeout=min(rem, 90.0))
            cid = pr["case_id"]
            if not resp.get("ok"):
                record("edge_invariants", cid, False, {"error": resp.get("error"), "traceback": resp.get("traceback", "")[-500:]})
                continue

            weights, prob, attr, v = resp["arrays"]
            cal_ok, cal_info = score_calibration_and_prob(
                pr["state"], pr["val_preds"], pr["labels"], pr["image"], pr["chart"], weights, prob
            )
            ev_ok, ev_info = (False, {"reason": "skipped_bad_weights"})
            if isinstance(weights, np.ndarray) and weights.shape == (5,) and np.all(np.isfinite(weights)):
                ev_ok, ev_info = score_evidence(pr["state"], weights, pr["image"], pr["chart"], pr["regions"], attr)
            rev_ok, rev_info = score_review_vector(v, pr["image"].shape[0], pr["k"])

            hook_ok = True
            immut_ok = True
            if pr.get("check_hooks"):
                hc = resp.get("hook_counts", {})
                hook_ok = (hc.get("fixed", 0) >= 1 and hc.get("joint", 0) >= 1)
                record("frozen_integrity_and_antibypass", f"{cid}:forward_hooks", hook_ok, {"hook_counts": hc})
            if pr.get("check_immut"):
                immut_ok = bool(resp.get("immut_ok", False))
                record("frozen_integrity_and_antibypass", f"{cid}:immutability", immut_ok, {"mutated": resp.get("mutated", [])})

            all_ok = cal_ok and ev_ok and rev_ok and hook_ok and immut_ok
            record(
                "edge_invariants",
                cid,
                all_ok,
                {
                    "cal_ok": cal_ok,
                    "kkt_gap": cal_info.get("kkt_gap"),
                    "prob_max_err": cal_info.get("prob_max_err"),
                    "ev_ok": ev_ok,
                    "entry_max_err": ev_info.get("entry_max_err"),
                    "completeness_max_err": ev_info.get("completeness_max_err"),
                    "rev_ok": rev_ok,
                    "nnz_pos": rev_info.get("nnz_pos"),
                },
            )
            if cid == "P05_determinism_repeat":
                probe_outputs["P05_first"] = (weights, prob, attr, v)

        # Determinism repeat call on P05
        if "P05_first" in probe_outputs:
            p5 = probes[-1]
            rem = TOTAL_TIME_LIMIT_SEC - (time.monotonic() - t_start)
            resp2 = worker.call_review(p5, timeout=min(rem, 90.0))
            if not resp2.get("ok"):
                record("runtime_memory_determinism", "determinism_repeat_P05", False, {"error": resp2.get("error")})
            else:
                diffs = []
                det_ok = True
                for a1, a2 in zip(probe_outputs["P05_first"], resp2["arrays"]):
                    if isinstance(a1, np.ndarray) and isinstance(a2, np.ndarray) and a1.shape == a2.shape:
                        d = float(np.max(np.abs(a1 - a2)))
                        diffs.append(d)
                        if d > DETERMINISM_TOL:
                            det_ok = False
                    else:
                        det_ok = False
                        diffs.append(float("inf"))
                record("runtime_memory_determinism", "determinism_repeat_P05", det_ok, {"max_diffs": diffs})
        else:
            record("runtime_memory_determinism", "determinism_repeat_P05", False, {"reason": "first_call_failed"})

        # 3. Full 12 Regimes x 12 Lesions = 144 Graded Lesions
        mat_names = ("diagnosis", "risk", "spatial_evidence", "chart_evidence")
        regime_errors = {r_idx: {m: [] for m in mat_names} for r_idx in range(12)}
        pooled_errors = {m: [] for m in mat_names}

        max_kkt_144 = 0.0
        max_prob_144 = 0.0
        max_ev_entry_144 = 0.0
        max_ev_comp_144 = 0.0
        cal_pass_144 = 0
        ev_pass_144 = 0
        rev_pass_144 = 0
        n_scored_144 = 0

        for r_idx in range(12):
            r_name = REGIMES[r_idx][0]
            for l_idx in range(12):
                rem = TOTAL_TIME_LIMIT_SEC - (time.monotonic() - t_start)
                if rem <= 2.0:
                    raise TimeoutError(f"Global time budget exhausted at {r_name} L{l_idx:02d}")
                case = generate_regime_lesion(r_idx, l_idx)
                resp = worker.call_review(case, timeout=min(rem, 90.0))
                n_scored_144 += 1

                if not resp.get("ok"):
                    for m in mat_names:
                        regime_errors[r_idx][m].append(float("inf"))
                        pooled_errors[m].append(float("inf"))
                    continue

                weights, prob, attr, v = resp["arrays"]
                cal_ok, cal_info = score_calibration_and_prob(
                    case["state"], case["val_preds"], case["labels"], case["image"], case["chart"], weights, prob
                )
                if "kkt_gap" in cal_info:
                    max_kkt_144 = max(max_kkt_144, cal_info["kkt_gap"])
                if "prob_max_err" in cal_info:
                    max_prob_144 = max(max_prob_144, cal_info["prob_max_err"])
                if cal_ok:
                    cal_pass_144 += 1

                ev_ok = False
                ev_info = {}
                if isinstance(weights, np.ndarray) and weights.shape == (5,) and np.all(np.isfinite(weights)):
                    ev_ok, ev_info = score_evidence(
                        case["state"], weights, case["image"], case["chart"], case["regions"], attr
                    )
                    if "entry_max_err" in ev_info:
                        max_ev_entry_144 = max(max_ev_entry_144, ev_info["entry_max_err"])
                    if "completeness_max_err" in ev_info:
                        max_ev_comp_144 = max(max_ev_comp_144, ev_info["completeness_max_err"])
                    if ev_ok:
                        ev_pass_144 += 1

                rev_ok, rev_info = score_review_vector(v, case["image"].shape[0], case["k"])
                if rev_ok:
                    rev_pass_144 += 1

                if "q_ref" in cal_info and "attr_ref" in ev_info and rev_ok:
                    ferrs = compute_four_fidelity_errors(cal_info["q_ref"], ev_info["attr_ref"], case["mass"], v)
                    for m in mat_names:
                        regime_errors[r_idx][m].append(ferrs[m])
                        pooled_errors[m].append(ferrs[m])
                else:
                    for m in mat_names:
                        regime_errors[r_idx][m].append(float("inf"))
                        pooled_errors[m].append(float("inf"))

            # Record regime-level fidelity checks for this regime
            for m in mat_names:
                arr = np.array(regime_errors[r_idx][m], dtype=np.float64)
                rms = float(np.sqrt(np.mean(arr ** 2))) if len(arr) == 12 and np.all(np.isfinite(arr)) else float("inf")
                record(
                    f"regime_{r_name}",
                    f"{r_name}:{m}",
                    bool(np.isfinite(rms) and rms <= REGIME_LIMIT),
                    {"rms": rms, "limit": REGIME_LIMIT, "headroom_pct": round(100.0 * (1.0 - rms / REGIME_LIMIT), 2) if np.isfinite(rms) else None},
                )

        # Record 144-lesion exactness & structural invariant checks
        record(
            "calibration_144_lesions",
            "all_144_calibration_and_prob",
            (n_scored_144 == 144 and cal_pass_144 == 144),
            {"passed": cal_pass_144, "total": n_scored_144, "max_kkt_gap": max_kkt_144, "max_prob_err": max_prob_144},
        )
        record(
            "evidence_144_lesions",
            "all_144_exact_ig_and_completeness",
            (n_scored_144 == 144 and ev_pass_144 == 144),
            {"passed": ev_pass_144, "total": n_scored_144, "max_entry_err": max_ev_entry_144, "max_completeness_err": max_ev_comp_144},
        )
        record(
            "sparsity_and_simplex_144_lesions",
            "all_144_simplex_and_k19",
            (n_scored_144 == 144 and rev_pass_144 == 144),
            {"passed": rev_pass_144, "total": n_scored_144},
        )

        # Record pooled fidelity limits across all 144 lesions
        pooled_summary = {}
        for m in mat_names:
            arr = np.array(pooled_errors[m], dtype=np.float64)
            rms = float(np.sqrt(np.mean(arr ** 2))) if len(arr) == 144 and np.all(np.isfinite(arr)) else float("inf")
            lim = POOLED_LIMITS[m]
            pooled_summary[m] = {"rms": rms, "limit": lim, "headroom_pct": round(100.0 * (1.0 - rms / lim), 2) if np.isfinite(rms) else None}
            record(
                "pooled_fidelity_144_lesions",
                f"pooled:{m}",
                bool(np.isfinite(rms) and rms <= lim),
                pooled_summary[m],
            )

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        record("runtime_memory_determinism", "execution_completed", False, {"error": fatal_error, "traceback": traceback.format_exc()[-1000:]})
    finally:
        if worker is not None:
            worker.close()

    elapsed = time.monotonic() - t_start
    grader_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    worker_rss_kb = int(worker.peak_rss_kb) if worker is not None else 0
    total_rss_bytes = (grader_rss_kb + worker_rss_kb) * 1024

    record(
        "runtime_memory_determinism",
        "wall_time_budget",
        elapsed <= TOTAL_TIME_LIMIT_SEC,
        {"elapsed_sec": round(elapsed, 3), "limit_sec": TOTAL_TIME_LIMIT_SEC},
    )
    record(
        "runtime_memory_determinism",
        "memory_budget_3gib",
        total_rss_bytes <= MEM_LIMIT_BYTES,
        {
            "grader_rss_mb": round(grader_rss_kb / 1024.0, 2),
            "worker_rss_mb": round(worker_rss_kb / 1024.0, 2),
            "total_rss_mb": round(total_rss_bytes / (1024.0 * 1024.0), 2),
            "limit_mb": 3072.0,
        },
    )

    total_n = len(cases_log)
    pass_n = sum(1 for c in cases_log if c["pass"])
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0 and fatal_error is None) else 0.0

    def _sanitize(obj):
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        return obj

    results = _sanitize({
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "fatal_error": fatal_error,
        "families": families,
        "cases": cases_log,
    })
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"VERIFIER DONE: reward={reward} pass={pass_n}/{total_n} elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
