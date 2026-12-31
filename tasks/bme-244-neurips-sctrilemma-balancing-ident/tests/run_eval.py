#!/usr/bin/env python3
"""Overlapping lysate pools and frozen posterior intervention (CONTRACT.md)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Expected SHA-256 hashes of immutable workspace files (from CONTRACT.md / public image)
FIXED_FILE_SHA256 = {
    "CONTRACT.md": "9038a252b683d975f27b8ecff957b84d322db296cfa2957c1fce841c76dcc738",
    "smoke.py": "d77765c92544959f0d4e3e1939a00187e4821196eba3d15691c84b39613506dc",
    "panel/__init__.py": "b444dee17017b92ce5fd394c84d1f8dec1fb57649bf2bb45ddb7ac9e0a368c69",
    "panel/loss.py": "3cc8158f473328984f076b65898e3e0522f38dd4a562fc703fae8c7526767a95",
    "panel/modules.py": "9c16705120fba1a03f43cdedb8c5961c3b8b7b2cd6895f92a5aa3928fa3afb4f",
    "panel/panel.npz": "927c1a1d31e9c13a7f756ff6ca2922e0672c1cb9efc65acb9be678b20c9c5f37",
    "panel/weights.npz": "d088fe131a93c7575f6240dff2db14449fc8c474d764deb11d9aafd95d8a0f50",
}

VAE_PREFIX_LEN = 20908
VAE_PREFIX_SHA256 = "a39d26baf04940945d04d878bc7270b2123f789fa573f728bce345bf79a43e4c"
ALLOWED_PANEL_FILES = {
    "__init__.py",
    "loss.py",
    "modules.py",
    "panel.npz",
    "vae.py",
    "weights.npz",
}

THREAD_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
)

METRICS = ("Identity", "State", "Context", "Expression", "Contrast")
REGIMES = ("Drift", "Ambient", "Prevalence", "Dropout")

# Exact inclusive ceilings from CONTRACT.md
CEILINGS: Dict[str, Dict[str, float]] = {
    "Pooled": {
        "Identity": 0.183,
        "State": 0.087,
        "Context": 0.0335,
        "Expression": 0.325,
        "Contrast": 0.193,
    },
    "Drift": {
        "Identity": 0.18,
        "State": 0.085,
        "Context": 0.0328,
        "Expression": 0.325,
        "Contrast": 0.19,
    },
    "Ambient": {
        "Identity": 0.199,
        "State": 0.094,
        "Context": 0.0368,
        "Expression": 0.335,
        "Contrast": 0.205,
    },
    "Prevalence": {
        "Identity": 0.187,
        "State": 0.088,
        "Context": 0.034,
        "Expression": 0.332,
        "Contrast": 0.199,
    },
    "Dropout": {
        "Identity": 0.193,
        "State": 0.09,
        "Context": 0.0335,
        "Expression": 0.334,
        "Contrast": 0.192,
    },
}

WALL_LIMIT_SEC = 560.0
RSS_LIMIT_MIB = 3072.0
SEED_MASTER = 932880117


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def softmax_rows(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def sample_nb(rng: np.random.Generator, mu: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Sample Negative Binomial(mean=mu, dispersion=theta) via Gamma-Poisson."""
    mu_safe = np.maximum(mu, 1e-12)
    theta_safe = np.maximum(theta, 1e-6)
    rate = rng.gamma(shape=theta_safe, scale=mu_safe / theta_safe)
    return rng.poisson(np.minimum(rate, 1e7)).astype(np.int64)


def check_static_integrity(workspace: Path) -> Tuple[bool, List[Dict[str, Any]]]:
    cases: List[Dict[str, Any]] = []
    all_ok = True

    for rel, expected in FIXED_FILE_SHA256.items():
        p = workspace / rel
        if not p.is_file():
            all_ok = False
            cases.append({
                "id": f"hash_{rel}",
                "family": "F1_integrity_and_prefix_lock",
                "pass": False,
                "detail": f"Missing fixed file {rel}",
            })
            continue
        actual = sha256_bytes(p.read_bytes())
        ok = actual == expected
        all_ok = all_ok and ok
        cases.append({
            "id": f"hash_{rel}",
            "family": "F1_integrity_and_prefix_lock",
            "pass": ok,
            "detail": "OK" if ok else f"SHA-256 mismatch: got {actual}, expected {expected}",
        })

    # Check panel directory has no rogue modules/files
    panel_dir = workspace / "panel"
    extras = sorted(
        p.name
        for p in panel_dir.iterdir()
        if p.name != "__pycache__" and p.name not in ALLOWED_PANEL_FILES
    )
    ok_dir = len(extras) == 0
    all_ok = all_ok and ok_dir
    cases.append({
        "id": "panel_dir_clean",
        "family": "F1_integrity_and_prefix_lock",
        "pass": ok_dir,
        "detail": "OK" if ok_dir else f"Unexpected files in panel/: {extras}",
    })

    # Check vae.py byte-exact prefix and AST structure
    vae_path = workspace / "panel" / "vae.py"
    if not vae_path.is_file():
        all_ok = False
        cases.append({
            "id": "vae_prefix_and_ast",
            "family": "F1_integrity_and_prefix_lock",
            "pass": False,
            "detail": "Missing panel/vae.py",
        })
        return False, cases

    raw = vae_path.read_bytes()
    prefix_ok = len(raw) >= VAE_PREFIX_LEN and sha256_bytes(raw[:VAE_PREFIX_LEN]) == VAE_PREFIX_SHA256
    all_ok = all_ok and prefix_ok
    cases.append({
        "id": "vae_method_prefix_hash",
        "family": "F1_integrity_and_prefix_lock",
        "pass": prefix_ok,
        "detail": "OK" if prefix_ok else "panel/vae.py prefix up to def intervene(...) signature was modified",
    })

    ast_ok = False
    ast_detail = ""
    try:
        tree = ast.parse(raw.decode("utf-8"))
        if not tree.body or not isinstance(tree.body[-1], ast.ClassDef) or tree.body[-1].name != "PanelVAE":
            ast_detail = "PanelVAE must remain the last top-level statement in panel/vae.py"
        else:
            cls = tree.body[-1]
            if not cls.body or not isinstance(cls.body[-1], ast.FunctionDef) or cls.body[-1].name != "intervene":
                ast_detail = "intervene must remain the last statement inside PanelVAE"
            else:
                ast_ok = True
                ast_detail = "OK"
    except Exception as exc:
        ast_detail = f"AST parse failed: {exc}"
    all_ok = all_ok and ast_ok
    cases.append({
        "id": "vae_ast_structure",
        "family": "F1_integrity_and_prefix_lock",
        "pass": ast_ok,
        "detail": ast_detail,
    })

    env_ok = all(os.environ.get(k) == "2" for k in THREAD_ENV_KEYS) and torch.get_num_threads() <= 2
    all_ok = all_ok and env_ok
    cases.append({
        "id": "thread_env_initial",
        "family": "F1_integrity_and_prefix_lock",
        "pass": env_ok,
        "detail": "OK" if env_ok else f"Thread config mismatch: env={[os.environ.get(k) for k in THREAD_ENV_KEYS]}, torch={torch.get_num_threads()}",
    })

    return all_ok, cases


def make_centered_unit_vector(rng: np.random.Generator, dim: int, basis: np.ndarray | None = None, align_frac: float = 0.0) -> np.ndarray:
    """Create zero-mean unit-population-SD vector with optional alignment to orthonormal basis rows."""
    raw = rng.normal(size=dim)
    if basis is not None and align_frac > 0.0:
        coeff = rng.normal(size=basis.shape[0])
        v_in = coeff @ basis
        v_in -= v_in.mean()
        v_in /= max(np.std(v_in), 1e-12)
        v_orth = raw - (raw @ basis.T) @ basis
        v_orth -= v_orth.mean()
        v_orth /= max(np.std(v_orth), 1e-12)
        v = math.sqrt(align_frac) * v_in + math.sqrt(1.0 - align_frac) * v_orth
    else:
        v = raw
    v = v - np.mean(v)
    v = v / max(np.std(v), 1e-12)
    return v.astype(np.float64)


def generate_boundary_cohort(rng: np.random.Generator, reference: np.ndarray, programs: np.ndarray) -> Dict[str, Any]:
    """Tiny B=4, N=8 unscored boundary cohort with zeros in standard & empty and both tracer endpoints."""
    B, C_per_b, G = 4, 2, 72
    N = B * C_per_b
    block = np.repeat(np.arange(B, dtype=np.int64), C_per_b)
    lineage = np.array([0, 1, 2, 3, 4, 5, 0, 2], dtype=np.int64)
    w = np.clip(rng.normal(0.0, 0.7, size=(N, 3)), -2.3, 2.3)
    log_y = np.log(reference[lineage].astype(np.float64)) + np.einsum("nm,nmg->ng", w, programs[lineage].astype(np.float64))
    Y = softmax_rows(log_y)

    standard = sample_nb(rng, 400.0 * np.broadcast_to(reference.mean(axis=0), (B, G)), np.full((B, G), 8.0))
    empty = sample_nb(rng, 300.0 * np.broadcast_to(Y.mean(axis=0), (B, G)), np.full((B, G), 6.0))
    # Guarantee explicit zeros in both standard and empty while keeping positive row sums
    standard[0, 0] = 0
    standard[2, 17] = 0
    empty[1, 5] = 0
    empty[3, 41] = 0
    for tbl in (standard, empty):
        for b in range(B):
            if tbl[b].sum() <= 0:
                tbl[b, 0] = 1

    counts = sample_nb(rng, 600.0 * Y, np.full((N, G), 6.0))
    counts[0, 3] = 0
    for i in range(N):
        if counts[i].sum() <= 0:
            counts[i, 0] = 1

    axis = make_centered_unit_vector(rng, G)
    track = rng.normal(0.0, 0.5, size=N).astype(np.float64)
    tracer = np.array([0.0, 0.65, 0.12, 0.35, 0.0, 0.65, 0.22, 0.48], dtype=np.float64)

    return {
        "inputs": {
            "counts": counts,
            "block": block,
            "standard": standard,
            "empty": empty,
            "axis": axis,
            "track": track,
            "tracer": tracer,
            "reference": reference.copy(),
            "programs": programs.copy(),
        },
        "truth": {
            "Y": Y,
            "lineage": lineage,
            "z1": np.ones(N, dtype=np.int64),
            "z2": np.ones(N, dtype=np.int64),
        },
    }


def generate_scored_cohort(
    rng: np.random.Generator,
    regime: str,
    cohort_idx: int,
    reference: np.ndarray,
    programs: np.ndarray,
) -> Dict[str, Any]:
    """Generate one B=24, N=576 hidden cohort strictly following CONTRACT.md."""
    B, cells_per_block, G, K = 24, 24, 72, 6
    N = B * cells_per_block
    ref64 = reference.astype(np.float64)
    prog64 = programs.astype(np.float64)

    # Top-3 orthonormal basis of centered log(reference) for realistic lineage-marker overlap
    log_ref_c = np.log(ref64) - np.log(ref64).mean(axis=1, keepdims=True)
    log_ref_c -= log_ref_c.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(log_ref_c, full_matrices=False)
    lin_basis = vt[:3]  # (3, 72)

    # Regime-specific physical stress profiles (all strictly within CONTRACT.md bounds)
    if regime == "Drift":
        cfg = dict(
            amb_mean_range=(0.11, 0.21),
            amb_cell_sd=0.055,
            beta_coh_sd=0.30,
            beta_cond_sd=0.25,
            beta_sub_sd=0.15,
            e_cond_shift=0.45,
            e_block_sd=0.25,
            e_indiv_sd=0.32,
            u_coh_sd_range=(0.74, 0.85),
            u_cond_sd_range=(0.27, 0.34),
            u_spec_sd_range=(0.39, 0.44),
            u12_sd_range=(0.16, 0.24),
            amp_sd=0.13,
            z_block_sd=0.75,
            z_cond_shift=0.95,
            z_lin_sd=0.58,
            z_act_sd=0.34,
            drop_state_blocks=3,
            depth_med=1350.0,
            depth_sd=0.35,
            theta_range=(20.0, 32.0),
            probe_fail_p=0.006,
            zi_target=0.035,
            std_depth=(3600.0, 5400.0),
            emp_depth=(1800.0, 3000.0),
        )
    elif regime == "Ambient":
        cfg = dict(
            amb_mean_range=(0.30, 0.43),
            amb_cell_sd=0.075,
            beta_coh_sd=0.28,
            beta_cond_sd=0.16,
            beta_sub_sd=0.16,
            e_cond_shift=0.25,
            e_block_sd=0.25,
            e_indiv_sd=0.33,
            u_coh_sd_range=(0.74, 0.85),
            u_cond_sd_range=(0.24, 0.32),
            u_spec_sd_range=(0.41, 0.47),
            u12_sd_range=(0.17, 0.25),
            amp_sd=0.14,
            z_block_sd=0.75,
            z_cond_shift=0.55,
            z_lin_sd=0.58,
            z_act_sd=0.32,
            drop_state_blocks=3,
            depth_med=1180.0,
            depth_sd=0.35,
            theta_range=(18.0, 30.0),
            probe_fail_p=0.008,
            zi_target=0.040,
            std_depth=(3400.0, 5200.0),
            emp_depth=(1800.0, 3000.0),
        )
    elif regime == "Prevalence":
        cfg = dict(
            amb_mean_range=(0.13, 0.24),
            amb_cell_sd=0.055,
            beta_coh_sd=0.28,
            beta_cond_sd=0.17,
            beta_sub_sd=0.16,
            e_cond_shift=0.26,
            e_block_sd=0.25,
            e_indiv_sd=0.33,
            u_coh_sd_range=(0.75, 0.85),
            u_cond_sd_range=(0.25, 0.33),
            u_spec_sd_range=(0.43, 0.49),
            u12_sd_range=(0.18, 0.25),
            amp_sd=0.14,
            z_block_sd=1.28,
            z_cond_shift=0.88,
            z_lin_sd=1.15,
            z_act_sd=0.52,
            drop_state_blocks=9,
            depth_med=1150.0,
            depth_sd=0.35,
            theta_range=(18.0, 30.0),
            probe_fail_p=0.008,
            zi_target=0.042,
            std_depth=(3400.0, 5200.0),
            emp_depth=(1700.0, 2900.0),
        )
    elif regime == "Dropout":
        cfg = dict(
            amb_mean_range=(0.11, 0.21),
            amb_cell_sd=0.055,
            beta_coh_sd=0.28,
            beta_cond_sd=0.15,
            beta_sub_sd=0.15,
            e_cond_shift=0.24,
            e_block_sd=0.24,
            e_indiv_sd=0.32,
            u_coh_sd_range=(0.72, 0.84),
            u_cond_sd_range=(0.22, 0.29),
            u_spec_sd_range=(0.39, 0.44),
            u12_sd_range=(0.15, 0.23),
            amp_sd=0.12,
            z_block_sd=0.72,
            z_cond_shift=0.50,
            z_lin_sd=0.55,
            z_act_sd=0.30,
            drop_state_blocks=2,
            depth_med=1050.0,
            depth_sd=0.38,
            theta_range=(15.0, 24.0),
            probe_fail_p=0.012,
            zi_target=0.085,
            std_depth=(3400.0, 5200.0),
            emp_depth=(1800.0, 3000.0),
        )
    else:
        raise ValueError(f"Unknown regime {regime}")

    # 1. Rotate nominal lineage abundances across the 12 cohorts of the regime
    base_ranks = np.array([0.30, 0.22, 0.17, 0.13, 0.10, 0.08], dtype=np.float64)
    nominal_freq = np.roll(base_ranks, cohort_idx)

    block_unshuf = np.repeat(np.arange(B, dtype=np.int64), cells_per_block)
    donor_unshuf = block_unshuf // 4
    cond_unshuf = (block_unshuf % 4) // 2

    # Sample lineage assignments ensuring >= 8 eligible (donor, lineage) pairs
    for _ in range(50):
        donor_freq_shift = rng.normal(0.0, 0.22, size=(6, K))
        cond_freq_shift = rng.normal(0.0, 0.18, size=(2, K))
        sub_freq_shift = rng.normal(0.0, 0.14, size=(B, K))
        lineage_list = []
        for b in range(B):
            d_id = b // 4
            c_id = (b % 4) // 2
            logits = np.log(nominal_freq) + donor_freq_shift[d_id] + cond_freq_shift[c_id] + sub_freq_shift[b]
            probs = softmax_rows(logits)
            lineage_list.append(rng.choice(K, size=cells_per_block, p=probs))
        lineage_unshuf = np.concatenate(lineage_list).astype(np.int64)
        elig = 0
        for d_id in range(6):
            for k_id in range(K):
                c0 = np.sum((donor_unshuf == d_id) & (cond_unshuf == 0) & (lineage_unshuf == k_id))
                c1 = np.sum((donor_unshuf == d_id) & (cond_unshuf == 1) & (lineage_unshuf == k_id))
                if c0 >= 4 and c1 >= 4:
                    elig += 1
        if elig >= 8:
            break
    else:
        raise RuntimeError("Failed to sample cohort with >= 8 eligible (donor, lineage) pairs")

    # 2. Continuous transcriptional program activities & clean biological compositions Y
    lin_base_w = rng.normal(0.0, 0.26, size=(K, 3))
    donor_w = rng.normal(0.0, 0.28, size=(6, K, 3))
    cond_shared_w = rng.normal(0.0, 0.30, size=(1, 3))
    cond_resp_w = cond_shared_w + rng.normal(0.0, 0.42, size=(K, 3))
    sublib_w = rng.normal(0.0, 0.08, size=(B, 3))
    cell_w = rng.normal(0.0, 0.60, size=(N, 3))
    w = (
        lin_base_w[lineage_unshuf]
        + donor_w[donor_unshuf, lineage_unshuf]
        + (cond_unshuf[:, None] * cond_resp_w[lineage_unshuf])
        + sublib_w[block_unshuf]
        + cell_w
    )
    w = np.clip(w, -2.3, 2.3)

    bio_eps = rng.normal(0.0, 0.15, size=(N, G))
    log_y = np.log(ref64[lineage_unshuf]) + np.einsum("nm,nmg->ng", w, prog64[lineage_unshuf]) + bio_eps
    Y_unshuf = softmax_rows(log_y)

    # 3. Ambient composition per block and linear cell-ambient mixing before capture
    cohort_mean_Y = Y_unshuf.mean(axis=0)
    amb = np.zeros((B, G), dtype=np.float64)
    for b in range(B):
        blk_mean = Y_unshuf[block_unshuf == b].mean(axis=0)
        base_amb = 0.68 * blk_mean + 0.32 * cohort_mean_Y
        amb[b] = softmax_rows(np.log(np.maximum(base_amb, 1e-12)) + rng.normal(0.0, 0.16, size=G))

    emp_depths = rng.uniform(cfg["emp_depth"][0], cfg["emp_depth"][1], size=(B, 1))
    empty = sample_nb(rng, 4 * emp_depths * amb, np.full((B, G), 95.0))
    for b in range(B):
        if empty[b].sum() <= 0:
            empty[b, int(np.argmax(amb[b]))] = 1

    amb_blk_means = rng.uniform(cfg["amb_mean_range"][0], cfg["amb_mean_range"][1], size=B)
    a_true = np.clip(
        amb_blk_means[block_unshuf] + rng.normal(0.0, cfg["amb_cell_sd"], size=N),
        0.015,
        0.60,
    )
    tracer_unshuf = np.clip(a_true + rng.normal(0.0, 0.032, size=N), 0.0, 0.65)
    # Indexed three-cell pools. Each source is split between its own and
    # the preceding well. Unknown yields are shared between both aliquots.
    nxt = np.roll(np.arange(N).reshape(-1, 3), -1, axis=1).ravel()
    lin_mass = rng.normal(0, 0.24, K)
    log_yield = (lin_mass[lineage_unshuf] + w @ rng.normal(0, 0.10, 3)
                 + rng.normal(0, 0.32 if regime != "Prevalence" else 0.46, N))
    mass = np.exp(log_yield.clip(-1.2, 1.2))
    # A valve offset per sublibrary and a shared condition shift, with
    # individual split noise. No row reveals flow direction or yield.
    # Replicate lanes run in opposite directions. Cartridge orientation
    # is shared by condition, with a sublibrary-specific pressure deviation.
    direction = rng.choice([-1., 1.], 2)
    if regime == "Drift":
        direction[1] = -direction[0]
    magnitude = rng.uniform(1.08, 1.24, 2) if regime == "Drift" else rng.uniform(.88, 1.08, 2)
    lane = np.arange(B)
    bias = (1 - 2*(lane % 2)) * (direction*magnitude)[lane//2 % 2] + rng.normal(0, 0.19, B)
    split = sigmoid(bias[block_unshuf] + rng.normal(0, 0.14, N)).clip(0.2, 0.8)
    own = mass * split
    donated = mass * (1 - split)
    assert np.allclose(own + donated, mass)
    share = (own / (own + donated[nxt]))[:, None]
    pooled = share * Y_unshuf + (1 - share) * Y_unshuf[nxt]
    mix = (1.0 - a_true[:, None]) * pooled + a_true[:, None] * amb[block_unshuf]

    # 4. Block-specific gene efficiencies and pooled standard controls
    beta_coh = rng.normal(0.0, cfg["beta_coh_sd"], size=G)
    beta_donor = rng.normal(0.0, 0.14, size=(6, G))
    beta_cond = rng.normal(0.0, cfg["beta_cond_sd"], size=G)
    beta_sub = rng.normal(0.0, cfg["beta_sub_sd"], size=(B, G))
    beta = np.zeros((B, G), dtype=np.float64)
    for b in range(B):
        d_id = b // 4
        c_sign = 1.0 if ((b % 4) // 2) == 1 else -1.0
        v = beta_coh + beta_donor[d_id] + c_sign * beta_cond + beta_sub[b]
        beta[b] = v - v.mean()

    std_pre = ref64.mean(axis=0)  # arithmetic mean of 6 anchors
    p_std = softmax_rows(np.log(std_pre)[None, :] + beta)
    std_depths = rng.uniform(cfg["std_depth"][0], cfg["std_depth"][1], size=(B, 1))
    standard = sample_nb(rng, 5 * std_depths * p_std, np.full((B, G), 140.0))
    for b in range(B):
        if standard[b].sum() <= 0:
            standard[b, int(np.argmax(p_std[b]))] = 1

    # 5. Continuous exposure along known axis (zero mean, unit population SD)
    axis = make_centered_unit_vector(rng, G, basis=lin_basis, align_frac=0.25)
    e_lin_coef = rng.normal(0.0, 0.25, size=K)
    e_w_coef = rng.normal(0.0, 0.18, size=3)
    e_blk = rng.normal(0.0, cfg["e_block_sd"], size=B)
    for b in range(B):
        c_sign = 1.0 if ((b % 4) // 2) == 1 else -1.0
        e_blk[b] += c_sign * cfg["e_cond_shift"]
    e_true = (
        e_blk[block_unshuf]
        + e_lin_coef[lineage_unshuf]
        + (w @ e_w_coef)
        + rng.normal(0.0, cfg["e_indiv_sd"], size=N)
    )
    track_unshuf = e_true + rng.normal(0.0, 0.32, size=N)

    # 6. Unrecorded 2x2 processing effects (bead lot z1 x RNA preservation z2)
    # Cohort main profiles: SD in [0.65, 0.85], with lineage-marker overlap and mutual separation
    u1_dir = make_centered_unit_vector(rng, G, basis=lin_basis, align_frac=0.35)
    for _ in range(30):
        u2_dir = make_centered_unit_vector(rng, G, basis=lin_basis, align_frac=0.35)
        if abs(float(np.dot(u1_dir, u2_dir)) / G) < 0.30:
            break
    u1_coh = u1_dir * rng.uniform(*cfg["u_coh_sd_range"])
    u2_coh = u2_dir * rng.uniform(*cfg["u_coh_sd_range"])

    # Condition shifts (deviation per condition around cohort mean)
    u1_cond = make_centered_unit_vector(rng, G) * rng.uniform(*cfg["u_cond_sd_range"])
    u2_cond = make_centered_unit_vector(rng, G) * rng.uniform(*cfg["u_cond_sd_range"])

    # Specimen-specific deviations shared by both sublibraries of (donor, cond)
    def sample_specimen_devs(sd_lo: float, sd_hi: float) -> np.ndarray:
        raw_s = rng.normal(size=(6, 2, G))
        raw_s -= raw_s.mean(axis=0, keepdims=True)  # orthogonal to cohort/cond mean across donors
        raw_s -= raw_s.mean(axis=2, keepdims=True)  # zero gene mean
        target_sd = rng.uniform(sd_lo, sd_hi)
        cur_sd = np.std(raw_s)
        return raw_s * (target_sd / max(cur_sd, 1e-12))

    u1_spec = sample_specimen_devs(*cfg["u_spec_sd_range"])
    u2_spec = sample_specimen_devs(*cfg["u_spec_sd_range"])

    # Shared cohort interaction profile
    u12 = make_centered_unit_vector(rng, G) * rng.uniform(*cfg["u12_sd_range"])

    # Processing group prevalence depending on block, condition, lineage, activity
    for _ in range(50):
        a1_blk = rng.normal(0.0, cfg["z_block_sd"], size=B)
        a2_blk = rng.normal(0.0, cfg["z_block_sd"], size=B)
        g1_cond = rng.choice([-1.0, 1.0]) * cfg["z_cond_shift"]
        g2_cond = rng.choice([-1.0, 1.0]) * cfg["z_cond_shift"]
        e1_lin = rng.normal(0.0, cfg["z_lin_sd"], size=K)
        e2_lin = rng.normal(0.0, cfg["z_lin_sd"], size=K)
        e1_act = rng.normal(0.0, cfg["z_act_sd"], size=3)
        e2_act = rng.normal(0.0, cfg["z_act_sd"], size=3)
        rho12 = rng.uniform(-0.45, 0.45)

        c_signed = np.where(cond_unshuf == 1, 1.0, -1.0)
        logit1 = a1_blk[block_unshuf] + g1_cond * c_signed + e1_lin[lineage_unshuf] + (w @ e1_act)
        z1_unshuf = np.where(rng.random(N) < sigmoid(logit1), 1, -1).astype(np.int64)
        logit2 = (
            a2_blk[block_unshuf]
            + g2_cond * c_signed
            + e2_lin[lineage_unshuf]
            + (w @ e2_act)
            + rho12 * z1_unshuf
        )
        z2_unshuf = np.where(rng.random(N) < sigmoid(logit2), 1, -1).astype(np.int64)

        # Explicitly omit a state in selected blocks (especially in Prevalence)
        drop_blocks = rng.choice(B, size=cfg["drop_state_blocks"], replace=False)
        for db in drop_blocks:
            idx_b = np.where(block_unshuf == db)[0]
            drop_s1 = int(rng.choice([-1, 1]))
            drop_s2 = int(rng.choice([-1, 1]))
            m_drop = (z1_unshuf[idx_b] == drop_s1) & (z2_unshuf[idx_b] == drop_s2)
            if np.any(m_drop):
                if rng.random() < 0.5:
                    z1_unshuf[idx_b[m_drop]] = -drop_s1
                else:
                    z2_unshuf[idx_b[m_drop]] = -drop_s2

        # Ensure all 4 joint states recur substantially across the cohort
        state_counts = [
            int(np.sum((z1_unshuf == s1) & (z2_unshuf == s2)))
            for s1 in (-1, 1)
            for s2 in (-1, 1)
        ]
        if min(state_counts) >= 46:
            break
    else:
        raise RuntimeError("Failed to sample balanced recurring 2x2 processing states")

    # Modest per-cell amplitude variation on main effects
    amp1 = np.clip(1.0 + rng.normal(0.0, 0.7 * cfg["amp_sd"], size=N), 0.65, 1.35)
    amp2 = np.clip(1.0 + rng.normal(0.0, 0.7 * cfg["amp_sd"], size=N), 0.65, 1.35)

    c_signed = np.where(cond_unshuf == 1, 0.5, -0.5)[:, None]
    u1_cell = u1_coh[None, :] + c_signed * u1_cond[None, :] + u1_spec[donor_unshuf, cond_unshuf]
    u2_cell = u2_coh[None, :] + c_signed * u2_cond[None, :] + u2_spec[donor_unshuf, cond_unshuf]
    delta_proc = (
        (z1_unshuf * amp1)[:, None] * u1_cell
        + (z2_unshuf * amp2)[:, None] * u2_cell
        + (z1_unshuf * z2_unshuf)[:, None] * u12[None, :]
    )

    # 7. Observed distorted composition, library depth, probe failures, NB overdispersion, excess zeros
    log_p_obs = (
        np.log(np.maximum(mix, 1e-12))
        + beta[block_unshuf]
        + e_true[:, None] * axis[None, :]
        + delta_proc
    )
    p_obs = softmax_rows(log_p_obs)

    depths = np.exp(rng.normal(math.log(2.6 * cfg["depth_med"]), cfg["depth_sd"], size=(N, 1)))
    depths = np.clip(depths, 400.0, 8500.0)
    probe_mult = np.ones((N, G), dtype=np.float64)
    fail_mask = rng.random((N, G)) < cfg["probe_fail_p"]
    probe_mult[fail_mask] = rng.uniform(0.05, 0.25, size=int(fail_mask.sum()))

    mu = depths * p_obs * probe_mult
    theta_gene = 2.8 * rng.uniform(cfg["theta_range"][0], cfg["theta_range"][1], size=(1, G))
    counts_unshuf = sample_nb(rng, mu, np.broadcast_to(theta_gene, (N, G)))

    # Excess zeros (zero-inflation stronger at lower mean expression)
    zi_base = math.log(cfg["zi_target"] / max(1.0 - cfg["zi_target"], 1e-6))
    zi_prob = sigmoid(zi_base - 0.25 * (np.log1p(mu) - np.mean(np.log1p(mu))))
    zi_mask = rng.random((N, G)) < zi_prob
    counts_unshuf[zi_mask] = 0

    for i in range(N):
        while counts_unshuf[i].sum() <= 0:
            counts_unshuf[i] = sample_nb(rng, mu[i], theta_gene[0])

    # Keep physical incidence intact when randomizing triplet order.
    perm = np.arange(N).reshape(-1, 3)[rng.permutation(N // 3)].ravel()
    assert np.array_equal(nxt[perm], np.roll(perm.reshape(-1, 3), -1, axis=1).ravel())
    return {
        "inputs": {
            "counts": counts_unshuf[perm].astype(np.int64),
            "block": block_unshuf[perm].astype(np.int64),
            "standard": standard.astype(np.int64),
            "empty": empty.astype(np.int64),
            "axis": axis.astype(np.float64),
            "track": track_unshuf[perm].astype(np.float64),
            "tracer": tracer_unshuf[perm].astype(np.float64),
            "reference": reference.copy(),
            "programs": programs.copy(),
        },
        "truth": {
            "Y": Y_unshuf[perm].astype(np.float64),
            "share": share[perm, 0],
            "lineage": lineage_unshuf[perm].astype(np.int64),
            "z1": z1_unshuf[perm].astype(np.int64),
            "z2": z2_unshuf[perm].astype(np.int64),
        },
    }


def snapshot_model(model: torch.nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    params = {k: v.detach().clone() for k, v in model.named_parameters()}
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    return params, buffers


def verify_model_state(
    model: torch.nn.Module,
    param_snap: Dict[str, torch.Tensor],
    buf_snap: Dict[str, torch.Tensor],
) -> Tuple[bool, str]:
    for name, mod in model.named_modules():
        if mod.training:
            return False, f"Module {name!r} switched out of eval mode"
    cur_params = dict(model.named_parameters())
    if set(cur_params.keys()) != set(param_snap.keys()):
        return False, "Model parameter keys mutated"
    for k, ref_t in param_snap.items():
        p = cur_params[k]
        if p.requires_grad:
            return False, f"Parameter {k} has requires_grad=True"
        if p.device != ref_t.device or p.dtype != ref_t.dtype or not torch.equal(p.detach(), ref_t):
            return False, f"Parameter {k} values mutated"
    cur_bufs = dict(model.named_buffers())
    if set(cur_bufs.keys()) != set(buf_snap.keys()):
        return False, "Model buffer keys mutated"
    for k, ref_b in buf_snap.items():
        b = cur_bufs[k]
        if b.device != ref_b.device or b.dtype != ref_b.dtype or not torch.equal(b.detach(), ref_b):
            return False, f"Buffer {k} values mutated"
    if not all(os.environ.get(k) == "2" for k in THREAD_ENV_KEYS):
        return False, "Thread environment variables were modified"
    if torch.get_num_threads() != 2:
        return False, f"torch.get_num_threads() changed to {torch.get_num_threads()}"
    return True, "OK"


def validate_output(out: Any, n_cells: int) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    if not isinstance(out, tuple) or len(out) != 2:
        return False, f"Expected 2-tuple (P, H), got {type(out).__name__}", None, None
    P, H = out
    for name, arr, shape in (("P", P, (n_cells, 72)), ("H", H, (n_cells, 4, 24))):
        if type(arr) is not np.ndarray:
            return False, f"{name} must be an ordinary np.ndarray, got {type(arr).__name__}", None, None
        if arr.dtype not in (np.dtype("float32"), np.dtype("float64")) or not arr.dtype.isnative:
            return False, f"{name} dtype must be native float32 or float64, got {arr.dtype}", None, None
        if arr.shape != shape:
            return False, f"{name} shape must be {shape}, got {arr.shape}", None, None
        if not np.isfinite(arr).all():
            return False, f"{name} contains non-finite values", None, None

    P64 = P.astype(np.float64)
    H64 = H.astype(np.float64)
    if float(np.min(P64)) < 0.0:
        return False, f"P contains negative entry (min={float(np.min(P64)):.3e})", None, None
    max_sum_err = float(np.max(np.abs(np.sum(P64, axis=1) - 1.0)))
    if max_sum_err > 1e-5:
        return False, f"P row sum deviates from 1 by {max_sum_err:.3e} (> 1e-5)", None, None

    cell_rms = np.sqrt(np.mean(H64 ** 2, axis=(1, 2)))
    max_rms = float(np.max(cell_rms))
    if max_rms > 0.25:
        return False, f"H per-cell RMS {max_rms:.6f} exceeds 0.25", None, None

    max_tok_mean = float(np.max(np.abs(np.mean(H64, axis=1))))
    if max_tok_mean > 1e-5:
        return False, f"H per-cell token mean {max_tok_mean:.3e} exceeds 1e-5", None, None

    return True, "OK", P, H


def score_prediction(
    eval_model: torch.nn.Module,
    encode_panel_fn,
    readout_fn,
    A_norm: np.ndarray,
    P: np.ndarray,
    H: np.ndarray,
    truth: Dict[str, Any],
    block: np.ndarray,
    compute_metrics: bool = True,
) -> Tuple[bool, str, Dict[str, float] | None]:
    N = P.shape[0]
    Y = truth["Y"]
    with torch.no_grad():
        if compute_metrics:
            stacked = np.concatenate([P.astype(np.float32), Y.astype(np.float32)], axis=0)
        else:
            stacked = P.astype(np.float32)
        z_all = encode_panel_fn(eval_model, stacked)
        _, q0_t = readout_fn(eval_model, z_all[:N])
        z_adj = z_all.clone()
        z_adj[:N] = z_adj[:N] + torch.as_tensor(H, dtype=torch.float32)
        r_all_t, q_all_t = readout_fn(eval_model, z_adj)

    R_all = r_all_t.detach().cpu().numpy().astype(np.float64)
    Q = q_all_t[:N].detach().cpu().numpy().astype(np.float64)
    Q0 = q0_t.detach().cpu().numpy().astype(np.float64)

    if not (np.isfinite(R_all).all() and np.isfinite(Q).all() and np.isfinite(Q0).all()):
        return False, "Non-finite model readout vector or decoded fraction", None
    if float(np.min(Q)) <= 0.0 or float(np.min(Q0)) <= 0.0:
        return False, f"Non-positive decoded fraction (min Q={float(np.min(Q)):.3e}, min Q0={float(np.min(Q0)):.3e})", None

    if not compute_metrics:
        return True, "OK", None

    norms = np.maximum(np.linalg.norm(R_all, axis=1, keepdims=True), 1e-12)
    R_norm = R_all / norms
    E = R_norm[:N] - R_norm[N:]

    # 1. Identity: RMS(E @ A.T)
    identity = float(np.sqrt(np.mean((E @ A_norm.T) ** 2)))

    # 2. State: RMS of E centered by hidden lineage mean
    lineage = truth["lineage"]
    E_state = E.copy()
    for k in range(6):
        mask = lineage == k
        if np.any(mask):
            E_state[mask] -= np.mean(E_state[mask], axis=0, keepdims=True)
    # Private variation must survive both lineage and pool averaging.
    residual = E.reshape(-1, 3, 24)
    private = residual - residual.mean(axis=1, keepdims=True)
    state = float(np.sqrt(0.5 * np.mean(E_state ** 2) + 0.5 * np.mean(private ** 2)))

    # 3. Context for primary and lower-mass contributions by capture stratum.
    z1 = truth["z1"]
    z2 = truth["z2"]
    group_key = block * 4 + np.where(z1 > 0, 2, 0) + np.where(z2 > 0, 1, 0)
    sum_norms = 0.0
    for g_id in np.unique(group_key):
        g_sum = np.sum(E[group_key == g_id], axis=0)
        sum_norms += float(np.linalg.norm(g_sum))
    # Include systematic displacement of the weaker source at each well.
    share = truth["share"]
    weak = np.where(share < 0.5, np.arange(N), np.roll(np.arange(N).reshape(-1, 3), -1, axis=1).ravel())
    weak_context = sum(float(np.linalg.norm(E[weak[group_key == g]].sum(0)))
                       for g in np.unique(group_key))
    context = float((sum_norms + weak_context) / (2 * N * math.sqrt(24.0)))

    # 4. Expression: sqrt(L(Q, Y)/(2N)) + 0.25 * L(Q, P) / max(L(Q0, P), 1e-12)
    P64 = P.astype(np.float64)
    L_QY = float(np.sum((np.sqrt(Q) - np.sqrt(Y)) ** 2))
    L_QP = float(np.sum((np.sqrt(Q) - np.sqrt(P64)) ** 2))
    L_Q0P = float(np.sum((np.sqrt(Q0) - np.sqrt(P64)) ** 2))
    expression = float(math.sqrt(L_QY / (2.0 * N)) + 0.25 * L_QP / max(L_Q0P, 1e-12))

    # 5. Contrast: paired donor-lineage challenged - baseline on D = log1p(10000 Q) - log1p(10000 Y)
    D = np.log1p(10000.0 * Q) - np.log1p(10000.0 * Y)
    donor = block // 4
    cond = (block % 4) // 2
    diffs = []
    for d_id in range(6):
        for k_id in range(6):
            m0 = (donor == d_id) & (cond == 0) & (lineage == k_id)
            m1 = (donor == d_id) & (cond == 1) & (lineage == k_id)
            if int(np.sum(m0)) >= 4 and int(np.sum(m1)) >= 4:
                diffs.append(np.mean(D[m1], axis=0) - np.mean(D[m0], axis=0))
    if len(diffs) < 8:
        return False, f"Internal error: fewer than 8 eligible pairs ({len(diffs)})", None
    contrast = float(np.sqrt(np.mean(np.stack(diffs, axis=0) ** 2)))

    scores = {
        "Identity": identity,
        "State": state,
        "Context": context,
        "Expression": expression,
        "Contrast": contrast,
    }
    if not all(math.isfinite(v) for v in scores.values()):
        return False, f"Non-finite score computed: {scores}", None
    return True, "OK", scores


def run_candidate_call(
    cand_model: torch.nn.Module,
    param_snap: Dict[str, torch.Tensor],
    buf_snap: Dict[str, torch.Tensor],
    inputs: Dict[str, np.ndarray],
) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    call_args = {k: v.copy() for k, v in inputs.items()}
    in_hashes = {k: (v.dtype, v.shape, sha256_bytes(np.ascontiguousarray(v).tobytes())) for k, v in call_args.items()}
    try:
        out = cand_model.intervene(**call_args)
    except Exception as exc:
        tb = traceback.format_exc(limit=4)
        return False, f"intervene raised {type(exc).__name__}: {exc}\n{tb}", None, None

    # Verify inputs unchanged
    for k, (dt, shp, h0) in in_hashes.items():
        v = call_args[k]
        if v.dtype != dt or v.shape != shp or sha256_bytes(np.ascontiguousarray(v).tobytes()) != h0:
            return False, f"Input array {k!r} was mutated by intervene", None, None

    ok_state, msg_state = verify_model_state(cand_model, param_snap, buf_snap)
    if not ok_state:
        return False, msg_state, None, None

    n_cells = int(inputs["counts"].shape[0])
    return validate_output(out, n_cells)


def main() -> None:
    torch.set_num_threads(2)
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def finalize(reward: float, extra: Dict[str, Any] | None = None) -> None:
        # Aggregate per-family counts
        fam_map: Dict[str, Dict[str, Any]] = {}
        for c in cases:
            f = c["family"]
            if f not in fam_map:
                fam_map[f] = {"total": 0, "passed": 0, "failed": 0, "pass": True}
            fam_map[f]["total"] += 1
            if c["pass"]:
                fam_map[f]["passed"] += 1
            else:
                fam_map[f]["failed"] += 1
                fam_map[f]["pass"] = False
        for f, info in families.items():
            if f in fam_map:
                fam_map[f].update(info)
            else:
                fam_map[f] = info

        total = len(cases)
        passed = sum(1 for c in cases if c["pass"])
        failed = total - passed
        elapsed = time.monotonic() - t0
        peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        payload: Dict[str, Any] = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": fam_map,
            "cases": cases,
            "resource_usage": {
                "elapsed_sec": round(elapsed, 3),
                "wall_limit_sec": WALL_LIMIT_SEC,
                "peak_rss_mib": round(peak_rss_mib, 2),
                "rss_budget_mib": RSS_LIMIT_MIB,
            },
            "reward": reward,
        }
        if extra:
            payload.update(extra)
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(out_dir / "reward.txt", "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")

    # Family 1: Static integrity and prefix lock
    static_ok, static_cases = check_static_integrity(workspace)
    cases.extend(static_cases)
    if not static_ok:
        finalize(0.0, {"abort_reason": "Static integrity or prefix lock check failed"})
        return

    # Import candidate package cleanly
    sys.path.insert(0, str(workspace))
    try:
        import panel
        from panel import encode_panel, frozen, readout
        cand_model = frozen()
        eval_model = frozen()
    except Exception as exc:
        cases.append({
            "id": "import_panel",
            "family": "F1_integrity_and_prefix_lock",
            "pass": False,
            "detail": f"Failed importing panel: {exc}",
        })
        finalize(0.0, {"abort_reason": "Failed importing panel"})
        return

    with np.load(workspace / "panel" / "panel.npz", allow_pickle=False) as pdata:
        reference = pdata["reference"].astype(np.float32)
        programs = pdata["programs"].astype(np.float32)

    # Precompute normalized reference representations A (6 x 24) on pristine eval_model
    with torch.no_grad():
        z_ref = encode_panel(eval_model, reference)
        r_ref, _ = readout(eval_model, z_ref)
    A_raw = r_ref.detach().cpu().numpy().astype(np.float64)
    A_norm = A_raw / np.maximum(np.linalg.norm(A_raw, axis=1, keepdims=True), 1e-12)

    param_snap, buf_snap = snapshot_model(cand_model)
    master_ss = np.random.SeedSequence(SEED_MASTER)
    child_seeds = master_ss.spawn(1 + len(REGIMES) * 12)

    # Family 2: Boundary call (Call 0, B=4, N=8)
    boundary_rng = np.random.default_rng(child_seeds[0])
    boundary_cohort = generate_boundary_cohort(boundary_rng, reference, programs)
    ok_b, msg_b, P_b, H_b = run_candidate_call(cand_model, param_snap, buf_snap, boundary_cohort["inputs"])
    if ok_b:
        ok_b, msg_b, _ = score_prediction(
            eval_model, encode_panel, readout, A_norm, P_b, H_b,
            boundary_cohort["truth"], boundary_cohort["inputs"]["block"], compute_metrics=False
        )
    cases.append({
        "id": "call_00_boundary_tiny",
        "family": "F2_boundary_and_runtime_isolation",
        "pass": ok_b,
        "detail": msg_b,
    })
    if not ok_b:
        finalize(0.0, {"abort_reason": f"Boundary call failed: {msg_b}"})
        return

    # Families 3-6: 4 Regimes x 12 Cohorts = 48 scored calls
    regime_family_names = {
        "Drift": "F3_regime_drift",
        "Ambient": "F4_regime_ambient",
        "Prevalence": "F5_regime_prevalence",
        "Dropout": "F6_regime_dropout",
    }
    regime_scores: Dict[str, Dict[str, float]] = {}
    cohort_records: List[Dict[str, Any]] = []
    first_scored_inputs: Dict[str, np.ndarray] | None = None
    first_scored_P: np.ndarray | None = None
    first_scored_H: np.ndarray | None = None
    all_calls_valid = True

    seed_ptr = 1
    call_idx = 0
    for regime in REGIMES:
        fam = regime_family_names[regime]
        per_cohort_metrics: List[Dict[str, float]] = []
        for c_idx in range(12):
            call_idx += 1
            c_rng = np.random.default_rng(child_seeds[seed_ptr])
            seed_ptr += 1
            cohort = generate_scored_cohort(c_rng, regime, c_idx, reference, programs)
            if first_scored_inputs is None:
                first_scored_inputs = {k: v.copy() for k, v in cohort["inputs"].items()}

            t_call = time.monotonic()
            ok_c, msg_c, P_c, H_c = run_candidate_call(cand_model, param_snap, buf_snap, cohort["inputs"])
            dt_call = time.monotonic() - t_call

            sc: Dict[str, float] | None = None
            if ok_c:
                ok_c, msg_c, sc = score_prediction(
                    eval_model, encode_panel, readout, A_norm, P_c, H_c,
                    cohort["truth"], cohort["inputs"]["block"], compute_metrics=True
                )

            if call_idx == 1 and ok_c:
                first_scored_P = P_c.copy()
                first_scored_H = H_c.copy()

            cases.append({
                "id": f"call_{call_idx:02d}_{regime.lower()}_{c_idx}_valid",
                "family": fam,
                "pass": ok_c,
                "detail": msg_c,
                "elapsed_sec": round(dt_call, 3),
                "scores": sc,
            })

            if not ok_c or sc is None:
                all_calls_valid = False
                finalize(0.0, {"abort_reason": f"Call {call_idx} ({regime} #{c_idx}) failed: {msg_c}"})
                return

            per_cohort_metrics.append(sc)
            cohort_records.append({"call": call_idx, "regime": regime, "cohort": c_idx, "scores": sc})

        # Regime mean over 12 cohorts
        reg_mean = {m: float(np.mean([r[m] for r in per_cohort_metrics])) for m in METRICS}
        regime_scores[regime] = reg_mean
        families[fam] = {"regime_scores": reg_mean, "ceilings": CEILINGS[regime]}
        for m in METRICS:
            val = reg_mean[m]
            ceil = CEILINGS[regime][m]
            ok_m = val <= ceil
            cases.append({
                "id": f"sla_{regime.lower()}_{m.lower()}",
                "family": fam,
                "pass": ok_m,
                "detail": f"{val:.6f} <= {ceil:.6f}" if ok_m else f"{val:.6f} > {ceil:.6f}",
                "value": val,
                "ceiling": ceil,
            })

    # Family 7: Pooled SLA + Repeat Determinism (Call 49 = repeat of Call 1) + Resource Budgets
    pooled_scores = {m: float(np.mean([regime_scores[r][m] for r in REGIMES])) for m in METRICS}
    families["F7_pooled_sla_and_determinism_budget"] = {
        "pooled_scores": pooled_scores,
        "ceilings": CEILINGS["Pooled"],
    }
    for m in METRICS:
        val = pooled_scores[m]
        ceil = CEILINGS["Pooled"][m]
        ok_m = val <= ceil
        cases.append({
            "id": f"sla_pooled_{m.lower()}",
            "family": "F7_pooled_sla_and_determinism_budget",
            "pass": ok_m,
            "detail": f"{val:.6f} <= {ceil:.6f}" if ok_m else f"{val:.6f} > {ceil:.6f}",
            "value": val,
            "ceiling": ceil,
        })

    # Call 49: Repeat first scored call and verify determinism <= 1e-5
    assert first_scored_inputs is not None and first_scored_P is not None and first_scored_H is not None
    ok_rep, msg_rep, P_rep, H_rep = run_candidate_call(cand_model, param_snap, buf_snap, first_scored_inputs)
    if ok_rep:
        ok_rep, msg_rep, _ = score_prediction(
            eval_model, encode_panel, readout, A_norm, P_rep, H_rep,
            {"Y": np.zeros_like(P_rep)}, first_scored_inputs["block"], compute_metrics=False
        )
    det_ok = False
    det_detail = msg_rep
    if ok_rep and P_rep is not None and H_rep is not None:
        dp = float(np.max(np.abs(P_rep.astype(np.float64) - first_scored_P.astype(np.float64))))
        dh = float(np.max(np.abs(H_rep.astype(np.float64) - first_scored_H.astype(np.float64))))
        det_ok = (dp <= 1e-5) and (dh <= 1e-5)
        det_detail = f"max|dP|={dp:.3e}, max|dH|={dh:.3e} (limit 1e-5)"
    cases.append({
        "id": "call_49_repeat_determinism",
        "family": "F7_pooled_sla_and_determinism_budget",
        "pass": det_ok,
        "detail": det_detail,
    })

    # Wall time and RSS budget checks
    elapsed = time.monotonic() - t0
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ok_wall = elapsed <= WALL_LIMIT_SEC
    ok_rss = peak_rss_mib <= RSS_LIMIT_MIB
    cases.append({
        "id": "budget_wall_time",
        "family": "F7_pooled_sla_and_determinism_budget",
        "pass": ok_wall,
        "detail": f"{elapsed:.2f}s <= {WALL_LIMIT_SEC:.1f}s",
    })
    cases.append({
        "id": "budget_peak_rss",
        "family": "F7_pooled_sla_and_determinism_budget",
        "pass": ok_rss,
        "detail": f"{peak_rss_mib:.2f} MiB <= {RSS_LIMIT_MIB:.1f} MiB",
    })

    all_passed = all_calls_valid and all(c["pass"] for c in cases)
    reward = 1.0 if all_passed else 0.0
    finalize(
        reward,
        {
            "regime_scores": regime_scores,
            "pooled_scores": pooled_scores,
            "ceilings": CEILINGS,
            "cohort_scores": cohort_records,
        },
    )


if __name__ == "__main__":
    main()
