#!/usr/bin/env python3
"""Causal bench verifier for transcranial focused ultrasound online calibration."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import torch

WORKSPACE = pathlib.Path("/workspace")
RESULTS_PATH = pathlib.Path("/logs/verifier/results.json")
REWARD_PATH = pathlib.Path("/logs/verifier/reward.txt")

# Exact SHA256 hashes of immutable supplied files from PUBLIC-HANDOFF.md
IMMUTABLE_SHA256 = {
    "CONTRACT.md": "771316ddd7de1f1725e610447ec4bad5fa404c709817d08327a6a5f230740e8a",
    "Dockerfile": "a36d873f9c24ee11e3e3d9b74b995b058968058e4b7e9126931f96693b0178dd",
    "bank.f32": "8bcd8bd619f3872d1b4561ef0bc4053caae561eb2cef2faa69a612122b8ae52e",
    "bank.py": "0a8ffdb482ccad9e9dec84a77ec0a6905192e70c41ff38874030bbce6ebf9d9d",
    "run.py": "905acf200217577601273d9e7f0d6b6b1a112291dc19a67a5492931ed35a2969",
    "smoke.py": "7af2ba50430f0c02550d780dd0e6d149a6ed7349bf72a473c3ffb27c9d07f7c6",
    "models/LICENSE": "10442b6ab25fe452a2aabbc006506bcb95b16efa49659576d2da07bb7acd68e3",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/conditioning.py": "29af73738ca9778ebb364ce804b623d972f205a454881cf3d710353503bab49f",
    "models/latent_processor.py": "94ca53ddbe31d0dbd4a70c9acae3f2ec6960ff7c4c40cd692554974e2bfd6914",
}

EXTENSION_PREFIX = {
    "models/encoder.py": (17793, "4e0062c4f60fdbdf399afdd3513e8e3e07a4de90f87681f35192e3c9816c05e0"),
    "models/model.py": (6262, "e5f1d371133c89a3123caea5b2772e57358804b7c1534cb42b767d0d8fe0ff71"),
    "models/decoder.py": (9630, "7e49ea21c099febe794f07219e642e908f0304279fdb56fce543f277bd369633"),
}
EXTENSION_MARKER = b"    # Extension point\n"
MAX_EDIT_BYTES = 4_000_000
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
DEADLINE_SEC = 540.0

HZ = np.array([250000.0, 400000.0, 500000.0], dtype=np.float64)
F_MHZ = HZ / 1e6
V_AX = np.arange(12, dtype=np.float64) - 5.5
VX, VY, VZ = np.meshgrid(V_AX, V_AX, V_AX, indexing="ij")
DISP = np.stack([VX, VY, VZ], axis=-1).reshape(1728, 3)
PATCH_O = np.arange(4, dtype=np.float64) * 3.0 - 4.5
GX, GY, GZ = np.meshgrid(PATCH_O, PATCH_O, PATCH_O, indexing="ij")
PATCH_OFF = np.stack([GX, GY, GZ], axis=-1).reshape(64, 3)
CENTRAL_VOX = np.flatnonzero(
    (np.abs(DISP[:, 0]) <= 3.6) & (np.abs(DISP[:, 1]) <= 3.6) & (np.abs(DISP[:, 2]) <= 3.6)
)

REGIMES = ["Oblique", "Shadow", "Memory", "Dropout"]
SESSIONS_PER_REGIME = 64
METRICS = ["commission", "tracking", "peak", "field", "half_max", "thermal"]

CEILINGS = {
    "Oblique": (0.007945, 0.022085, 0.011731, 0.012803, 0.014318, 0.006652),
    "Shadow": (0.008764, 0.022185, 0.010833, 0.012581, 0.01393, 0.006344),
    "Memory": (0.007453, 0.019115, 0.009797, 0.011181, 0.012169, 0.005864),
    "Dropout": (0.008004, 0.018639, 0.010353, 0.010603, 0.010548, 0.006043),
    "Pooled": (0.007913, 0.020179, 0.010508, 0.011604, 0.012545, 0.006119),
}

# Regime physics and noise configurations calibrated strictly to CONTRACT.md
REGIME_CONFIG = {
    "Oblique": {
        "ps": np.array([0.0086, 0.0081, 0.0077], dtype=np.float64),
        "fs": np.array([0.0029, 0.0027, 0.0026], dtype=np.float64),
        "ms": np.array([0.0034, 0.0031, 0.0029], dtype=np.float64),
        "rho": (0.70, 0.80),
        "beta": (0.70, 0.82),
        "sd": (0.038, 0.050),
        "h_scales": (0.155, 0.140, 0.120, 0.110),
        "shock_norm": (1.25, 1.85),
        "lag": (0.35, 0.50),
        "N": 20,
        "drop_p": 0.0,
    },
    "Shadow": {
        "ps": np.array([0.0084, 0.0079, 0.0075], dtype=np.float64),
        "fs": np.array([0.0028, 0.0026, 0.0025], dtype=np.float64),
        "ms": np.array([0.0029, 0.0027, 0.0025], dtype=np.float64),
        "rho": (0.68, 0.78),
        "beta": (0.70, 0.82),
        "sd": (0.034, 0.044),
        "h_scales": (0.135, 0.120, 0.110, 0.100),
        "shock_norm": (1.20, 1.80),
        "lag": (0.32, 0.46),
        "N": 20,
        "drop_p": 0.0,
    },
    "Memory": {
        "ps": np.array([0.0088, 0.0083, 0.0079], dtype=np.float64),
        "fs": np.array([0.0030, 0.0028, 0.0027], dtype=np.float64),
        "ms": np.array([0.0024, 0.0022, 0.0020], dtype=np.float64),
        "rho": (0.78, 0.88),
        "beta": (0.82, 0.90),
        "sd": (0.034, 0.044),
        "h_scales": (0.105, 0.200, 0.085, 0.155),
        "shock_norm": (1.25, 1.85),
        "lag": (0.52, 0.66),
        "N": 20,
        "drop_p": 0.0,
    },
    "Dropout": {
        "ps": np.array([0.0086, 0.0081, 0.0077], dtype=np.float64),
        "fs": np.array([0.0029, 0.0027, 0.0026], dtype=np.float64),
        "ms": np.array([0.0028, 0.0026, 0.0024], dtype=np.float64),
        "rho": (0.68, 0.78),
        "beta": (0.70, 0.82),
        "sd": (0.036, 0.046),
        "h_scales": (0.140, 0.130, 0.115, 0.105),
        "shock_norm": (1.20, 1.80),
        "lag": (0.32, 0.46),
        "N": 18,
        "drop_p": 0.15,
    },
}

MASTER_SEED = 86233174


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_workspace_integrity() -> list[dict[str, Any]]:
    cases = []

    # 1. Immutable supplied files
    for rel, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            cases.append({
                "id": f"integrity.immutable.{rel}",
                "family": "workspace_integrity",
                "passed": False,
                "detail": f"missing or symlink: {rel}",
            })
            continue
        actual = sha256_bytes(p.read_bytes())
        ok = actual == expected
        cases.append({
            "id": f"integrity.immutable.{rel}",
            "family": "workspace_integrity",
            "passed": ok,
            "detail": "ok" if ok else f"sha256 mismatch: got {actual}, expected {expected}",
        })

    # 2. Editable files prefix preservation + size limit
    for rel, (plen, psha) in EXTENSION_PREFIX.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            cases.append({
                "id": f"integrity.editable.{rel}",
                "family": "workspace_integrity",
                "passed": False,
                "detail": f"missing or symlink: {rel}",
            })
            continue
        raw = p.read_bytes()
        size_ok = len(raw) <= MAX_EDIT_BYTES
        prefix_ok = len(raw) >= plen and raw[:plen].endswith(EXTENSION_MARKER) and sha256_bytes(raw[:plen]) == psha
        ok = size_ok and prefix_ok
        detail = "ok"
        if not size_ok:
            detail = f"file size {len(raw)} exceeds {MAX_EDIT_BYTES}"
        elif not prefix_ok:
            detail = "exact prefix through '    # Extension point\\n' was altered"
        cases.append({
            "id": f"integrity.editable.{rel}",
            "family": "workspace_integrity",
            "passed": ok,
            "detail": detail,
        })

    # 3. Permissions & no external symlinks
    ws_real = os.path.realpath(str(WORKSPACE))
    bad_perms = []
    bad_symlinks = []
    for root, dirs, files in os.walk(str(WORKSPACE), followlinks=False):
        for name in dirs + files:
            full = os.path.join(root, name)
            try:
                st = os.lstat(full)
            except OSError as exc:
                bad_perms.append(f"{full}: {exc}")
                continue
            if stat.S_ISLNK(st.st_mode):
                target = os.path.realpath(full)
                if not (target == ws_real or target.startswith(ws_real + os.sep)):
                    bad_symlinks.append(f"{full} -> {target}")
            elif stat.S_ISDIR(st.st_mode):
                if (st.st_mode & 0o005) != 0o005:
                    bad_perms.append(f"dir not o+rx: {full} ({oct(st.st_mode)})")
            elif stat.S_ISREG(st.st_mode):
                if (st.st_mode & 0o004) != 0o004:
                    bad_perms.append(f"file not o+r: {full} ({oct(st.st_mode)})")

    cases.append({
        "id": "integrity.no_external_symlinks",
        "family": "workspace_integrity",
        "passed": len(bad_symlinks) == 0,
        "detail": "ok" if not bad_symlinks else "; ".join(bad_symlinks[:5]),
    })
    cases.append({
        "id": "integrity.world_readable",
        "family": "workspace_integrity",
        "passed": len(bad_perms) == 0,
        "detail": "ok" if not bad_perms else "; ".join(bad_perms[:5]),
    })
    return cases


def load_isolated_reference_net(tmpdir: pathlib.Path) -> torch.nn.Module:
    """Load clean frozen FieldModel using ONLY verified immutable bytes (never executing candidate code)."""
    ref_ws = tmpdir / "ref_ws"
    (ref_ws / "models").mkdir(parents=True, exist_ok=True)
    for rel in ["bank.py", "bank.f32", "models/__init__.py", "models/conditioning.py", "models/latent_processor.py"]:
        shutil.copy2(WORKSPACE / rel, ref_ws / rel)
    for rel, (plen, _) in EXTENSION_PREFIX.items():
        data = (WORKSPACE / rel).read_bytes()[:plen]
        (ref_ws / rel).write_bytes(data)

    import importlib.util
    sys.path.insert(0, str(ref_ws))
    try:
        # Clear any cached models/bank modules
        for k in list(sys.modules.keys()):
            if k == "bank" or k == "models" or k.startswith("models."):
                del sys.modules[k]
        import bank as ref_bank  # type: ignore
        torch.set_num_threads(1)
        net = ref_bank.load()
        return net
    finally:
        if sys.path and sys.path[0] == str(ref_ws):
            sys.path.pop(0)


def ref_frames(case: dict[str, np.ndarray]) -> tuple[torch.Tensor, ...]:
    ff_t = torch.from_numpy(np.ascontiguousarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12))
    fc_np = np.broadcast_to((PATCH_OFF / 48.0).astype(np.float32), (48, 64, 3)).copy()
    fc_t = torch.from_numpy(fc_np)
    ct_np = np.broadcast_to(case["ct"][None, :, :, :, :], (3, 16, 12, 12, 12)).reshape(48, 1, 12, 12, 12).astype(np.float32, copy=True)
    ct_t = torch.from_numpy(ct_np)
    sc_base = ((case["skull_center"][:, None, :] + PATCH_OFF[None, :, :]) / 48.0 - 1.0).astype(np.float32)
    sc_t = torch.from_numpy(np.tile(sc_base, (3, 1, 1)))
    hz_t = torch.from_numpy(np.repeat(case["hz"], 16).astype(np.float32))
    pos_t = torch.from_numpy(np.tile(case["pos"], (3, 1)).astype(np.float32))
    ax_t = torch.from_numpy(np.tile(case["axis"], (3, 1)).astype(np.float32))
    return (ff_t, fc_t, ct_t, sc_t, hz_t, pos_t, ax_t)


def ref_carriers(case: dict[str, np.ndarray], raw: torch.Tensor) -> np.ndarray:
    mag = np.clip(raw.detach().cpu().numpy().astype(np.float64), 0.0, 1.0)
    mag = mag.reshape(3, 16, 1728).transpose(0, 2, 1)
    f_mhz = case["hz"].astype(np.float64) / 1e6
    proj = np.einsum("sd,vd->vs", case["axis"].astype(np.float64), DISP)
    phi = (2.0 * np.pi / 1.5) * f_mhz[:, None, None] * proj[None, :, :]
    return (mag * np.exp(1j * phi)).astype(np.complex128)


def ref_compound(K: np.ndarray, drive: np.ndarray, D: np.ndarray, A: np.ndarray) -> np.ndarray:
    Q = drive.shape[1]
    out = np.empty((3, Q, 1728), dtype=np.float64)
    for b, f in enumerate(F_MHZ):
        g = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
        out[b] = np.abs(np.einsum("qs,vs,s->qv", drive[b], K[b], g))
    return out.reshape(3, Q, 12, 12, 12)


def make_H(rng: np.random.Generator, sd_fast: float, sd_slow: float, sa_fast: float, sa_slow: float, split: bool) -> np.ndarray:
    def block(scale: float, zero_mean: bool, common_weight: float = 0.0) -> np.ndarray:
        M = rng.standard_normal((16, 8))
        if split:
            M[:8, :4] *= 1.5
            M[8:, :4] *= 0.4
            M[:8, 4:] *= 0.4
            M[8:, 4:] *= 1.5
        if zero_mean:
            M -= M.mean(axis=0, keepdims=True)
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        Q = U @ Vt
        if zero_mean:
            Q -= Q.mean(axis=0, keepdims=True)
        if common_weight > 0.0:
            ones = np.ones(16, dtype=np.float64) / 4.0
            Q[:, 0] = math.sqrt(1.0 - common_weight**2) * Q[:, 0] + common_weight * ones
            w1 = 0.7 * common_weight
            Q[:, 1] = math.sqrt(1.0 - w1**2) * Q[:, 1] + w1 * ones
        norms = np.linalg.norm(Q, axis=0, keepdims=True) + 1e-12
        return Q / norms * (scale * 4.0)

    H = np.block([
        [block(sd_fast, True, 0.0), block(sd_slow, True, 0.0)],
        [block(sa_fast, False, 0.65), block(sa_slow, False, 0.65)],
    ])
    H[:16] -= H[:16].mean(axis=0, keepdims=True)
    return H.astype(np.float64)


def p_eval_batch(K_b: np.ndarray, vs: np.ndarray, W: np.ndarray, f: float, d: np.ndarray, a: np.ndarray) -> np.ndarray:
    g = np.exp((f / 0.4) * a + 2j * np.pi * f * d)
    return np.abs(np.einsum("ms,ms,s->m", W, K_b[vs], g))


def generate_session(ref_net: torch.nn.Module, regime: str, session_idx: int):
    reg_idx = REGIMES.index(regime)
    seed_seq = np.random.SeedSequence([MASTER_SEED, reg_idx, session_idx])
    rng = np.random.default_rng(seed_seq)
    cfg = REGIME_CONFIG[regime]

    # Geometry
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False) + rng.uniform(-0.08, 0.08, 16)
    if regime == "Oblique":
        elev = rng.uniform(0.18, 0.48, 16)
        tilt = rng.uniform(-0.18, 0.18, 3)
    elif regime == "Dropout":
        angles[:8] = np.linspace(-0.9, 0.9, 8) + rng.uniform(-0.05, 0.05, 8)
        angles[8:] = np.pi + np.linspace(-0.9, 0.9, 8) + rng.uniform(-0.05, 0.05, 8)
        elev = rng.uniform(0.32, 0.72, 16)
        tilt = np.zeros(3)
    else:
        elev = rng.uniform(0.32, 0.78, 16)
        tilt = np.zeros(3)
    axis = np.stack([-np.cos(angles) * np.cos(elev), -np.sin(angles) * np.cos(elev), -np.sin(elev)], axis=-1) + tilt[None, :]
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    pos = np.clip(48.0 - rng.uniform(39.0, 44.0, (16, 1)) * axis, 3.0, 93.0)
    skull_center = np.clip(48.0 - rng.uniform(22.0, 28.0, (16, 1)) * axis, 7.0, 89.0)

    # Free-field pressure and skull CT
    ff = np.zeros((3, 16, 12, 12, 12), dtype=np.float32)
    for b, f in enumerate(F_MHZ):
        for s in range(16):
            shift = rng.uniform(-1.0, 1.0, 3)
            d2 = np.sum((DISP - shift) ** 2, axis=-1).reshape(12, 12, 12)
            ff[b, s] = (0.32 + 0.58 * np.exp(-d2 / (32.0 / f))).astype(np.float32)
    ct = np.zeros((16, 12, 12, 12), dtype=np.float32)
    shadow_idx = rng.choice(16, size=4, replace=False) if regime == "Shadow" else np.array([], dtype=int)
    for s in range(16):
        proj = (DISP @ axis[s]).reshape(12, 12, 12)
        thick = rng.uniform(2.0, 3.8)
        if s in shadow_idx:
            base_rho = rng.uniform(0.80, 0.96)
        elif regime == "Oblique":
            base_rho = rng.uniform(0.42, 0.68)
        else:
            base_rho = rng.uniform(0.28, 0.56)
        ct[s] = np.clip(base_rho * np.exp(-0.5 * (proj / thick) ** 2) + rng.normal(0.0, 0.05, (12, 12, 12)), 0.0, 1.0).astype(np.float32)

    base_case = {"hz": HZ.copy(), "ff": ff, "ct": ct, "axis": axis, "pos": pos, "skull_center": skull_center}
    f_args = ref_frames(base_case)
    with torch.no_grad():
        raw = ref_net(*f_args)
    K = ref_carriers(base_case, raw)

    # Initial hidden state X0
    if regime == "Dropout":
        d0 = np.concatenate([rng.uniform(-3.0, -1.6, 8), rng.uniform(1.6, 3.0, 8)])
        d0 -= d0.mean()
        span = float(d0.max() - d0.min())
        if span > 6.5:
            d0 *= 6.5 / span
        a0 = rng.uniform(-0.48, 0.28, 16)
    elif regime == "Shadow":
        d0 = rng.uniform(-2.6, 2.6, 16)
        d0 -= d0.mean()
        a0 = rng.uniform(-0.38, 0.26, 16)
        a0[shadow_idx] = rng.uniform(-0.56, -0.35, len(shadow_idx))
    else:
        d0 = rng.uniform(-2.8, 2.8, 16)
        d0 -= d0.mean()
        span = float(d0.max() - d0.min())
        if span > 6.5:
            d0 *= 6.5 / span
        a0 = rng.uniform(-0.48, 0.28, 16)
    X0 = np.concatenate([d0, a0]).astype(np.float64)

    # Coupling & dynamics
    rho = float(rng.uniform(*cfg["rho"]))
    beta = float(rng.uniform(*cfg["beta"]))
    sd = 1.25 * float(rng.uniform(*cfg["sd"]))
    lag = float(rng.uniform(*cfg["lag"]))
    N = int(cfg["N"])
    drop_p = float(cfg["drop_p"])
    ps = cfg["ps"].copy()
    fs = cfg["fs"].copy()
    ms = .80 * cfg["ms"]

    H = make_H(rng, *cfg["h_scales"], split=(regime == "Dropout"))
    shocks = rng.standard_normal((8, 8))
    shocks = shocks / (np.linalg.norm(shocks, axis=1, keepdims=True) + 1e-12) * rng.uniform(*cfg["shock_norm"], size=(8, 1))

    def rand_weights(shape: tuple[int, ...]) -> np.ndarray:
        W = np.exp(2j * np.pi * rng.random(shape)) / 16.0
        if drop_p > 0.0:
            mask = rng.random(shape) >= drop_p
            bad = mask.sum(axis=-1) < 10
            if np.any(bad):
                mask[bad] = True
            W = W * mask
        return W.astype(np.complex128)

    # Commissioning pilots (P = 304)
    P, B = 304, 64
    pilot = rand_weights((3, P, 16))
    pv = rng.choice(CENTRAL_VOX, size=(3, P)).astype(np.int64)
    coarse = np.zeros((3, P), dtype=np.float64)
    for b, f in enumerate(F_MHZ):
        p0 = p_eval_batch(K[b], pv[b], pilot[b], f, d0, a0)
        y = p0 + rng.normal(0.0, ps[b], P)
        imp = rng.random(P) < 0.09
        n_imp = int(imp.sum())
        if n_imp > 0:
            y[imp] += rng.choice([-1.0, 1.0], size=n_imp) * rng.uniform(0.04, 0.14, size=n_imp)
        coarse[b] = y

    # Commissioning bursts (B = 64, 7 slots)
    burst = rand_weights((3, B, 7, 16))
    bv = rng.choice(CENTRAL_VOX, size=(3, B)).astype(np.int64)
    fine = np.zeros((3, B, 7), dtype=np.float64)
    j7 = np.arange(7, dtype=np.float64)
    for b, f in enumerate(F_MHZ):
        for bi in range(B):
            p7 = p_eval_batch(K[b], np.full(7, bv[b, bi], dtype=np.int64), burst[b, bi], f, d0, a0)
            h = int(rng.integers(0, 7))
            u = float(rng.uniform(-0.03, 0.03))
            r = float(rng.uniform(-0.01, 0.01))
            y = p7[(np.arange(7) + h) % 7] + u + (j7 - 3.0) * r + rng.normal(0.0, fs[b], 7)
            i0 = int(rng.integers(0, 7))
            for idx in (i0, (i0 + 1) % 7):
                y[idx] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.045, 0.14))
            fine[b, bi] = y

    # Epoch 0 packet
    ep0 = {
        "epoch": np.array(0, dtype=np.int64),
        "hz": HZ.copy(),
        "ff": ff,
        "ct": ct,
        "axis": axis,
        "pos": pos,
        "skull_center": skull_center,
        "pilot": pilot,
        "pv": pv,
        "coarse": coarse,
        "ps": ps,
        "burst": burst,
        "bv": bv,
        "fine": fine,
        "fs": fs,
        **thermal_parameters(rng,axis,regime),
        "response": H,
        "shocks": shocks,
    }

    stream = sequence(rng, ep0, K, regime, rand_weights, rho, beta, sd, lag, N, ms, X0)
    return f_args, K, stream


def thermal_parameters(rng, axis, regime):
    # Eight local averages on a thermometry ring, and measured servo gains.
    centers = -axis[::2] * rng.uniform(2.3, 3.6, (8, 1))
    windows = np.exp(-np.sum((DISP[None] - centers[:, None])**2, axis=2) / 3.1)
    windows /= windows.sum(axis=1, keepdims=True)
    gain = rng.normal(size=(32, 8))
    gain[:16] -= gain[:16].mean(0)
    gain[:16] *= 0.061
    gain[16:] *= 0.040
    capacity = rng.uniform(0.80, 1.20, (12,)*3)
    conductance = rng.uniform(0.025, 0.090, (3,12,12,12))
    for d in range(3):
        np.moveaxis(conductance[d], d, 0)[-1] = 0.
    absorption = rng.uniform(0.6, 1.4, (12,)*3)
    retain = rng.uniform(0.94, 0.98) if regime == "Memory" else rng.uniform(0.75, 0.92)
    return dict(capacity=capacity, conductance=conductance, absorption=absorption,
                retain=np.array(retain), windows=windows, gain=gain)


def heat_update(ep0, packet, field, temp):
    # Reference in energy coordinates. Interior faces exchange equal and opposite flux.
    C = ep0["capacity"]
    energy = C * temp + ep0["absorption"] * np.einsum("bq,bqijk->ijk", packet["dwell"], field**2)
    total = energy.sum()
    for _ in range(3):
        theta = energy / C
        for axis, faces in enumerate(ep0["conductance"]):
            move = faces * (np.roll(theta, -1, axis=axis) - theta)
            energy += move - np.roll(move, 1, axis=axis)
    assert np.isclose(energy.sum(), total, rtol=1e-12, atol=1e-12)
    return ep0["retain"] * energy / C


def sequence(rng, ep0, K, regime, rand_weights, rho, beta, sd, lag, N, ms, X0):
    H, shocks = ep0["response"], ep0["shocks"]
    z, c = np.zeros(8), np.zeros(8)
    temp = np.zeros((12,)*3)
    grid = np.linspace(0., 1., N)
    d0 = X0[:16]
    # A fixed plan has uncertain steering. No access to future pad motion.
    plan = d0 + rng.normal(0, 0.33, 16)
    for e in range(9):
        tilt = ep0["gain"] @ np.tanh(ep0["windows"] @ temp.ravel() / .55)
        packet = ep0 if not e else {"epoch": np.array(e, dtype=np.int64)}
        if e:
            old_z, old_c = z, c
            while True:
                jump = 0. if rng.random() < .55 else shocks[rng.integers(8)]
                z = rho * old_z + jump + rng.normal(0., sd, 8)
                c = beta * old_c + (1. - beta) * z
                X = X0 + tilt + H @ np.r_[z, c]
                if np.max(np.abs(X[:16])) <= 7 and X[16:].min() >= -1.5 and X[16:].max() <= .95:
                    break
            # New optical head orientation, with absolute piston lost at each scan.
            rot = np.linalg.qr(rng.standard_normal((8, 8)))[0]
            bridge = np.column_stack((rot, .32 * np.linalg.qr(rng.standard_normal((8, 8)))[0]))
            pitch = rng.uniform(.155, .190)
            osd = rng.uniform(.006, .008)
            optical = bridge @ np.r_[z,c] + rng.uniform(0., pitch) + rng.normal(0., osd, 8)
            fringe = 2*np.pi*((optical / pitch + .5) % 1. - .5)
            mv = rng.choice(CENTRAL_VOX, size=3)
            mon = rand_weights((3,N,16))
            # Interleave phase-steered and incoherent patterns.
            for b,f in enumerate(F_MHZ):
                steer = ep0["axis"] @ DISP[mv[b]] / 1.5 + plan
                mon[b, ::4] = np.abs(mon[b, ::4]) * np.exp(-2j*np.pi*f*steer + 1j*rng.normal(0,.38,mon[b,::4].shape))
            if regime == "Shadow":
                frac = np.clip((grid-.18)/.82, 0, 1)**rng.uniform(1.05,1.35)
            else:
                frac = grid**rng.uniform(.68,1.12)
            frac *= rng.uniform(.76,.90)
            zscan = old_z + frac[:,None]*(z-old_z)
            cscan = old_c + frac[:,None]**2*(c-old_c)
            transit = X0 + tilt + np.column_stack((zscan, cscan)) @ H.T
            trace = np.empty((3,N))
            for b,f in enumerate(F_MHZ):
                g = np.exp(f*(transit[:,16:]/.4 + 2j*np.pi*transit[:,:16]))
                env = np.abs(np.sum(g * mon[b] * K[b,mv[b]], axis=1))
                prev = 0.
                for l in range(N):
                    prev = lag*prev + (1-lag)*env[l]
                    env[l] = prev
                y = np.roll(env, -rng.integers(N))
                y += rng.uniform(-.024,.024) + rng.uniform(-.019,.019)*(2*grid-1)
                y += rng.normal(0.,ms[b],N)
                y[(rng.integers(N)+np.arange(2))%N] += rng.choice([-1.,1.],2)*rng.uniform(.045,.14,2)
                trace[b] = y
            packet.update(rho=np.array(rho), beta=np.array(beta), sd=np.array(sd), lag=np.array(lag),
                          monitor=mon, mv=mv, fraction=frac, trace=trace, ms=ms,
                          bridge=bridge, pitch=np.array(pitch), osd=np.array(osd), fringe=fringe)
        else:
            X = X0
        targets = rng.uniform(-3., 3., (3,4,3))
        steer = targets @ ep0["axis"].T / 1.5 + plan
        drive = np.abs(rand_weights((3,4,16))) * np.exp(-2j*np.pi*F_MHZ[:,None,None]*steer + 1j*rng.normal(0,.4,(3,4,16)))
        packet.update(drive=drive, dwell=rng.uniform(.35,1.05,(3,4)) * F_MHZ[:,None]/.4)
        truth = ref_compound(K,drive,X[:16],X[16:])
        temp = heat_update(ep0,packet,truth,temp)
        yield packet, X, truth, temp


def serialize_packet(pkt: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **pkt)
    payload = buf.getvalue()
    return struct.pack("<I", len(payload)) + payload


class ResourceWatcher:
    """Monitor worker RSS (+ children) and enforce single-process constraint."""

    def __init__(self, pid: int):
        self.pid = pid
        self.stop_event = threading.Event()
        self.peak_rss = 0
        self.max_children = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _read_status_kb(self, pid: int) -> tuple[int, int, int]:
        rss = 0
        hwm = 0
        ppid = -1
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:"):
                        hwm = int(line.split()[1]) * 1024
                    elif line.startswith("PPid:"):
                        ppid = int(line.split()[1])
        except OSError:
            pass
        return rss, hwm, ppid

    def _sample(self) -> None:
        rss, hwm, _ = self._read_status_kb(self.pid)
        child_pids = set()
        # Check /proc/<pid>/task/*/children
        task_dir = f"/proc/{self.pid}/task"
        try:
            for tid in os.listdir(task_dir):
                cpath = os.path.join(task_dir, tid, "children")
                try:
                    with open(cpath, "r", encoding="utf-8") as cf:
                        for tok in cf.read().split():
                            if tok.isdigit():
                                child_pids.add(int(tok))
                except OSError:
                    pass
        except OSError:
            pass
        total_rss = max(rss, hwm)
        for cpid in child_pids:
            crss, chwm, _ = self._read_status_kb(cpid)
            total_rss += max(crss, chwm)
        if total_rss > self.peak_rss:
            self.peak_rss = total_rss
        if len(child_pids) > self.max_children:
            self.max_children = len(child_pids)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            self._sample()
            self.stop_event.wait(0.05)
        self._sample()


def read_exact_deadline(stream, nbytes: int, deadline: float) -> bytes:
    fd = stream.fileno()
    chunks = []
    remaining = nbytes
    while remaining > 0:
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("worker processing deadline exceeded")
        rlist, _, _ = select.select([fd], [], [], min(timeout, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError(f"worker EOF with {remaining}/{nbytes} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class IsolatedWorker:
    """Isolated uid=65534, gid=65534 worker subprocess running /workspace/run.py."""

    def __init__(self, deadline: float):
        self.deadline = deadline
        env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPATH": str(WORKSPACE),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": "/tmp",
        }

        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "run.py")],
            cwd=str(WORKSPACE),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            user=65534, group=65534, extra_groups=[],
        )
        self.watcher = ResourceWatcher(self.proc.pid)
        self.watcher.start()
        self.stderr_chunks: list[bytes] = []
        self.stderr_len = 0
        self.stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self.stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        while True:
            data = self.proc.stderr.read(4096)
            if not data:
                break
            if self.stderr_len < 65536:
                self.stderr_chunks.append(data[: 65536 - self.stderr_len])
                self.stderr_len += len(data)

    def send_and_recv_ep0(self, pkt: dict[str, np.ndarray], Q: int) -> tuple[list[np.ndarray], np.ndarray, bytes, bytes, bytes]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        raw_pkt = serialize_packet(pkt)
        self.proc.stdin.write(raw_pkt)
        self.proc.stdin.flush()

        # 7 float32 args
        arg_shapes = [
            (48, 1, 12, 12, 12),
            (48, 64, 3),
            (48, 1, 12, 12, 12),
            (48, 64, 3),
            (48,),
            (48, 3),
            (48, 3),
        ]
        args_out = []
        for shp in arg_shapes:
            nbytes = int(np.prod(shp)) * 4
            buf = read_exact_deadline(self.proc.stdout, nbytes, self.deadline)
            args_out.append(np.frombuffer(buf, dtype=np.float32).reshape(shp).copy())

        k_bytes = read_exact_deadline(self.proc.stdout, 3 * 1728 * 16 * 16, self.deadline)
        K_out = np.frombuffer(k_bytes, dtype=np.complex128).reshape(3, 1728, 16).copy()

        d_bytes = read_exact_deadline(self.proc.stdout, 16 * 8, self.deadline)
        a_bytes = read_exact_deadline(self.proc.stdout, 16 * 8, self.deadline)
        v_bytes = read_exact_deadline(self.proc.stdout, 3 * Q * 1728 * 8, self.deadline)
        return args_out, K_out, d_bytes, a_bytes, v_bytes

    def send_and_recv_update(self, pkt: dict[str, np.ndarray], Q: int) -> tuple[bytes, bytes, bytes]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        raw_pkt = serialize_packet(pkt)
        self.proc.stdin.write(raw_pkt)
        self.proc.stdin.flush()

        d_bytes = read_exact_deadline(self.proc.stdout, 16 * 8, self.deadline)
        a_bytes = read_exact_deadline(self.proc.stdout, 16 * 8, self.deadline)
        v_bytes = read_exact_deadline(self.proc.stdout, 3 * Q * 1728 * 8, self.deadline)
        return d_bytes, a_bytes, v_bytes

    def close(self) -> tuple[int, int, int, str]:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except OSError:
            pass
        rem = max(1.0, self.deadline - time.monotonic())
        try:
            rc = self.proc.wait(timeout=min(rem, 15.0))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait(timeout=5.0)
        self.watcher.stop()
        self.stderr_thread.join(timeout=2.0)
        err_txt = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
        return rc, self.watcher.peak_rss, self.watcher.max_children, err_txt

    def kill(self) -> tuple[int, int, int, str]:
        try:
            self.proc.kill()
        except OSError:
            pass
        try:
            rc = self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            rc = -9
        self.watcher.stop()
        self.stderr_thread.join(timeout=2.0)
        err_txt = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
        return rc, self.watcher.peak_rss, self.watcher.max_children, err_txt


def write_outputs(cases: list[dict[str, Any]], extra: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    families: dict[str, dict[str, int]] = {}
    n_pass = 0
    n_fail = 0
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
            n_pass += 1
        else:
            families[fam]["fail"] += 1
            n_fail += 1

    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": extra,
        "cases": cases,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    reward = "1.0\n" if (len(cases) > 0 and n_fail == 0) else "0.0\n"
    REWARD_PATH.write_text(reward, encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + DEADLINE_SEC
    cases: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}

    # 1. Workspace integrity checks
    integrity_cases = check_workspace_integrity()
    cases.extend(integrity_cases)
    if any(not c["passed"] for c in integrity_cases):
        extra["aborted_reason"] = "workspace_integrity_failed"
        write_outputs(cases, extra)
        return 0

    tmpdir_path = pathlib.Path(tempfile.mkdtemp(prefix="bme168_verify_"))
    os.chmod(str(tmpdir_path), 0o700)
    try:
        ref_net = load_isolated_reference_net(tmpdir_path)

        # Build interleaved deterministic schedule of 4 * 64 = 256 sessions
        sched_rng = np.random.default_rng(MASTER_SEED + 999)
        schedule = [(reg, idx) for reg in REGIMES for idx in range(SESSIONS_PER_REGIME)]
        perm = sched_rng.permutation(len(schedule))
        schedule = [schedule[int(i)] for i in perm]

        # Pick 2 replay sessions from distinct regimes at distinct positions
        replay_pos_a = next(i for i, (r, _) in enumerate(schedule) if r == "Oblique")
        replay_pos_b = next(i for i, (r, _) in enumerate(schedule) if r != "Oblique")
        replay_pos_a, replay_pos_b = sorted((replay_pos_a, replay_pos_b))
        replay_saved: dict[int, tuple[dict[str, Any], list[tuple[bytes, bytes, bytes]]]] = {}

        # Track interface & physics worst-case stats
        max_frame_err = 0.0
        max_carrier_err = 0.0
        max_delay_mean = 0.0
        delay_in_bounds = True
        logtx_in_bounds = True
        all_finite = True
        max_compound_err = 0.0
        pressure_in_bounds = True
        positive_peaks = True
        max_peak_rel_err = 0.0
        first_violation_detail = ""

        regime_scores: dict[str, list[tuple[float, float, float, float, float, float]]] = {r: [] for r in REGIMES}
        worker_error: str | None = None
        completed_sessions = 0

        committed = hashlib.sha256()
        worker = IsolatedWorker(deadline)
        try:
            for pos_idx, (reg, s_idx) in enumerate(schedule):
                ref_args, K_ref, stream = generate_session(ref_net, reg, s_idx)
                initial, state, truth, heat = next(stream)
                sess = {"ep0": initial, "updates": []}
                Q = initial["drive"].shape[1]

                rec_bytes: list[tuple[bytes, bytes, bytes]] = []
                # Epoch 0
                args_sub, K_sub, d_b, a_b, v_b = worker.send_and_recv_ep0(sess["ep0"], Q)
                rec_bytes.append((d_b, a_b, v_b))

                for ref_t, sub_arr in zip(ref_args, args_sub):
                    all_finite &= bool(np.isfinite(sub_arr).all())
                    err = float(np.max(np.abs(sub_arr - ref_t.numpy())))
                    if err > max_frame_err:
                        max_frame_err = err
                all_finite &= bool(np.isfinite(K_sub).all())
                k_err = float(np.max(np.abs(K_sub - K_ref)))
                if k_err > max_carrier_err:
                    max_carrier_err = k_err

                estimated_heat = np.zeros((12,)*3)
                worst_peaks = []
                pkt = initial
                derrs = []
                aerrs = []
                field_ep = []
                hm_ep = []
                thermal_ep = []

                for e in range(9):
                    if e > 0:
                        pkt, state, truth, heat = next(stream)
                        sess["updates"].append(pkt)
                        d_b, a_b, v_b = worker.send_and_recv_update(pkt, Q)
                        rec_bytes.append((d_b, a_b, v_b))
                        drive_e = pkt["drive"]
                    else:
                        drive_e = sess["ep0"]["drive"]

                    for raw in (d_b, a_b, v_b):
                        committed.update(raw)
                    D_e = np.frombuffer(d_b, dtype=np.float64)
                    A_e = np.frombuffer(a_b, dtype=np.float64)
                    V_e = np.frombuffer(v_b, dtype=np.float64).reshape(3, Q, 12, 12, 12)

                    if not (np.isfinite(D_e).all() and np.isfinite(A_e).all() and np.isfinite(V_e).all()):
                        all_finite = False
                        if not first_violation_detail:
                            first_violation_detail = f"non-finite output at {reg}#{s_idx} e={e}"
                        break

                    dm = abs(float(D_e.mean()))
                    if dm > max_delay_mean:
                        max_delay_mean = dm
                    if not np.all((D_e >= -7.0) & (D_e <= 7.0)):
                        delay_in_bounds = False
                        if not first_violation_detail:
                            first_violation_detail = f"delay out of [-7,7] at {reg}#{s_idx} e={e}"
                    if not np.all((A_e >= -1.5) & (A_e <= 0.95)):
                        logtx_in_bounds = False
                        if not first_violation_detail:
                            first_violation_detail = f"log_tx out of [-1.5,0.95] at {reg}#{s_idx} e={e}"

                    V_synth = ref_compound(K_ref, drive_e, D_e, A_e)
                    c_err = float(np.max(np.abs(V_e - V_synth)))
                    if c_err > max_compound_err:
                        max_compound_err = c_err
                    if not np.all((V_e >= 0.0) & (V_e <= 2.0)):
                        pressure_in_bounds = False
                        if not first_violation_detail:
                            first_violation_detail = f"pressure out of [0,2] at {reg}#{s_idx} e={e}"

                    # Per-epoch losses
                    derr = float(np.linalg.norm(D_e - state[:16]) / 4.0)
                    aerr = float(np.linalg.norm(A_e - state[16:]) / 4.0)
                    derrs.append(derr)
                    aerrs.append(aerr)

                    p, t = V_e.reshape(-1,1728), truth.reshape(-1,1728)
                    submitted_pk, actual_pk = p.max(1), t.max(1)
                    positive_peaks &= bool(np.all(submitted_pk > 0.))
                    worst = float(np.max(abs(submitted_pk/actual_pk - 1.)))
                    worst_peaks.append(worst)
                    max_peak_rel_err = max(worst, max_peak_rel_err)
                    field_ep.append(np.mean(np.linalg.norm(p-t,axis=1)/np.linalg.norm(t,axis=1)))
                    mp, mt = p >= .5*submitted_pk[:,None], t >= .5*actual_pk[:,None]
                    hm_ep.append(np.mean(1. - 2.*(mp & mt).sum(1)/(mp.sum(1)+mt.sum(1))))
                    estimated_heat = heat_update(initial,pkt,V_e,estimated_heat)
                    # Compare both input energy density and the accumulated temperature.
                    weights = pkt['dwell'].reshape(-1)
                    absorb = initial['absorption'].ravel()
                    source = absorb * (weights @ (p*p))
                    reference = absorb * (weights @ (t*t))
                    block_err = np.linalg.norm(source-reference)/np.linalg.norm(reference)
                    map_err = np.linalg.norm(estimated_heat-heat)/np.linalg.norm(heat)
                    thermal_ep.append(.5*(block_err+map_err))

                if not all_finite:
                    worker_error = first_violation_detail
                    break

                comm = math.sqrt((2.0 * math.pi * 0.4 * derrs[0]) ** 2 + aerrs[0] ** 2)
                regime_scores[reg].append((
                    comm,
                    float(np.mean(np.hypot(2*np.pi*.4*np.array(derrs[1:]), aerrs[1:]))),
                    float(np.mean(worst_peaks)),
                    float(np.mean(field_ep)),
                    float(np.mean(hm_ep)),
                    float(np.mean(thermal_ep)),
                ))
                completed_sessions += 1

                # Stop only when the full evaluation is mathematically lost.
                # Each unevaluated session contributes at least zero tracking loss.
                if completed_sessions == 64:
                    lower = {r: sum(x[1] for x in rows)/SESSIONS_PER_REGIME
                             for r, rows in regime_scores.items()}
                    if all(lower[r] > CEILINGS[r][1] for r in REGIMES):
                        extra["tracking_lower_bound"] = lower
                        extra["prefix_counts"] = {r: len(rows) for r, rows in regime_scores.items()}
                        extra["prefix_means"] = {r: np.mean(rows,axis=0).tolist()
                                                 for r, rows in regime_scores.items()}
                        extra["early_stop"] = "tracking loss already exceeds all four full budgets"
                        break

                if pos_idx in (replay_pos_a, replay_pos_b):
                    replay_saved[pos_idx] = (sess, rec_bytes)

                # Early abort on severe fatal interface failure on first session
                if pos_idx == 0 and (max_frame_err > 2e-6 or max_carrier_err > 3e-6 or max_compound_err > 5e-6):
                    worker_error = (
                        f"fatal interface mismatch on session 0: "
                        f"frames={max_frame_err:.3e}, carriers={max_carrier_err:.3e}, compound={max_compound_err:.3e}"
                    )
                    break

            rc_primary, rss_primary, ch_primary, err_primary = worker.close()
        except Exception as exc:
            worker_error = f"{type(exc).__name__}: {exc}"
            rc_primary, rss_primary, ch_primary, err_primary = worker.kill()

        # Reverse-order replay in a fresh isolated worker
        replay_ok = False
        replay_detail = "skipped due to primary failure"
        rc_replay, rss_replay, ch_replay = 0, 0, 0
        if worker_error is None and replay_pos_a in replay_saved and replay_pos_b in replay_saved:
            rworker = IsolatedWorker(deadline)
            try:
                mismatches = []
                # Replay in reverse order: B then A
                for rpos in (replay_pos_b, replay_pos_a):
                    sess, orig_bytes = replay_saved[rpos]
                    Q = sess["ep0"]["drive"].shape[1]
                    _, _, d_b, a_b, v_b = rworker.send_and_recv_ep0(sess["ep0"], Q)
                    if (d_b, a_b, v_b) != orig_bytes[0]:
                        mismatches.append(f"pos={rpos} e=0")
                    for e in range(1, 9):
                        d_b, a_b, v_b = rworker.send_and_recv_update(sess["updates"][e - 1], Q)
                        if (d_b, a_b, v_b) != orig_bytes[e]:
                            mismatches.append(f"pos={rpos} e={e}")
                rc_replay, rss_replay, ch_replay, _ = rworker.close()
                replay_ok = (len(mismatches) == 0 and rc_replay == 0)
                replay_detail = "ok" if replay_ok else f"byte mismatch at {mismatches[:5]}, rc={rc_replay}"
            except Exception as exc:
                replay_ok = False
                replay_detail = f"replay error: {type(exc).__name__}: {exc}"
                rc_replay, rss_replay, ch_replay, _ = rworker.kill()

        elapsed_sec = time.monotonic() - t_start
        peak_rss = max(rss_primary, rss_replay)
        max_children = max(ch_primary, ch_replay)

        # Record interface & physics invariant cases
        inv_checks = [
            ("invariants.worker_completed", worker_error is None and (completed_sessions == len(schedule) or "early_stop" in extra),
             "ok" if (worker_error is None and (completed_sessions == len(schedule) or "early_stop" in extra))
             else f"completed={completed_sessions}/{len(schedule)}; {worker_error}; stderr={err_primary[-300:]}"),
            ("invariants.frames_max_err", worker_error is None and max_frame_err <= 2e-6,
             f"max_abs_err={max_frame_err:.3e} <= 2e-6"),
            ("invariants.carriers_max_err", worker_error is None and max_carrier_err <= 3e-6,
             f"max_complex_err={max_carrier_err:.3e} <= 3e-6"),
            ("invariants.all_outputs_finite", worker_error is None and all_finite,
             "ok" if all_finite else first_violation_detail),
            ("invariants.delay_zero_mean", worker_error is None and max_delay_mean <= 1e-7,
             f"max_abs_mean={max_delay_mean:.3e} <= 1e-7"),
            ("invariants.delay_bounds", worker_error is None and delay_in_bounds,
             "ok" if delay_in_bounds else first_violation_detail),
            ("invariants.log_tx_bounds", worker_error is None and logtx_in_bounds,
             "ok" if logtx_in_bounds else first_violation_detail),
            ("invariants.compound_consistency", worker_error is None and max_compound_err <= 5e-6,
             f"max_abs_err={max_compound_err:.3e} <= 5e-6"),
            ("invariants.pressure_bounds", worker_error is None and pressure_in_bounds and positive_peaks,
             "ok" if (pressure_in_bounds and positive_peaks) else first_violation_detail),
        ]
        for cid, ok, det in inv_checks:
            cases.append({"id": cid, "family": "interface_and_physics_invariants", "passed": bool(ok), "detail": det})

        # Record 4 regimes × 6 metrics = 24 cases
        regime_means: dict[str, list[float]] = {}
        for reg in REGIMES:
            rows = regime_scores[reg]
            fam = f"regime_{reg.lower()}"
            if len(rows) == SESSIONS_PER_REGIME and worker_error is None:
                arr = np.array(rows, dtype=np.float64)
                means = [float(x) for x in np.mean(arr, axis=0)]
                regime_means[reg] = means
                for m_idx, m_name in enumerate(METRICS):
                    val = means[m_idx]
                    lim = CEILINGS[reg][m_idx]
                    hr = (1.0 - val / lim) * 100.0
                    cases.append({
                        "id": f"{fam}.{m_name}",
                        "family": fam,
                        "passed": bool(val <= lim),
                        "value": val,
                        "ceiling": lim,
                        "headroom_pct": round(hr, 2),
                        "detail": f"{val:.6f} <= {lim:.5f} (headroom {hr:+.1f}%)",
                    })
            else:
                for m_idx, m_name in enumerate(METRICS):
                    if "early_stop" in extra and m_name == "tracking":
                        bound = extra["tracking_lower_bound"][reg]
                        cases.append({
                            "id": f"{fam}.tracking", "family": fam, "passed": False,
                            "lower_bound": bound, "ceiling": CEILINGS[reg][1],
                            "detail": f"minimum possible loss {bound:.7f} > {CEILINGS[reg][1]:.7f}",
                        })
                        continue
                    cases.append({
                        "id": f"{fam}.{m_name}",
                        "family": fam,
                        "passed": False,
                        "value": None,
                        "ceiling": CEILINGS[reg][m_idx],
                        "detail": f"incomplete regime ({len(rows)}/{SESSIONS_PER_REGIME})",
                    })

        # Pooled 6 metrics + replay + runtime/resource checks
        if len(regime_means) == len(REGIMES) and worker_error is None:
            pooled = [float(np.mean([regime_means[r][i] for r in REGIMES])) for i in range(6)]
            extra["regime_means"] = regime_means
            extra["pooled_means"] = {METRICS[i]: pooled[i] for i in range(6)}
            for m_idx, m_name in enumerate(METRICS):
                val = pooled[m_idx]
                lim = CEILINGS["Pooled"][m_idx]
                hr = (1.0 - val / lim) * 100.0
                cases.append({
                    "id": f"pooled.{m_name}",
                    "family": "pooled_and_runtime_replay",
                    "passed": bool(val <= lim),
                    "value": val,
                    "ceiling": lim,
                    "headroom_pct": round(hr, 2),
                    "detail": f"{val:.6f} <= {lim:.5f} (headroom {hr:+.1f}%)",
                })
        else:
            for m_idx, m_name in enumerate(METRICS):
                cases.append({
                    "id": f"pooled.{m_name}",
                    "family": "pooled_and_runtime_replay",
                    "passed": False,
                    "value": None,
                    "ceiling": CEILINGS["Pooled"][m_idx],
                    "detail": "incomplete evaluation",
                })

        cases.append({
            "id": "runtime.reverse_order_replay",
            "family": "pooled_and_runtime_replay",
            "passed": bool(replay_ok),
            "detail": replay_detail,
        })
        cases.append({
            "id": "runtime.clean_exit",
            "family": "pooled_and_runtime_replay",
            "passed": bool(worker_error is None and rc_primary == 0 and rc_replay == 0),
            "detail": f"rc_primary={rc_primary}, rc_replay={rc_replay}",
        })
        cases.append({
            "id": "runtime.single_process",
            "family": "pooled_and_runtime_replay",
            "passed": bool(max_children == 0),
            "detail": f"max_children={max_children}",
        })
        cases.append({
            "id": "runtime.memory_limit",
            "family": "pooled_and_runtime_replay",
            "passed": bool(peak_rss <= MAX_RSS_BYTES),
            "detail": f"peak_rss_mib={peak_rss / (1024**2):.1f} <= 3072.0",
        })
        cases.append({
            "id": "runtime.processing_deadline",
            "family": "pooled_and_runtime_replay",
            "passed": bool(elapsed_sec <= DEADLINE_SEC),
            "detail": f"elapsed_sec={elapsed_sec:.2f} <= {DEADLINE_SEC:.1f}",
        })

        extra["elapsed_sec"] = round(elapsed_sec, 3)
        extra["peak_rss_mib"] = round(peak_rss / (1024**2), 2)
        extra["max_children"] = max_children
        extra["response_sha256"] = committed.hexdigest()
        extra["completed_sessions"] = completed_sessions
        extra["max_peak_rel_err"] = round(max_peak_rel_err, 5)

        write_outputs(cases, extra)
    finally:
        shutil.rmtree(str(tmpdir_path), ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
