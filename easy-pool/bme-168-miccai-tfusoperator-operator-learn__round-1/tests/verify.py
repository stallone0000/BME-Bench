#!/usr/bin/env python3
"""Independent blind hidden verifier for transcranial focused ultrasound online calibration."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import select
import shutil
import signal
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
    "CONTRACT.md": "fe33a5a5f8466c19792d3a9d50c81f6c3201ac5a01072daac745251a482b4381",
    "Dockerfile": "a36d873f9c24ee11e3e3d9b74b995b058968058e4b7e9126931f96693b0178dd",
    "bank.f32": "8bcd8bd619f3872d1b4561ef0bc4053caae561eb2cef2faa69a612122b8ae52e",
    "bank.py": "0a8ffdb482ccad9e9dec84a77ec0a6905192e70c41ff38874030bbce6ebf9d9d",
    "run.py": "c3bf4310a63e858f8b0420e3b6f99dadad0182861f151ecb0c990dbc5ab73e29",
    "smoke.py": "915429f324af458fcc046bdf067af6c8c4e297544ccdaf49de466814375be41c",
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

REGIMES = ["Oblique", "Split", "Shadow", "Late", "Memory", "Dropout"]
SESSIONS_PER_REGIME = 72
METRICS = ["commission", "delay", "transmission", "field", "half_max", "exposure"]

CEILINGS = {
    "Oblique": (0.00810, 0.01360, 0.01325, 0.02490, 0.02690, 0.00925),
    "Split":   (0.00800, 0.01340, 0.01240, 0.02440, 0.02650, 0.00865),
    "Shadow":  (0.00860, 0.01210, 0.01250, 0.02250, 0.02400, 0.00805),
    "Late":    (0.00810, 0.01330, 0.01260, 0.02430, 0.02640, 0.00850),
    "Memory":  (0.00810, 0.01310, 0.01190, 0.02380, 0.02620, 0.00840),
    "Dropout": (0.00860, 0.01310, 0.01300, 0.02420, 0.02610, 0.00895),
    "Pooled":  (0.00810, 0.01290, 0.01240, 0.02360, 0.02560, 0.00850),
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
    "Split": {
        "ps": np.array([0.0086, 0.0081, 0.0077], dtype=np.float64),
        "fs": np.array([0.0029, 0.0027, 0.0026], dtype=np.float64),
        "ms": np.array([0.0034, 0.0031, 0.0029], dtype=np.float64),
        "rho": (0.70, 0.80),
        "beta": (0.70, 0.82),
        "sd": (0.038, 0.050),
        "h_scales": (0.155, 0.130, 0.115, 0.105),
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
    "Late": {
        "ps": np.array([0.0088, 0.0083, 0.0079], dtype=np.float64),
        "fs": np.array([0.0030, 0.0028, 0.0027], dtype=np.float64),
        "ms": np.array([0.0024, 0.0022, 0.0020], dtype=np.float64),
        "rho": (0.68, 0.78),
        "beta": (0.70, 0.82),
        "sd": (0.034, 0.044),
        "h_scales": (0.135, 0.120, 0.105, 0.095),
        "shock_norm": (1.20, 1.80),
        "lag": (0.35, 0.48),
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

MASTER_SEED = 20261230168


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


def generate_session(ref_net: torch.nn.Module, regime: str, session_idx: int) -> dict[str, Any]:
    reg_idx = REGIMES.index(regime)
    seed_seq = np.random.SeedSequence([MASTER_SEED, reg_idx, session_idx])
    rng = np.random.default_rng(seed_seq)
    cfg = REGIME_CONFIG[regime]

    # Geometry
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False) + rng.uniform(-0.08, 0.08, 16)
    if regime == "Oblique":
        elev = rng.uniform(0.18, 0.48, 16)
        tilt = rng.uniform(-0.18, 0.18, 3)
    elif regime == "Split":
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
    if regime == "Split":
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
    sd = float(rng.uniform(*cfg["sd"]))
    lag = float(rng.uniform(*cfg["lag"]))
    N = int(cfg["N"])
    drop_p = float(cfg["drop_p"])
    ps = cfg["ps"].copy()
    fs = cfg["fs"].copy()
    ms = cfg["ms"].copy()

    H = make_H(rng, *cfg["h_scales"], split=(regime == "Split"))
    shocks = rng.standard_normal((8, 8))
    shocks = shocks / (np.linalg.norm(shocks, axis=1, keepdims=True) + 1e-12) * rng.uniform(*cfg["shock_norm"], size=(8, 1))

    # Trajectory e = 0..8 with exact CONTRACT.md bounds & redraw rule
    Z = np.zeros((9, 8), dtype=np.float64)
    C = np.zeros((9, 8), dtype=np.float64)
    X = np.zeros((9, 32), dtype=np.float64)
    X[0] = X0
    for e in range(1, 9):
        while True:
            if rng.random() < 0.55:
                jmp = np.zeros(8, dtype=np.float64)
            else:
                jmp = shocks[int(rng.integers(0, 8))]
            ze = rho * Z[e - 1] + jmp + rng.normal(0.0, sd, 8)
            ce = beta * C[e - 1] + (1.0 - beta) * ze
            xe = X0 + H @ np.concatenate([ze, ce])
            if np.all((xe[:16] >= -7.0) & (xe[:16] <= 7.0)) and np.all((xe[16:] >= -1.5) & (xe[16:] <= 0.95)):
                # Ensure settled pressures remain comfortably below 1.85 MPa (safety margin inside [0,2])
                if np.max(np.exp((0.5 / 0.4) * xe[16:])) <= 2.4:
                    Z[e], C[e], X[e] = ze, ce, xe
                    break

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
    P, B, Q = 304, 64, 4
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

    # Requested therapeutic drives for e = 0..8 (semi-focused steered beams)
    drives = np.zeros((9, 3, Q, 16), dtype=np.complex128)
    truths = np.zeros((9, 3, Q, 12, 12, 12), dtype=np.float64)
    for e in range(9):
        for b, f in enumerate(F_MHZ):
            for q in range(Q):
                for _ in range(20):
                    tgt = rng.uniform(-3.0, 3.0, 3)
                    steer = -2.0 * np.pi * f * (axis @ tgt) / 1.5 - 2.0 * np.pi * f * d0 + rng.normal(0.0, 0.40, 16)
                    w = np.exp(1j * steer) / 16.0
                    if drop_p > 0.0:
                        m = rng.random(16) >= 0.5 * drop_p
                        if m.sum() < 12:
                            m[:] = True
                        w = w * m
                    g = np.exp((f / 0.4) * X[e, 16:] + 2j * np.pi * f * X[e, :16])
                    vol = np.abs(np.einsum("s,vs,s->v", w, K[b], g))
                    pk = float(vol.max())
                    if 0.12 <= pk <= 1.70:
                        drives[e, b, q] = w
                        truths[e, b, q] = vol.reshape(12, 12, 12)
                        break
                else:
                    # Fallback scaled unit weights
                    w = np.exp(2j * np.pi * rng.random(16)) / 16.0
                    g = np.exp((f / 0.4) * X[e, 16:] + 2j * np.pi * f * X[e, :16])
                    vol = np.abs(np.einsum("s,vs,s->v", w, K[b], g))
                    if vol.max() > 1.70:
                        w = w * (1.50 / float(vol.max()))
                        vol = np.abs(np.einsum("s,vs,s->v", w, K[b], g))
                    drives[e, b, q] = w
                    truths[e, b, q] = vol.reshape(12, 12, 12)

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
        "drive": drives[0],
        "response": H,
        "shocks": shocks,
    }

    # Epochs 1..8 monitor packets
    updates = []
    jN = np.arange(N, dtype=np.float64)
    u_grid = np.linspace(0.0, 1.0, N)
    for e in range(1, 9):
        mon = rand_weights((3, N, 16))
        mv = rng.choice(CENTRAL_VOX, size=3).astype(np.int64)
        # Mix 35% semi-focused probes across slots for strong envelope modulation under high lag
        for b, f in enumerate(F_MHZ):
            for l in range(0, N, 3):
                tgt = DISP[mv[b]]
                steer = -2.0 * np.pi * f * (axis @ tgt) / 1.5 - 2.0 * np.pi * f * d0 + rng.normal(0.0, 0.45, 16)
                w = np.exp(1j * steer) / 16.0
                if drop_p > 0.0:
                    m = rng.random(16) >= drop_p
                    if m.sum() < 10:
                        m[:] = True
                    w = w * m
                mon[b, l] = w
        if regime == "Late":
            t0 = float(rng.uniform(0.24, 0.36))
            pw = float(rng.uniform(1.3, 1.8))
            frac = np.clip((u_grid - t0) / (1.0 - t0), 0.0, 1.0) ** pw
            frac[-1] = 1.0
        else:
            frac = u_grid ** float(rng.uniform(0.65, 1.30))
            frac[-1] = 1.0
        trace = np.zeros((3, N), dtype=np.float64)
        for b, f in enumerate(F_MHZ):
            g_arr = np.zeros(N, dtype=np.float64)
            g_prev = 0.0
            k_mv = K[b, mv[b]]
            for l in range(N):
                t = float(frac[l])
                Y = (1.0 - t) * X[e - 1] + t * X[e]
                pl = abs(np.sum(mon[b, l] * k_mv * np.exp((f / 0.4) * Y[16:] + 2j * np.pi * f * Y[:16])))
                g_prev = lag * g_prev + (1.0 - lag) * pl
                g_arr[l] = g_prev
            h = int(rng.integers(0, N))
            u = float(rng.uniform(-0.024, 0.024))
            r = float(rng.uniform(-0.019, 0.019))
            y = g_arr[(np.arange(N) + h) % N] + u + (2.0 * jN / (N - 1.0) - 1.0) * r + rng.normal(0.0, ms[b], N)
            i0 = int(rng.integers(0, N))
            for idx in (i0, (i0 + 1) % N):
                y[idx] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.045, 0.14))
            trace[b] = y

        updates.append({
            "epoch": np.array(e, dtype=np.int64),
            "drive": drives[e],
            "rho": np.array(rho, dtype=np.float64),
            "beta": np.array(beta, dtype=np.float64),
            "sd": np.array(sd, dtype=np.float64),
            "monitor": mon,
            "mv": mv,
            "fraction": frac.astype(np.float64),
            "lag": np.array(lag, dtype=np.float64),
            "trace": trace,
            "ms": ms,
        })

    return {
        "regime": regime,
        "session_idx": session_idx,
        "ref_args": f_args,
        "ref_K": K,
        "X_true": X,
        "truths": truths,
        "ep0": ep0,
        "updates": updates,
    }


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
        def _drop_privs() -> None:
            os.setgid(65534)
            os.setuid(65534)

        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "run.py")],
            cwd=str(WORKSPACE),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=_drop_privs,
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

        # Build interleaved deterministic schedule of 6 * 72 = 432 sessions
        sched_rng = np.random.default_rng(MASTER_SEED + 999)
        schedule = [(reg, idx) for reg in REGIMES for idx in range(SESSIONS_PER_REGIME)]
        perm = sched_rng.permutation(len(schedule))
        schedule = [schedule[int(i)] for i in perm]

        # Pick 2 replay sessions from distinct regimes at distinct positions
        replay_pos_a = next(i for i, (r, _) in enumerate(schedule) if r == "Oblique")
        replay_pos_b = next(i for i, (r, _) in enumerate(schedule) if r == "Memory" and i > 100)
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
        peak_rel_violations = 0
        first_violation_detail = ""

        regime_scores: dict[str, list[tuple[float, float, float, float, float, float]]] = {r: [] for r in REGIMES}
        worker_error: str | None = None
        completed_sessions = 0

        worker = IsolatedWorker(deadline)
        try:
            for pos_idx, (reg, s_idx) in enumerate(schedule):
                sess = generate_session(ref_net, reg, s_idx)
                K_ref = sess["ref_K"]
                X_true = sess["X_true"]
                truths = sess["truths"]
                Q = sess["ep0"]["drive"].shape[1]

                rec_bytes: list[tuple[bytes, bytes, bytes]] = []
                # Epoch 0
                args_sub, K_sub, d_b, a_b, v_b = worker.send_and_recv_ep0(sess["ep0"], Q)
                rec_bytes.append((d_b, a_b, v_b))

                for ref_t, sub_arr in zip(sess["ref_args"], args_sub):
                    err = float(np.max(np.abs(sub_arr - ref_t.numpy())))
                    if err > max_frame_err:
                        max_frame_err = err
                k_err = float(np.max(np.abs(K_sub - K_ref)))
                if k_err > max_carrier_err:
                    max_carrier_err = k_err

                E_sub = np.zeros(1728, dtype=np.float64)
                E_true = np.zeros(1728, dtype=np.float64)
                derrs = []
                aerrs = []
                field_ep = []
                hm_ep = []
                exp_ep = []

                for e in range(9):
                    if e > 0:
                        pkt = sess["updates"][e - 1]
                        d_b, a_b, v_b = worker.send_and_recv_update(pkt, Q)
                        rec_bytes.append((d_b, a_b, v_b))
                        drive_e = pkt["drive"]
                    else:
                        drive_e = sess["ep0"]["drive"]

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
                    derr = float(np.linalg.norm(D_e - X_true[e, :16]) / 4.0)
                    aerr = float(np.linalg.norm(A_e - X_true[e, 16:]) / 4.0)
                    derrs.append(derr)
                    aerrs.append(aerr)

                    T_e = truths[e]
                    fl_list = []
                    hm_list = []
                    for b in range(3):
                        for q in range(Q):
                            p_flat = V_e[b, q].reshape(1728)
                            t_flat = T_e[b, q].reshape(1728)
                            p_max = float(p_flat.max())
                            t_max = float(t_flat.max())
                            if p_max <= 0.0:
                                positive_peaks = False
                                peak_rel_violations += 1
                            else:
                                pk_rel = abs(p_max / t_max - 1.0)
                                if pk_rel > max_peak_rel_err:
                                    max_peak_rel_err = pk_rel
                                if pk_rel > 0.12:
                                    peak_rel_violations += 1
                                    if not first_violation_detail:
                                        first_violation_detail = f"peak rel err {pk_rel:.4f} > 0.12 at {reg}#{s_idx} e={e} b={b} q={q}"
                            fl_list.append(float(np.linalg.norm(p_flat - t_flat) / np.linalg.norm(t_flat)))
                            mp = p_flat >= 0.5 * p_max
                            mt = t_flat >= 0.5 * t_max
                            inter = int(np.sum(mp & mt))
                            denom = int(np.sum(mp) + np.sum(mt))
                            hm_list.append(1.0 - (2.0 * inter / denom if denom > 0 else 0.0))

                    field_ep.append(float(np.mean(fl_list)))
                    hm_ep.append(float(np.mean(hm_list)))
                    E_sub += np.sum(V_e.reshape(3 * Q, 1728) ** 2, axis=0)
                    E_true += np.sum(T_e.reshape(3 * Q, 1728) ** 2, axis=0)
                    exp_ep.append(float(np.linalg.norm(E_sub - E_true) / np.linalg.norm(E_true)))

                if not all_finite:
                    worker_error = first_violation_detail
                    break

                comm = math.sqrt((2.0 * math.pi * 0.4 * derrs[0]) ** 2 + aerrs[0] ** 2)
                regime_scores[reg].append((
                    comm,
                    float(np.mean(derrs)),
                    float(np.mean(aerrs)),
                    float(np.mean(field_ep)),
                    float(np.mean(hm_ep)),
                    float(np.mean(exp_ep)),
                ))
                completed_sessions += 1

                if pos_idx in (replay_pos_a, replay_pos_b):
                    replay_saved[pos_idx] = (sess, rec_bytes)

                # Early abort on severe fatal interface failure on first session
                if pos_idx == 0 and (max_frame_err > 1e-3 or max_carrier_err > 1e-3 or max_compound_err > 1e-3):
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
            ("invariants.worker_completed", worker_error is None and completed_sessions == len(schedule),
             "ok" if (worker_error is None and completed_sessions == len(schedule))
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
            ("invariants.peak_relative_error", worker_error is None and peak_rel_violations == 0 and max_peak_rel_err <= 0.12,
             f"max_peak_rel_err={max_peak_rel_err:.5f} <= 0.12, violations={peak_rel_violations}"),
        ]
        for cid, ok, det in inv_checks:
            cases.append({"id": cid, "family": "interface_and_physics_invariants", "passed": bool(ok), "detail": det})

        # Record 6 regimes × 6 metrics = 36 cases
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
        extra["completed_sessions"] = completed_sessions
        extra["max_peak_rel_err"] = round(max_peak_rel_err, 5)

        write_outputs(cases, extra)
    finally:
        shutil.rmtree(str(tmpdir_path), ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
