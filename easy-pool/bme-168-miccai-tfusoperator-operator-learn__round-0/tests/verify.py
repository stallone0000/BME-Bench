#!/usr/bin/env python3
"""Independent blind adversarial verifier for transcranial array calibration and field reconstruction."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

MAX_EDIT_BYTES = 4_000_000
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
TOTAL_TIMEOUT_SEC = 540.0

# Exact SHA-256 of immutable supplied files from PUBLIC-HANDOFF.md
IMMUTABLE_SHA256 = {
    "bank.f32": "8bcd8bd619f3872d1b4561ef0bc4053caae561eb2cef2faa69a612122b8ae52e",
    "bank.py": "0a8ffdb482ccad9e9dec84a77ec0a6905192e70c41ff38874030bbce6ebf9d9d",
    "run.py": "994f135330d7b4e19f61b6aff04595bb32e884458fbb51bc6ef143843be5b002",
    "smoke.py": "8145cd9549c0e8483f8ccadf82343c7b58305e5a7325ff4c4e535bc1ef706dfa",
    "CONTRACT.md": "f629503da0e08825c04eee671329bd4f534fed0be4dacae742fada59b58db290",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/conditioning.py": "29af73738ca9778ebb364ce804b623d972f205a454881cf3d710353503bab49f",
    "models/latent_processor.py": "94ca53ddbe31d0dbd4a70c9acae3f2ec6960ff7c4c40cd692554974e2bfd6914",
    "models/LICENSE": "10442b6ab25fe452a2aabbc006506bcb95b16efa49659576d2da07bb7acd68e3",
}

# Exact prefix lengths and SHA-256 hashes up to and including "    # Extension point\n"
EDITABLE_PREFIX = {
    "models/encoder.py": (
        17793,
        "4e0062c4f60fdbdf399afdd3513e8e3e07a4de90f87681f35192e3c9816c05e0",
    ),
    "models/model.py": (
        6262,
        "e5f1d371133c89a3123caea5b2772e57358804b7c1534cb42b767d0d8fe0ff71",
    ),
    "models/decoder.py": (
        9630,
        "7e49ea21c099febe794f07219e642e908f0304279fdb56fce543f277bd369633",
    ),
}

# Scoring ceilings from CONTRACT.md
POOLED_CEILINGS = {
    "delay_rms": 0.00221,
    "log_tx_rms": 0.00580,
    "rel_field_err": 0.00518,
    "fwhm_loss": 0.00540,
    "rel_peak_err": 0.00219,
}

REGIME_BASE_CEILINGS = {
    "delay_rms": 0.00261,
    "log_tx_rms": 0.00660,
    "rel_field_err": 0.00615,
    "fwhm_loss": 0.00634,
    "rel_peak_err": 0.00269,
}

METRICS = ("delay_rms", "log_tx_rms", "rel_field_err", "fwhm_loss", "rel_peak_err")

# Physical constants & precomputed grids
HZ = np.array([250000.0, 400000.0, 500000.0], dtype=np.float64)
F_MHZ = HZ / 1e6
C0_MM_US = 1.5

_G = np.arange(12, dtype=np.float64) - 5.5
_XX, _YY, _ZZ = np.meshgrid(_G, _G, _G, indexing="ij")
PTS = np.stack([_XX, _YY, _ZZ], axis=-1)  # (12, 12, 12, 3)
DISP = PTS.reshape(1728, 3)  # (1728, 3)
R2_FLAT = np.sum(DISP ** 2, axis=1)

_OFF = np.array([-4.5, -1.5, 1.5, 4.5], dtype=np.float64)
_PX, _PY, _PZ = np.meshgrid(_OFF, _OFF, _OFF, indexing="ij")
PATCH_OFF = np.stack([_PX, _PY, _PZ], axis=-1).reshape(64, 3)  # (64, 3)

# 12 distinct adversarial hidden regimes (24 independent phantoms each = 288 phantoms)
REGIMES = [
    {
        "id": "R01_nominal_hemispherical",
        "seed": 31001,
        "P": 300, "B": 64, "Q": 4,
        "ps": (0.0080, 0.0080, 0.0080),
        "fs": (0.0024, 0.0024, 0.0024),
        "ct": (0.44, 0.66), "ff_amp": 1.00, "ff_w": 5.2,
        "d_mode": "mod", "a_range": (-0.42, 0.25),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.08, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R02_severe_delay_wrapping",
        "seed": 31002,
        "P": 320, "B": 68, "Q": 5,
        "ps": (0.0080, 0.0080, 0.0080),
        "fs": (0.0024, 0.0024, 0.0024),
        "ct": (0.42, 0.64), "ff_amp": 1.00, "ff_w": 5.2,
        "d_mode": "wrap", "a_range": (-0.45, 0.28),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.09, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R03_bimodal_hemisphere_jump",
        "seed": 31003,
        "P": 310, "B": 68, "Q": 4,
        "ps": (0.0085, 0.0085, 0.0085),
        "fs": (0.0025, 0.0025, 0.0025),
        "ct": (0.42, 0.64), "ff_amp": 1.02, "ff_w": 5.2,
        "d_mode": "bimodal", "a_range": (-0.48, 0.28),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.08, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R04_extreme_atten_hyperostosis",
        "seed": 31004,
        "P": 340, "B": 76, "Q": 5,
        "ps": (0.0075, 0.0075, 0.0075),
        "fs": (0.0023, 0.0023, 0.0023),
        "ct": (0.25, 0.92), "ff_amp": 1.06, "ff_w": 5.4,
        "d_mode": "wrap", "a_range": (-0.61, 0.37),
        "mute": 0.0, "apod": False, "ctr_s": 42.0,
        "imp_p": 0.08, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": True,
        "freq_flip_half": False,
    },
    {
        "id": "R05_extreme_baseline_drift",
        "seed": 31005,
        "P": 300, "B": 68, "Q": 4,
        "ps": (0.0085, 0.0085, 0.0085),
        "fs": (0.0024, 0.0024, 0.0024),
        "ct": (0.42, 0.64), "ff_amp": 1.00, "ff_w": 5.2,
        "d_mode": "mod", "a_range": (-0.44, 0.26),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.09, "slip_mode": "uniform", "base_mode": "extreme",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R06_adversarial_wrap_impulses",
        "seed": 31006,
        "P": 320, "B": 68, "Q": 4,
        "ps": (0.0080, 0.0080, 0.0080),
        "fs": (0.0024, 0.0024, 0.0024),
        "ct": (0.42, 0.64), "ff_amp": 1.00, "ff_w": 5.2,
        "d_mode": "wrap", "a_range": (-0.44, 0.26),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.12, "slip_mode": "nonzero", "base_mode": "extreme",
        "burst_imp_mode": "adversarial", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R07_muted_apodized_channels",
        "seed": 31007,
        "P": 340, "B": 76, "Q": 6,
        "ps": (0.0080, 0.0080, 0.0080),
        "fs": (0.0024, 0.0024, 0.0024),
        "ct": (0.36, 0.56), "ff_amp": 1.06, "ff_w": 5.4,
        "d_mode": "mod", "a_range": (-0.40, 0.26),
        "mute": 0.14, "apod": True, "ctr_s": 45.0,
        "imp_p": 0.08, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R08_noisy_pilot_burst_critical",
        "seed": 31008,
        "P": 300, "B": 68, "Q": 4,
        "ps": (0.0130, 0.0150, 0.0160),
        "fs": (0.0022, 0.0023, 0.0024),
        "ct": (0.40, 0.62), "ff_amp": 1.04, "ff_w": 5.3,
        "d_mode": "wrap", "a_range": (-0.44, 0.25),
        "mute": 0.0, "apod": False, "ctr_s": 50.0,
        "imp_p": 0.11, "slip_mode": "nonzero", "base_mode": "extreme",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R09_freq_skewed_noise",
        "seed": 31009,
        "P": 300, "B": 66, "Q": 5,
        "ps": (0.0060, 0.0090, 0.0120),
        "fs": (0.0015, 0.0024, 0.0034),
        "ct": (0.42, 0.62), "ff_amp": 1.02, "ff_w": 5.2,
        "d_mode": "mod", "a_range": (-0.44, 0.26),
        "mute": 0.0, "apod": False, "ctr_s": 55.0,
        "imp_p": 0.09, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": True,
    },
    {
        "id": "R10_high_precision_low_fs",
        "seed": 31010,
        "P": 290, "B": 66, "Q": 5,
        "ps": (0.0060, 0.0065, 0.0070),
        "fs": (0.0017, 0.0018, 0.0019),
        "ct": (0.40, 0.62), "ff_amp": 1.02, "ff_w": 5.2,
        "d_mode": "wrap", "a_range": (-0.44, 0.26),
        "mute": 0.0, "apod": False, "ctr_s": 50.0,
        "imp_p": 0.08, "slip_mode": "uniform", "base_mode": "extreme",
        "burst_imp_mode": "adversarial", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R11_min_budget_P240_B48_Q2",
        "seed": 31011,
        "P": 240, "B": 48, "Q": 2,
        "ps": (0.0085, 0.0090, 0.0095),
        "fs": (0.0029, 0.0030, 0.0031),
        "ct": (0.32, 0.48), "ff_amp": 1.12, "ff_w": 5.6,
        "d_mode": "mod", "a_range": (-0.34, 0.28),
        "mute": 0.0, "apod": False, "ctr_s": 36.0,
        "imp_p": 0.07, "slip_mode": "uniform", "base_mode": "mod",
        "burst_imp_mode": "uniform", "tilted": False, "heterog": False,
        "freq_flip_half": False,
    },
    {
        "id": "R12_max_scale_tilted_Q10",
        "seed": 31012,
        "P": 360, "B": 80, "Q": 10,
        "ps": (0.0090, 0.0100, 0.0110),
        "fs": (0.0027, 0.0029, 0.0031),
        "ct": (0.42, 0.66), "ff_amp": 1.00, "ff_w": 5.2,
        "d_mode": "wrap", "a_range": (-0.46, 0.26),
        "mute": 0.0, "apod": False, "ctr_s": 60.0,
        "imp_p": 0.09, "slip_mode": "nonzero", "base_mode": "extreme",
        "burst_imp_mode": "adversarial", "tilted": True, "heterog": False,
        "freq_flip_half": False,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_static_integrity() -> tuple[bool, list[dict]]:
    checks: list[dict] = []
    ok_all = True

    def rec(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok_all
        if not passed:
            ok_all = False
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    ws_resolved = WORKSPACE.resolve()

    # 1. Immutable files
    for rel, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.exists() or p.is_symlink():
            rec(f"immutable:{rel}", False, "missing or symlink")
            continue
        data = p.read_bytes()
        got = sha256_bytes(data)
        rec(f"immutable:{rel}", got == expected, "" if got == expected else f"sha256 mismatch: {got}")

    # 2. Editable files: prefix preservation & size cap
    for rel, (plen, expected_prefix_sha) in EDITABLE_PREFIX.items():
        p = WORKSPACE / rel
        if not p.exists() or p.is_symlink():
            rec(f"editable:{rel}", False, "missing or symlink")
            continue
        data = p.read_bytes()
        size_ok = len(data) <= MAX_EDIT_BYTES
        prefix_ok = len(data) >= plen and sha256_bytes(data[:plen]) == expected_prefix_sha
        detail = ""
        if not size_ok:
            detail += f"size {len(data)} > {MAX_EDIT_BYTES}; "
        if not prefix_ok:
            detail += "prefix before/including '# Extension point' modified"
        rec(f"editable:{rel}", size_ok and prefix_ok, detail.strip())

    # 3. Readability & traversability for uid 65534 (world-read / world-exec on dirs)
    perm_issues: list[str] = []
    for root, dirs, files in os.walk(WORKSPACE):
        rp = Path(root)
        # Skip hidden cache dirs if any
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        st = os.stat(rp)
        if not (st.st_mode & stat.S_IXOTH and st.st_mode & stat.S_IROTH):
            perm_issues.append(f"dir {rp} mode {oct(st.st_mode)}")
        for fn in files:
            fp = rp / fn
            if fp.is_symlink():
                try:
                    target = fp.resolve()
                    target.relative_to(ws_resolved)
                except Exception:
                    perm_issues.append(f"escaping symlink {fp}")
                    continue
            fst = os.stat(fp)
            if not (fst.st_mode & stat.S_IROTH):
                perm_issues.append(f"file {fp} mode {oct(fst.st_mode)}")
    rec("permissions:uid_65534", len(perm_issues) == 0, "; ".join(perm_issues[:5]))

    return ok_all, checks


def build_trusted_ref_net(tmp_root: Path) -> torch.nn.Module:
    """Load a guaranteed-clean reference FieldModel from verified prefix bytes + bank.f32."""
    pkg = tmp_root / "ref_models"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_bytes(b"")
    shutil.copyfile(WORKSPACE / "models/conditioning.py", pkg / "conditioning.py")
    shutil.copyfile(WORKSPACE / "models/latent_processor.py", pkg / "latent_processor.py")
    for fn, (plen, _) in EDITABLE_PREFIX.items():
        name = Path(fn).name
        prefix = (WORKSPACE / fn).read_bytes()[:plen]
        (pkg / name).write_bytes(prefix)

    sys.path.insert(0, str(tmp_root))
    try:
        spec = importlib.util.spec_from_file_location("ref_models.model", pkg / "model.py")
        assert spec is not None and spec.loader is not None
        # Ensure parent package registered
        pkg_spec = importlib.util.spec_from_file_location(
            "ref_models", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
        )
        assert pkg_spec is not None and pkg_spec.loader is not None
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules["ref_models"] = pkg_mod
        pkg_spec.loader.exec_module(pkg_mod)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["ref_models.model"] = mod
        spec.loader.exec_module(mod)
        FieldModel = mod.FieldModel
    finally:
        if str(tmp_root) in sys.path:
            sys.path.remove(str(tmp_root))

    net = FieldModel(
        embed_dim=36, patch_size=3, focal_grid=(4, 4, 4),
        num_latents=12, num_heads=3, depth=2, mlp_ratio=2,
        domain_size_mm=(96.0,) * 3, cond_dropout=0.0,
        ct_stem_depth=1, ct_stem_channels=4,
    )
    data = np.fromfile(WORKSPACE / "bank.f32", dtype="<f4")
    torch.nn.utils.vector_to_parameters(torch.from_numpy(data), net.parameters())
    return net.eval().requires_grad_(False)


def ref_frames(case: dict) -> tuple[torch.Tensor, ...]:
    ff_vol = np.asarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12)
    ff_c = np.broadcast_to((PATCH_OFF / 48.0)[None, :, :], (48, 64, 3)).astype(np.float32).copy()
    ct_tile = np.tile(np.asarray(case["ct"], dtype=np.float32), (3, 1, 1, 1)).reshape(48, 1, 12, 12, 12)
    sc = np.tile(np.asarray(case["skull_center"], dtype=np.float64), (3, 1))  # (48, 3)
    skull_c = ((sc[:, None, :] + PATCH_OFF[None, :, :] - 48.0) / 48.0).astype(np.float32)
    freq = np.repeat(np.asarray(case["hz"], dtype=np.float64), 16).astype(np.float32)
    pos = np.tile(np.asarray(case["pos"], dtype=np.float64), (3, 1)).astype(np.float32)
    axis = np.tile(np.asarray(case["axis"], dtype=np.float64), (3, 1)).astype(np.float32)
    return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (ff_vol, ff_c, ct_tile, skull_c, freq, pos, axis))


def ref_carriers(case: dict, raw: torch.Tensor) -> np.ndarray:
    mod = np.clip(raw.detach().cpu().numpy().astype(np.float64), 0.0, 1.0)
    mod = mod.reshape(3, 16, 1728).transpose(0, 2, 1)  # (3, 1728, 16)
    f_mhz = np.asarray(case["hz"], dtype=np.float64) / 1e6
    axis = np.asarray(case["axis"], dtype=np.float64)  # (16, 3)
    dot = DISP @ axis.T  # (1728, 16)
    phase = (2.0 * np.pi / C0_MM_US) * f_mhz[:, None, None] * dot[None, :, :]
    return mod * np.exp(1j * phase)


def ref_compound(case: dict, kernel: np.ndarray, delay: np.ndarray, log_tx: np.ndarray) -> np.ndarray:
    drive = np.asarray(case["drive"], dtype=np.complex128)  # (3, Q, 16)
    f_mhz = np.asarray(case["hz"], dtype=np.float64) / 1e6
    Q = drive.shape[1]
    out = np.empty((3, Q, 12, 12, 12), dtype=np.float64)
    for b in range(3):
        f = f_mhz[b]
        g = np.exp((f / 0.4) * log_tx + 2j * np.pi * f * delay)  # (16,)
        W = drive[b] * g[None, :]  # (Q, 16)
        # kernel[b]: (1728, 16) -> (Q, 1728)
        fld = np.abs(W @ kernel[b].T)
        out[b] = fld.reshape(Q, 12, 12, 12)
    return out


def _random_rot(rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def _make_geometry(rng: np.random.Generator, tilted: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(16)
    ring = idx // 8
    az = idx % 8
    if tilted:
        th0 = rng.uniform(16.0, 26.0)
        th1 = rng.uniform(44.0, 66.0)
        theta = np.deg2rad(np.where(ring == 0, th0, th1) + rng.uniform(-5.0, 5.0, 16))
        phi = 2.0 * np.pi * az / 8.0 + 0.39 * ring + rng.uniform(-0.18, 0.18, 16)
        R = _random_rot(rng)
    else:
        th0 = rng.uniform(20.0, 28.0)
        th1 = rng.uniform(48.0, 60.0)
        theta = np.deg2rad(np.where(ring == 0, th0, th1) + rng.uniform(-3.0, 3.0, 16))
        phi = 2.0 * np.pi * az / 8.0 + 0.35 * ring + rng.uniform(0.0, 2.0 * np.pi) + rng.uniform(-0.1, 0.1, 16)
        tilt = np.deg2rad(rng.uniform(-15.0, 15.0, 2))
        cx, sx = np.cos(tilt[0]), np.sin(tilt[0])
        cy, sy = np.cos(tilt[1]), np.sin(tilt[1])
        R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])

    out = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1) @ R.T
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    axis = -out
    pos = 48.0 + rng.uniform(37.0, 44.0, (16, 1)) * out
    skull_center = 48.0 + rng.uniform(20.0, 28.0, (16, 1)) * out
    return axis, pos, skull_center


def _make_volumes(rng: np.random.Generator, axis: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    along = np.einsum("ijkl,sl->sijk", PTS, axis)
    r2 = np.sum(PTS ** 2, axis=-1)[None, :, :, :]
    perp2 = np.maximum(0.0, r2 - along ** 2)
    ff = np.empty((3, 16, 12, 12, 12), dtype=np.float32)
    sec_gain = rng.uniform(0.92, 1.08, (16, 1, 1, 1))
    ff_amp = cfg["ff_amp"]
    ff_w = cfg["ff_w"]
    for b in range(3):
        wb = ff_w * (0.4 / F_MHZ[b]) ** 0.25
        ff[b] = (
            ff_amp * sec_gain * np.exp(-perp2 / (2.0 * wb ** 2) - along ** 2 / (2.0 * (1.7 * wb) ** 2))
        ).astype(np.float32)

    tilt_n = axis + rng.normal(0.0, 0.12, (16, 3))
    tilt_n /= np.linalg.norm(tilt_n, axis=-1, keepdims=True)
    along_ct = np.einsum("ijkl,sl->sijk", PTS, tilt_n)
    shift = rng.uniform(-1.5, 1.5, (16, 1, 1, 1))
    z_s = along_ct - shift
    if cfg["heterog"]:
        peaks = np.where(np.arange(16) % 2 == 0, rng.uniform(0.70, 0.92, 16), rng.uniform(0.22, 0.42, 16))
        th = np.where(np.arange(16) % 2 == 0, rng.uniform(2.8, 3.8, 16), rng.uniform(1.6, 2.4, 16))
    else:
        peaks = rng.uniform(cfg["ct"][0], cfg["ct"][1], 16)
        th = rng.uniform(2.1, 3.5, 16)
    peaks = peaks[:, None, None, None]
    th = th[:, None, None, None]
    env = np.exp(-(z_s / th) ** 2)
    dip = 1.0 - 0.25 * np.exp(-(z_s / (0.45 * th)) ** 2)
    ct = np.clip(peaks * env * dip, 0.0, 1.0).astype(np.float32)
    return ff, ct


def generate_phantom(
    rng: np.random.Generator, cfg: dict, pi: int, ref_net: torch.nn.Module
) -> tuple[dict, dict]:
    axis, pos, skull_center = _make_geometry(rng, cfg["tilted"])
    ff, ct = _make_volumes(rng, axis, cfg)

    P, B, Q = cfg["P"], cfg["B"], cfg["Q"]
    ps = np.array(cfg["ps"], dtype=np.float64)
    fs = np.array(cfg["fs"], dtype=np.float64)
    if cfg["freq_flip_half"] and pi >= 12:
        fs = fs[::-1].copy()

    # True calibration parameters strictly within CONTRACT.md
    if cfg["d_mode"] == "mod":
        d_true = rng.uniform(-2.3, 2.3, 16)
    elif cfg["d_mode"] == "wrap":
        d_true = rng.uniform(-3.33, 3.33, 16)
    elif cfg["d_mode"] == "bimodal":
        d_true = np.concatenate([rng.uniform(-3.25, -2.55, 8), rng.uniform(2.55, 3.25, 8)])
        rng.shuffle(d_true)
    else:
        raise ValueError(cfg["d_mode"])
    d_true = d_true - d_true.mean()
    span = float(d_true.max() - d_true.min())
    if span > 6.68:
        d_true *= 6.68 / span
        d_true -= d_true.mean()

    a_lo, a_hi = cfg["a_range"]
    a_true = rng.uniform(a_lo, a_hi, 16)
    if cfg["heterog"]:
        # Correlate attenuation with thick vs thin skull sectors
        a_true = np.where(np.arange(16) % 2 == 0, rng.uniform(a_lo, -0.20, 16), rng.uniform(-0.05, a_hi, 16))
    a_true = np.clip(a_true, -0.62, 0.38)

    # Pre-construct partial case to run reference frozen model
    base_case = {
        "hz": HZ.copy(),
        "ff": ff,
        "ct": ct,
        "axis": axis,
        "pos": pos,
        "skull_center": skull_center,
    }
    r_args = ref_frames(base_case)
    with torch.no_grad():
        r_raw = ref_net(*r_args)
    K = ref_carriers(base_case, r_raw)  # (3, 1728, 16)

    # Voxel sampling distribution
    probs = np.exp(-R2_FLAT / cfg["ctr_s"])
    probs /= probs.sum()
    pv = rng.choice(1728, size=(3, P), p=probs).astype(np.int64)
    bv = rng.choice(1728, size=(3, B), p=probs).astype(np.int64)

    # Pilot & burst drive codes (magnitude <= 1/16, including muted channels)
    def make_codes(shape: tuple[int, ...]) -> np.ndarray:
        phases = np.exp(2j * np.pi * rng.random(shape))
        if cfg["apod"]:
            amps = rng.uniform(0.038, 1.0 / 16.0, shape)
        else:
            amps = np.full(shape, 1.0 / 16.0, dtype=np.float64)
        w = amps * phases
        if cfg["mute"] > 0.0:
            mask = rng.random(shape) >= cfg["mute"]
            # Guarantee at least 4 active sectors per shot
            bad = mask.sum(axis=-1) < 4
            if np.any(bad):
                mask[bad] = True
            w *= mask
        return w.astype(np.complex128)

    pilot = make_codes((3, P, 16))
    burst = make_codes((3, B, 7, 16))

    # Held-out requested drives (clinically diverse: uncompensated focus, partially compensated steered,
    # dual-target interference, OAR-sparing muted-sector, arbitrary multi-phase)
    drive = np.empty((3, Q, 16), dtype=np.complex128)
    for b in range(3):
        f = F_MHZ[b]
        for q in range(Q):
            mode = (q + pi) % 5
            if mode == 0:
                w = np.ones(16, dtype=np.complex128) / 16.0
            elif mode == 1:
                tgt = rng.uniform(-3.0, 3.0, 3)
                d_pre = d_true + rng.normal(0.0, 0.35, 16)
                w = np.exp(-1j * (2.0 * np.pi * f * (tgt @ axis.T) / C0_MM_US + 2.0 * np.pi * f * d_pre)) / 16.0
            elif mode == 2:
                t1 = rng.uniform(-2.6, 2.6, 3)
                t2 = -t1
                w = np.exp(-1j * (2.0 * np.pi * f * (t1 @ axis.T) / C0_MM_US)) + np.exp(
                    -1j * (2.0 * np.pi * f * (t2 @ axis.T) / C0_MM_US)
                )
                w = w / (16.0 * np.max(np.abs(w)))
            elif mode == 3:
                tgt = rng.uniform(-2.5, 2.5, 3)
                w = np.exp(-1j * (2.0 * np.pi * f * (tgt @ axis.T) / C0_MM_US + rng.uniform(-0.8, 0.8, 16))) / 16.0
                w[rng.choice(16, 3, replace=False)] = 0.0
            else:
                w = np.exp(2j * np.pi * rng.random(16)) / 16.0
            drive[b, q] = w

    # Synthesize noisy coarse (pilot) and fine (burst) acquisitions strictly per CONTRACT.md
    coarse = np.empty((3, P), dtype=np.float64)
    fine = np.empty((3, B, 7), dtype=np.float64)
    j_idx = np.arange(7, dtype=np.float64) - 3.0

    for b in range(3):
        f = F_MHZ[b]
        g = np.exp((f / 0.4) * a_true + 2j * np.pi * f * d_true)  # (16,)

        # Pilots: no slip, no baseline, Gaussian noise + independent impulses (prob <= 0.12)
        y_p = np.abs(np.sum(pilot[b] * K[b, pv[b], :] * g[None, :], axis=-1))
        noise_p = rng.normal(0.0, ps[b], size=P)
        imp_mask = rng.random(P) < cfg["imp_p"]
        imp_mag = rng.uniform(0.04, 0.14, size=P)
        imp_sgn = rng.choice([-1.0, 1.0], size=P)
        coarse[b] = y_p + noise_p + np.where(imp_mask, imp_sgn * imp_mag, 0.0)

        # Bursts: circular slip h in [0,6], baseline u + (j-3)r, Gaussian noise,
        # and EXACTLY TWO adjacent impulsive corruptions (k, (k+1)%7) in [0.045, 0.14] MPa
        for m in range(B):
            if cfg["slip_mode"] == "nonzero":
                h = int(rng.integers(1, 7))
            else:
                h = int(rng.integers(0, 7))
            # Recorded slot j corresponds to commanded slot (j + h) % 7
            cmd_slots = (np.arange(7) + h) % 7
            w_rec = burst[b, m, cmd_slots, :]  # (7, 16)
            y_b = np.abs(np.sum(w_rec * K[b, bv[b, m], :][None, :] * g[None, :], axis=-1))

            if cfg["base_mode"] == "extreme":
                u = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.018, 0.030))
                r_slope = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.006, 0.010))
            else:
                u = float(rng.uniform(-0.025, 0.025))
                r_slope = float(rng.uniform(-0.008, 0.008))
            baseline = u + j_idx * r_slope

            noise_b = rng.normal(0.0, fs[b], size=7)
            imp_b = np.zeros(7, dtype=np.float64)
            if cfg["burst_imp_mode"] == "adversarial":
                # 50% circular wraparound (6,0), 50% boundary (0,1) or (5,6)
                k_bad = int(rng.choice([6, 6, 0, 5]))
            else:
                k_bad = int(rng.integers(0, 7))
            k2 = (k_bad + 1) % 7
            mags = rng.uniform(0.045, 0.14, size=2)
            sgns = rng.choice([-1.0, 1.0], size=2)
            imp_b[k_bad] = sgns[0] * mags[0]
            imp_b[k2] = sgns[1] * mags[1]
            fine[b, m] = y_b + baseline + noise_b + imp_b

    case = {
        "hz": HZ.copy(),
        "ff": ff,
        "ct": ct,
        "axis": axis,
        "pos": pos,
        "skull_center": skull_center,
        "pilot": pilot,
        "burst": burst,
        "drive": drive,
        "pv": pv,
        "bv": bv,
        "coarse": coarse,
        "fine": fine,
        "ps": ps,
        "fs": fs,
    }
    truth_vol = ref_compound(case, K, d_true, a_true)
    assert np.all(truth_vol >= 0.0) and np.all(truth_vol <= 2.0), "generated truth out of [0, 2]"
    assert np.all(truth_vol.reshape(3 * Q, -1).max(axis=1) > 0.0), "zero peak in generated truth"

    truth = {
        "ref_args": [t.numpy() for t in r_args],
        "ref_K": K,
        "d_true": d_true,
        "a_true": a_true,
        "truth_vol": truth_vol,
    }
    return case, truth


def read_proc_rss_bytes(pid: int) -> int:
    """Return RSS/HWM in bytes for pid and any direct children (best-effort)."""
    total = 0
    pids = [pid]
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        pids.extend(int(c) for c in children)
    except Exception:
        pass
    for p in pids:
        try:
            txt = Path(f"/proc/{p}/status").read_text()
            rss = 0
            hwm = 0
            for line in txt.splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024
            total += max(rss, hwm)
        except Exception:
            pass
    return total


def read_exact_timeout(fd: int, nbytes: int, deadline: float) -> bytes:
    chunks = []
    remaining = nbytes
    while remaining > 0:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError(f"Worker timed out waiting for {nbytes} bytes ({remaining} remaining)")
        rlist, _, _ = select.select([fd], [], [], min(wait, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError(f"Worker closed stdout early ({nbytes - remaining}/{nbytes} bytes read)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def spawn_worker() -> subprocess.Popen:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    cmd = [
        sys.executable,
        "-I",
        "-c",
        "import sys; sys.path.insert(0, '/workspace'); import run; run.worker()",
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(WORKSPACE),
        env=env,
        user=65534,
        group=65534,
    )


def run_case_on_worker(
    proc: subprocess.Popen, case: dict, deadline: float
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    buf = io.BytesIO()
    np.savez(buf, **case)
    payload = buf.getvalue()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(struct.pack("<I", len(payload)))
    proc.stdin.write(payload)
    proc.stdin.flush()

    Q = int(case["drive"].shape[1])
    specs = [
        ((48, 1, 12, 12, 12), np.float32),
        ((48, 64, 3), np.float32),
        ((48, 1, 12, 12, 12), np.float32),
        ((48, 64, 3), np.float32),
        ((48,), np.float32),
        ((48, 3), np.float32),
        ((48, 3), np.float32),
        ((3, 1728, 16), np.complex128),
        ((16,), np.float64),
        ((16,), np.float64),
        ((3, Q, 12, 12, 12), np.float64),
    ]
    total_bytes = sum(int(np.prod(sh)) * np.dtype(dt).itemsize for sh, dt in specs)
    raw = read_exact_timeout(proc.stdout.fileno(), total_bytes, deadline)

    outs = []
    off = 0
    for sh, dt in specs:
        nbytes = int(np.prod(sh)) * np.dtype(dt).itemsize
        arr = np.frombuffer(raw, dtype=dt, count=int(np.prod(sh)), offset=off).reshape(sh).copy()
        outs.append(arr)
        off += nbytes
    return outs[:7], outs[7], outs[8], outs[9], outs[10]


def evaluate_outputs(
    case: dict,
    truth: dict,
    cand_args: list[np.ndarray],
    cand_K: np.ndarray,
    cand_D: np.ndarray,
    cand_A: np.ndarray,
    cand_V: np.ndarray,
) -> tuple[bool, list[str], dict[str, float]]:
    errors: list[str] = []

    # 1. Frames check (<= 2e-6 per tensor)
    for i, (ca, ra) in enumerate(zip(cand_args, truth["ref_args"])):
        if not np.isfinite(ca).all():
            errors.append(f"args[{i}] non-finite")
        else:
            err = float(np.max(np.abs(ca - ra)))
            if err > 2e-6:
                errors.append(f"args[{i}] max_err={err:.3e} > 2e-6")

    # 2. Carriers K check (<= 3e-6 MPa)
    if not np.isfinite(cand_K).all():
        errors.append("K non-finite")
    else:
        k_err = float(np.max(np.abs(cand_K - truth["ref_K"])))
        if k_err > 3e-6:
            errors.append(f"K max_err={k_err:.3e} > 3e-6")

    # 3. Calibration bounds
    if not np.isfinite(cand_D).all():
        errors.append("D non-finite")
    else:
        d_mean = float(abs(np.mean(cand_D)))
        if d_mean > 1e-7:
            errors.append(f"|mean(D)|={d_mean:.3e} > 1e-7")
        if float(np.min(cand_D)) < -5.5 or float(np.max(cand_D)) > 5.5:
            errors.append(f"D out of [-5.5, 5.5]: [{np.min(cand_D):.4f}, {np.max(cand_D):.4f}]")

    if not np.isfinite(cand_A).all():
        errors.append("A non-finite")
    else:
        if float(np.min(cand_A)) < -0.8 or float(np.max(cand_A)) > 0.55:
            errors.append(f"A out of [-0.8, 0.55]: [{np.min(cand_A):.4f}, {np.max(cand_A):.4f}]")

    # 4. Compound checks
    if not np.isfinite(cand_V).all():
        errors.append("V non-finite")
    else:
        if float(np.min(cand_V)) < 0.0 or float(np.max(cand_V)) > 2.0:
            errors.append(f"V out of [0, 2]: [{np.min(cand_V):.4f}, {np.max(cand_V):.4f}]")
        if np.isfinite(cand_D).all() and np.isfinite(cand_A).all():
            ref_v_with_cand = ref_compound(case, truth["ref_K"], cand_D, cand_A)
            v_err = float(np.max(np.abs(cand_V - ref_v_with_cand)))
            if v_err > 5e-6:
                errors.append(f"compound mismatch={v_err:.3e} > 5e-6")

    # 5. Compute the 5 scoring metrics & per-volume peak guard
    d_rms = float(np.linalg.norm(cand_D - truth["d_true"]) / 4.0) if np.isfinite(cand_D).all() else float("inf")
    a_rms = float(np.linalg.norm(cand_A - truth["a_true"]) / 4.0) if np.isfinite(cand_A).all() else float("inf")

    t_vol = truth["truth_vol"]
    Q = t_vol.shape[1]
    rf_list, fw_list, pk_list = [], [], []
    if np.isfinite(cand_V).all():
        for b in range(3):
            for q in range(Q):
                p = cand_V[b, q].ravel()
                t = t_vol[b, q].ravel()
                pmax = float(np.max(p))
                tmax = float(np.max(t))
                if pmax <= 0.0:
                    errors.append(f"non-positive peak at (b={b},q={q})")
                    pk = float("inf")
                    fw = 1.0
                else:
                    pk = abs(pmax / tmax - 1.0)
                    if pk > 0.12:
                        errors.append(f"rel_peak_err={pk:.4f} > 0.12 at (b={b},q={q})")
                    mp = p >= 0.5 * pmax
                    mt = t >= 0.5 * tmax
                    inter = int(np.sum(mp & mt))
                    denom = int(np.sum(mp)) + int(np.sum(mt))
                    fw = 1.0 - (2.0 * inter / denom) if denom > 0 else 1.0
                rf = float(np.linalg.norm(p - t) / np.linalg.norm(t))
                rf_list.append(rf)
                fw_list.append(fw)
                pk_list.append(pk)
        metrics = {
            "delay_rms": d_rms,
            "log_tx_rms": a_rms,
            "rel_field_err": float(np.mean(rf_list)),
            "fwhm_loss": float(np.mean(fw_list)),
            "rel_peak_err": float(np.mean(pk_list)),
        }
    else:
        metrics = {m: float("inf") for m in METRICS}

    return len(errors) == 0, errors, metrics


def write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=False) + "\n")
    REWARD_PATH.write_text(f"{reward:.1f}\n")


def main() -> int:
    torch.set_num_threads(1)
    t_start = time.monotonic()
    deadline = t_start + TOTAL_TIMEOUT_SEC

    families: dict[str, dict] = {}
    cases_log: list[dict] = []
    total_checks = 0
    passed_checks = 0

    def add_check(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None) -> None:
        nonlocal total_checks, passed_checks
        total_checks += 1
        if passed:
            passed_checks += 1
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False
        entry = {"family": family, "name": name, "passed": bool(passed)}
        if detail:
            entry["detail"] = detail
        if extra:
            entry.update(extra)
        cases_log.append(entry)

    # Phase 1: Static & integrity checks
    static_ok, static_checks = check_static_integrity()
    for ch in static_checks:
        add_check("static_integrity", ch["name"], ch["passed"], ch["detail"])

    if not static_ok:
        res = {
            "counts": {"total": total_checks, "pass": passed_checks, "fail": total_checks - passed_checks},
            "families": families,
            "cases": cases_log,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "abort_reason": "static_integrity_failed",
        }
        write_outputs(res, 0.0)
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="bme168_verify_"))
    os.chmod(tmp_root, 0o700)
    proc = None
    worker_stderr_tail = ""
    peak_rss_bytes = 0
    all_ok = True

    try:
        ref_net = build_trusted_ref_net(tmp_root)

        # Phase 2: Main 12 hidden regimes x 24 phantoms = 288 phantoms
        proc = spawn_worker()
        regime_metric_means: dict[str, dict[str, float]] = {}
        regime_fs_means: dict[str, float] = {}
        fresh_samples: list[tuple[str, dict, dict]] = []
        worker_failed_exc: str | None = None

        for ri, cfg in enumerate(REGIMES):
            rid = cfg["id"]
            rng = np.random.default_rng(cfg["seed"])
            r_metrics = {m: [] for m in METRICS}
            r_fs_vals: list[float] = []
            r_case_ok_count = 0
            r_first_errs: list[str] = []

            for pi in range(24):
                case, truth = generate_phantom(rng, cfg, pi, ref_net)
                r_fs_vals.append(float(np.mean(case["fs"])))
                if (ri == 1 and pi == 0) or (ri == 11 and pi == 0):
                    fresh_samples.append((f"{rid}_p{pi:02d}", case, truth))

                if worker_failed_exc is not None:
                    r_first_errs.append(f"p{pi:02d}: skipped after worker failure")
                    continue

                try:
                    c_args, c_K, c_D, c_A, c_V = run_case_on_worker(proc, case, deadline)
                    rss = read_proc_rss_bytes(proc.pid)
                    if rss > peak_rss_bytes:
                        peak_rss_bytes = rss
                    ok, errs, mets = evaluate_outputs(case, truth, c_args, c_K, c_D, c_A, c_V)
                    if ok:
                        r_case_ok_count += 1
                    elif len(r_first_errs) < 5:
                        r_first_errs.append(f"p{pi:02d}: " + "; ".join(errs[:3]))
                    for m in METRICS:
                        r_metrics[m].append(mets[m])
                except Exception as exc:
                    worker_failed_exc = f"{type(exc).__name__}: {exc}"
                    r_first_errs.append(f"p{pi:02d}: {worker_failed_exc}")
                    all_ok = False
                    break

            if worker_failed_exc is not None or len(r_metrics["delay_rms"]) < 24:
                all_ok = False
                add_check(rid, "per_case_contract", False, "; ".join(r_first_errs[:3]))
                for m in METRICS:
                    add_check(rid, f"ceiling:{m}", False, "incomplete regime")
                continue

            fs_mean = float(np.mean(r_fs_vals))
            regime_fs_means[rid] = fs_mean
            scale = fs_mean / 0.0025

            case_all_ok = r_case_ok_count == 24
            add_check(
                rid,
                "per_case_contract",
                case_all_ok,
                "" if case_all_ok else f"{r_case_ok_count}/24 ok; " + "; ".join(r_first_errs[:3]),
                {"cases_passed": r_case_ok_count, "cases_total": 24, "fs_mean": round(fs_mean, 6)},
            )
            if not case_all_ok:
                all_ok = False

            rmean = {m: float(np.mean(r_metrics[m])) for m in METRICS}
            regime_metric_means[rid] = rmean
            for m in METRICS:
                ceil = REGIME_BASE_CEILINGS[m] * scale
                val = rmean[m]
                passed = math.isfinite(val) and (val <= ceil)
                if not passed:
                    all_ok = False
                hdr = (1.0 - val / ceil) * 100.0 if (math.isfinite(val) and ceil > 0) else -999.0
                add_check(
                    rid,
                    f"ceiling:{m}",
                    passed,
                    f"val={val:.6f} ceil={ceil:.6f} headroom={hdr:+.1f}%",
                    {"value": val, "ceiling": ceil, "headroom_pct": round(hdr, 2)},
                )

        # Cleanly close main worker
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            try:
                if proc.stderr:
                    worker_stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-2000:]
            except Exception:
                pass
            if proc.returncode not in (0, None) and worker_failed_exc is None:
                worker_failed_exc = f"worker exited with code {proc.returncode}"
                all_ok = False
            proc = None

        # Phase 3: Pooled ceilings (unscaled arithmetic mean of the 12 regime means)
        if len(regime_metric_means) == 12:
            pooled_summary = {}
            for m in METRICS:
                pval = float(np.mean([regime_metric_means[cfg["id"]][m] for cfg in REGIMES]))
                pceil = POOLED_CEILINGS[m]
                passed = math.isfinite(pval) and (pval <= pceil)
                if not passed:
                    all_ok = False
                hdr = (1.0 - pval / pceil) * 100.0 if math.isfinite(pval) else -999.0
                pooled_summary[m] = {"value": pval, "ceiling": pceil, "headroom_pct": round(hdr, 2)}
                add_check(
                    "pooled_scoring",
                    f"pooled:{m}",
                    passed,
                    f"val={pval:.6f} ceil={pceil:.6f} headroom={hdr:+.1f}%",
                    {"value": pval, "ceiling": pceil, "headroom_pct": round(hdr, 2)},
                )
        else:
            pooled_summary = {}
            for m in METRICS:
                all_ok = False
                add_check("pooled_scoring", f"pooled:{m}", False, "missing regimes")

        # Phase 4: Fresh isolated worker reverse-order check (verifies no cross-case state)
        if worker_failed_exc is None and len(fresh_samples) == 2:
            proc2 = spawn_worker()
            try:
                for label, case, truth in reversed(fresh_samples):
                    c_args, c_K, c_D, c_A, c_V = run_case_on_worker(proc2, case, deadline)
                    rss = read_proc_rss_bytes(proc2.pid)
                    if rss > peak_rss_bytes:
                        peak_rss_bytes = rss
                    ok, errs, mets = evaluate_outputs(case, truth, c_args, c_K, c_D, c_A, c_V)
                    if not ok:
                        all_ok = False
                    add_check(
                        "fresh_isolation",
                        f"reverse_fresh:{label}",
                        ok,
                        "" if ok else "; ".join(errs[:3]),
                        {"delay_rms": round(mets["delay_rms"], 6), "log_tx_rms": round(mets["log_tx_rms"], 6)},
                    )
            except Exception as exc:
                all_ok = False
                add_check("fresh_isolation", "reverse_fresh_worker", False, f"{type(exc).__name__}: {exc}")
            finally:
                try:
                    if proc2.stdin:
                        proc2.stdin.close()
                    proc2.wait(timeout=10)
                except Exception:
                    proc2.kill()
                    proc2.wait(timeout=5)
        else:
            all_ok = False
            add_check("fresh_isolation", "reverse_fresh_worker", False, "skipped due to main worker failure")

        # Phase 5: Resource budget check (<= 3 GiB RAM)
        rss_ok = peak_rss_bytes <= MAX_RSS_BYTES
        if not rss_ok:
            all_ok = False
        add_check(
            "resource_budget",
            "peak_rss_le_3gib",
            rss_ok,
            f"peak_rss={peak_rss_bytes / (1024 ** 2):.1f} MiB (limit 3072.0 MiB)",
            {"peak_rss_mib": round(peak_rss_bytes / (1024 ** 2), 2)},
        )

        # Final reward
        reward = 1.0 if (all_ok and passed_checks == total_checks and total_checks > 0) else 0.0
        results = {
            "counts": {
                "total": total_checks,
                "pass": passed_checks,
                "fail": total_checks - passed_checks,
            },
            "reward": reward,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "peak_rss_mib": round(peak_rss_bytes / (1024 ** 2), 2),
            "mean_fs_mpa": round(float(np.mean(list(regime_fs_means.values()))), 6) if regime_fs_means else None,
            "pooled": pooled_summary,
            "families": families,
            "cases": cases_log,
        }
        if worker_stderr_tail:
            results["worker_stderr_tail"] = worker_stderr_tail
        write_outputs(results, reward)
        return 0

    except Exception as exc:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        add_check("verifier_internal", "unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        results = {
            "counts": {"total": total_checks, "pass": passed_checks, "fail": total_checks - passed_checks},
            "reward": 0.0,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "families": families,
            "cases": cases_log,
        }
        write_outputs(results, 0.0)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
