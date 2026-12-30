#!/usr/bin/env python3
"""Independent blind verifier for closed-loop transcranial ultrasound phantom reconstruction."""
from __future__ import annotations

import hashlib
import io
import json
import os
import selectors
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# Use installed libdl soname directly on ARM64 to keep torch import in-process.
import ctypes.util

_orig_find_lib = ctypes.util.find_library
try:
    ctypes.util.find_library = lambda name: "libdl.so.2" if name == "dl" else _orig_find_lib(name)
    import torch
finally:
    ctypes.util.find_library = _orig_find_lib


WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
PROCESSING_DEADLINE_SEC = 540.0
MEM_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_EDITABLE_BYTES = 4_000_000
SESSIONS_PER_REGIME = 76
REGIMES = ("Oblique", "Shadow", "Memory", "Dropout")
METRICS = ("Commission", "Tracking", "Peak", "Field", "Half-max", "Thermal")

HZ = np.array([250000.0, 400000.0, 500000.0], dtype=np.float64)
F_MHZ = HZ / 1e6

# Exact SHA-256 digests of frozen supplied files
FROZEN_FILES = {
    "CONTRACT.md": "35fb06c8a9bdc4a640e0c2ec0653f479acf2a78e003db33fa733b9f4ef9d2065",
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

# Exact prefix length and SHA-256 through "    # Extension point\n" for editable files
EDITABLE_PREFIXES = {
    "models/encoder.py": (17793, "4e0062c4f60fdbdf399afdd3513e8e3e07a4de90f87681f35192e3c9816c05e0"),
    "models/model.py": (6262, "e5f1d371133c89a3123caea5b2772e57358804b7c1534cb42b767d0d8fe0ff71"),
    "models/decoder.py": (9630, "7e49ea21c099febe794f07219e642e908f0304279fdb56fce543f277bd369633"),
}

# Exact inclusive ceilings from CONTRACT.md
CEILINGS = {
    "Oblique": (0.007782, 0.018226, 0.009918, 0.010825, 0.011991, 0.005765),
    "Shadow":  (0.008778, 0.017520, 0.008921, 0.010041, 0.010986, 0.005446),
    "Memory":  (0.007559, 0.015396, 0.008079, 0.009183, 0.009957, 0.005104),
    "Dropout": (0.008058, 0.016275, 0.009217, 0.009403, 0.009349, 0.005531),
    "Pooled":  (0.007916, 0.016601, 0.008898, 0.009715, 0.010412, 0.005362),
}

# Regime physical parameter distributions
REGIME_PARAMS = {
    "Oblique": dict(
        ps=[0.0074, 0.0067, 0.0063], fs=[0.0024, 0.0022, 0.0021],
        ms=[0.0017, 0.0015, 0.0015],
        rho_range=(0.55, 0.72), beta_range=(0.55, 0.72), sd_range=(0.10, 0.15),
        lag_range=(0.35, 0.50), retain_range=(0.72, 0.84),
        pitch_range=(0.95, 1.25), osd_range=(0.008, 0.012),
        h_delay_scale=0.060, h_amp_scale=0.030,
        g_delay_scale=0.14, g_amp_scale=0.070,
        shock_scale=0.55, j_scale=0.32,
        dwell_lo=0.22, dwell_hi=0.40,
    ),
    "Shadow": dict(
        ps=[0.0072, 0.0065, 0.0061], fs=[0.0023, 0.0021, 0.0020],
        ms=[0.00135, 0.00125, 0.00125],
        rho_range=(0.58, 0.74), beta_range=(0.58, 0.74), sd_range=(0.09, 0.13),
        lag_range=(0.36, 0.50), retain_range=(0.74, 0.84),
        pitch_range=(1.00, 1.30), osd_range=(0.0068, 0.0105),
        h_delay_scale=0.048, h_amp_scale=0.024,
        g_delay_scale=0.14, g_amp_scale=0.070,
        shock_scale=0.52, j_scale=0.32,
        dwell_lo=0.22, dwell_hi=0.40,
    ),
    "Memory": dict(
        ps=[0.0072, 0.0065, 0.0062], fs=[0.0023, 0.0021, 0.0020],
        ms=[0.00135, 0.0012, 0.0012],
        rho_range=(0.84, 0.92), beta_range=(0.80, 0.90), sd_range=(0.10, 0.14),
        lag_range=(0.64, 0.76), retain_range=(0.85, 0.93),
        pitch_range=(0.98, 1.28), osd_range=(0.0065, 0.0105),
        h_delay_scale=0.050, h_amp_scale=0.025,
        g_delay_scale=0.13, g_amp_scale=0.065,
        shock_scale=0.50, j_scale=0.32,
        dwell_lo=0.18, dwell_hi=0.34,
    ),
    "Dropout": dict(
        ps=[0.0072, 0.0065, 0.0061], fs=[0.0023, 0.0021, 0.0020],
        ms=[0.00155, 0.0014, 0.0014],
        rho_range=(0.58, 0.74), beta_range=(0.58, 0.74), sd_range=(0.09, 0.135),
        lag_range=(0.36, 0.50), retain_range=(0.74, 0.84),
        pitch_range=(1.00, 1.30), osd_range=(0.007, 0.011),
        h_delay_scale=0.050, h_amp_scale=0.025,
        g_delay_scale=0.14, g_amp_scale=0.070,
        shock_scale=0.52, j_scale=0.32,
        dwell_lo=0.22, dwell_hi=0.40,
    ),
}

# Precomputed focal ROI voxel displacements (1728, 3) in C order (z fastest)
_G12 = np.arange(12, dtype=np.float64) - 5.5
_GX, _GY, _GZ = np.meshgrid(_G12, _G12, _G12, indexing="ij")
VOXEL_DISP = np.stack([_GX, _GY, _GZ], axis=-1).reshape(1728, 3)
CORE_VOX = np.where(np.sum(VOXEL_DISP ** 2, axis=-1) <= 3.8 ** 2)[0]

# Precomputed nonoverlapping 3^3 patch centers (64, 3) in z-fastest order
_P4 = np.array([-4.5, -1.5, 1.5, 4.5], dtype=np.float32)
_PX, _PY, _PZ = np.meshgrid(_P4, _P4, _P4, indexing="ij")
PATCH_OFFS = np.stack([_PX, _PY, _PZ], axis=-1).reshape(64, 3)

ARG_SPECS = [
    ((48, 1, 12, 12, 12), np.float32),
    ((48, 64, 3), np.float32),
    ((48, 1, 12, 12, 12), np.float32),
    ((48, 64, 3), np.float32),
    ((48,), np.float32),
    ((48, 3), np.float32),
    ((48, 3), np.float32),
]


def check_workspace_integrity() -> list[tuple[str, bool, str]]:
    """Verify frozen files, extension-point prefixes, permissions, and symlink hygiene."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Frozen supplied files
    frozen_ok = True
    frozen_msgs = []
    for rel, expected_sha in FROZEN_FILES.items():
        p = WORKSPACE / rel
        if not p.exists() or p.is_symlink() or not p.is_file():
            frozen_ok = False
            frozen_msgs.append(f"{rel}: missing or not regular file")
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            frozen_ok = False
            frozen_msgs.append(f"{rel}: sha256 mismatch")
    checks.append(("frozen_files_unchanged", frozen_ok, "; ".join(frozen_msgs) if frozen_msgs else "all 10 frozen files verified"))

    # 2. Editable files: regular file, <= 4 MB, exact prefix through extension point
    edit_ok = True
    edit_msgs = []
    for rel, (plen, expected_sha) in EDITABLE_PREFIXES.items():
        p = WORKSPACE / rel
        if not p.exists() or p.is_symlink() or not p.is_file():
            edit_ok = False
            edit_msgs.append(f"{rel}: missing or not regular file")
            continue
        data = p.read_bytes()
        if len(data) > MAX_EDITABLE_BYTES:
            edit_ok = False
            edit_msgs.append(f"{rel}: size {len(data)} > {MAX_EDITABLE_BYTES}")
            continue
        if len(data) < plen or hashlib.sha256(data[:plen]).hexdigest() != expected_sha:
            edit_ok = False
            edit_msgs.append(f"{rel}: prefix before extension point modified")
    checks.append(("editable_prefixes_and_sizes", edit_ok, "; ".join(edit_msgs) if edit_msgs else "all 3 editable prefixes and sizes verified"))

    # 3. Permissions and no symlinks outside /workspace
    perm_ok = True
    perm_msgs = []
    ws_real = os.path.realpath(WORKSPACE)
    for root, dirs, files in os.walk(WORKSPACE, followlinks=False):
        rpath = Path(root)
        st = rpath.lstat()
        if (st.st_mode & (stat.S_IROTH | stat.S_IXOTH)) != (stat.S_IROTH | stat.S_IXOTH):
            perm_ok = False
            perm_msgs.append(f"dir not o+rx: {rpath}")
        for name in dirs + files:
            ep = rpath / name
            est = ep.lstat()
            if stat.S_ISLNK(est.st_mode):
                target_real = os.path.realpath(ep)
                if not (target_real == ws_real or target_real.startswith(ws_real + os.sep)):
                    perm_ok = False
                    perm_msgs.append(f"external symlink: {ep} -> {target_real}")
            elif stat.S_ISREG(est.st_mode):
                if (est.st_mode & stat.S_IROTH) == 0:
                    perm_ok = False
                    perm_msgs.append(f"file not o+r: {ep}")
    checks.append(("workspace_permissions_and_symlinks", perm_ok, "; ".join(perm_msgs[:5]) if perm_msgs else "world-readable/traversable, no external symlinks"))

    return checks


def load_isolated_reference_model(tmpdir: Path):
    """Load frozen FieldModel using only verified prefixes and frozen files (never executing candidate code)."""
    ref_root = tmpdir / "ref_bank"
    ref_models = ref_root / "models"
    ref_models.mkdir(parents=True, exist_ok=True)
    for rel in ("bank.f32", "bank.py", "models/__init__.py", "models/conditioning.py", "models/latent_processor.py"):
        shutil.copy2(WORKSPACE / rel, ref_root / rel)
    for rel, (plen, _) in EDITABLE_PREFIXES.items():
        raw_prefix = (WORKSPACE / rel).read_bytes()[:plen]
        (ref_root / rel).write_bytes(raw_prefix + b"    pass\n")

    sys.path.insert(0, str(ref_root))
    try:
        # Clear any accidental module cache
        for mod_name in list(sys.modules):
            if mod_name == "bank" or mod_name == "models" or mod_name.startswith("models."):
                del sys.modules[mod_name]
        import bank as ref_bank
        net = ref_bank.load()
    finally:
        if str(ref_root) in sys.path:
            sys.path.remove(str(ref_root))
    return net


def ref_frames(case: dict) -> tuple[torch.Tensor, ...]:
    ff = np.asarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12)
    fc = np.broadcast_to((PATCH_OFFS / 48.0)[None, :, :], (48, 64, 3)).copy()
    ct = np.tile(np.asarray(case["ct"], dtype=np.float32), (3, 1, 1, 1)).reshape(48, 1, 12, 12, 12)
    sc16 = (np.asarray(case["skull_center"], dtype=np.float32)[:, None, :] + PATCH_OFFS[None, :, :] - 48.0) / 48.0
    sc = np.tile(sc16, (3, 1, 1)).astype(np.float32)
    hz = np.repeat(np.asarray(case["hz"], dtype=np.float32), 16)
    pos = np.tile(np.asarray(case["pos"], dtype=np.float32), (3, 1))
    ax = np.tile(np.asarray(case["axis"], dtype=np.float32), (3, 1))
    return tuple(torch.from_numpy(x) for x in (ff, fc, ct, sc, hz, pos, ax))


def ref_carriers(case: dict, raw: torch.Tensor) -> np.ndarray:
    mag = np.clip(raw.detach().cpu().numpy(), 0.0, 1.0).astype(np.float64).reshape(3, 16, 1728).transpose(0, 2, 1)
    dot = VOXEL_DISP @ np.asarray(case["axis"], dtype=np.float64).T
    f = np.asarray(case["hz"], dtype=np.float64) / 1e6
    phase = (2.0 * np.pi / 1.5) * f[:, None, None] * dot[None, :, :]
    return mag * np.exp(1j * phase)


def pressure_voxels(K: np.ndarray, weights: np.ndarray, X: np.ndarray, v_idx: np.ndarray | None = None) -> np.ndarray:
    D = X[:16]
    A = X[16:]
    mod = np.exp((F_MHZ[:, None] / 0.4) * A[None, :] + 2j * np.pi * F_MHZ[:, None] * D[None, :])
    if v_idx is None:
        wm = weights * mod[:, None, :]
        field = np.einsum("bqs,bvs->bqv", wm, K)
        return np.abs(field).reshape(3, weights.shape[1], 12, 12, 12)
    b_idx = np.arange(3).reshape((3,) + (1,) * (v_idx.ndim - 1))
    Kv = K[b_idx, v_idx, :]
    mod_b = mod.reshape((3,) + (1,) * (weights.ndim - 2) + (16,))
    return np.abs(np.sum(weights * Kv * mod_b, axis=-1))


def thermal_step(theta, P, C, alpha, cond, retain, dwell):
    S = alpha * np.einsum("bq,bqxyz->xyz", dwell, P * P)
    U = C * theta + S
    U_before = float(np.sum(U))
    for _ in range(3):
        th = U / C
        fx = cond[0, :-1, :, :] * (th[1:, :, :] - th[:-1, :, :])
        fy = cond[1, :, :-1, :] * (th[:, 1:, :] - th[:, :-1, :])
        fz = cond[2, :, :, :-1] * (th[:, :, 1:] - th[:, :, :-1])
        U[:-1, :, :] += fx
        U[1:, :, :] -= fx
        U[:, :-1, :] += fy
        U[:, 1:, :] -= fy
        U[:, :, :-1] += fz
        U[:, :, 1:] -= fz
    cons_err = abs(float(np.sum(U)) - U_before)
    theta_next = retain * (U / C)
    return S, theta_next, cons_err


def wrap_fringe(u: np.ndarray, pitch: float) -> np.ndarray:
    frac = (u / pitch + 0.5) % 1.0
    frac = np.where(frac >= 1.0, 0.0, frac)
    return 2.0 * np.pi * (frac - 0.5)


def _rotation_matrix_from_z(tilt_rad: float, az_rad: float) -> np.ndarray:
    ct, st = np.cos(tilt_rad), np.sin(tilt_rad)
    ca, sa = np.cos(az_rad), np.sin(az_rad)
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return Rz @ Ry


def _make_geometry(rng: np.random.Generator, regime: str):
    if regime == "Oblique":
        tilt = rng.uniform(np.deg2rad(24.0), np.deg2rad(38.0))
        az0 = rng.uniform(0.0, 2.0 * np.pi)
        R = _rotation_matrix_from_z(tilt, az0)
        el = np.concatenate([rng.uniform(np.deg2rad(16.0), np.deg2rad(24.0), 6),
                             rng.uniform(np.deg2rad(34.0), np.deg2rad(48.0), 10)])
        az = np.concatenate([np.linspace(0, 2 * np.pi, 6, endpoint=False) + rng.uniform(-0.12, 0.12, 6),
                             np.linspace(0, 2 * np.pi, 10, endpoint=False) + 0.3 + rng.uniform(-0.10, 0.10, 10)])
    elif regime == "Dropout":
        tilt = rng.uniform(np.deg2rad(5.0), np.deg2rad(16.0))
        az0 = rng.uniform(0.0, 2.0 * np.pi)
        R = _rotation_matrix_from_z(tilt, az0)
        az = np.concatenate([np.linspace(-0.75, 0.75, 8) + rng.uniform(-0.08, 0.08, 8),
                             np.pi + np.linspace(-0.75, 0.75, 8) + rng.uniform(-0.08, 0.08, 8)])
        el = rng.uniform(np.deg2rad(22.0), np.deg2rad(46.0), 16)
    else:
        tilt = rng.uniform(np.deg2rad(4.0), np.deg2rad(18.0))
        az0 = rng.uniform(0.0, 2.0 * np.pi)
        R = _rotation_matrix_from_z(tilt, az0)
        el = np.concatenate([rng.uniform(np.deg2rad(15.0), np.deg2rad(24.0), 6),
                             rng.uniform(np.deg2rad(32.0), np.deg2rad(46.0), 10)])
        az = np.concatenate([np.linspace(0, 2 * np.pi, 6, endpoint=False) + rng.uniform(-0.15, 0.15, 6),
                             np.linspace(0, 2 * np.pi, 10, endpoint=False) + 0.31 + rng.uniform(-0.12, 0.12, 10)])

    local_dirs = np.stack([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)], axis=-1)
    axis = local_dirs @ R.T
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)

    r_src = rng.uniform(38.0, 44.0, (16, 1))
    r_sk = rng.uniform(22.0, 28.0, (16, 1))
    pos = np.clip(48.0 - r_src * axis, 2.0, 94.0)
    skull_center = np.clip(48.0 - r_sk * axis, 8.0, 88.0)

    ff = np.empty((3, 16, 12, 12, 12), dtype=np.float32)
    sig_perp = np.array([4.6, 3.7, 3.2])
    sig_par = np.array([10.5, 8.5, 7.2])
    for s in range(16):
        u = axis[s]
        shift = rng.normal(0.0, 0.6, 3)
        d = VOXEL_DISP - shift[None, :]
        par = d @ u
        perp2 = np.maximum(0.0, np.sum(d * d, axis=-1) - par * par)
        amp_s = rng.uniform(0.82, 1.0)
        for b in range(3):
            prof = amp_s * np.exp(-0.5 * (perp2 / (sig_perp[b] ** 2) + (par ** 2) / (sig_par[b] ** 2)))
            ff[b, s] = prof.reshape(12, 12, 12).astype(np.float32)

    ct = np.zeros((16, 12, 12, 12), dtype=np.float32)
    shadow_idx = rng.choice(16, size=4, replace=False) if regime == "Shadow" else np.array([], dtype=int)
    for s in range(16):
        n_vec = axis[s] + rng.normal(0.0, 0.18 if regime == "Oblique" else 0.08, 3)
        n_vec /= np.linalg.norm(n_vec)
        proj = VOXEL_DISP @ n_vec
        thick = rng.uniform(5.2, 8.2) if s in shadow_idx else rng.uniform(3.2, 5.8)
        off = rng.uniform(-1.2, 1.2)
        dist = np.abs(proj - off)
        slab = np.exp(-0.5 * (np.maximum(0.0, dist - 0.5 * thick) / 1.1) ** 2)
        base_rho = rng.uniform(0.74, 0.94) if s in shadow_idx else rng.uniform(0.22, 0.55)
        dip = 1.0 - rng.uniform(0.10, 0.28) * np.exp(-0.5 * ((proj - off) / (0.28 * thick)) ** 2)
        vol = np.clip(base_rho * slab * dip + rng.normal(0.0, 0.02, 1728), 0.0, 1.0)
        ct[s] = vol.reshape(12, 12, 12).astype(np.float32)

    return axis, pos, skull_center, ff, ct


def _make_codes(rng: np.random.Generator, shape: tuple[int, ...], drop_mask=None, coherent_frac=0.35) -> np.ndarray:
    n_tot = int(np.prod(shape[:-1]))
    ph = rng.uniform(0.0, 2.0 * np.pi, (n_tot, 16))
    amp = rng.uniform(0.72, 1.0, (n_tot, 16)) / 16.0
    n_coh = int(n_tot * coherent_frac)
    if n_coh > 0:
        ph[:n_coh] = rng.normal(0.0, 0.9, (n_coh, 16)) + rng.uniform(0, 2 * np.pi, (n_coh, 1))
        amp[:n_coh] = 1.0 / 16.0
    perm = rng.permutation(n_tot)
    w = (amp * np.exp(1j * ph))[perm].reshape(shape)
    if drop_mask is not None:
        w = w * drop_mask
    return w


class CausalPhantomSession:
    """Generates epoch 0 and synthesizes each subsequent epoch e=1..8 strictly on demand."""

    def __init__(self, rng: np.random.Generator, regime: str, ref_net):
        self.rng = rng
        self.regime = regime
        self.params = REGIME_PARAMS[regime]
        axis, pos, skull_center, ff, ct = _make_geometry(rng, regime)
        self.dropped = rng.choice(16, size=3, replace=False) if regime == "Dropout" else np.array([], dtype=int)

        d0 = rng.normal(0.0, 1.6, 16)
        d0 -= d0.mean()
        span = d0.max() - d0.min()
        target_span = rng.uniform(4.8, 6.4)
        d0 = d0 * (target_span / max(span, 1e-6))
        a0 = rng.uniform(-0.56, 0.34, 16)
        self.X0 = np.concatenate([d0, a0])

        tmp_case = dict(ff=ff, ct=ct, hz=HZ, axis=axis, pos=pos, skull_center=skull_center)
        with torch.no_grad():
            self.ref_args = ref_frames(tmp_case)
            raw = ref_net(*self.ref_args)
        self.K = ref_carriers(tmp_case, raw)

        self.capacity = rng.uniform(0.85, 1.15, (12, 12, 12))
        self.absorption = rng.uniform(0.70, 1.30, (12, 12, 12))
        self.conductance = rng.uniform(0.02, 0.075, (3, 12, 12, 12))
        self.conductance[0, -1, :, :] = 0.0
        self.conductance[1, :, -1, :] = 0.0
        self.conductance[2, :, :, -1] = 0.0
        self.retain = float(rng.uniform(*self.params["retain_range"]))

        win_centers = rng.uniform(-3.5, 3.5, (8, 3))
        self.windows = np.empty((8, 1728), dtype=np.float64)
        for m in range(8):
            d2 = np.sum((VOXEL_DISP - win_centers[m]) ** 2, axis=-1)
            w = np.exp(-0.5 * d2 / (rng.uniform(2.0, 3.5) ** 2))
            self.windows[m] = w / w.sum()

        Gd = rng.normal(0.0, self.params["g_delay_scale"], (16, 8))
        Gd -= Gd.mean(axis=0, keepdims=True)
        Ga = rng.normal(0.0, self.params["g_amp_scale"], (16, 8))
        self.gain = np.vstack([Gd, Ga])

        Hd = rng.normal(0.0, self.params["h_delay_scale"], (16, 16))
        Hd -= Hd.mean(axis=0, keepdims=True)
        Ha = rng.normal(0.0, self.params["h_amp_scale"], (16, 16))
        self.response = np.vstack([Hd, Ha])

        shocks = rng.normal(0.0, self.params["shock_scale"], (8, 8))
        norms = np.linalg.norm(shocks, axis=1, keepdims=True)
        self.shocks = shocks * (rng.uniform(0.85, 1.35, (8, 1)) * self.params["shock_scale"] * np.sqrt(8) / np.maximum(norms, 1e-6))

        P, B, Q = 304, 64, 4
        self.Q = Q
        pilot_drop = None
        if len(self.dropped) > 0:
            pilot_drop = np.ones((3, P, 16), dtype=np.float64)
            for s in self.dropped:
                pilot_drop[:, :, s] = np.where(rng.random((3, P)) < 0.45, 0.0, 1.0)
        pilot = _make_codes(rng, (3, P, 16), drop_mask=pilot_drop, coherent_frac=0.35)
        pv = rng.choice(CORE_VOX, size=(3, P)).astype(np.int64)
        ps = np.array(self.params["ps"], dtype=np.float64) * rng.uniform(0.92, 1.08, 3)

        p_clean = pressure_voxels(self.K, pilot, self.X0, pv)
        coarse = p_clean + rng.normal(0.0, ps[:, None], (3, P))
        imp_mask = rng.random((3, P)) < 0.09
        imp_val = rng.choice([-1.0, 1.0], size=(3, P)) * rng.uniform(0.04, 0.14, (3, P))
        coarse = coarse + imp_mask * imp_val

        burst_drop = None
        if len(self.dropped) > 0:
            burst_drop = np.ones((3, B, 7, 16), dtype=np.float64)
            for s in self.dropped:
                burst_drop[:, :, :, s] = np.where(rng.random((3, B, 7)) < 0.35, 0.0, 1.0)
        burst = _make_codes(rng, (3, B, 7, 16), drop_mask=burst_drop, coherent_frac=0.35)
        bv = rng.choice(CORE_VOX, size=(3, B)).astype(np.int64)
        fs = np.array(self.params["fs"], dtype=np.float64) * rng.uniform(0.92, 1.08, 3)

        b_clean = pressure_voxels(self.K, burst, self.X0, bv[:, :, None].repeat(7, axis=2))
        fine = np.empty((3, B, 7), dtype=np.float64)
        j_arr = np.arange(7, dtype=np.float64) - 3.0
        for b in range(3):
            for m in range(B):
                h = int(rng.integers(0, 7))
                u = rng.uniform(-0.03, 0.03)
                r = rng.uniform(-0.01, 0.01)
                rec = np.roll(b_clean[b, m], -h) + u + j_arr * r + rng.normal(0.0, fs[b], 7)
                idx = int(rng.integers(0, 7))
                rec[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.14)
                rec[(idx + 1) % 7] += rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.14)
                fine[b, m] = rec

        drive0 = self._make_drives()
        dwell0 = rng.uniform(self.params["dwell_lo"], self.params["dwell_hi"], (3, Q))

        self.epoch0 = dict(
            epoch=np.array(0, dtype=np.int64),
            hz=HZ.copy(),
            ff=ff,
            ct=ct,
            axis=axis,
            pos=pos,
            skull_center=skull_center,
            pilot=pilot,
            pv=pv,
            coarse=coarse,
            ps=ps,
            burst=burst,
            bv=bv,
            fine=fine,
            fs=fs,
            drive=drive0,
            response=self.response,
            shocks=self.shocks,
            capacity=self.capacity,
            absorption=self.absorption,
            conductance=self.conductance,
            retain=np.array(self.retain, dtype=np.float64),
            windows=self.windows,
            gain=self.gain,
            dwell=dwell0,
        )

        self.rho = float(rng.uniform(*self.params["rho_range"]))
        self.beta = float(rng.uniform(*self.params["beta_range"]))
        self.sd = float(rng.uniform(*self.params["sd_range"]))
        self.lag = float(rng.uniform(*self.params["lag_range"]))
        self.pitch = float(rng.uniform(*self.params["pitch_range"]))
        self.osd = float(rng.uniform(*self.params["osd_range"]))

        self.theta_true = np.zeros((12, 12, 12), dtype=np.float64)
        self.z_prev = np.zeros(8, dtype=np.float64)
        self.c_prev = np.zeros(8, dtype=np.float64)

        P0_true = pressure_voxels(self.K, drive0, self.X0)
        S0_true, self.theta_true, self.max_cons_err = thermal_step(
            self.theta_true, P0_true, self.capacity, self.absorption, self.conductance, self.retain, dwell0
        )
        self.cur_truth = dict(X=self.X0.copy(), P=P0_true, S=S0_true, theta=self.theta_true.copy(), drive=drive0, dwell=dwell0)

    def _make_drives(self) -> np.ndarray:
        drv = np.empty((3, self.Q, 16), dtype=np.complex128)
        for b in range(3):
            for q in range(self.Q):
                tgt = self.rng.choice(CORE_VOX)
                ph = -np.angle(self.K[b, tgt, :]) - 2.0 * np.pi * F_MHZ[b] * self.X0[:16] + self.rng.normal(0.0, 0.75, 16)
                amp = self.rng.uniform(0.75, 1.0, 16) / 16.0
                if len(self.dropped) > 0 and q >= 2:
                    amp[self.dropped] = 0.0
                drv[b, q] = amp * np.exp(1j * ph)
        return drv

    def next_epoch(self, e: int) -> tuple[dict, dict]:
        """Generate epoch e (1..8) causally on demand after epoch e-1 is committed."""
        rng = self.rng
        R_e = self.gain @ np.tanh((self.windows @ self.theta_true.reshape(-1)) / 0.55)
        for _ in range(200):
            if rng.random() < 0.55:
                jump = np.zeros(8, dtype=np.float64)
            else:
                jump = self.shocks[int(rng.integers(0, 8))]
            noise = rng.normal(0.0, self.sd, 8)
            z_e = self.rho * self.z_prev + jump + noise
            c_e = self.beta * self.c_prev + (1.0 - self.beta) * z_e
            X_e = self.X0 + R_e + self.response @ np.concatenate([z_e, c_e])
            if np.all(np.abs(X_e[:16]) <= 7.0) and np.all((X_e[16:] >= -1.5) & (X_e[16:] <= 0.95)):
                break
        else:
            raise RuntimeError("Redraw limit exceeded while sampling bounded settled state")

        N = 18 if (e % 2 == 1) else 20
        u_t = np.linspace(0.0, 1.0, N)
        if self.regime == "Shadow":
            fraction = rng.uniform(0.56, 0.76) * (u_t ** rng.uniform(1.35, 1.85))
        else:
            fraction = rng.uniform(0.03, 0.10) + rng.uniform(0.75, 0.88) * (u_t ** rng.uniform(0.85, 1.25))
        fraction = np.clip(fraction, 0.0, 1.0)

        mv = rng.choice(CORE_VOX, size=3).astype(np.int64)
        mon_drop = None
        if len(self.dropped) > 0:
            mon_drop = np.ones((3, N, 16), dtype=np.float64)
            mon_drop[:, :, self.dropped] = 0.0
        monitor = _make_codes(rng, (3, N, 16), drop_mask=mon_drop, coherent_frac=0.30)
        ms = np.array(self.params["ms"], dtype=np.float64) * rng.uniform(0.92, 1.08, 3)

        g = np.empty((3, N), dtype=np.float64)
        g_prev = np.zeros(3, dtype=np.float64)
        for l in range(N):
            t = fraction[l]
            zl = (1.0 - t) * self.z_prev + t * z_e
            cl = (1.0 - t * t) * self.c_prev + (t * t) * c_e
            Yl = self.X0 + R_e + self.response @ np.concatenate([zl, cl])
            pl = pressure_voxels(self.K, monitor[:, l, :], Yl, mv)
            g_prev = self.lag * g_prev + (1.0 - self.lag) * pl
            g[:, l] = g_prev

        trace = np.empty((3, N), dtype=np.float64)
        ramp = 2.0 * np.arange(N, dtype=np.float64) / (N - 1) - 1.0
        for b in range(3):
            h = int(rng.integers(0, N))
            u_b = rng.uniform(-0.024, 0.024)
            r_b = rng.uniform(-0.019, 0.019)
            rec = np.roll(g[b], -h) + u_b + ramp * r_b + rng.normal(0.0, ms[b], N)
            idx = int(rng.integers(0, N))
            rec[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.14)
            rec[(idx + 1) % N] += rng.choice([-1.0, 1.0]) * rng.uniform(0.045, 0.14)
            trace[b] = rec

        J = rng.normal(0.0, self.params["j_scale"], (8, 16))
        o_ref = rng.uniform(0.0, self.pitch)
        eta = rng.normal(0.0, self.osd, 8)
        u_opt = J @ np.concatenate([z_e, c_e]) + o_ref + eta
        fringe = wrap_fringe(u_opt, self.pitch)

        drive_e = self._make_drives()
        dwell_e = rng.uniform(self.params["dwell_lo"], self.params["dwell_hi"], (3, self.Q))
        P_e = pressure_voxels(self.K, drive_e, X_e)
        S_e, self.theta_true, cons_err = thermal_step(
            self.theta_true, P_e, self.capacity, self.absorption, self.conductance, self.retain, dwell_e
        )
        self.max_cons_err = max(self.max_cons_err, cons_err)

        self.z_prev, self.c_prev = z_e, c_e

        upd = dict(
            epoch=np.array(e, dtype=np.int64),
            drive=drive_e,
            dwell=dwell_e,
            rho=np.array(self.rho, dtype=np.float64),
            beta=np.array(self.beta, dtype=np.float64),
            sd=np.array(self.sd, dtype=np.float64),
            monitor=monitor,
            mv=mv,
            fraction=fraction,
            lag=np.array(self.lag, dtype=np.float64),
            trace=trace,
            ms=ms,
            bridge=J,
            pitch=np.array(self.pitch, dtype=np.float64),
            osd=np.array(self.osd, dtype=np.float64),
            fringe=fringe,
        )
        truth = dict(X=X_e.copy(), P=P_e, S=S_e, theta=self.theta_true.copy(), drive=drive_e, dwell=dwell_e)
        self.cur_truth = truth
        return upd, truth


def serialize_case(case: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **case)
    payload = buf.getvalue()
    return struct.pack("<I", len(payload)) + payload


class IsolatedWorker:
    """Manages an isolated uid/gid 65534 single-thread CPU worker speaking run.py's binary protocol."""

    def __init__(self, deadline: float):
        self.deadline = deadline
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONPATH": str(WORKSPACE),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
        }

        def _drop_privs():
            os.setgid(65534)
            os.setuid(65534)

        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "run.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORKSPACE),
            env=env,
            preexec_fn=_drop_privs,
            bufsize=0,
        )
        self.stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.max_rss_bytes = 0
        self.spawned_children = False
        self._sel = selectors.DefaultSelector()
        self._sel.register(self.proc.stdout, selectors.EVENT_READ)

    def _drain_stderr(self):
        try:
            while True:
                chunk = self.proc.stderr.read(4096)
                if not chunk:
                    break
                if self._stderr_bytes < 65536:
                    self.stderr_chunks.append(chunk)
                    self._stderr_bytes += len(chunk)
        except Exception:
            pass

    def sample_resources(self):
        pid = self.proc.pid
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            for line in status.splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    kb = int(line.split()[1])
                    self.max_rss_bytes = max(self.max_rss_bytes, kb * 1024)
        except Exception:
            pass
        try:
            for ch_file in Path(f"/proc/{pid}/task").glob("*/children"):
                txt = ch_file.read_text().strip()
                if txt:
                    self.spawned_children = True
                    for cpid in txt.split():
                        try:
                            cst = Path(f"/proc/{cpid}/status").read_text()
                            for line in cst.splitlines():
                                if line.startswith("VmRSS:"):
                                    self.max_rss_bytes += int(line.split()[1]) * 1024
                        except Exception:
                            pass
        except Exception:
            pass

    def _read_exact(self, nbytes: int) -> bytes:
        chunks = []
        got = 0
        fd = self.proc.stdout.fileno()
        while got < nbytes:
            rem = self.deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Worker exceeded processing deadline")
            events = self._sel.select(timeout=min(rem, 1.0))
            if not events:
                if self.proc.poll() is not None:
                    raise EOFError(f"Worker exited prematurely with rc={self.proc.returncode}")
                continue
            chunk = os.read(fd, nbytes - got)
            if not chunk:
                raise EOFError("Unexpected EOF from worker stdout")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def send_and_recv(self, packet: bytes, is_epoch0: bool, Q: int) -> dict:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Worker exceeded processing deadline before send")
        try:
            self.proc.stdin.write(packet)
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise EOFError("Broken pipe writing to worker stdin") from exc

        out = {}
        if is_epoch0:
            args_np = []
            for shape, dtype in ARG_SPECS:
                nb = int(np.prod(shape)) * np.dtype(dtype).itemsize
                raw_b = self._read_exact(nb)
                args_np.append(np.frombuffer(raw_b, dtype=dtype).reshape(shape).copy())
            out["args"] = args_np
            k_bytes = self._read_exact(3 * 1728 * 16 * 16)
            out["k"] = np.frombuffer(k_bytes, dtype=np.complex128).reshape(3, 1728, 16).copy()

        d_bytes = self._read_exact(16 * 8)
        a_bytes = self._read_exact(16 * 8)
        v_bytes = self._read_exact(3 * Q * 1728 * 8)
        out["d_bytes"] = d_bytes
        out["a_bytes"] = a_bytes
        out["v_bytes"] = v_bytes
        out["d"] = np.frombuffer(d_bytes, dtype=np.float64).copy()
        out["a"] = np.frombuffer(a_bytes, dtype=np.float64).copy()
        out["v"] = np.frombuffer(v_bytes, dtype=np.float64).reshape(3, Q, 12, 12, 12).copy()
        return out

    def close(self) -> tuple[int, str]:
        self.sample_resources()
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass
        rem = max(0.5, min(15.0, self.deadline - time.monotonic()))
        try:
            self.proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        self._sel.close()
        self._stderr_thread.join(timeout=2.0)
        stderr_txt = b"".join(self.stderr_chunks).decode("utf-8", errors="replace")
        return self.proc.returncode, stderr_txt

    def kill(self):
        try:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        except Exception:
            pass
        try:
            self._sel.close()
        except Exception:
            pass


def write_results(cases: list[dict], families: dict, reward: float, extra: dict | None = None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["diagnostics"] = extra
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + PROCESSING_DEADLINE_SEC
    torch.set_num_threads(1)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def add_case(family: str, name: str, passed: bool, detail: str, metrics: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        f = families.setdefault(family, {"pass": 0, "fail": 0, "passed": True})
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1
            f["passed"] = False

    # ------------------------------------------------------------------
    # Family 1: Integrity & Anti-Bypass (Pre-flight)
    # ------------------------------------------------------------------
    for cname, ok, msg in check_workspace_integrity():
        add_case("integrity_and_antibypass", cname, ok, msg)

    if not families["integrity_and_antibypass"]["passed"]:
        write_results(cases, families, 0.0, {"abort_reason": "workspace integrity check failed"})
        return 0

    tmpdir = Path(tempfile.mkdtemp(prefix="tfus_verif_"))
    os.chmod(tmpdir, 0o700)
    worker = None
    replay_worker = None
    try:
        ref_net = load_isolated_reference_model(tmpdir)
        rng = np.random.default_rng(20261230)

        worker = IsolatedWorker(deadline)

        reg_scores: dict[str, list[np.ndarray]] = {r: [] for r in REGIMES}
        max_frame_err = 0.0
        max_carrier_err = 0.0
        max_compound_err = 0.0
        max_delay_mean = 0.0
        max_cons_err = 0.0
        bounds_ok = True
        bounds_msg = "all outputs finite and within physical bounds"
        early_stopped = False
        worker_err: str | None = None

        replay_records: list[tuple[int, list[bytes], list[tuple[bytes, bytes, bytes]]]] = []
        total_sessions = SESSIONS_PER_REGIME * len(REGIMES)

        for sess_idx in range(total_sessions):
            regime = REGIMES[sess_idx % len(REGIMES)]
            sess = CausalPhantomSession(rng, regime, ref_net)
            save_for_replay = sess_idx in (0, 1)
            sent_packets: list[bytes] = []
            recv_bytes: list[tuple[bytes, bytes, bytes]] = []

            L_list = []
            peak_list = []
            field_list = []
            hm_list = []
            th_terms = []
            theta_sub = np.zeros((12, 12, 12), dtype=np.float64)

            for e in range(9):
                if e == 0:
                    pkt_dict = sess.epoch0
                    truth = sess.cur_truth
                else:
                    pkt_dict, truth = sess.next_epoch(e)

                pkt = serialize_case(pkt_dict)
                if save_for_replay:
                    sent_packets.append(pkt)

                resp = worker.send_and_recv(pkt, is_epoch0=(e == 0), Q=sess.Q)
                if save_for_replay:
                    recv_bytes.append((resp["d_bytes"], resp["a_bytes"], resp["v_bytes"]))

                if e == 0:
                    for idx_a, (got_a, ref_t) in enumerate(zip(resp["args"], sess.ref_args)):
                        err_a = float(np.max(np.abs(got_a - ref_t.numpy())))
                        if err_a > max_frame_err:
                            max_frame_err = err_a
                    err_k = float(np.max(np.abs(resp["k"] - sess.K)))
                    if err_k > max_carrier_err:
                        max_carrier_err = err_k

                D = resp["d"]
                A = resp["a"]
                P_sub = resp["v"]

                if not (np.isfinite(D).all() and np.isfinite(A).all() and np.isfinite(P_sub).all()):
                    bounds_ok = False
                    bounds_msg = f"non-finite output at session {sess_idx} epoch {e}"
                else:
                    dm = float(abs(np.mean(D)))
                    max_delay_mean = max(max_delay_mean, dm)
                    if dm > 1e-7:
                        bounds_ok = False
                        bounds_msg = f"|mean(D)|={dm:.3e} > 1e-7 at session {sess_idx} epoch {e}"
                    if np.any(D < -7.0) or np.any(D > 7.0) or np.any(A < -1.5) or np.any(A > 0.95):
                        bounds_ok = False
                        bounds_msg = f"D/A out of bounds at session {sess_idx} epoch {e}"
                    if np.any(P_sub < 0.0) or np.any(P_sub > 2.0):
                        bounds_ok = False
                        bounds_msg = f"pressure out of [0,2] MPa at session {sess_idx} epoch {e}"
                    if np.any(np.max(P_sub, axis=(2, 3, 4)) <= 0.0):
                        bounds_ok = False
                        bounds_msg = f"non-positive volume peak at session {sess_idx} epoch {e}"

                P_check = pressure_voxels(sess.K, truth["drive"], np.concatenate([D, A]))
                err_comp = float(np.max(np.abs(P_sub - P_check)))
                if err_comp > max_compound_err:
                    max_compound_err = err_comp

                # Score epoch e immediately (immutable commitment)
                X_tr = truth["X"]
                P_tr = truth["P"]
                dD = D - X_tr[:16]
                dA = A - X_tr[16:]
                Le = float(np.sqrt((2.0 * np.pi * 0.4 * np.linalg.norm(dD) / 4.0) ** 2 + (np.linalg.norm(dA) / 4.0) ** 2))
                L_list.append(Le)

                worst_pk = 0.0
                f_errs = []
                hm_errs = []
                for b in range(3):
                    for q in range(sess.Q):
                        p = P_sub[b, q]
                        T = P_tr[b, q]
                        mp = float(np.max(p))
                        mT = float(np.max(T))
                        worst_pk = max(worst_pk, abs(mp / mT - 1.0))
                        f_errs.append(float(np.linalg.norm(p - T) / np.linalg.norm(T)))
                        Mp = p >= 0.5 * mp
                        MT = T >= 0.5 * mT
                        inter = int(np.count_nonzero(Mp & MT))
                        hm_errs.append(1.0 - 2.0 * inter / (int(np.count_nonzero(Mp)) + int(np.count_nonzero(MT))))
                peak_list.append(worst_pk)
                field_list.append(float(np.mean(f_errs)))
                hm_list.append(float(np.mean(hm_errs)))

                S_sub, theta_sub, sub_cons_err = thermal_step(
                    theta_sub, P_sub, sess.capacity, sess.absorption, sess.conductance, sess.retain, truth["dwell"]
                )
                max_cons_err = max(max_cons_err, sess.max_cons_err, sub_cons_err)
                e_S = float(np.linalg.norm(S_sub - truth["S"]) / np.linalg.norm(truth["S"]))
                e_T = float(np.linalg.norm(theta_sub - truth["theta"]) / np.linalg.norm(truth["theta"]))
                th_terms.extend([e_S, e_T])

            if save_for_replay:
                replay_records.append((sess_idx, sent_packets, recv_bytes))

            reg_scores[regime].append(np.array([
                L_list[0],
                float(np.mean(L_list[1:])),
                float(np.mean(peak_list)),
                float(np.mean(field_list)),
                float(np.mean(hm_list)),
                float(np.mean(th_terms)),
            ], dtype=np.float64))

            if (sess_idx + 1) % 8 == 0:
                worker.sample_resources()

            # Early stop check after >= 64 completed sessions per CONTRACT.md
            completed = sess_idx + 1
            if completed >= 64 and completed % 4 == 0 and completed < total_sessions:
                if all(
                    sum(float(x[1]) for x in reg_scores[r]) > SESSIONS_PER_REGIME * CEILINGS[r][1]
                    for r in REGIMES
                ):
                    early_stopped = True
                    break

        rc_main, stderr_main = worker.close()
        max_rss = worker.max_rss_bytes
        spawned_ch = worker.spawned_children
        worker = None

        # Family 1 anti-bypass check (upstream neural operator execution verified via frames & carriers)
        add_case(
            "integrity_and_antibypass",
            "upstream_operator_execution",
            (max_frame_err <= 2e-6 and max_carrier_err <= 3e-6),
            f"max_frame_err={max_frame_err:.3e} (<=2e-6), max_carrier_err={max_carrier_err:.3e} (<=3e-6)",
            {"max_frame_err": max_frame_err, "max_carrier_err": max_carrier_err},
        )

        # Family 2: Operator & Physical Invariants
        add_case(
            "operator_and_physical_invariants",
            "frames_exactness",
            max_frame_err <= 2e-6,
            f"max_abs_err={max_frame_err:.3e} <= 2e-6",
            {"max_frame_err": max_frame_err},
        )
        add_case(
            "operator_and_physical_invariants",
            "carriers_exactness",
            max_carrier_err <= 3e-6,
            f"max_complex_abs_err={max_carrier_err:.3e} <= 3e-6",
            {"max_carrier_err": max_carrier_err},
        )
        add_case(
            "operator_and_physical_invariants",
            "compound_synthesis_consistency",
            max_compound_err <= 5e-6,
            f"max_abs_err={max_compound_err:.3e} <= 5e-6",
            {"max_compound_err": max_compound_err},
        )
        add_case(
            "operator_and_physical_invariants",
            "physical_bounds_and_zero_mean_delay",
            bounds_ok,
            f"{bounds_msg}; max_|mean(D)|={max_delay_mean:.3e}",
            {"max_delay_mean": max_delay_mean},
        )
        add_case(
            "operator_and_physical_invariants",
            "thermal_energy_conservation",
            max_cons_err <= 1e-10,
            f"max_diffusion_conservation_err={max_cons_err:.3e}",
            {"max_cons_err": max_cons_err},
        )

        # Families 3-6: Four Regimes (Oblique, Shadow, Memory, Dropout)
        regime_means = {}
        for r in REGIMES:
            fam = f"regime_{r.lower()}"
            n_done = len(reg_scores[r])
            if early_stopped or n_done < SESSIONS_PER_REGIME:
                mean_vec = np.mean(reg_scores[r], axis=0) if n_done > 0 else np.full(6, np.inf)
                regime_means[r] = mean_vec
                for idx_m, mname in enumerate(METRICS):
                    add_case(
                        fam,
                        f"{r.lower()}_{mname.lower().replace('-', '_')}",
                        False,
                        f"early_stopped after {n_done}/{SESSIONS_PER_REGIME} sessions (partial mean={mean_vec[idx_m]:.6f}, ceiling={CEILINGS[r][idx_m]:.6f})",
                        {"value": float(mean_vec[idx_m]), "ceiling": CEILINGS[r][idx_m], "completed": n_done},
                    )
            else:
                mean_vec = np.mean(reg_scores[r], axis=0)
                regime_means[r] = mean_vec
                for idx_m, mname in enumerate(METRICS):
                    val = float(mean_vec[idx_m])
                    ceil = CEILINGS[r][idx_m]
                    hr = (1.0 - val / ceil) * 100.0
                    add_case(
                        fam,
                        f"{r.lower()}_{mname.lower().replace('-', '_')}",
                        val <= ceil,
                        f"val={val:.6f} <= {ceil:.6f} (headroom={hr:+.2f}%)",
                        {"value": val, "ceiling": ceil, "headroom_pct": hr},
                    )

        # Family 7: Pooled SLA
        pooled_vec = np.mean([regime_means[r] for r in REGIMES], axis=0)
        for idx_m, mname in enumerate(METRICS):
            val = float(pooled_vec[idx_m])
            ceil = CEILINGS["Pooled"][idx_m]
            ok = (not early_stopped) and (val <= ceil)
            hr = (1.0 - val / ceil) * 100.0
            add_case(
                "pooled_sla",
                f"pooled_{mname.lower().replace('-', '_')}",
                ok,
                f"val={val:.6f} <= {ceil:.6f} (headroom={hr:+.2f}%)" if not early_stopped else f"early_stopped (partial={val:.6f})",
                {"value": val, "ceiling": ceil, "headroom_pct": hr},
            )

        # Family 8: Causality, Reverse-Order Byte-for-Byte Replay & Resource Limits
        replay_ok = False
        replay_msg = "skipped due to early stop"
        rc_replay = 0
        if not early_stopped and len(replay_records) == 2:
            replay_worker = IsolatedWorker(deadline)
            replay_ok = True
            replay_diffs = []
            # Replay in reverse session order: session 1 first, then session 0
            for orig_idx, pkts, expected_list in reversed(replay_records):
                for e, (pkt, exp_tuple) in enumerate(zip(pkts, expected_list)):
                    rresp = replay_worker.send_and_recv(pkt, is_epoch0=(e == 0), Q=4)
                    got_tuple = (rresp["d_bytes"], rresp["a_bytes"], rresp["v_bytes"])
                    if got_tuple != exp_tuple:
                        replay_ok = False
                        replay_diffs.append(f"sess={orig_idx} ep={e}")
            rc_replay, _ = replay_worker.close()
            max_rss = max(max_rss, replay_worker.max_rss_bytes)
            spawned_ch = spawned_ch or replay_worker.spawned_children
            replay_worker = None
            if rc_replay != 0:
                replay_ok = False
                replay_diffs.append(f"replay_rc={rc_replay}")
            replay_msg = "byte-for-byte identical across 2 reverse-ordered sessions" if replay_ok else f"mismatch: {', '.join(replay_diffs[:5])}"

        elapsed = time.monotonic() - t_start
        add_case(
            "causality_replay_and_resources",
            "reverse_session_replay_exact",
            replay_ok,
            replay_msg,
        )
        add_case(
            "causality_replay_and_resources",
            "worker_clean_exit_and_single_process",
            (rc_main == 0 and rc_replay == 0 and not spawned_ch),
            f"rc_main={rc_main}, rc_replay={rc_replay}, spawned_children={spawned_ch}",
        )
        add_case(
            "causality_replay_and_resources",
            "memory_and_deadline_budget",
            (max_rss <= MEM_LIMIT_BYTES and elapsed <= PROCESSING_DEADLINE_SEC),
            f"max_rss={max_rss / (1024**2):.1f} MiB (<=3072 MiB), elapsed={elapsed:.2f}s (<=540s)",
            {"max_rss_mib": max_rss / (1024**2), "elapsed_sec": elapsed},
        )

        all_passed = all(c["passed"] for c in cases)
        reward = 1.0 if all_passed else 0.0
        diag = {
            "elapsed_sec": elapsed,
            "max_rss_mib": max_rss / (1024**2),
            "early_stopped": early_stopped,
            "sessions_completed": sum(len(v) for v in reg_scores.values()),
            "worker_stderr_tail": stderr_main[-1000:] if stderr_main else "",
        }
        write_results(cases, families, reward, diag)
        return 0

    except Exception as exc:
        stderr_tail = ""
        if worker is not None:
            worker.kill()
            stderr_tail = b"".join(worker.stderr_chunks).decode("utf-8", errors="replace")[-1500:]
        if replay_worker is not None:
            replay_worker.kill()
        add_case(
            "causality_replay_and_resources",
            "worker_runtime_exception",
            False,
            f"{type(exc).__name__}: {exc}",
        )
        write_results(
            cases,
            families,
            0.0,
            {"exception": f"{type(exc).__name__}: {exc}", "elapsed_sec": time.monotonic() - t_start, "worker_stderr_tail": stderr_tail},
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
