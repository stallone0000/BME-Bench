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
    "run.py": "c3bf4310a63e858f8b0420e3b6f99dadad0182861f151ecb0c990dbc5ab73e29",
    "smoke.py": "915429f324af458fcc046bdf067af6c8c4e297544ccdaf49de466814375be41c",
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

METRICS = ("commission", "delay", "log_tx", "field", "half_max", "exposure")
ROOT_SEED = 582370146
SESSIONS = 48
STEPS = 8
# limits
LIMITS = np.ones((7, 6))
# end limits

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

# label, commissioning delay, tissue, orientation, monitor slots,
# contact retention, creep retention, new jitter, readout noise, ringdown, settling, aperture
REGIMES = [
    ("oblique", "mod", False, True, 18, .86, .72, .023, .0025, .22, .25, .0),
    ("split", "bimodal", False, False, 18, .78, .83, .022, .0025, .25, .25, .0),
    ("shadow", "wrap", True, False, 20, .88, .69, .021, .0024, .20, .30, .14),
    ("late", "mod", False, False, 20, .81, .77, .025, .0023, .21, .07, .0),
    ("memory", "wrap", False, True, 20, .85, .88, .022, .0022, .39, .32, .0),
    ("dropout", "bimodal", True, True, 18, .75, .71, .023, .0022, .18, .32, .23),
]

def config(row):
    label, mode, heterog, tilted, *_ = row
    return dict(d_mode=mode, heterog=heterog, tilted=tilted, P=304, B=64, Q=4,
                ps=[.008,.009,.008], fs=[.0022,.0024,.0025],
                ff_amp=1., ff_w=5.2, ct=(.42,.68), a_range=(-.46,.26),
                ctr_s=55., imp_p=.09, slip_mode="uniform", base_mode="mod",
                burst_imp_mode="adversarial" if heterog else "uniform")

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
        return phases / 16

    pilot = make_codes((3, P, 16))
    burst = make_codes((3, B, 7, 16))

    drive = drives(rng, Q, axis)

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
        stderr=None,
        extra_groups=(),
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
    if case["epoch"] != 0:
        specs = specs[8:]
    total_bytes = sum(int(np.prod(sh)) * np.dtype(dt).itemsize for sh, dt in specs)
    raw = read_exact_timeout(proc.stdout.fileno(), total_bytes, deadline)

    outs = []
    off = 0
    for sh, dt in specs:
        nbytes = int(np.prod(sh)) * np.dtype(dt).itemsize
        arr = np.frombuffer(raw, dtype=dt, count=int(np.prod(sh)), offset=off).reshape(sh).copy()
        outs.append(arr)
        off += nbytes
    if case["epoch"] != 0:
        return None, None, *outs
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
    for i, (ca, ra) in enumerate(zip(cand_args or [], truth["ref_args"])):
        if not np.isfinite(ca).all():
            errors.append(f"args[{i}] non-finite")
        else:
            err = float(np.max(np.abs(ca - ra)))
            if err > 2e-6:
                errors.append(f"args[{i}] max_err={err:.3e} > 2e-6")

    # 2. Carriers K check (<= 3e-6 MPa)
    if cand_K is None:
        pass
    elif not np.isfinite(cand_K).all():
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
        if float(np.min(cand_D)) < -7.0 or float(np.max(cand_D)) > 7.0:
            errors.append(f"D out of [-7, 7]: [{np.min(cand_D):.4f}, {np.max(cand_D):.4f}]")

    if not np.isfinite(cand_A).all():
        errors.append("A non-finite")
    else:
        if float(np.min(cand_A)) < -1.5 or float(np.max(cand_A)) > 0.95:
            errors.append(f"A out of [-1.5, 0.95]: [{np.min(cand_A):.4f}, {np.max(cand_A):.4f}]")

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

    p = cand_V.reshape(-1,1728)
    t = truth["truth_vol"].reshape(-1,1728)
    pm, tm = p.max(1), t.max(1)
    peak = np.max(abs(pm/tm - 1))
    if np.any(pm <= 0) or peak > 0.12:
        errors.append(f"peak guard {peak:.6g}")
    mp, mt = p >= pm[:,None]/2, t >= tm[:,None]/2
    dice_loss = 1 - 2*(mp & mt).sum(1)/(mp.sum(1)+mt.sum(1))
    norm = np.linalg.norm
    metrics = [norm(cand_D-truth["d_true"])/4, norm(cand_A-truth["a_true"])/4,
               np.mean(norm(p-t,axis=1)/norm(t,axis=1)), np.mean(dice_loss)]
    return errors, metrics, peak

def write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=False) + "\n")
    REWARD_PATH.write_text(f"{reward:.1f}\n")


def drives(rng, Q, axis):
    # Steering, split focus, masked steering and random phases. No latent state in commands.
    f = F_MHZ[:,None]
    phase = -2j*np.pi*f/1.5
    steer = np.exp(phase * (axis @ rng.uniform(-3,3,3)))
    split = np.cos(phase.imag * (axis @ rng.uniform(-3,3,3)))
    partial = np.exp(phase * (axis @ rng.uniform(-2,2,3)) + 1j*rng.normal(size=(3,16)))
    partial[:, rng.choice(16,3,replace=False)] = 0
    rand = np.exp(2j*np.pi*rng.random((3,16)))
    return np.stack([steer, split, partial, rand], axis=1)[:,:Q]/16


def stream(rng, row, pi, net):
    _, _, _, _, n, rho, beta, sd, noise, lag, start, mute = row
    case, truth = generate_phantom(rng, config(row), pi, net)
    # Pair pads on two rings, with lateral load spreading and nonuniform compliance.
    I = np.eye(8)
    spread = I + .19*(np.roll(I,1,0)+np.roll(I,-1,0))
    front = np.vstack((spread, np.roll(spread,1,0)))
    rear = np.vstack((np.roll(spread,-1,0), spread))
    h = np.block([[front, .67*rear], [-.55*front, -.74*rear]])
    h *= rng.uniform(.64,1.20,h.shape)
    h += rng.normal(0,.065,h.shape)
    h[:16] -= h[:16].mean(0)
    basis = np.linalg.qr(rng.normal(size=(8,4)))[0].T
    shocks = .48*np.vstack((basis,-basis))
    case.update(epoch=np.array(0), response=h, shocks=shocks)
    yield case,truth
    z, c = np.zeros((2,8))
    base = np.r_[truth["d_true"],truth["a_true"]]
    k = truth["ref_K"]
    p = np.exp(-R2_FLAT/32)
    u = np.linspace(-1,1,n)
    for epoch in range(1, STEPS+1):
        old = base + h @ np.r_[z,c]
        z = rho*z + rng.normal(0,sd,8)
        if rng.random() < .45:
            z += shocks[rng.integers(8)]
        c = beta*c + (1-beta)*z
        now = base + h @ np.r_[z,c]
        assert abs(now[:16]).max() < 7 and -1.5 < now[16:].min() and now[16:].max() < .95
        frac = np.linspace(start,1,n)**1.25
        cmd = np.exp(2j*np.pi*rng.random((3,n,16)))/16
        cmd[rng.random(cmd.shape)<mute] = 0
        mv = rng.choice(1728,size=3,p=p/p.sum())
        obs = np.empty((3,n))
        jitter = noise*np.array([1.1,1,.9])
        for b,f in enumerate(F_MHZ):
            shift, gl = rng.integers(n,size=2)
            echo = 0.
            for l, t in enumerate(frac):
                state = (1-t)*old+t*now
                gain = np.exp(f*(state[16:]/.4 + 2j*np.pi*state[:16]))
                echo = lag*echo + (1-lag)*abs(np.dot(cmd[b,l]*k[b,mv[b]],gain))
                obs[b,(l-shift)%n] = echo
            obs[b] += rng.uniform(-.024,.024) + u*rng.uniform(-.019,.019)
            obs[b] += rng.normal(0,jitter[b],n)
            obs[b,[gl,(gl+1)%n]] += rng.choice([-1,1],2)*rng.uniform(.045,.14,2)

        packet = dict(hz=HZ,epoch=np.array(epoch), drive=drives(rng,4,case["axis"]),
                      monitor=cmd, mv=mv, trace=obs, ms=jitter, fraction=frac,
                      rho=np.array(rho), beta=np.array(beta), sd=np.array(sd), lag=np.array(lag))
        yield packet, dict(truth, d_true=now[:16], a_true=now[16:],
                           truth_vol=ref_compound(packet,k,now[:16],now[16:]))


def evaluate_session(proc, row, seed, ri, pi, net, deadline):
    rng = np.random.default_rng([seed, ri, pi])
    estimate = np.zeros((12,)*3)
    target = np.zeros_like(estimate)
    errors, scores = [], []
    peak, rss = 0., 0
    digest = hashlib.sha256()
    for case, truth in stream(rng, row, pi, net):
        # No future packet is generated until this record is committed and scored.
        out = run_case_on_worker(proc, case, deadline)
        rss = max(rss, read_proc_rss_bytes(proc.pid))
        if rss > MAX_RSS_BYTES:
            raise MemoryError("worker exceeded 3 GiB")
        failed, metrics, pk = evaluate_outputs(case, truth, *out)
        errors.extend(f"epoch {case['epoch']} {e}" for e in failed)
        peak = max(peak, pk)
        d, a, v = out[-3:]
        for x in out[-3:]:
            digest.update(x.tobytes())
        if case["epoch"] == 0:
            commission = np.hypot(2*np.pi*.4*metrics[0], metrics[1])
        estimate += np.sum(v*v,axis=(0,1))
        target += np.sum(truth["truth_vol"]**2,axis=(0,1))
        exposure = np.linalg.norm(estimate-target)/np.linalg.norm(target)
        scores.append([*metrics,exposure])
    return np.r_[commission,np.mean(scores,axis=0)], errors, peak, rss, digest.hexdigest()


def main():
    torch.set_num_threads(1)
    started = time.monotonic()
    deadline = started + TOTAL_TIMEOUT_SEC
    checks = []
    def record(family,name,passed,**extra):
        checks.append(dict(family=family,name=name,passed=bool(passed),**extra))
    def lock(label,values,limits):
        for m,x,y in zip(METRICS,values,limits):
            record(label,m,x<=y,value=x,ceiling=y,headroom_pct=100*(1-x/y))
    proc = None
    rss = 0
    try:
        valid, static = check_static_integrity()
        for item in static:
            record("static_integrity",**item)
        if not valid:
            raise ValueError("invalid workspace")
        with tempfile.TemporaryDirectory() as tmp:
            net = build_trusted_ref_net(Path(tmp))
            proc = spawn_worker()
            means, replay = [], []
            for ri,row in enumerate(REGIMES):
                label = row[0]
                scores, failures = [], []
                maxpeak = 0
                for pi in range(SESSIONS):
                    x, err, peak, mem, signature = evaluate_session(proc,row,ROOT_SEED,ri,pi,net,deadline)
                    rss = max(rss,mem)
                    maxpeak = max(maxpeak,peak)
                    if pi==0 and ri in (0,len(REGIMES)-1):
                        replay.append((ri,pi,signature))
                    scores.append(x)
                    if err:
                        failures.append([pi,err[:4]])
                    # Stop on repeated physical violations; never accept an incomplete run.
                    if len(failures) == 3:
                        record(label,"physical",False,completed=pi+1,failures=failures,max_peak=maxpeak,
                               sample_mean=dict(zip(METRICS,np.mean(scores,axis=0))))
                        raise ValueError("three failed sessions within one regime")
                record(label,"physical",not failures,completed=len(scores),failures=failures,max_peak=maxpeak)
                means.append(np.mean(scores,axis=0))
                lock(label,means[-1],LIMITS[ri])
            lock("pooled",np.mean(means,axis=0),LIMITS[-1])
            proc.stdin.close()
            proc.wait(timeout=10)
            record("worker","exit",proc.returncode==0)
            proc = spawn_worker()
            for ri,pi,sig in reversed(replay):
                _,err,_,mem,actual = evaluate_session(proc,REGIMES[ri],ROOT_SEED,ri,pi,net,deadline)
                rss = max(rss,mem)
                record("reset",REGIMES[ri][0],not err and actual==sig)
            proc.stdin.close()
            proc.wait(timeout=10)
            record("worker","replay_exit",proc.returncode==0)
            record("worker","rss",rss<=MAX_RSS_BYTES)
    except Exception as exc:
        record("execution","incomplete",False,detail=f"{type(exc).__name__} {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    families = {}
    for item in checks:
        f = families.setdefault(item["family"], dict(total=0,fail=0,passed=True))
        f["total"] += 1
        f["fail"] += int(not item["passed"])
        f["pass"] = f["total"]-f["fail"]
        f["passed"] = f["fail"]==0
    passed = sum(x["passed"] for x in checks)
    total = len(checks)
    reward = float(passed==total and "pooled" in families and "reset" in families)
    write_outputs(dict(counts={"total":total,"pass":passed,"fail":total-passed},
                       reward=reward, runtime_sec=time.monotonic()-started, peak_rss_mib=rss/2**20,
                       families=families,cases=checks),reward)


if __name__ == "__main__":
    main()
