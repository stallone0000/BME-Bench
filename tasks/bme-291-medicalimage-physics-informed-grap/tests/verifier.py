#!/usr/bin/env python3
"""Independent hidden verifier for peak-systolic carotid velocity reconstruction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import stat
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

RHO = 1060.0
MU = 0.004

MAX_WALL_TIME_SEC = 580.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB

WORKSPACE = Path("/workspace")
TESTS_DIR = Path("/tests")

EXPECTED_PREFIX = {
    "main.py": (
        1744,
        "ec0da93976892dd23ed64fac1b023485c1d808f96e18807467592f92839d08eb",
    ),
    "transforms/fem.py": (
        1266,
        "af20e75de42b0d4d071d290ac8d749919176b4b33ccff2852bf2ba573ad66920",
    ),
}

EXPECTED_FIXED_FILES = {
    "smoke.py": "ddf0009b22e417ae3c15b454b7ed9ed81d0ee62ce1c30991caa4d3c5b16ce0ea",
    "CONTRACT.md": "3717d9d62f732c607e36b00c21dac75e627145486b56f681b6a11d1289ff395a",
    "transforms/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

METRICS = ("Jet", "Secondary", "Wall", "Continuity", "Momentum", "Blind")
REGIMES = ("R01", "R02", "R03", "R04", "R05", "R06")
REGIME_LABELS = {
    "R01": "R01_mixed_acquisition",
    "R02": "R02_folding_partial_volume",
    "R03": "R03_fast_stenotic_jet",
    "R04": "R04_high_curvature_motion",
    "R05": "R05_sparse_noisy",
    "R06": "R06_combined_stress",
}

CEILINGS = {
    "R01": {"Jet": 0.0098476, "Secondary": 0.0095826, "Wall": 0.0117840, "Continuity": 0.0015413, "Momentum": 0.0051781, "Blind": 0.0164145},
    "R02": {"Jet": 0.0113229, "Secondary": 0.0110058, "Wall": 0.0136738, "Continuity": 0.0017637, "Momentum": 0.0058347, "Blind": 0.0181408},
    "R03": {"Jet": 0.0086542, "Secondary": 0.0085028, "Wall": 0.0106065, "Continuity": 0.0014644, "Momentum": 0.0041886, "Blind": 0.0143016},
    "R04": {"Jet": 0.0107522, "Secondary": 0.0105468, "Wall": 0.0128043, "Continuity": 0.0017184, "Momentum": 0.0058581, "Blind": 0.0178749},
    "R05": {"Jet": 0.0111188, "Secondary": 0.0108045, "Wall": 0.0133021, "Continuity": 0.0017239, "Momentum": 0.0057546, "Blind": 0.0181353},
    "R06": {"Jet": 0.0123803, "Secondary": 0.0122174, "Wall": 0.0150567, "Continuity": 0.0020060, "Momentum": 0.0064033, "Blind": 0.0206259},
    "Pooled": {"Jet": 0.0104968, "Secondary": 0.0102648, "Wall": 0.0126512, "Continuity": 0.0016738, "Momentum": 0.0054416, "Blind": 0.0172816},
}

CASES_PER_REGIME = 80
MASTER_SEED = 20260291


# ---------------------------------------------------------------------------
# Static integrity & anti-bypass checks
# ---------------------------------------------------------------------------

def check_workspace_integrity() -> tuple[list[dict], dict[str, bytes]]:
    checks = []
    prefixes: dict[str, bytes] = {}
    marker = b"# --- implementation ---\n"

    for rel, (exp_len, exp_sha) in EXPECTED_PREFIX.items():
        p = WORKSPACE / rel
        ok = False
        detail = ""
        if not p.is_file() or p.is_symlink():
            detail = f"missing or symlink: {rel}"
        else:
            raw = p.read_bytes()
            if len(raw) < exp_len:
                detail = f"file shorter than expected prefix ({len(raw)} < {exp_len})"
            else:
                pref = raw[:exp_len]
                got_sha = hashlib.sha256(pref).hexdigest()
                if not pref.endswith(marker):
                    detail = "prefix does not end with exact implementation marker"
                elif got_sha != exp_sha:
                    detail = f"prefix sha256 mismatch: got {got_sha}, expected {exp_sha}"
                else:
                    ok = True
                    detail = "prefix verified"
                    prefixes[rel] = pref
        checks.append({"name": f"prefix_{rel}", "passed": ok, "detail": detail})

    for rel, exp_sha in EXPECTED_FIXED_FILES.items():
        p = WORKSPACE / rel
        ok = False
        detail = ""
        if not p.is_file() or p.is_symlink():
            detail = f"missing or symlink: {rel}"
        else:
            got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if got_sha != exp_sha:
                detail = f"sha256 mismatch: got {got_sha}, expected {exp_sha}"
            else:
                ok = True
                detail = "exact match"
        checks.append({"name": f"fixed_{rel}", "passed": ok, "detail": detail})

    return checks, prefixes


def extract_func_bytecodes(source_bytes: bytes, names: tuple[str, ...]) -> dict[str, bytes]:
    code = compile(source_bytes.decode("utf-8"), "<verified_prefix>", "exec")
    found: dict[str, bytes] = {}
    for const in code.co_consts:
        if hasattr(const, "co_name") and const.co_name in names:
            found[const.co_name] = const.co_code
    return found


def verify_runtime_functions(main_mod, fem_mod, prefixes: dict[str, bytes]) -> list[dict]:
    checks = []
    main_expected = extract_func_bytecodes(
        prefixes["main.py"],
        (
            "compute_wss",
            "project_onto_plane",
            "compute_continuity_residual",
            "compute_momentum_residual",
            "diagnostics",
            "estimate",
        ),
    )
    fem_expected = extract_func_bytecodes(
        prefixes["transforms/fem.py"],
        ("scatter", "compute_jacobian", "compute_laplacian"),
    )

    for fn_name, exp_code in main_expected.items():
        fn = getattr(main_mod, fn_name, None)
        ok = callable(fn) and hasattr(fn, "__code__") and fn.__code__.co_code == exp_code
        checks.append({
            "name": f"unpatched_main.{fn_name}",
            "passed": ok,
            "detail": "ok" if ok else f"main.{fn_name} missing or monkey-patched",
        })

    for fn_name, exp_code in fem_expected.items():
        fn = getattr(fem_mod, fn_name, None)
        ok = callable(fn) and hasattr(fn, "__code__") and fn.__code__.co_code == exp_code
        checks.append({
            "name": f"unpatched_fem.{fn_name}",
            "passed": ok,
            "detail": "ok" if ok else f"transforms.fem.{fn_name} missing or monkey-patched",
        })

    for mod_name, fn_name in (("main", "background"), ("transforms.fem", "reconstruct")):
        mod = main_mod if mod_name == "main" else fem_mod
        fn = getattr(mod, fn_name, None)
        ok = callable(fn)
        checks.append({
            "name": f"callable_{mod_name}.{fn_name}",
            "passed": ok,
            "detail": "ok" if ok else f"{mod_name}.{fn_name} not callable",
        })

    return checks


# ---------------------------------------------------------------------------
# Fast independent graph diagnostics & synthetic carotid physics generator
# ---------------------------------------------------------------------------

def precompute_diag_geom(
    pos: np.ndarray,
    edge_index: np.ndarray,
    wall: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src = edge_index[0]
    dst = edge_index[1]
    h = pos[dst] - pos[src]
    l2 = np.maximum(np.sum(h * h, axis=-1, keepdims=True), 1e-32)
    h_over_l2 = (h / l2).reshape(-1, 13, 3)  # (N, 13, 3)
    dst_grid = dst.reshape(-1, 13)
    nw = normal[wall]
    nw = nw / np.clip(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-16, None)
    return dst_grid, h_over_l2, nw


def indep_diagnostics_fast(
    dst_grid: np.ndarray,
    h_over_l2: np.ndarray,
    wall: np.ndarray,
    nw: np.ndarray,
    vel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # J_i = (1/13) sum_j (vel[j] - vel[i]) @ h_ij^T / l_ij^2
    df = vel[dst_grid] - vel[:, None, :]  # (N, 13, 3)
    J = np.einsum("nka,nkb->nab", df, h_over_l2) / 13.0  # (N, 3, 3)
    dJ = J[dst_grid] - J[:, None, :, :]  # (N, 13, 3, 3)
    L = np.einsum("nkab,nkb->na", dJ, h_over_l2) / 13.0  # (N, 3)
    C = J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]
    M = RHO * np.einsum("nab,nb->na", J, vel) - MU * L
    Jn = np.einsum("nab,nb->na", J[wall], nw)
    T = MU * (Jn - np.sum(Jn * nw, axis=-1, keepdims=True) * nw)
    return C, M, T


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.where(np.diag(R) >= 0.0, 1.0, -1.0))
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return Q


def _smooth_and_deriv(
    z: np.ndarray,
    coeffs: np.ndarray,
    trig_amp: float,
    trig_freq: float,
    trig_phase: float,
) -> tuple[np.ndarray, np.ndarray]:
    L = 0.012
    zt = z / L
    val = (
        coeffs[0]
        + coeffs[1] * zt
        + coeffs[2] * (1.5 * zt**2 - 0.5)
        + coeffs[3] * (2.5 * zt**3 - 1.5 * zt)
        + trig_amp * np.sin(trig_freq * zt + trig_phase)
    )
    dval = (
        coeffs[1] / L
        + coeffs[2] * (3.0 * zt / L)
        + coeffs[3] * ((7.5 * zt**2 - 1.5) / L)
        + trig_amp * (trig_freq / L) * np.cos(trig_freq * zt + trig_phase)
    )
    return val, dval


def _poly2_features(pts: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    q = (pts - center) / scale
    qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
    return np.column_stack([
        np.ones_like(qx), qx, qy, qz,
        qx * qx, qy * qy, qz * qz,
        qx * qy, qx * qz, qy * qz,
    ])


def _rx(alpha: float) -> np.ndarray:
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(beta: float) -> np.ndarray:
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


REGIME_CFGS = {
    "R01": dict(
        bend=0.0014, sten=(0.00, 0.12), u_base=(0.66, 0.83), bg_scale=1.05,
        venc=(0.34, 0.44), high=(0.90, 1.06),
        gain_core=(0.70, 0.88), gain_drop=(0.14, 0.26), sigma=(0.112, 0.155),
        t=(0.82, 1.18), tilt=0.125, b=(-0.11, 0.11), g=(0.11, 0.24),
        p_out=(0.055, 0.10), s_out=(0.085, 0.15), s_std=(0.005, 0.010),
        miss0=(0.11, 0.18), miss1=(0.25, 0.38), blind_boost=0.58, blind_w=0.0023,
    ),
    "R02": dict(
        bend=0.0015, sten=(0.00, 0.14), u_base=(0.67, 0.83), bg_scale=1.05,
        venc=(0.32, 0.43), high=(0.88, 1.05),
        gain_core=(0.62, 0.82), gain_drop=(0.17, 0.29), sigma=(0.110, 0.152),
        t=(0.80, 1.20), tilt=0.13, b=(-0.15, 0.08), g=(0.22, 0.38),
        p_out=(0.055, 0.105), s_out=(0.08, 0.155), s_std=(0.005, 0.010),
        miss0=(0.11, 0.18), miss1=(0.25, 0.38), blind_boost=0.56, blind_w=0.0022,
    ),
    "R03": dict(
        bend=0.0015, sten=(0.16, 0.28), u_base=(0.69, 0.86), bg_scale=1.05,
        venc=(0.30, 0.39), high=(0.85, 1.00),
        gain_core=(0.67, 0.87), gain_drop=(0.15, 0.26), sigma=(0.115, 0.158),
        t=(0.80, 1.20), tilt=0.13, b=(-0.11, 0.11), g=(0.11, 0.25),
        p_out=(0.06, 0.11), s_out=(0.09, 0.155), s_std=(0.005, 0.010),
        miss0=(0.13, 0.20), miss1=(0.27, 0.40), blind_boost=0.58, blind_w=0.0023,
    ),
    "R04": dict(
        bend=0.0031, sten=(0.02, 0.15), u_base=(0.66, 0.83), bg_scale=1.45,
        venc=(0.32, 0.43), high=(0.88, 1.06),
        gain_core=(0.67, 0.86), gain_drop=(0.15, 0.27), sigma=(0.118, 0.162),
        t=(0.75, 1.25), tilt=0.175, b=(-0.135, 0.135), g=(0.13, 0.26),
        p_out=(0.06, 0.115), s_out=(0.10, 0.18), s_std=(0.006, 0.012),
        miss0=(0.13, 0.20), miss1=(0.27, 0.40), blind_boost=0.58, blind_w=0.0023,
    ),
    "R05": dict(
        bend=0.0016, sten=(0.02, 0.15), u_base=(0.70, 0.88), bg_scale=1.1,
        venc=(0.32, 0.44), high=(0.88, 1.06),
        gain_core=(0.70, 0.90), gain_drop=(0.14, 0.26), sigma=(0.132, 0.182),
        t=(0.78, 1.22), tilt=0.14, b=(-0.125, 0.125), g=(0.11, 0.23),
        p_out=(0.09, 0.145), s_out=(0.135, 0.205), s_std=(0.008, 0.014),
        miss0=(0.16, 0.24), miss1=(0.32, 0.45), blind_boost=0.62, blind_w=0.0024,
    ),
    "R06": dict(
        bend=0.0027, sten=(0.10, 0.22), u_base=(0.70, 0.88), bg_scale=1.45,
        venc=(0.30, 0.42), high=(0.85, 1.04),
        gain_core=(0.65, 0.85), gain_drop=(0.16, 0.28), sigma=(0.122, 0.174),
        t=(0.75, 1.25), tilt=0.175, b=(-0.145, 0.145), g=(0.19, 0.36),
        p_out=(0.09, 0.145), s_out=(0.135, 0.205), s_std=(0.008, 0.014),
        miss0=(0.15, 0.22), miss1=(0.30, 0.43), blind_boost=0.62, blind_w=0.0024,
    ),
}

# Precomputed templates
_K = 25
_N = _K * 84
_Z_GRID = (np.arange(_K, dtype=np.float64) - 12.0) * 0.001
_ZT_GRID = _Z_GRID / 0.012
_SECTION_BASE = np.repeat(np.arange(_K, dtype=np.int64), 84)
_SLAB_BASE = (_SECTION_BASE // 5).astype(np.int64)
_WALL_BASE = np.tile(np.concatenate([np.zeros(60, dtype=bool), np.ones(24, dtype=bool)]), _K)
_INT_IDX_ALL = np.where(~_WALL_BASE)[0]
_INT_GRID = np.arange(_K, dtype=np.int64)[:, None] * 84 + np.arange(60, dtype=np.int64)[None, :]
_WALL_GRID = np.arange(_K, dtype=np.int64)[:, None] * 84 + np.arange(60, 84, dtype=np.int64)[None, :]
_SRC_TEMPLATE = np.repeat(np.arange(_N, dtype=np.int64), 13)

_RING_COUNTS = (6, 12, 18, 24)
_RING_R = np.sqrt(np.array([0.05, 0.20, 0.45, 0.80], dtype=np.float64))
_BASE_UV_INT = np.vstack([
    np.column_stack([
        rr * np.cos(2.0 * np.pi * (np.arange(cnt) + 0.5 * (ri % 2)) / cnt),
        rr * np.sin(2.0 * np.pi * (np.arange(cnt) + 0.5 * (ri % 2)) / cnt),
    ])
    for ri, (cnt, rr) in enumerate(zip(_RING_COUNTS, _RING_R))
])  # (60, 2)
_TH_W = 2.0 * np.pi * np.arange(24, dtype=np.float64) / 24.0
_BASE_UV_WALL = np.column_stack([np.cos(_TH_W), np.sin(_TH_W)])  # (24, 2)


def generate_case(regime: str, seed: int) -> tuple[SimpleNamespace, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one independent hidden vessel case + ground truth velocity, H, G."""
    rng = np.random.default_rng(seed)
    cfg = REGIME_CFGS[regime]
    K = _K
    N = _N
    z = _Z_GRID
    zt = _ZT_GRID

    # 1. Centerline & radius
    cp_x = rng.uniform(-1.0, 1.0, size=4) * np.array([0.25, 0.55, 0.45, 0.20]) * cfg["bend"]
    cx, dcx = _smooth_and_deriv(z, cp_x, float(rng.uniform(-0.30, 0.30) * cfg["bend"]), float(rng.uniform(1.2, 2.4)), float(rng.uniform(0.0, 2.0 * np.pi)))
    cp_y = rng.uniform(-1.0, 1.0, size=4) * np.array([0.25, 0.55, 0.45, 0.20]) * cfg["bend"]
    cy, dcy = _smooth_and_deriv(z, cp_y, float(rng.uniform(-0.30, 0.30) * cfg["bend"]), float(rng.uniform(1.2, 2.4)), float(rng.uniform(0.0, 2.0 * np.pi)))

    R0 = float(rng.uniform(0.0028, 0.0036))
    g1 = float(rng.uniform(-0.08, 0.08))
    g2 = float(rng.uniform(-0.05, 0.05))
    sten = float(rng.uniform(*cfg["sten"]))
    zs = float(rng.uniform(-0.005, 0.005))
    sigs = float(rng.uniform(0.0030, 0.0048))
    gauss_s = np.exp(-0.5 * ((z - zs) / sigs) ** 2)
    radius = R0 * (1.0 + g1 * zt + g2 * (zt**2 - 1.0 / 3.0) - sten * gauss_s)
    dradius = R0 * (g1 / 0.012 + g2 * (2.0 * zt / 0.012) + sten * ((z - zs) / (sigs**2)) * gauss_s)

    # 2. Vectorized cross-section node build (25 x 84)
    twist0 = float(rng.uniform(0.0, 2.0 * np.pi))
    twist_rate = float(rng.uniform(-0.20, 0.20))
    angs = twist0 + twist_rate * zt  # (25,)
    ca = np.cos(angs)
    sa = np.sin(angs)

    # Rotate base interior & wall templates for all 25 sections at once
    # rot(ang) @ [u, v] = [ca*u - sa*v, sa*u + ca*v]
    ui0, vi0 = _BASE_UV_INT[:, 0], _BASE_UV_INT[:, 1]
    uvi = np.empty((K, 60, 2), dtype=np.float64)
    uvi[:, :, 0] = ca[:, None] * ui0[None, :] - sa[:, None] * vi0[None, :]
    uvi[:, :, 1] = sa[:, None] * ui0[None, :] + ca[:, None] * vi0[None, :]
    uvi += rng.normal(0.0, 0.008, size=uvi.shape)
    rn = np.linalg.norm(uvi, axis=-1)
    over = rn > 0.94
    if np.any(over):
        uvi[over] *= (0.94 / rn[over])[:, None]

    uw0, vw0 = _BASE_UV_WALL[:, 0], _BASE_UV_WALL[:, 1]
    uvw = np.empty((K, 24, 2), dtype=np.float64)
    uvw[:, :, 0] = ca[:, None] * uw0[None, :] - sa[:, None] * vw0[None, :]
    uvw[:, :, 1] = sa[:, None] * uw0[None, :] + ca[:, None] * vw0[None, :]

    uv_grid = np.concatenate([uvi, uvw], axis=1)  # (25, 84, 2)
    uv = uv_grid.reshape(N, 2)

    raw_w = 1.0 + rng.uniform(-0.04, 0.04, size=(K, 60))
    area_grid = np.zeros((K, 84), dtype=np.float64)
    area_grid[:, :60] = (np.pi * radius**2)[:, None] * (raw_w / np.sum(raw_w, axis=1, keepdims=True))
    area = area_grid.reshape(N)

    slope_grid = np.empty((K, 84, 2), dtype=np.float64)
    slope_grid[:, :, 0] = dcx[:, None] + dradius[:, None] * uv_grid[:, :, 0]
    slope_grid[:, :, 1] = dcy[:, None] + dradius[:, None] * uv_grid[:, :, 1]
    slope = slope_grid.reshape(N, 2)

    ploc_grid = np.empty((K, 84, 3), dtype=np.float64)
    ploc_grid[:, :, 0] = cx[:, None] + radius[:, None] * uv_grid[:, :, 0]
    ploc_grid[:, :, 1] = cy[:, None] + radius[:, None] * uv_grid[:, :, 1]
    ploc_grid[:, :, 2] = z[:, None]
    p_loc = ploc_grid.reshape(N, 3)

    nloc_grid = np.zeros((K, 84, 3), dtype=np.float64)
    nz_w = -(uvw[:, :, 0] * slope_grid[:, 60:, 0] + uvw[:, :, 1] * slope_grid[:, 60:, 1])
    nw_raw = np.stack([uvw[:, :, 0], uvw[:, :, 1], nz_w], axis=-1)
    nloc_grid[:, 60:, :] = nw_raw / np.linalg.norm(nw_raw, axis=-1, keepdims=True)
    n_loc = nloc_grid.reshape(N, 3)

    section = _SECTION_BASE
    wall = _WALL_BASE
    slab = _SLAB_BASE

    axes = _random_so3(rng)
    origin = rng.uniform(-0.06, 0.06, size=3)
    pos = origin + p_loc @ axes.T
    normal = n_loc @ axes.T

    # 3. Clean reference peak-systolic velocity field
    flux = float(np.pi * (R0**2) * rng.uniform(*cfg["u_base"]))
    U_sec = flux / (np.pi * radius**2)

    def smooth_mode(scale: float) -> tuple[np.ndarray, np.ndarray]:
        cp = rng.normal(0.0, 1.0, size=4) * np.array([0.55, 0.40, 0.25, 0.12]) * scale
        return _smooth_and_deriv(z, cp, float(rng.normal(0.0, 0.12 * scale)), float(rng.uniform(1.0, 2.2)), float(rng.uniform(0.0, 2.0 * np.pi)))

    c_blunt, dc_blunt = smooth_mode(0.30)
    if regime == "R03":
        c_blunt = c_blunt - 0.20
    c_sk1, dc_sk1 = smooth_mode(0.40)
    c_sk2, dc_sk2 = smooth_mode(0.40)
    c_rsk1, dc_rsk1 = smooth_mode(0.22)
    c_rsk2, dc_rsk2 = smooth_mode(0.22)
    c_q1, dc_q1 = smooth_mode(0.22)
    c_q2, dc_q2 = smooth_mode(0.22)

    z_jet = float(rng.uniform(-0.0055, 0.0055))
    sig_jet = float(rng.uniform(0.0020, 0.0040))
    sign_off = float(rng.choice([-1.0, 1.0]))
    z_circ = float(np.clip(z_jet + sign_off * rng.uniform(0.0035, 0.0080), -0.008, 0.008))
    if abs(z_circ - z_jet) < 0.003:
        z_circ = float(np.clip(z_jet - sign_off * rng.uniform(0.0035, 0.0075), -0.008, 0.008))
    sig_circ = float(rng.uniform(0.0020, 0.0040))

    g_jet = np.exp(-0.5 * ((z - z_jet) / sig_jet) ** 2)
    dg_jet = -((z - z_jet) / (sig_jet**2)) * g_jet
    j_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    j_amp = float(rng.uniform(0.32, 0.58))
    c_sk1 = c_sk1 + j_amp * np.cos(j_ang) * g_jet
    dc_sk1 = dc_sk1 + j_amp * np.cos(j_ang) * dg_jet
    c_sk2 = c_sk2 + j_amp * np.sin(j_ang) * g_jet
    dc_sk2 = dc_sk2 + j_amp * np.sin(j_ang) * dg_jet

    circ_scale = 0.23 if regime in ("R04", "R06") else 0.16
    s0, _ = smooth_mode(circ_scale)
    d1, _ = smooth_mode(circ_scale * 0.85)
    d2, _ = smooth_mode(circ_scale * 0.85)
    g_circ = np.exp(-0.5 * ((z - z_circ) / sig_circ) ** 2)
    s0 = s0 + float(rng.uniform(-0.22, 0.22)) * g_circ
    c_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    c_amp = float(rng.uniform(0.10, 0.22))
    d1 = d1 + c_amp * np.cos(c_ang) * g_circ
    d2 = d2 + c_amp * np.sin(c_ang) * g_circ

    a1, a2 = uv[:, 0], uv[:, 1]
    r2 = a1 * a1 + a2 * a2
    om = np.maximum(1.0 - r2, 0.0)
    om2 = om * om
    Uk = U_sec[section]
    Rk = radius[section]

    wz_hat = (
        2.0 * om
        + c_blunt[section] * om * (1.0 - 3.0 * r2)
        + (c_sk1[section] * a1 + c_sk2[section] * a2) * om
        + (c_rsk1[section] * a1 + c_rsk2[section] * a2) * om * (1.0 - 3.0 * r2)
        + (c_q1[section] * (a1 * a1 - a2 * a2) + c_q2[section] * (2.0 * a1 * a2)) * om
    )
    wz_grid = (Uk * wz_hat).reshape(K, 84)
    om_int = om.reshape(K, 84)[:, :60]
    a_int = area_grid[:, :60]
    q_cur = np.sum(a_int * wz_grid[:, :60], axis=1)
    q_base = np.sum(a_int * (2.0 * om_int), axis=1)
    wz_grid[:, :60] += ((flux - q_cur) / q_base)[:, None] * (2.0 * om_int)
    wz = wz_grid.reshape(N)

    red_x = Rk * Uk * (
        dc_blunt[section] * (-0.5 * om2 * a1)
        + dc_sk1[section] * (0.25 * om2)
        + dc_rsk1[section] * (-0.5 * om2 * r2)
        + dc_q1[section] * (0.25 * om2 * a1)
        + dc_q2[section] * (0.25 * om2 * a2)
    )
    red_y = Rk * Uk * (
        dc_blunt[section] * (-0.5 * om2 * a2)
        + dc_sk2[section] * (0.25 * om2)
        + dc_rsk2[section] * (-0.5 * om2 * r2)
        + dc_q1[section] * (-0.25 * om2 * a2)
        + dc_q2[section] * (0.25 * om2 * a1)
    )
    swirl_x = Uk * s0[section] * om * (-a2)
    swirl_y = Uk * s0[section] * om * a1
    dot_d = d1[section] * a1 + d2[section] * a2
    dean_x = Uk * (om2 * d2[section] - 4.0 * a2 * om * dot_d)
    dean_y = Uk * (-om2 * d1[section] + 4.0 * a1 * om * dot_d)

    w_loc = np.column_stack([
        slope[:, 0] * wz + red_x + swirl_x + dean_x,
        slope[:, 1] * wz + red_y + swirl_y + dean_y,
        wz,
    ])
    w_loc[wall] = 0.0

    max_spd = float(np.max(np.linalg.norm(w_loc, axis=1)))
    if max_spd > 2.22:
        sc = 2.20 / max_spd
        w_loc *= sc
        flux *= sc

    vel_clean = w_loc @ axes.T

    # 4. Background polynomial B(p) & stationary calibration scan
    M_stat = int(rng.integers(170, 240))
    stat_r = rng.uniform(1.25, 3.8, size=M_stat) * float(np.max(radius))
    stat_th = rng.uniform(0.0, 2.0 * np.pi, size=M_stat)
    stat_z = rng.uniform(-0.014, 0.014, size=M_stat)
    c_mid0 = float(np.mean(cx))
    c_mid1 = float(np.mean(cy))
    stat_loc = np.column_stack([c_mid0 + stat_r * np.cos(stat_th), c_mid1 + stat_r * np.sin(stat_th), stat_z])
    static_pos = origin + stat_loc @ axes.T

    bg_center = np.mean(pos, axis=0)
    bg_scale = 0.015
    bg_coeff = np.zeros((10, 3), dtype=np.float64)
    bg_coeff[0] = rng.uniform(-0.075, 0.075, size=3) * cfg["bg_scale"]
    bg_coeff[1:4] = rng.uniform(-0.055, 0.055, size=(3, 3)) * cfg["bg_scale"]
    bg_coeff[4:] = rng.uniform(-0.032, 0.032, size=(6, 3)) * cfg["bg_scale"]

    B_lumen = _poly2_features(pos, bg_center, bg_scale) @ bg_coeff
    B_static = _poly2_features(static_pos, bg_center, bg_scale) @ bg_coeff

    sigma_static = float(rng.uniform(*cfg["s_std"]))
    static_obs = B_static + rng.normal(0.0, sigma_static, size=(M_stat, 3))
    frac_s_out = float(rng.uniform(*cfg["s_out"]))
    n_s_out = min(int(frac_s_out * M_stat), int(0.21 * M_stat))
    if n_s_out > 0:
        s_out_idx = rng.choice(M_stat, size=n_s_out, replace=False)
        bias_dir = rng.normal(size=3)
        bias_dir /= max(float(np.linalg.norm(bias_dir)), 1e-12)
        amps = rng.uniform(0.14, 0.72, size=(n_s_out, 1))
        vecs = 0.55 * bias_dir[None, :] + 0.45 * rng.normal(size=(n_s_out, 3))
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        static_obs[s_out_idx] += amps * vecs

    # 5. Acquisition parameters, coherent folding, phase outliers & missingness
    venc = float(rng.uniform(*cfg["venc"]))
    high = float(rng.uniform(*cfg["high"]))
    g_core = float(rng.uniform(*cfg["gain_core"]))
    g_drop = float(rng.uniform(*cfg["gain_drop"]))
    gain = np.clip(g_core - g_drop * r2 + rng.normal(0.0, 0.035, size=N), 0.30, 0.95)
    sig_base = float(rng.uniform(*cfg["sigma"]))
    sigma = np.clip(sig_base * (1.0 + 0.08 * r2 + rng.normal(0.0, 0.03, size=N)), 0.10, 0.21)

    # Vectorized fold map per section & channel
    fold = np.empty((N, 2), dtype=np.int64)
    col_idx = np.arange(60, dtype=np.int64)
    for a in range(2):
        shifts = rng.integers(14, 46, size=(K, 1))
        don_local = (col_idx[None, :] + shifts) % 60
        # Non-reciprocal shared donors on ~25% of receivers per section
        share_mask = rng.random((K, 60)) < 0.25
        pool_choice = rng.integers(0, 6, size=(K, 60))
        pool_vals = rng.integers(0, 60, size=(K, 6))
        shared_local = np.take_along_axis(pool_vals, pool_choice, axis=1)
        # Prevent self-donor
        same = shared_local == col_idx[None, :]
        shared_local = np.where(same, don_local, shared_local)
        don_local = np.where(share_mask, shared_local, don_local)
        fold[_INT_GRID, a] = _INT_GRID[:, 0:1] + don_local
        fold[_WALL_GRID, a] = _INT_GRID[:, :24]

    measure = np.full((N, 2, 3), np.nan, dtype=np.float64)
    magnitude = np.full((N, 2, 3), np.nan, dtype=np.float64)

    n_int = len(_INT_IDX_ALL)  # 1500
    max_phase_out = int(0.15 * n_int)  # 225

    for a, V in enumerate((venc, high)):
        S_all = np.zeros((N, 3), dtype=np.complex128)
        g_slab = np.empty(5, dtype=np.float64)
        for h in range(5):
            t_ha = float(rng.uniform(*cfg["t"]))
            al_ha = float(rng.uniform(-cfg["tilt"], cfg["tilt"]))
            be_ha = float(rng.uniform(-cfg["tilt"], cfg["tilt"]))
            b_ha = float(rng.uniform(*cfg["b"]))
            g_ha = float(rng.uniform(*cfg["g"]))
            g_slab[h] = g_ha

            R_scan = axes @ _ry(be_ha) @ _rx(al_ha) @ axes.T
            mh = (slab == h) & (~wall)
            w_enc = t_ha * (vel_clean[mh] @ R_scan.T)
            f_h = np.clip(gain[mh] + b_ha, 0.18, 0.98)
            S_all[mh] = np.exp(1j * np.pi * B_lumen[mh] / V) * (
                (1.0 - f_h[:, None]) + f_h[:, None] * np.exp(1j * np.pi * w_enc / V)
            )

        g_node = g_slab[slab]
        S_mix = (1.0 - g_node[:, None]) * S_all + g_node[:, None] * S_all[fold[:, a]]

        # Vectorized phase outliers BEFORE masking (<= 15% of interior vectors)
        phi = np.zeros((N, 3), dtype=np.float64)
        p_out_rate = float(rng.uniform(*cfg["p_out"]))
        n_p_out = min(int(p_out_rate * n_int), max_phase_out)
        if n_p_out > 0:
            out_nodes = rng.choice(_INT_IDX_ALL, size=n_p_out, replace=False)
            comp_mask = rng.random((n_p_out, 3)) < 0.72
            empty_rows = ~np.any(comp_mask, axis=1)
            if np.any(empty_rows):
                comp_mask[empty_rows, rng.integers(0, 3, size=int(np.sum(empty_rows)))] = True
            signs = rng.choice([-1.0, 1.0], size=(n_p_out, 3))
            phi_vals = signs * rng.uniform(0.55, np.pi, size=(n_p_out, 3))
            phi[out_nodes] = np.where(comp_mask, phi_vals, 0.0)

        S_corrupt = S_mix * np.exp(1j * phi)
        Z = (
            S_corrupt
            + rng.normal(0.0, sigma[:, None], size=(N, 3))
            + 1j * rng.normal(0.0, sigma[:, None], size=(N, 3))
        )
        ang = np.angle(Z)
        ang = np.where(ang >= np.pi, -np.pi, ang)
        measure[~wall, a, :] = (V / np.pi) * ang[~wall]
        magnitude[~wall, a, :] = np.abs(Z[~wall])

    # 6. Masking: random + contiguous jet-aligned dropout (ch1 sparser on average)
    p0 = float(rng.uniform(*cfg["miss0"]))
    p1 = float(rng.uniform(*cfg["miss1"]))
    if p1 <= p0 + 0.05:
        p1 = min(0.65, p0 + 0.12)

    lobe_dir = np.array([np.cos(j_ang), np.sin(j_ang)], dtype=np.float64)
    lobe_align = 0.5 * (1.0 + np.clip(uv @ lobe_dir, -1.0, 1.0))
    d_jet = np.exp(-0.5 * ((z[section] - z_jet) / cfg["blind_w"]) ** 2)

    obs_mask = np.zeros((N, 2), dtype=bool)
    for a, pm in enumerate((p0, p1)):
        drop_prob = np.clip(pm + cfg["blind_boost"] * d_jet * (0.45 + 0.55 * lobe_align) * (0.85 + 0.25 * a), 0.0, 0.94)
        obs = (~wall) & (rng.random(N) >= drop_prob)
        for h in range(5):
            mh = np.where((slab == h) & (~wall))[0]
            cnt = int(np.sum(obs[mh]))
            if cnt < 65:
                need = 65 - cnt
                missing_h = mh[~obs[mh]]
                order = np.argsort(-np.abs(z[section[missing_h]] - z_jet))
                obs[missing_h[order[:need]]] = True
        obs_mask[:, a] = obs

    blind_mask = (~wall) & (~obs_mask[:, 0]) & (~obs_mask[:, 1])
    if int(np.sum(blind_mask)) < 8:
        cand_b = np.where((~wall) & (np.abs(z[section] - z_jet) <= 0.0025))[0]
        order = np.argsort(np.abs(z[section[cand_b]] - z_jet) - 0.001 * (uv[cand_b] @ lobe_dir))
        pick = cand_b[order[:12]]
        obs_mask[pick, :] = False
        blind_mask = (~wall) & (~obs_mask[:, 0]) & (~obs_mask[:, 1])

    for a in range(2):
        miss_a = ~obs_mask[:, a]
        measure[miss_a, a, :] = np.nan
        magnitude[miss_a, a, :] = np.nan

    # 7. Random node permutation
    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N, dtype=np.int64)

    pos = np.ascontiguousarray(pos[perm], dtype=np.float64)
    section = np.ascontiguousarray(section[perm], dtype=np.int64)
    uv = np.ascontiguousarray(uv[perm], dtype=np.float64)
    slope = np.ascontiguousarray(slope[perm], dtype=np.float64)
    area = np.ascontiguousarray(area[perm], dtype=np.float64)
    wall = np.ascontiguousarray(wall[perm], dtype=bool)
    normal = np.ascontiguousarray(normal[perm], dtype=np.float64)
    slab = np.ascontiguousarray(slab[perm], dtype=np.int64)
    gain = np.ascontiguousarray(gain[perm], dtype=np.float64)
    sigma = np.ascontiguousarray(sigma[perm], dtype=np.float64)
    fold = np.ascontiguousarray(inv_perm[fold[perm]], dtype=np.int64)
    measure = np.ascontiguousarray(measure[perm], dtype=np.float64)
    magnitude = np.ascontiguousarray(magnitude[perm], dtype=np.float64)
    vel_clean = np.ascontiguousarray(vel_clean[perm], dtype=np.float64)
    blind_mask = np.ascontiguousarray(blind_mask[perm], dtype=bool)

    # 8. Authoritative 13-NN directed edge_index grouped by increasing evaluation index
    nbrs = cKDTree(pos, leafsize=24).query(pos, 14)[1][:, 1:]
    edge_index = np.ascontiguousarray(
        np.stack([_SRC_TEMPLATE, nbrs.ravel().astype(np.int64)]),
        dtype=np.int64,
    )

    # 9. Exact H (top-6 reference axial velocity per section, ties by smaller input index) and G
    v_loc_z = vel_clean @ axes[:, 2]
    # Fast vectorized section-wise top-6 with exact smaller-index tiebreak
    int_indices = np.where(~wall)[0]
    int_sec = section[int_indices]
    int_vz = v_loc_z[int_indices]
    # Sort by (section asc, -vz asc, input_index asc) -> reshape (25, 60)[:, :6]
    order_all = np.lexsort((int_indices, -int_vz, int_sec))
    H = np.ascontiguousarray(int_indices[order_all].reshape(K, 60)[:, :6].ravel(), dtype=np.int64)
    G = np.where(blind_mask)[0].astype(np.int64)

    data = SimpleNamespace(
        pos=pos,
        axes=np.ascontiguousarray(axes, dtype=np.float64),
        z=np.ascontiguousarray(z, dtype=np.float64),
        section=section,
        radius=np.ascontiguousarray(radius, dtype=np.float64),
        uv=uv,
        slope=slope,
        area=area,
        flux=float(flux),
        wall=wall,
        normal=normal,
        edge_index=edge_index,
        measure=measure,
        magnitude=magnitude,
        gain=gain,
        sigma=sigma,
        venc=float(venc),
        high=float(high),
        fold=fold,
        slab=slab,
        static_pos=np.ascontiguousarray(static_pos, dtype=np.float64),
        static=np.ascontiguousarray(static_obs, dtype=np.float64),
    )
    return data, vel_clean, H, G


def lock_readonly(data: SimpleNamespace) -> dict:
    snap = {}
    for k, v in data.__dict__.items():
        if isinstance(v, np.ndarray):
            v.setflags(write=False)
            snap[k] = ("ndarray", id(v))
        else:
            snap[k] = ("scalar", v)
    return snap


def check_unmutated(data: SimpleNamespace, snap: dict) -> str | None:
    if set(data.__dict__.keys()) != set(snap.keys()):
        return "data attributes added or removed"
    for k, (kind, ref) in snap.items():
        val = getattr(data, k)
        if kind == "ndarray":
            if id(val) != ref:
                return f"data.{k} array replaced"
        else:
            if val != ref:
                return f"data.{k} scalar mutated"
    return None


def validate_output_and_metrics(
    data: SimpleNamespace,
    vel_clean: np.ndarray,
    H: np.ndarray,
    G: np.ndarray,
    out,
) -> tuple[bool, list[str], dict[str, float]]:
    errs: list[str] = []
    if not isinstance(out, tuple) or len(out) != 4:
        return False, ["estimate must return a 4-tuple (velocity, C, M, T)"], {}

    u, C_cand, M_cand, T_cand = out
    N = data.pos.shape[0]
    n_wall = int(np.sum(data.wall))
    expected_specs = [
        ("velocity", u, (N, 3)),
        ("C", C_cand, (N,)),
        ("M", M_cand, (N, 3)),
        ("T", T_cand, (n_wall, 3)),
    ]
    for name, arr, shp in expected_specs:
        if not isinstance(arr, np.ndarray):
            errs.append(f"{name} is not a numpy ndarray")
        elif arr.dtype != np.float64:
            errs.append(f"{name} dtype is {arr.dtype}, expected float64")
        elif arr.shape != shp:
            errs.append(f"{name} shape is {arr.shape}, expected {shp}")
        elif not np.isfinite(arr).all():
            errs.append(f"{name} contains non-finite values")
    if errs:
        return False, errs, {}

    # Physical invariants
    spd = np.linalg.norm(u, axis=1)
    max_spd = float(np.max(spd))
    if max_spd > 2.5:
        errs.append(f"max speed {max_spd:.6f} > 2.5")

    max_wall_spd = float(np.max(spd[data.wall]))
    if max_wall_spd > 1e-9:
        errs.append(f"max wall speed {max_wall_spd:.3e} > 1e-9")

    u_loc_z = u @ data.axes[:, 2]
    sec_flux = np.bincount(data.section, weights=data.area * u_loc_z, minlength=len(data.z))
    max_flux_err = float(np.max(np.abs(sec_flux / data.flux - 1.0)))
    if max_flux_err > 1e-5:
        errs.append(f"max section flux error {max_flux_err:.3e} > 1e-5")

    # Independent diagnostics check (reusing precomputed edge geometry for u and vel_clean)
    dst_grid, h_over_l2, nw = precompute_diag_geom(data.pos, data.edge_index, data.wall, data.normal)
    C_u, M_u, T_u = indep_diagnostics_fast(dst_grid, h_over_l2, data.wall, nw, u)
    for name, cand, indep in (("C", C_cand, C_u), ("M", M_cand, M_u), ("T", T_cand, T_u)):
        tol = 1e-8 + 1e-9 * np.abs(indep)
        diff = np.abs(cand - indep)
        if not np.all(diff <= tol):
            mx = float(np.max(diff - tol))
            errs.append(f"diagnostic {name} mismatch vs independent eval (max excess {mx:.3e})")

    # Error metrics against clean field
    C_v, M_v, T_v = indep_diagnostics_fast(dst_grid, h_over_l2, data.wall, nw, vel_clean)
    R_i = data.radius[data.section]
    U_i = data.flux / (np.pi * R_i * R_i)
    e = u - vel_clean
    w = e @ data.axes

    jet = float(np.sqrt(np.mean((w[H, 2] / U_i[H]) ** 2)))
    sec_diff = w[:, :2] - data.slope * w[:, 2:3]
    secondary = float(np.sqrt(np.mean(np.sum(sec_diff * sec_diff, axis=1) / (U_i * U_i))))
    wall_m = float(np.mean(np.linalg.norm(T_u - T_v, axis=1) * R_i[data.wall] / (MU * U_i[data.wall])))
    cont = float(np.mean(np.abs(C_u - C_v) * R_i / U_i))
    mom = float(np.mean(np.linalg.norm(M_u - M_v, axis=1) * R_i / (RHO * (U_i * U_i))))
    blind = float(np.sqrt(np.mean(np.sum(e[G] * e[G], axis=1) / (U_i[G] * U_i[G]))))

    metrics = {
        "Jet": jet,
        "Secondary": secondary,
        "Wall": wall_m,
        "Continuity": cont,
        "Momentum": mom,
        "Blind": blind,
    }
    return len(errs) == 0, errs, metrics


# ---------------------------------------------------------------------------
# Unprivileged worker execution
# ---------------------------------------------------------------------------

def run_unprivileged_worker(prefixes: dict[str, bytes]) -> dict:
    t_start = time.perf_counter()

    # Drop privileges to nobody (65534:65534) BEFORE importing /workspace
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

    # Capture stdout at fd 1 level so any candidate print/write is detected
    stdout_cap = tempfile.TemporaryFile(mode="w+b")
    os.dup2(stdout_cap.fileno(), 1)
    sys.stdout = open(1, "w", buffering=1, closefd=False)

    # Restrict sys.path: prepend /workspace, remove /tests
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != TESTS_DIR.resolve()]
    sys.path.insert(0, str(WORKSPACE))

    result = {
        "runtime_checks": [],
        "stage_checks": [],
        "repeat_checks": [],
        "physical_failures": [],
        "regime_metrics": {},
        "pooled_metrics": {},
        "scored_count": 0,
        "stdout_bytes": 0,
        "crash": None,
        "runtime_sec": 0.0,
        "peak_rss_bytes": 0,
    }

    try:
        import main as cand_main
        import transforms.fem as cand_fem
    except Exception:
        result["crash"] = f"import_error: {traceback.format_exc(limit=8)}"
        sys.stdout.flush()
        result["stdout_bytes"] = int(stdout_cap.tell())
        result["runtime_sec"] = float(time.perf_counter() - t_start)
        result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        return result

    result["runtime_checks"] = verify_runtime_functions(cand_main, cand_fem, prefixes)
    if not all(c["passed"] for c in result["runtime_checks"]):
        sys.stdout.flush()
        result["stdout_bytes"] = int(stdout_cap.tell())
        result["runtime_sec"] = float(time.perf_counter() - t_start)
        result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        return result

    # 1. Three additional stage-consistency cases (estimate vs background + reconstruct)
    stage_specs = [("R01", MASTER_SEED + 90001), ("R04", MASTER_SEED + 90002), ("R06", MASTER_SEED + 90003)]
    for s_idx, (reg, seed) in enumerate(stage_specs):
        data, vel_clean, H, G = generate_case(reg, seed)
        snap = lock_readonly(data)
        try:
            out_est = cand_main.estimate(data)
            mut_err = check_unmutated(data, snap)
            ok_phys, phys_errs, _ = validate_output_and_metrics(data, vel_clean, H, G, out_est)

            # Two stages directly on fresh read-only copy
            data2, _, _, _ = generate_case(reg, seed)
            snap2 = lock_readonly(data2)
            offset = cand_main.background(data2)
            mut_err2 = check_unmutated(data2, snap2)
            bg_ok = (
                isinstance(offset, np.ndarray)
                and offset.dtype == np.float64
                and offset.shape == data2.pos.shape
                and bool(np.isfinite(offset).all())
            )
            if not bg_ok:
                result["stage_checks"].append({
                    "name": f"stage_case_{s_idx}_{reg}",
                    "passed": False,
                    "detail": "background() returned invalid dtype/shape/non-finite",
                })
                result["crash"] = "stage_background_invalid"
                break

            corrected = np.array(data2.measure - offset[:, None, :], dtype=np.float64, copy=True)
            corrected.setflags(write=False)
            vel_stg = cand_fem.reconstruct(data2, corrected)
            mut_err3 = check_unmutated(data2, snap2)
            rec_ok = (
                isinstance(vel_stg, np.ndarray)
                and vel_stg.dtype == np.float64
                and vel_stg.shape == data2.pos.shape
                and bool(np.isfinite(vel_stg).all())
            )
            if not rec_ok:
                result["stage_checks"].append({
                    "name": f"stage_case_{s_idx}_{reg}",
                    "passed": False,
                    "detail": "reconstruct() returned invalid dtype/shape/non-finite",
                })
                result["crash"] = "stage_reconstruct_invalid"
                break

            diff = float(np.max(np.abs(out_est[0] - vel_stg))) if ok_phys else float("inf")
            errs = []
            if mut_err:
                errs.append(f"estimate mutated input: {mut_err}")
            if mut_err2:
                errs.append(f"background mutated input: {mut_err2}")
            if mut_err3:
                errs.append(f"reconstruct mutated input: {mut_err3}")
            errs.extend(phys_errs)
            if diff > 1e-12:
                errs.append(f"estimate vs two-stage max abs diff {diff:.3e} > 1e-12")
            result["stage_checks"].append({
                "name": f"stage_case_{s_idx}_{reg}",
                "passed": len(errs) == 0,
                "detail": "ok" if not errs else "; ".join(errs),
                "max_diff": diff,
            })
        except Exception:
            result["stage_checks"].append({
                "name": f"stage_case_{s_idx}_{reg}",
                "passed": False,
                "detail": traceback.format_exc(limit=6),
            })
            result["crash"] = f"stage_exception: {traceback.format_exc(limit=6)}"
            break

    if result["crash"] is not None:
        sys.stdout.flush()
        result["stdout_bytes"] = int(stdout_cap.tell())
        result["runtime_sec"] = float(time.perf_counter() - t_start)
        result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        return result

    # 2. Interleaved 480 scored cases (80 per regime R01..R06)
    schedule: list[tuple[str, int, int]] = []
    for i in range(CASES_PER_REGIME):
        for r_idx, reg in enumerate(REGIMES):
            seed = MASTER_SEED + (r_idx + 1) * 10000 + i
            schedule.append((reg, i, seed))

    repeat_indices = {0, 117, 293, 451}
    repeat_saved: dict[int, tuple[str, int, np.ndarray]] = {}
    per_regime_vals: dict[str, dict[str, list[float]]] = {
        reg: {m: [] for m in METRICS} for reg in REGIMES
    }

    for call_idx, (reg, i_in_reg, seed) in enumerate(schedule):
        if time.perf_counter() - t_start > MAX_WALL_TIME_SEC:
            result["crash"] = f"wall_time_exceeded_at_case_{call_idx}"
            break

        data, vel_clean, H, G = generate_case(reg, seed)
        snap = lock_readonly(data)
        try:
            out = cand_main.estimate(data)
        except Exception:
            result["crash"] = f"estimate_exception_case_{reg}_{i_in_reg}: {traceback.format_exc(limit=6)}"
            break

        mut_err = check_unmutated(data, snap)
        ok_phys, phys_errs, metrics = validate_output_and_metrics(data, vel_clean, H, G, out)
        if mut_err:
            phys_errs.append(f"mutated_input: {mut_err}")
            ok_phys = False

        if not ok_phys:
            if len(result["physical_failures"]) < 25:
                result["physical_failures"].append({
                    "case": f"{reg}_{i_in_reg:02d}",
                    "errors": phys_errs,
                })
            if not metrics:
                result["crash"] = f"invalid_output_case_{reg}_{i_in_reg}: {'; '.join(phys_errs)}"
                break

        for m in METRICS:
            per_regime_vals[reg][m].append(metrics[m])
        result["scored_count"] += 1

        if call_idx in repeat_indices:
            repeat_saved[call_idx] = (reg, seed, np.array(out[0], dtype=np.float64, copy=True))

    # 3. Four repeat calls in permuted order
    if result["crash"] is None:
        for call_idx in (451, 117, 0, 293):
            reg, seed, vel_ref = repeat_saved[call_idx]
            data, _, _, _ = generate_case(reg, seed)
            snap = lock_readonly(data)
            try:
                out_rep = cand_main.estimate(data)
                mut_err = check_unmutated(data, snap)
                diff = float(np.max(np.abs(out_rep[0] - vel_ref)))
                ok = (mut_err is None) and (diff <= 1e-12)
                detail = "ok" if ok else f"mut={mut_err}, max_diff={diff:.3e}"
                result["repeat_checks"].append({
                    "name": f"repeat_case_{call_idx}_{reg}",
                    "passed": ok,
                    "max_diff": diff,
                    "detail": detail,
                })
            except Exception:
                result["repeat_checks"].append({
                    "name": f"repeat_case_{call_idx}_{reg}",
                    "passed": False,
                    "detail": traceback.format_exc(limit=6),
                })
                result["crash"] = f"repeat_exception_{call_idx}"
                break

    # Aggregate means across completed cases
    if result["scored_count"] == len(schedule):
        for reg in REGIMES:
            result["regime_metrics"][reg] = {
                m: float(np.mean(per_regime_vals[reg][m])) for m in METRICS
            }
        result["pooled_metrics"] = {
            m: float(np.mean([v for reg in REGIMES for v in per_regime_vals[reg][m]]))
            for m in METRICS
        }

    sys.stdout.flush()
    result["stdout_bytes"] = int(stdout_cap.tell())
    result["runtime_sec"] = float(time.perf_counter() - t_start)
    result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return result


# ---------------------------------------------------------------------------
# Parent coordinator & final grading
# ---------------------------------------------------------------------------

def make_workspace_readable():
    for root, dirs, files in os.walk(WORKSPACE):
        try:
            st = os.stat(root).st_mode
            os.chmod(root, st | stat.S_IROTH | stat.S_IXOTH | stat.S_IRGRP | stat.S_IXGRP)
        except OSError:
            pass
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                if not os.path.islink(fpath):
                    st = os.stat(fpath).st_mode
                    os.chmod(fpath, st | stat.S_IROTH | stat.S_IRGRP)
            except OSError:
                pass


def build_report(
    integrity_checks: list[dict],
    worker: dict | None,
    worker_err: str | None,
) -> tuple[dict, float]:
    cases: list[dict] = []
    families: dict[str, dict] = {}

    # Family 1: Integrity & anti-bypass
    integ_items = list(integrity_checks)
    if worker is not None:
        integ_items.extend(worker.get("runtime_checks", []))
    integ_pass = sum(1 for c in integ_items if c["passed"])
    families["integrity_and_anti_bypass"] = {
        "pass": integ_pass,
        "total": len(integ_items),
        "passed": len(integ_items) > 0 and integ_pass == len(integ_items),
    }
    for c in integ_items:
        cases.append({"family": "integrity_and_anti_bypass", **c})

    # Family 2: Interface, stages, repeatability & zero stdout
    iface_items: list[dict] = []
    if worker is not None:
        iface_items.extend(worker.get("stage_checks", []))
        iface_items.extend(worker.get("repeat_checks", []))
        zero_stdout = worker.get("stdout_bytes", 1) == 0
        iface_items.append({
            "name": "zero_candidate_stdout",
            "passed": zero_stdout,
            "detail": f"stdout_bytes={worker.get('stdout_bytes')}",
        })
        no_crash = worker.get("crash") is None and worker_err is None
        iface_items.append({
            "name": "no_crash_or_timeout",
            "passed": no_crash,
            "detail": "ok" if no_crash else str(worker.get("crash") or worker_err),
        })
    else:
        iface_items.append({
            "name": "worker_execution",
            "passed": False,
            "detail": worker_err or "worker did not execute",
        })
    expected_iface_count = 3 + 4 + 2
    iface_pass = sum(1 for c in iface_items if c["passed"])
    iface_total = max(len(iface_items), expected_iface_count)
    families["interface_stages_and_repeatability"] = {
        "pass": iface_pass,
        "total": iface_total,
        "passed": iface_pass == iface_total and len(iface_items) == expected_iface_count,
    }
    for c in iface_items:
        cases.append({"family": "interface_stages_and_repeatability", **c})

    # Family 3: Physical & diagnostic invariants across all 480 scored vessels
    scored_ok = worker is not None and worker.get("scored_count", 0) == CASES_PER_REGIME * len(REGIMES)
    phys_fail_list = worker.get("physical_failures", []) if worker is not None else []
    phys_passed = scored_ok and len(phys_fail_list) == 0
    phys_cases = [
        {
            "name": "all_480_scored_completed",
            "passed": scored_ok,
            "detail": f"scored={worker.get('scored_count', 0) if worker else 0}/480",
        },
        {
            "name": "all_480_physical_and_diagnostics_valid",
            "passed": phys_passed,
            "detail": "ok" if phys_passed else f"failures={phys_fail_list[:5]}",
        },
    ]
    families["physical_and_diagnostic_invariants"] = {
        "pass": sum(1 for c in phys_cases if c["passed"]),
        "total": len(phys_cases),
        "passed": all(c["passed"] for c in phys_cases),
    }
    for c in phys_cases:
        cases.append({"family": "physical_and_diagnostic_invariants", **c})

    # Family 4: Resource & runtime budget
    rt = float(worker.get("runtime_sec", 0.0)) if worker else 0.0
    rss = int(worker.get("peak_rss_bytes", 0)) if worker else 0
    rt_ok = (worker is not None) and (worker_err is None) and (rt <= MAX_WALL_TIME_SEC)
    rss_ok = (worker is not None) and (worker_err is None) and (rss <= MAX_RSS_BYTES)
    res_cases = [
        {"name": "wall_time_under_580s", "passed": rt_ok, "detail": f"{rt:.2f}s <= {MAX_WALL_TIME_SEC:.1f}s"},
        {"name": "peak_rss_under_3GiB", "passed": rss_ok, "detail": f"{rss / (1024**2):.1f} MiB <= 3072.0 MiB"},
    ]
    families["resource_and_runtime_budget"] = {
        "pass": sum(1 for c in res_cases if c["passed"]),
        "total": len(res_cases),
        "passed": rt_ok and rss_ok,
    }
    for c in res_cases:
        cases.append({"family": "resource_and_runtime_budget", **c})

    # Families 5..10: Regimes R01..R06 (6 metrics each = 36 checks)
    reg_metrics_all = worker.get("regime_metrics", {}) if worker else {}
    for reg in REGIMES:
        fam_key = REGIME_LABELS[reg]
        got = reg_metrics_all.get(reg)
        ceil = CEILINGS[reg]
        p_cnt = 0
        for m in METRICS:
            if got is not None and m in got:
                val = got[m]
                ok = bool(np.isfinite(val) and val <= ceil[m])
                detail = f"{val:.7f} <= {ceil[m]:.7f}"
            else:
                val = None
                ok = False
                detail = "not evaluated"
            if ok:
                p_cnt += 1
            cases.append({
                "family": fam_key,
                "name": f"{reg}_{m}",
                "passed": ok,
                "value": val,
                "ceiling": ceil[m],
                "detail": detail,
            })
        families[fam_key] = {
            "pass": p_cnt,
            "total": len(METRICS),
            "passed": p_cnt == len(METRICS),
            "metrics": got or {},
            "ceilings": ceil,
        }

    # Family 11: Pooled 480 vessels (6 metrics)
    pooled_got = worker.get("pooled_metrics") if worker else None
    pooled_ceil = CEILINGS["Pooled"]
    p_cnt = 0
    for m in METRICS:
        if pooled_got and m in pooled_got:
            val = pooled_got[m]
            ok = bool(np.isfinite(val) and val <= pooled_ceil[m])
            detail = f"{val:.7f} <= {pooled_ceil[m]:.7f}"
        else:
            val = None
            ok = False
            detail = "not evaluated"
        if ok:
            p_cnt += 1
        cases.append({
            "family": "Pooled_480_vessels",
            "name": f"Pooled_{m}",
            "passed": ok,
            "value": val,
            "ceiling": pooled_ceil[m],
            "detail": detail,
        })
    families["Pooled_480_vessels"] = {
        "pass": p_cnt,
        "total": len(METRICS),
        "passed": p_cnt == len(METRICS),
        "metrics": pooled_got or {},
        "ceilings": pooled_ceil,
    }

    total_checks = sum(f["total"] for f in families.values())
    pass_checks = sum(f["pass"] for f in families.values())
    fail_checks = total_checks - pass_checks
    all_passed = all(f["passed"] for f in families.values()) and fail_checks == 0
    reward = 1.0 if all_passed else 0.0

    report = {
        "counts": {"total": total_checks, "pass": pass_checks, "fail": fail_checks},
        "reward": reward,
        "runtime_sec": round(rt, 3),
        "peak_rss_mib": round(rss / (1024**2), 2),
        "families": families,
        "cases": cases,
    }
    return report, reward


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/logs/verifier")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    integrity_checks, prefixes = check_workspace_integrity()
    worker_res = None
    worker_err = None

    if all(c["passed"] for c in integrity_checks):
        make_workspace_readable()
        orig_tests_mode = None
        try:
            orig_tests_mode = stat.S_IMODE(os.stat(TESTS_DIR).st_mode)
            os.chmod(TESTS_DIR, 0o700)
        except OSError:
            orig_tests_mode = None

        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                payload = run_unprivileged_worker(prefixes)
                raw = json.dumps(payload).encode("utf-8")
            except Exception:
                raw = json.dumps({"crash": f"fatal_worker: {traceback.format_exc(limit=8)}"}).encode("utf-8")
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(w_fd, view[written:])
                if n <= 0:
                    break
                written += n
            os.close(w_fd)
            os._exit(0)
        else:
            os.close(w_fd)
            chunks = []
            try:
                while True:
                    chunk = os.read(r_fd, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
            finally:
                os.close(r_fd)
                _, status = os.waitpid(pid, 0)
                if orig_tests_mode is not None:
                    try:
                        os.chmod(TESTS_DIR, orig_tests_mode)
                    except OSError:
                        pass

            raw_out = b"".join(chunks)
            if not raw_out:
                worker_err = f"worker exited with status={status} and empty payload"
            else:
                try:
                    worker_res = json.loads(raw_out.decode("utf-8"))
                except Exception as exc:
                    worker_err = f"malformed worker json: {exc}"
    else:
        worker_err = "workspace static integrity check failed"

    report, reward = build_report(integrity_checks, worker_res, worker_err)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
