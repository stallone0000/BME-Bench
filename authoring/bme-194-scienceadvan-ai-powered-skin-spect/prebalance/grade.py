#!/usr/bin/env python3
"""Instrument verifier for paired line-scan hyperspectral palm reconstruction."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

# Ensure /workspace is importable for imaging.py / frozen.bin scoring
WORKSPACE = Path("/workspace")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

LOGS_DIR = Path("/logs/verifier")
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
FULL_TIMEOUT_SEC = 720.0
REV_TIMEOUT_SEC = 90.0
REPRO_ATOL = 1e-6
HARD_DELTA_TOL = 1e-7

EXPECTED_FILE_HASHES = {
    "process.py": "15dc7b916c9ad676f65ee246ede51c0bc5fd4d42d7895c1e584293d1e16f7dee",
    "hsi.py": "0ee1f811a06ff520be2f4a442ac0a17f4022c28d6ed303e934a36b6851048462",
    "imaging.py": "ee610322f1d00d7178d6720a91d7ea08b99f5c02752e9c99f2169ff3e4fbdeab",
    "frozen.bin": "406d8ddb953dbe7793119e2405d45d847f3edae78340c3fa679dd4b4548a3220",
}

STARTER_DATAPATH_SRC = """\
# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT
from dataclasses import dataclass

import numpy as np

from hsi import read_tivita_dark, read_tivita_hsi


@dataclass
class CalibrationFiles:
    white_image: np.ndarray
    dark_image: np.ndarray


class DataPath:
    def __init__(self, directory):
        self.raw = read_tivita_hsi(directory / 'scan.dat')
        self.calibration = CalibrationFiles(
            read_tivita_hsi(directory / 'white.dat'),
            read_tivita_dark(directory / 'dark.dpic')[:, None, :],
        )
        with np.load(directory / 'optics.npz', allow_pickle=False) as f:
            self.optics = dict(f)

    def read_cube_raw(self, cube, calibration_original):
        return cube * calibration_original.white_image + calibration_original.dark_image

    def compute_oversaturation_mask(self, threshold=1000):
        cube_raw = self.raw
        return np.any(cube_raw > threshold, axis=-1)

    def estimate_gain(self):
        \"\"\"Return one positive relative illumination spectrum per scan column.\"\"\"
        raise NotImplementedError

    def read_cube(self):
        gain = self.estimate_gain()
        cal = self.calibration
        mixed = (self.raw - cal.dark_image) / (cal.white_image * gain[None])
        return mixed, gain
"""

STARTER_RUN_PARAM_SRC = """\
# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT
import numpy as np


class ParameterImages:
    def __init__(self, paths):
        self.paths = paths

    def recover(self, path, mixed, gain):
        \"\"\"Return stacked 2H x W x 5 endpoints in native coordinates.\"\"\"
        raise NotImplementedError

    def compute(self, i):
        path = self.paths[i]
        cube, gain = path.read_cube()
        coeff = self.recover(path, cube, gain)
        params = {
            "StO2": coeff[..., 2] / (coeff[..., 2] + coeff[..., 3]),
            "THI": coeff[..., 2] + coeff[..., 3],
            "TWI": coeff[..., 4],
        }
        for data in params.values():
            assert np.all(data >= 0) and np.all(data <= 1)
        return gain, coeff
"""

LIMITS_POOLED = {
    "Gain": 0.000979,
    "Spectrum": 0.003486,
    "Oxygen": 0.014827,
    "Exchange": 0.019841,
    "Detail": 0.011708,
    "Response": 0.011677
}
LIMITS_LOCAL = [
    {
        "Gain": 0.001046,
        "Spectrum": 0.003797,
        "Oxygen": 0.016381,
        "Exchange": 0.021592,
        "Detail": 0.012637,
        "Response": 0.012741
    },
    {
        "Gain": 0.000973,
        "Spectrum": 0.003156,
        "Oxygen": 0.013656,
        "Exchange": 0.017695,
        "Detail": 0.011005,
        "Response": 0.010509
    },
    {
        "Gain": 0.000917,
        "Spectrum": 0.003576,
        "Oxygen": 0.014483,
        "Exchange": 0.019919,
        "Detail": 0.011968,
        "Response": 0.011925
    },
    {
        "Gain": 0.001053,
        "Spectrum": 0.003677,
        "Oxygen": 0.015899,
        "Exchange": 0.021646,
        "Detail": 0.012101,
        "Response": 0.012409
    }
]

METRICS = ("Gain", "Spectrum", "Oxygen", "Exchange", "Detail", "Response")
BASE_SEED = 28017071
PAIRS_PER_REGIME = 24
WL = np.linspace(500.0, 1000.0, 100, dtype=np.float64)

REGIME_CONFIGS = [
    # 1: Heavy detector memory & rapid turnaround
    dict(
        name="high_persistence_turnaround",
        n_vessels=4, vessel_amp=1.15, vessel_w_min=0.85, vessel_w_max=1.50,
        n_patches=2, patch_amp=1.10,
        transfer_base=0.26, transfer_grad=0.09, n_transfer_peaks=3,
        transfer_x_lo=0.45, transfer_x_hi=0.88, transfer_peak_amp=1.20,
        g_smooth=0.09, g_jitter=0.011, g_steps=1, g_step_amp=0.06,
        b_smooth=0.06, b_jitter=0.009, b_steps=1, b_step_amp=0.06,
        ref=0.0070, w_spike_rate=0.010, w_block_count=1, w_block_len=(4, 8),
        d_smooth=0.80, d_jitter=0.08, d_steps=1, d_step_amp=0.60,
        track_sd=0.26, track_bias_blocks=1, track_bias_len=(4, 7), track_bias_amp=1.00,
        psf_sig=0.52, psf_asym=0.14, psf_chrom=0.25,
        ret_lo=0.40, ret_hi=0.62, turn_range=(0.82, 0.95),
        t0_range=(0.02, 0.44), t1_range=(0.56, 0.98),
        sd_base=3.85, impulse_rate=0.0030, defect_blocks=2, defect_k=(4, 7), defect_x=(2, 5),
    ),
    # 2: Severe return motion slips & contiguous tracker bias
    dict(
        name="abrupt_motion_tracker_bias",
        n_vessels=5, vessel_amp=1.25, vessel_w_min=0.80, vessel_w_max=1.45,
        n_patches=3, patch_amp=1.15,
        transfer_base=0.25, transfer_grad=0.09, n_transfer_peaks=3,
        transfer_x_lo=0.18, transfer_x_hi=0.82, transfer_peak_amp=1.15,
        g_smooth=0.08, g_jitter=0.011, g_steps=1, g_step_amp=0.07,
        b_smooth=0.06, b_jitter=0.009, b_steps=1, b_step_amp=0.06,
        ref=0.0074, w_spike_rate=0.010, w_block_count=1, w_block_len=(4, 8),
        d_smooth=1.45, d_jitter=0.14, d_steps=2, d_step_amp=1.25,
        track_sd=0.40, track_bias_blocks=2, track_bias_len=(5, 9), track_bias_amp=1.80,
        psf_sig=0.55, psf_asym=0.16, psf_chrom=0.28,
        ret_lo=0.18, ret_hi=0.32, turn_range=(0.55, 0.75),
        t0_range=(0.02, 0.42), t1_range=(0.58, 0.98),
        sd_base=4.05, impulse_rate=0.0025, defect_blocks=1, defect_k=(4, 7), defect_x=(2, 5),
    ),
    # 3: Strong chromatic asymmetric PSF & dense fine vessels
    dict(
        name="chromatic_psf_fine_vessels",
        n_vessels=6, vessel_amp=1.35, vessel_w_min=0.75, vessel_w_max=1.25,
        n_patches=3, patch_amp=1.20,
        transfer_base=0.24, transfer_grad=0.08, n_transfer_peaks=4,
        transfer_x_lo=0.16, transfer_x_hi=0.84, transfer_peak_amp=1.20,
        g_smooth=0.08, g_jitter=0.011, g_steps=1, g_step_amp=0.07,
        b_smooth=0.06, b_jitter=0.009, b_steps=1, b_step_amp=0.06,
        ref=0.0074, w_spike_rate=0.010, w_block_count=1, w_block_len=(4, 8),
        d_smooth=0.90, d_jitter=0.10, d_steps=1, d_step_amp=0.70,
        track_sd=0.28, track_bias_blocks=1, track_bias_len=(4, 7), track_bias_amp=1.10,
        psf_sig=0.72, psf_asym=0.26, psf_chrom=0.42,
        ret_lo=0.18, ret_hi=0.32, turn_range=(0.55, 0.75),
        t0_range=(0.02, 0.42), t1_range=(0.58, 0.98),
        sd_base=4.00, impulse_rate=0.0025, defect_blocks=1, defect_k=(4, 7), defect_x=(2, 5),
    ),
    # 4: Severe readout impulses, contiguous saturated channel defects & low-SNR high deoxygenation
    dict(
        name="monitor_dropout_and_readout_defects",
        n_vessels=4, vessel_amp=1.20, vessel_w_min=0.85, vessel_w_max=1.50,
        n_patches=3, patch_amp=1.15,
        transfer_base=0.32, transfer_grad=0.10, n_transfer_peaks=4,
        transfer_x_lo=0.18, transfer_x_hi=0.84, transfer_peak_amp=1.30,
        g_smooth=0.09, g_jitter=0.012, g_steps=3, g_step_amp=0.12,
        b_smooth=0.07, b_jitter=0.010, b_steps=1, b_step_amp=0.08,
        ref=0.0070, w_spike_rate=0.023, w_block_count=3, w_block_len=(5, 9),
        d_smooth=0.95, d_jitter=0.10, d_steps=1, d_step_amp=0.75,
        track_sd=0.30, track_bias_blocks=1, track_bias_len=(5, 8), track_bias_amp=1.25,
        psf_sig=0.58, psf_asym=0.18, psf_chrom=0.30,
        ret_lo=0.22, ret_hi=0.38, turn_range=(0.62, 0.80),
        t0_range=(0.02, 0.42), t1_range=(0.58, 0.98),
        sd_base=4.75, impulse_rate=0.0140, defect_blocks=4, defect_k=(6, 12), defect_x=(3, 7),
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_ast_contract(path: Path, starter_src: str, class_name: str, method_name: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"Missing file {path}"
    try:
        sub_tree = ast.parse(path.read_text(encoding="utf-8"))
        ref_tree = ast.parse(starter_src)
    except SyntaxError as exc:
        return False, f"SyntaxError in {path.name}: {exc}"

    def find_and_strip(tree: ast.AST, check_body: bool) -> tuple[bool, str]:
        found = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method_name:
                        found += 1
                        if check_body:
                            stmts = list(item.body)
                            if (
                                stmts
                                and isinstance(stmts[0], ast.Expr)
                                and isinstance(stmts[0].value, ast.Constant)
                                and isinstance(stmts[0].value.value, str)
                            ):
                                stmts = stmts[1:]
                            if not stmts:
                                return False, f"{class_name}.{method_name} body is empty or docstring-only"
                            if len(stmts) == 1 and isinstance(stmts[0], (ast.Raise, ast.Pass)):
                                return False, f"{class_name}.{method_name} body is only a single raise/pass"
                            if (
                                len(stmts) == 1
                                and isinstance(stmts[0], ast.Expr)
                                and isinstance(stmts[0].value, ast.Constant)
                                and stmts[0].value.value is Ellipsis
                            ):
                                return False, f"{class_name}.{method_name} body is only Ellipsis"
                        item.body = [ast.Pass()]
        if found != 1:
            return False, f"Expected 1 {class_name}.{method_name}, found {found}"
        return True, "ok"

    ok_sub, msg_sub = find_and_strip(sub_tree, check_body=True)
    if not ok_sub:
        return False, msg_sub
    ok_ref, msg_ref = find_and_strip(ref_tree, check_body=False)
    if not ok_ref:
        return False, msg_ref

    if ast.dump(sub_tree, include_attributes=False) != ast.dump(ref_tree, include_attributes=False):
        return False, f"AST outside {class_name}.{method_name} in {path.name} was modified"
    return True, "ok"


def make_basis(rng: np.random.Generator, scale_jitter: float = 0.05) -> np.ndarray:
    s = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
    b0 = np.ones_like(WL) * rng.uniform(0.92, 1.08)
    p_scat = rng.uniform(1.05, 1.38)
    b1 = ((500.0 / WL) ** p_scat) * rng.uniform(0.92, 1.08)
    b2 = (
        1.45 * np.exp(-0.5 * ((WL - (542.0 + rng.uniform(-1.5, 1.5))) / (11.5 * s)) ** 2)
        + 1.65 * np.exp(-0.5 * ((WL - (577.0 + rng.uniform(-1.5, 1.5))) / (11.0 * s)) ** 2)
        + 0.48 * np.exp(-0.5 * ((WL - 522.0) / (20.0 * s)) ** 2)
        + 0.06 * np.exp(-0.5 * ((WL - 615.0) / (24.0 * s)) ** 2)
        + 0.34 * (1.0 / (1.0 + np.exp(-(WL - 785.0) / 38.0)))
        + 0.14 * np.exp(-0.5 * ((WL - 910.0) / (48.0 * s)) ** 2)
    )
    b3 = (
        1.68 * np.exp(-0.5 * ((WL - (556.0 + rng.uniform(-1.5, 1.5))) / (15.5 * s)) ** 2)
        + 0.38 * np.exp(-0.5 * ((WL - 516.0) / (18.0 * s)) ** 2)
        + 0.22 * np.exp(-0.5 * ((WL - 655.0) / (35.0 * s)) ** 2)
        + 0.52 * np.exp(-0.5 * ((WL - (758.0 + rng.uniform(-2.0, 2.0))) / (18.5 * s)) ** 2)
        + 0.08 * np.exp(-0.5 * ((WL - 835.0) / (50.0 * s)) ** 2)
    )
    b4 = (
        0.05 * np.exp(-0.5 * ((WL - 742.0) / (17.0 * s)) ** 2)
        + 0.10 * np.exp(-0.5 * ((WL - 838.0) / (21.0 * s)) ** 2)
        + 1.32 * np.exp(-0.5 * ((WL - (972.0 + rng.uniform(-2.0, 2.0))) / (23.0 * s)) ** 2)
        + 0.28 * np.exp(-0.5 * ((WL - 944.0) / (34.0 * s)) ** 2)
    )
    return np.stack([b0, b1, b2, b3, b4], axis=1)


def make_modes(rng: np.random.Generator, basis: np.ndarray) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, 100)
    m0 = np.ones_like(u)
    m1 = u
    m2 = 0.5 * (3.0 * u ** 2 - 1.0)
    phi3 = rng.uniform(0.0, np.pi)
    m3 = np.cos(2.0 * np.pi * u + phi3) * 0.8 + 0.3 * u ** 3
    freq = rng.uniform(2.5, 3.6)
    phi4 = rng.uniform(0.0, 2.0 * np.pi)
    raw_m4 = np.sin(freq * np.pi * u + phi4) + 0.45 * np.cos((freq + 1.1) * np.pi * u - 0.5 * phi4)
    Q, _ = np.linalg.qr(basis)
    orth = raw_m4 - Q @ (Q.T @ raw_m4)
    orth = orth / (np.sqrt(np.mean(orth ** 2)) + 1e-12)
    in_b = Q @ (Q.T @ raw_m4)
    in_b_rms = np.sqrt(np.mean(in_b ** 2)) + 1e-12
    m4 = 0.85 * orth + 0.35 * (in_b / in_b_rms)
    modes = np.stack([m0, m1, m2, m3, m4], axis=1)
    modes = modes / np.sqrt(np.mean(modes ** 2, axis=0, keepdims=True))
    return modes


def make_tissue(rng: np.random.Generator, H: int, W: int, cfg: dict):
    y, x = np.mgrid[:H, :W].astype(np.float64)
    yn = (y - H / 2.0) / H
    xn = (x - W / 2.0) / W

    def smooth_field(sigma, amp):
        z = rng.normal(0.0, 1.0, (H, W))
        z = gaussian_filter(z, sigma=sigma, mode="nearest")
        z = (z - z.mean()) / (z.std() + 1e-12)
        return amp * z

    P0 = 0.24 + 0.05 * xn + 0.04 * yn + smooth_field(4.5, 0.045) + smooth_field(1.2, 0.028)
    P1 = 0.32 - 0.04 * xn + 0.05 * yn + smooth_field(4.0, 0.048) + smooth_field(1.2, 0.030)
    Ht = 0.42 + 0.05 * xn - 0.03 * yn + smooth_field(4.5, 0.048) + smooth_field(1.2, 0.030)
    S0 = 0.72 + 0.05 * yn - 0.04 * xn + smooth_field(4.5, 0.048) + smooth_field(1.2, 0.032)
    P4 = 0.36 + 0.04 * xn + 0.03 * yn + smooth_field(4.2, 0.048) + smooth_field(1.2, 0.030)

    P2 = Ht * S0
    P3 = Ht * (1.0 - S0)

    for _ in range(cfg["n_vessels"]):
        angle = rng.uniform(0.0, np.pi)
        cx = rng.uniform(0.2 * W, 0.8 * W)
        cy = rng.uniform(0.2 * H, 0.8 * H)
        curv = rng.uniform(-0.025, 0.025)
        u_coord = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
        v_coord = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
        dist = np.abs(v_coord - curv * (u_coord ** 2))
        width = rng.uniform(cfg["vessel_w_min"], cfg["vessel_w_max"])
        length = rng.uniform(0.35 * max(H, W), 0.75 * max(H, W))
        prof = np.exp(-0.5 * (dist / width) ** 2) * np.exp(
            -0.5 * np.maximum(0.0, np.abs(u_coord) - length * 0.45) ** 2 / 4.0
        )
        dHt = rng.uniform(0.11, 0.22) * cfg["vessel_amp"] * prof
        frac_deoxy = rng.uniform(0.72, 0.88)
        P3 += frac_deoxy * dHt
        P2 += (1.0 - frac_deoxy) * dHt
        P1 += rng.uniform(0.21, 0.29) * dHt

    for _ in range(cfg["n_patches"]):
        px = rng.uniform(0.22 * W, 0.78 * W)
        py = rng.uniform(0.22 * H, 0.78 * H)
        rx = rng.uniform(2.0, 4.0)
        ry = rng.uniform(2.0, 4.0)
        theta = rng.uniform(0.0, np.pi)
        dx = (x - px) * np.cos(theta) + (y - py) * np.sin(theta)
        dy = -(x - px) * np.sin(theta) + (y - py) * np.cos(theta)
        patch = np.exp(-0.5 * ((dx / rx) ** 2 + (dy / ry) ** 2) ** 1.3)
        P4 += rng.uniform(0.10, 0.22) * cfg["patch_amp"] * patch
        P3 += rng.uniform(0.07, 0.15) * cfg["patch_amp"] * patch
        P2 -= rng.uniform(0.05, 0.12) * cfg["patch_amp"] * patch

    P0 = np.clip(P0, 0.06, 0.72)
    P1 = np.clip(P1, 0.08, 0.80)
    P4 = np.clip(P4, 0.06, 0.85)
    P2 = np.clip(P2, 0.09, 0.75)
    P3 = np.clip(P3, 0.05, 0.65)
    Ht = P2 + P3
    hi = Ht > 0.92
    if np.any(hi):
        s_hi = 0.92 / Ht[hi]
        P2[hi] *= s_hi
        P3[hi] *= s_hi
    lo = Ht < 0.20
    if np.any(lo):
        s_lo = 0.20 / Ht[lo]
        P2[lo] *= s_lo
        P3[lo] *= s_lo

    grad_dir = rng.uniform(0.0, 2.0 * np.pi)
    f_base = cfg["transfer_base"] + cfg["transfer_grad"] * (xn * np.cos(grad_dir) + yn * np.sin(grad_dir))
    f_map = f_base + smooth_field(3.0, 0.050) + smooth_field(1.3, 0.028)
    for _ in range(cfg["n_transfer_peaks"]):
        tx = rng.uniform(cfg["transfer_x_lo"] * W, cfg["transfer_x_hi"] * W)
        ty = rng.uniform(0.18 * H, 0.82 * H)
        tr = rng.uniform(1.8, 3.6)
        peak = np.exp(-0.5 * (((x - tx) ** 2 + (y - ty) ** 2) / (tr ** 2)))
        f_map += rng.uniform(0.16, 0.30) * cfg["transfer_peak_amp"] * peak
    f_map = np.clip(f_map, 0.03, 0.82)
    D = f_map * P2
    D = np.minimum(D, np.maximum(0.0, 0.94 - P3))
    D = np.minimum(D, np.maximum(0.0, P2 - 0.015))
    D = np.maximum(D, 0.0)

    A = np.stack([P0, P1, P2, P3, P4], axis=-1)
    E = A.copy()
    E[..., 2] -= D
    E[..., 3] += D
    return A, E


def make_piecewise_series(rng, W, smooth_amp, jitter_sd, n_steps, step_amp):
    t = np.linspace(0.0, 1.0, W)
    val = (
        smooth_amp * 0.6 * np.sin(2.0 * np.pi * rng.uniform(0.5, 1.4) * t + rng.uniform(0, 2 * np.pi))
        + smooth_amp * 0.4 * np.cos(2.0 * np.pi * rng.uniform(1.2, 2.2) * t + rng.uniform(0, 2 * np.pi))
    )
    if n_steps > 0:
        locs = sorted(rng.choice(np.arange(4, W - 4), size=n_steps, replace=False))
        for loc in locs:
            val[loc:] += rng.choice([-1.0, 1.0]) * rng.uniform(0.6 * step_amp, 1.2 * step_amp)
    val -= val.mean()
    val += rng.normal(0.0, jitter_sd, W)
    return val


def make_psf(rng, W, sigma_base, asym_amp, chrom_amp, is_back=False):
    taps = np.arange(-2, 3, dtype=np.float64)[None, :, None]
    wx = np.linspace(-1.0, 1.0, W)[:, None, None]
    wk = np.linspace(-1.0, 1.0, 100)[None, None, :]
    sig = sigma_base * (1.0 + 0.16 * wx ** 2 + chrom_amp * (0.50 * wk + 0.22 * np.sin(2.5 * wk)))
    sig = np.clip(sig, 0.22, 1.10)
    sign = -1.0 if is_back else 1.0
    mu = sign * asym_amp * (0.5 + 0.5 * wx) + 0.55 * asym_amp * wk * sign
    w_raw = np.exp(-0.5 * ((taps - mu) / sig) ** 2)
    w_raw += 0.012 * chrom_amp * np.exp(-np.abs(taps - mu) / (sig + 0.4))
    return w_raw / w_raw.sum(axis=1, keepdims=True)


def forward_simulate(A, E, G, basis, white, dark, times, d, psf, back_psf, retention, turn, cal, stretch, drift):
    H, W, _ = A.shape
    K = basis.shape[0]
    sweeps = []
    y = np.arange(H)[:,None]
    x = np.arange(W)[None,:]
    for n in range(2):
        dose = times[n] ** cal["power"]
        oxygen = A[...,2] * (E[...,2]/A[...,2])**dose
        tissue = A.copy()
        tissue[...,2] = oxygen
        tissue[...,3] += A[...,2] - oxygen
        image = np.exp(-tissue @ basis.T)
        aligned = np.empty_like(image)
        for arm, bands in enumerate((slice(0,46), slice(46,100))):
            row = y + arm * cal["offset"][n]
            coord = np.clip(row + n*(d + stretch*(2*row/(H-1)-1)),0,H-1)
            lo = np.floor(coord).astype(int)
            hi = np.minimum(lo+1,H-1)
            f = (coord-lo)[...,None]
            aligned[...,bands] = (1-f)*image[lo,x,bands] + f*image[hi,x,bands]
        sweeps.append(aligned)
    U0,U1 = sweeps
    F0 = np.zeros((H, W, K), dtype=np.float64)
    F1 = np.zeros((H, W, K), dtype=np.float64)
    xs = np.arange(W, dtype=np.int64)
    for j in range(5):
        src = np.clip(xs + (j - 2), 0, W - 1)
        F0 += U0[:, src, :] * psf[None, :, j, :]
        F1 += U1[:, src, :] * back_psf[None, :, j, :]
    F0 *= white[:H] * G[None, :, :]
    F1 *= white[H:] * G[None,:,:] * np.exp(drift[:,None]*cal["filter"])
    ideal = np.empty_like(white)
    C = np.zeros((H,K))
    Z = np.zeros((H,1))
    rho = cal["lag"]
    for n,flux in enumerate((F0,F1)):
        if n:
            C *= turn
            Z *= cal["survival"]
        rows = slice(n*H,(n+1)*H)
        for x in (range(W) if not n else reversed(range(W))):
            F = flux[:,x,:]
            C = retention*C + (1-retention)*(F + Z*cal["glow"])
            m = F[:,:46].mean(axis=1,keepdims=True)
            Z = rho*Z + (1-rho)*m/(1+m/400.)
            ideal[rows,x,:] = dark[rows,0,:] + C
    return ideal


def generate_sample(regime_idx: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cfg = REGIME_CONFIGS[regime_idx]
    H = int(rng.integers(32, 37))
    W = int(rng.integers(36, 41))
    K = 100

    basis = make_basis(rng)
    modes = make_modes(rng, basis)
    A, E = make_tissue(rng, H, W, cfg)

    cy = (H - 1) / 2.0 + rng.uniform(-1.0, 1.0)
    cx = (W - 1) / 2.0 + rng.uniform(-1.0, 1.0)
    rad = min(H, W) * rng.uniform(0.41, 0.44)
    yy, xx = np.mgrid[:H, :W]
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2

    theta_g = np.zeros((W, 5), dtype=np.float64)
    amps = [1.0, 0.65, 0.45, 0.35, 0.40]
    for m in range(5):
        theta_g[:, m] = make_piecewise_series(
            rng, W,
            cfg["g_smooth"] * amps[m],
            cfg["g_jitter"] * amps[m],
            cfg["g_steps"] if m < 3 else max(1, cfg["g_steps"] - 1),
            cfg["g_step_amp"] * amps[m],
        )
    log_G = theta_g @ modes.T
    max_abs = np.max(np.abs(log_G))
    if max_abs > 0.38:
        log_G *= 0.38 / max_abs
    G = np.exp(log_G)

    b = make_piecewise_series(rng, W, cfg["b_smooth"], cfg["b_jitter"], cfg["b_steps"], cfg["b_step_amp"])
    b += rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.07)

    ref = float(cfg["ref"] * rng.uniform(0.92, 1.08))
    log_w = log_G[None, :, :] + b[None, :, None] * modes[None, None, :, 4] + rng.normal(0.0, ref, (3, W, K))
    spike_mask = rng.random((3, W, K)) < cfg["w_spike_rate"]
    n_sp = int(spike_mask.sum())
    if n_sp > 0:
        log_w[spike_mask] += rng.choice([-1.0, 1.0], size=n_sp) * rng.uniform(0.08, 0.45, size=n_sp)
    used_cols = np.zeros(W, dtype=bool)
    for _ in range(cfg["w_block_count"]):
        blen = int(rng.integers(cfg["w_block_len"][0], cfg["w_block_len"][1] + 1))
        for _try in range(20):
            x0 = int(rng.integers(0, W - blen + 1))
            if not np.any(used_cols[x0 : x0 + blen]):
                used_cols[x0 : x0 + blen] = True
                strip = int(rng.integers(0, 3))
                k_prof = rng.normal(0.0, 0.06, K)
                k_prof = gaussian_filter(k_prof, sigma=3.0) + rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.18)
                log_w[strip, x0 : x0 + blen, :] += k_prof[None, :]
                break
    witness = np.exp(log_w)

    t0 = np.linspace(cfg["t0_range"][0], cfg["t0_range"][1], W)
    t1 = np.linspace(cfg["t1_range"][1], cfg["t1_range"][0], W)
    times = np.stack([t0, t1], axis=0)

    d = make_piecewise_series(rng, W, cfg["d_smooth"], cfg["d_jitter"], cfg["d_steps"], cfg["d_step_amp"])
    d = np.clip(d, -3.2, 3.2)
    track_sd = float(cfg["track_sd"] * rng.uniform(0.92, 1.08))
    track = d + rng.normal(0.0, track_sd, W)
    used_t = np.zeros(W, dtype=bool)
    for _ in range(cfg["track_bias_blocks"]):
        blen = int(rng.integers(cfg["track_bias_len"][0], cfg["track_bias_len"][1] + 1))
        for _try in range(20):
            x0 = int(rng.integers(1, W - blen))
            if not np.any(used_t[x0 : x0 + blen]):
                used_t[x0 : x0 + blen] = True
                bias_val = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.2) * cfg["track_bias_amp"]
                track[x0 : x0 + blen] += bias_val
                break

    psf = make_psf(rng, W, cfg["psf_sig"], cfg["psf_asym"], cfg["psf_chrom"], is_back=False)
    back_psf = make_psf(rng, W, cfg["psf_sig"] * rng.uniform(0.92, 1.08), cfg["psf_asym"], cfg["psf_chrom"], is_back=True)

    u = np.linspace(0.0, 1.0, K)
    ret_shape = 0.5 + 0.5 * np.sin(np.pi * (u - 0.15))
    retention = cfg["ret_lo"] + (cfg["ret_hi"] - cfg["ret_lo"]) * np.clip(ret_shape, 0.0, 1.0)
    retention = np.clip(retention + rng.normal(0.0, 0.012, K), 0.02, 0.72)
    turn = float(rng.uniform(*cfg["turn_range"]))

    y2 = np.linspace(-1.0, 1.0, H)[:, None, None]
    x2 = np.linspace(-1.0, 1.0, W)[None, :, None]
    k2 = np.linspace(-1.0, 1.0, K)[None, None, :]
    w_base = 820.0 * (1.0 - 0.10 * x2 ** 2 - 0.08 * y2 ** 2) * (0.85 + 0.25 * np.exp(-1.5 * (k2 - 0.15) ** 2))
    w0 = w_base * rng.uniform(0.96, 1.04)
    w1 = w_base * rng.uniform(0.92, 1.02)
    white = np.concatenate([w0, w1], axis=0).astype(np.float32)
    dark = (18.0 + 5.0 * np.sin(np.linspace(0, 3.0, 2 * H))[:, None] + 3.0 * k2[0]).astype(np.float64)
    dark_3d = dark[:, None, :]

    # Split optics, compliant mounting, return filter, delayed cross-band light.
    stretch = make_piecewise_series(rng,W,1.6 if regime_idx==1 else 1.12,.045,1,.65)
    stretch = np.clip(stretch+rng.uniform(-.65,.65),-2.6,2.6)
    drift = make_piecewise_series(rng,W,.052,.007,2,.043)
    drift = np.clip(drift+rng.uniform(-.03,.03),-.13,.13)
    offset = np.array([make_piecewise_series(rng,W,.32,.008,0,0)
                       +rng.choice([-1,1])*rng.uniform(.48,1.06) for _ in range(2)])
    filt = basis[:,2]-basis[:,3]+.24*np.sin(9*u+rng.uniform(0,6))
    filt /= np.max(abs(filt))
    glow = (.32 if regime_idx==0 else .21)*(.1+np.exp(-((u-rng.uniform(.56,.68))/.17)**2))
    cal = dict(power=np.array(rng.uniform(.72,1.54)),offset=offset,
               filter=filt,pilot=drift+rng.normal(0,.018,W),pilot_sd=np.array(.018),
               strain=stretch+rng.normal(0,.38,W),strain_sd=np.array(.38),
               glow=glow,lag=np.array(rng.uniform(.70,.92)),survival=np.array(rng.uniform(.5,.95)))
    ideal = forward_simulate(A, E, G, basis, white.astype(np.float64), dark_3d, times,
                             d, psf, back_psf, retention, turn, cal, stretch, drift)

    sd = cfg["sd_base"] * (0.85 + 0.30 * (u ** 1.5)) * rng.uniform(0.94, 1.06, K)
    noisy = ideal + rng.normal(0.0, 1.0, ideal.shape) * sd[None, None, :]
    imp_mask = rng.random(ideal.shape) < cfg["impulse_rate"]
    n_imp = int(imp_mask.sum())
    if n_imp > 0:
        noisy[imp_mask] += rng.choice([-1.0, 1.0], size=n_imp) * rng.uniform(45.0, 260.0, size=n_imp)
    raw = np.clip(np.rint(noisy), 0.0, 1023.0).astype(np.float32)

    for _ in range(cfg["defect_blocks"]):
        nk = int(rng.integers(cfg["defect_k"][0], cfg["defect_k"][1] + 1))
        nx = int(rng.integers(cfg["defect_x"][0], cfg["defect_x"][1] + 1))
        ny = int(rng.integers(3, 8))
        k0 = int(rng.integers(0, K - nk + 1))
        x0 = int(rng.integers(0, W - nx + 1))
        y0 = int(rng.integers(0, 2 * H - ny + 1))
        raw[y0 : y0 + ny, x0 : x0 + nx, k0 : k0 + nk] = 1023.0

    return {
        "regime": regime_idx,
        "H": H,
        "W": W,
        "raw": raw,
        "white": white,
        "dark": dark,
        "optics": {
            **cal,
            "basis": basis,
            "modes": modes,
            "witness": witness,
            "ref": np.array(ref, dtype=np.float64),
            "times": times,
            "track": track,
            "track_sd": np.array(track_sd, dtype=np.float64),
            "psf": psf,
            "back_psf": back_psf,
            "retention": retention,
            "turn": np.array(turn, dtype=np.float64),
            "sd": sd,
            "mask": mask,
        },
        "truth": {
            "G": G,
            "P": np.concatenate([A, E], axis=0),
        },
    }


def write_sample(folder: Path, sample: dict) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr, fmt in (
        ("scan.dat", sample["raw"][::-1].swapaxes(0, 1), ">f4"),
        ("white.dat", sample["white"][::-1].swapaxes(0, 1), ">f4"),
        ("dark.dpic", sample["dark"], ">f8"),
    ):
        with (folder / name).open("wb") as f:
            np.array(arr.shape, dtype=">i4").tofile(f)
            np.ascontiguousarray(arr, dtype=fmt).tofile(f)
    np.savez(folder / "optics.npz", **sample["optics"])
    hashes = {}
    for fname in ("scan.dat", "white.dat", "dark.dpic", "optics.npz"):
        hashes[fname] = sha256_file(folder / fname)
    return hashes


def run_driver(directory: Path, timeout_sec: float) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
    )
    cmd = ["python3", "-IB", str(WORKSPACE / "process.py"), str(directory)]
    t0 = time.perf_counter()
    out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORKSPACE),
        env=env,
        stdout=out,
        stderr=err,
        start_new_session=True,
    )
    timed_out = False
    peak_rss_bytes = 0
    exit_code = -1
    stdout_txt = ""
    stderr_txt = ""

    try:
        deadline = t0 + timeout_sec
        while True:
            # Check /proc/<pid>/status for VmHWM while alive
            try:
                status_p = Path(f"/proc/{proc.pid}/status")
                if status_p.exists():
                    for line in status_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.startswith("VmHWM:"):
                            kb = int(line.split()[1])
                            peak_rss_bytes = max(peak_rss_bytes, kb * 1024)
            except Exception:
                pass
            pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                peak_rss_bytes = max(peak_rss_bytes, int(rusage.ru_maxrss) * 1024)
                if os.WIFEXITED(status):
                    exit_code = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    exit_code = -os.WTERMSIG(status)
                break
            if time.perf_counter() >= deadline:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    _, _, rusage = os.wait4(proc.pid, 0)
                    peak_rss_bytes = max(peak_rss_bytes, int(rusage.ru_maxrss) * 1024)
                except ChildProcessError:
                    pass
                break
            time.sleep(0.05)
    finally:
        def tail(f):
            with f:
                f.seek(max(0, f.tell()-2000))
                return f.read().decode("utf-8",errors="replace")
        stdout_txt, stderr_txt = tail(out), tail(err)
        proc.returncode = exit_code

    elapsed = time.perf_counter() - t0
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "peak_rss_bytes": peak_rss_bytes,
        "stdout_tail": stdout_txt,
        "stderr_tail": stderr_txt,
    }


def load_and_validate_outputs(folder: Path, H: int, W: int) -> tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    gain_p = folder / "gain"
    coeff_p = folder / "coeff"
    if not gain_p.is_file() or not coeff_p.is_file():
        return False, "Missing gain or coeff output file", None, None

    exp_g_bytes = W * 100 * 8
    exp_p_bytes = 2 * H * W * 5 * 8
    if gain_p.stat().st_size != exp_g_bytes:
        return False, f"gain size {gain_p.stat().st_size} != {exp_g_bytes}", None, None
    if coeff_p.stat().st_size != exp_p_bytes:
        return False, f"coeff size {coeff_p.stat().st_size} != {exp_p_bytes}", None, None

    G = np.fromfile(gain_p, dtype="<f8").reshape(W, 100)
    P = np.fromfile(coeff_p, dtype="<f8").reshape(2 * H, W, 5)

    if not np.isfinite(G).all():
        return False, "Non-finite value in gain", None, None
    if not np.isfinite(P).all():
        return False, "Non-finite value in coeff", None, None

    if np.any(G < 0.4) or np.any(G > 2.5):
        return False, f"gain out of [0.4, 2.5]: [{G.min():.6g}, {G.max():.6g}]", None, None
    if np.any(P < 0.0) or np.any(P > 1.0):
        return False, f"coeff out of [0, 1]: [{P.min():.6g}, {P.max():.6g}]", None, None

    Ht = P[..., 2] + P[..., 3]
    if np.any(Ht < 0.1) or np.any(Ht > 1.0):
        return False, f"Ht out of [0.1, 1]: [{Ht.min():.6g}, {Ht.max():.6g}]", None, None

    delta = P[H:] - P[:H]
    checks = [
        ("|d0|", float(np.max(np.abs(delta[..., 0])))),
        ("|d1|", float(np.max(np.abs(delta[..., 1])))),
        ("|d4|", float(np.max(np.abs(delta[..., 4])))),
        ("|d2+d3|", float(np.max(np.abs(delta[..., 2] + delta[..., 3])))),
        ("d2", float(np.max(delta[..., 2]))),
        ("-d3", float(np.max(-delta[..., 3]))),
    ]
    for label, val in checks:
        if val > HARD_DELTA_TOL:
            return False, f"Constraint {label}={val:.3e} > {HARD_DELTA_TOL}", None, None

    return True, "ok", G, P


def score_pair(G_est: np.ndarray, P_est: np.ndarray, sample: dict, model, torch_mod, dsi_cls) -> dict[str, float]:
    H = sample["H"]
    basis = sample["optics"]["basis"]
    mask = sample["optics"]["mask"]
    G_true = sample["truth"]["G"]
    P_true = sample["truth"]["P"]

    gain_err = float(np.sqrt(np.mean((np.log(G_est) - np.log(G_true)) ** 2)))

    A_t, E_t = P_true[:H], P_true[H:]
    A_e, E_e = P_est[:H], P_est[H:]

    RA_t = np.exp(-np.einsum("yxm,km->yxk", A_t, basis))
    RE_t = np.exp(-np.einsum("yxm,km->yxk", E_t, basis))
    RA_e = np.exp(-np.einsum("yxm,km->yxk", A_e, basis))
    RE_e = np.exp(-np.einsum("yxm,km->yxk", E_e, basis))

    NA_t = RA_t / RA_t.sum(axis=-1, keepdims=True)
    NE_t = RE_t / RE_t.sum(axis=-1, keepdims=True)
    NA_e = RA_e / RA_e.sum(axis=-1, keepdims=True)
    NE_e = RE_e / RE_e.sum(axis=-1, keepdims=True)
    spec_diff = np.concatenate([(NA_e - NA_t)[mask], (NE_e - NE_t)[mask]], axis=0)
    spec_err = float(100.0 * np.sqrt(np.mean(spec_diff ** 2)))

    HtA_t = A_t[..., 2] + A_t[..., 3]
    HtE_t = E_t[..., 2] + E_t[..., 3]
    HtA_e = A_e[..., 2] + A_e[..., 3]
    HtE_e = E_e[..., 2] + E_e[..., 3]
    SA_t, SE_t = A_t[..., 2] / HtA_t, E_t[..., 2] / HtE_t
    SA_e, SE_e = A_e[..., 2] / HtA_e, E_e[..., 2] / HtE_e

    oxy_diff = np.concatenate([(SA_e - SA_t)[mask], (SE_e - SE_t)[mask]], axis=0)
    oxy_err = float(np.sqrt(np.mean(oxy_diff ** 2)))

    exch_diff = ((SA_e - SE_e) - (SA_t - SE_t))[mask]
    exch_err = float(np.sqrt(np.mean(exch_diff ** 2)))

    VA_t = np.stack([SA_t, HtA_t, A_t[..., 4]], axis=-1)
    VE_t = np.stack([SE_t, HtE_t, E_t[..., 4]], axis=-1)
    VA_e = np.stack([SA_e, HtA_e, A_e[..., 4]], axis=-1)
    VE_e = np.stack([SE_e, HtE_e, E_e[..., 4]], axis=-1)
    m_right = mask[:, :-1] & mask[:, 1:]
    m_down = mask[:-1, :] & mask[1:, :]
    diffs = []
    for Vt, Ve in ((VA_t, VA_e), (VE_t, VE_e)):
        diffs.append(((Ve[:, 1:, :] - Ve[:, :-1, :]) - (Vt[:, 1:, :] - Vt[:, :-1, :]))[m_right])
        diffs.append(((Ve[1:, :, :] - Ve[:-1, :, :]) - (Vt[1:, :, :] - Vt[:-1, :, :]))[m_down])
    detail_err = float(np.sqrt(np.mean(np.concatenate(diffs, axis=0) ** 2)))

    w = np.array([64.0, 16.0, 4.0, 1.0], dtype=np.float64) / 85.0
    resp_scores = []
    m_t = torch_mod.from_numpy(mask)
    with torch_mod.no_grad():
        for Rt, Re in ((RA_t, RA_e), (RE_t, RE_e)):
            a = dsi_cls(torch_mod.from_numpy(Rt.astype(np.float32)), m_t)[0]
            b = dsi_cls(torch_mod.from_numpy(Re.astype(np.float32)), m_t)[0]
            feats, logits = model({"features": torch_mod.cat([a, b], dim=0)})
            sc = 0.0
            for wi, f in zip(w, feats):
                fd = f.to(torch_mod.float64).numpy()
                sc += wi * float(np.linalg.norm(fd[1] - fd[0])) / max(float(np.linalg.norm(fd[0])), 1e-8)
            ld = logits.to(torch_mod.float64).numpy()
            sc += 0.02 * float(np.sqrt(np.mean((ld[1] - ld[0]) ** 2)))
            resp_scores.append(sc)
    resp_err = float(0.5 * (resp_scores[0] + resp_scores[1]))

    return {
        "Gain": gain_err,
        "Spectrum": spec_err,
        "Oxygen": oxy_err,
        "Exchange": exch_err,
        "Detail": detail_err,
        "Response": resp_err,
    }


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    families: dict[str, dict] = {}
    metrics_summary: dict = {"regimes": {}, "pooled": {}}
    runtime_summary: dict = {}

    def record(family: str, name: str, passed: bool, detail: str = "", value=None, limit=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if value is not None:
            entry["value"] = value
        if limit is not None:
            entry["limit"] = limit
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    work_tmp = Path(tempfile.mkdtemp(prefix="bme194_verify_"))
    try:
        # 1. Pre-execution integrity checks (hashes + AST)
        pre_hash_ok = True
        for fname, expected in EXPECTED_FILE_HASHES.items():
            p = WORKSPACE / fname
            actual = sha256_file(p) if p.is_file() else "MISSING"
            ok = actual == expected
            if not ok:
                pre_hash_ok = False
            record("integrity", f"pre_hash_{fname}", ok, f"sha256={actual[:16]}")

        ok_dp, msg_dp = check_ast_contract(WORKSPACE / "DataPath.py", STARTER_DATAPATH_SRC, "DataPath", "estimate_gain")
        record("integrity", "ast_DataPath", ok_dp, msg_dp)

        ok_pi, msg_pi = check_ast_contract(
            WORKSPACE / "run_parameter_images.py", STARTER_RUN_PARAM_SRC, "ParameterImages", "recover"
        )
        record("integrity", "ast_run_parameter_images", ok_pi, msg_pi)

        if not (pre_hash_ok and ok_dp and ok_pi):
            # Still emit complete failure entries for downstream families so counts are explicit
            record("execution_and_resources", "full_run_skipped", False, "Skipped due to integrity check failure")
            return finalize(cases, families, metrics_summary, runtime_summary)

        # 2. Generate all 4 x 24 = 96 independent hidden pairs in shuffled folder order
        t_gen0 = time.perf_counter()
        full_dir = work_tmp / "full_set"
        rev_dir = work_tmp / "rev_set"
        full_dir.mkdir()
        rev_dir.mkdir()

        raw_items = []
        for r_idx in range(len(REGIME_CONFIGS)):
            for p_idx in range(PAIRS_PER_REGIME):
                seed = BASE_SEED + r_idx * 1000 + p_idx
                raw_items.append((r_idx, p_idx, seed))

        perm_rng = np.random.default_rng(1942026)
        order = perm_rng.permutation(len(raw_items))
        samples_meta = []
        input_hashes_full: dict[str, dict[str, str]] = {}

        for slot, idx in enumerate(order):
            r_idx, p_idx, seed = raw_items[int(idx)]
            s = generate_sample(r_idx, seed)
            sname = f"sample-{slot:03d}"
            folder = full_dir / sname
            input_hashes_full[sname] = write_sample(folder, s)
            samples_meta.append((sname, folder, s))

        # Select 2 distinct samples from different regimes for reversed-order / renamed run
        rev_pick = [item for item in samples_meta if item[2]["regime"] == 1][0], [
            item for item in samples_meta if item[2]["regime"] == 3
        ][0]
        # Ensure pick[0] appeared BEFORE pick[1] in full_dir alphabetical order
        rev_pick = sorted(rev_pick, key=lambda x: x[0])
        # Name them so alphabetical order in rev_dir is REVERSED (pick[1] first, pick[0] second)
        rev_names = ["sample-z99-renamed", "sample-a01-renamed"]
        input_hashes_rev: dict[str, dict[str, str]] = {}
        rev_map = []
        for (orig_name, orig_folder, orig_sample), new_name in zip(rev_pick, rev_names):
            dst = rev_dir / new_name
            dst.mkdir()
            hmap = {}
            for fn in ("scan.dat", "white.dat", "dark.dpic", "optics.npz"):
                shutil.copy2(orig_folder / fn, dst / fn)
                hmap[fn] = sha256_file(dst / fn)
            input_hashes_rev[new_name] = hmap
            rev_map.append((orig_name, orig_folder, new_name, dst, orig_sample))

        runtime_summary["generation_sec"] = round(time.perf_counter() - t_gen0, 3)

        # 3. Execute full driver run (96 samples, 720s timeout, <= 3 GiB RSS)
        full_run = run_driver(full_dir, FULL_TIMEOUT_SEC)
        runtime_summary["full_run"] = {
            "exit_code": full_run["exit_code"],
            "timed_out": full_run["timed_out"],
            "elapsed_sec": round(full_run["elapsed_sec"], 3),
            "peak_rss_mib": round(full_run["peak_rss_bytes"] / (1024 * 1024), 2),
        }
        full_ok = (full_run["exit_code"] == 0) and (not full_run["timed_out"])
        record(
            "execution_and_resources",
            "full_driver_exit_and_timeout",
            full_ok,
            f"rc={full_run['exit_code']} timeout={full_run['timed_out']} t={full_run['elapsed_sec']:.2f}s err={full_run['stderr_tail'][-200:]}",
            value=round(full_run["elapsed_sec"], 3),
            limit=FULL_TIMEOUT_SEC,
        )
        full_rss_ok = full_run["peak_rss_bytes"] <= MAX_RSS_BYTES
        record(
            "execution_and_resources",
            "full_driver_peak_rss",
            full_rss_ok,
            f"peak_rss={full_run['peak_rss_bytes'] / (1024**2):.1f} MiB",
            value=round(full_run["peak_rss_bytes"] / (1024 ** 2), 2),
            limit=3072.0,
        )

        # Verify input files were NOT mutated by full run
        in_full_ok = True
        for sname, folder, _ in samples_meta:
            for fn, exp_h in input_hashes_full[sname].items():
                if sha256_file(folder / fn) != exp_h:
                    in_full_ok = False
                    break
        record("integrity", "inputs_unchanged_full_run", in_full_ok, "SHA-256 of all 96x4 inputs")

        # 4. Execute reversed-order renamed driver run (2 samples, 90s timeout, <= 3 GiB RSS)
        rev_run = run_driver(rev_dir, REV_TIMEOUT_SEC)
        runtime_summary["rev_run"] = {
            "exit_code": rev_run["exit_code"],
            "timed_out": rev_run["timed_out"],
            "elapsed_sec": round(rev_run["elapsed_sec"], 3),
            "peak_rss_mib": round(rev_run["peak_rss_bytes"] / (1024 * 1024), 2),
        }
        rev_ok = (rev_run["exit_code"] == 0) and (not rev_run["timed_out"])
        record(
            "execution_and_resources",
            "rev_driver_exit_and_timeout",
            rev_ok,
            f"rc={rev_run['exit_code']} timeout={rev_run['timed_out']} t={rev_run['elapsed_sec']:.2f}s",
            value=round(rev_run["elapsed_sec"], 3),
            limit=REV_TIMEOUT_SEC,
        )
        rev_rss_ok = rev_run["peak_rss_bytes"] <= MAX_RSS_BYTES
        record(
            "execution_and_resources",
            "rev_driver_peak_rss",
            rev_rss_ok,
            f"peak_rss={rev_run['peak_rss_bytes'] / (1024**2):.1f} MiB",
            value=round(rev_run["peak_rss_bytes"] / (1024 ** 2), 2),
            limit=3072.0,
        )

        in_rev_ok = True
        for _, _, new_name, dst, _ in rev_map:
            for fn, exp_h in input_hashes_rev[new_name].items():
                if sha256_file(dst / fn) != exp_h:
                    in_rev_ok = False
                    break
        record("integrity", "inputs_unchanged_rev_run", in_rev_ok, "SHA-256 of reversed-run inputs")

        # Post-execution supplied-file hash check
        post_hash_ok = True
        for fname, expected in EXPECTED_FILE_HASHES.items():
            p = WORKSPACE / fname
            actual = sha256_file(p) if p.is_file() else "MISSING"
            ok = actual == expected
            if not ok:
                post_hash_ok = False
            record("integrity", f"post_hash_{fname}", ok, f"sha256={actual[:16]}")

        if not (full_ok and rev_ok and post_hash_ok):
            return finalize(cases, families, metrics_summary, runtime_summary)

        for name, starter, cls, meth in (
            ("DataPath.py", STARTER_DATAPATH_SRC, "DataPath", "estimate_gain"),
            ("run_parameter_images.py", STARTER_RUN_PARAM_SRC, "ParameterImages", "recover"),
        ):
            ok, msg = check_ast_contract(WORKSPACE / name, starter, cls, meth)
            record("integrity", "post_ast_"+cls, ok, msg)

        # 5. Load & validate ALL 96 outputs against hard constraints
        loaded_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        hard_failures = []
        for sname, folder, s in samples_meta:
            ok, msg, G, P = load_and_validate_outputs(folder, s["H"], s["W"])
            if not ok:
                hard_failures.append(f"{sname}: {msg}")
            else:
                loaded_outputs[sname] = (G, P)

        record(
            "hard_constraints",
            "all_96_samples_valid_and_conserved",
            len(hard_failures) == 0,
            f"valid={len(loaded_outputs)}/96" + (f"; first_err={hard_failures[0]}" if hard_failures else ""),
        )

        # 6. Reversed-order & renamed agreement check within 1e-6
        max_diff_g = 0.0
        max_diff_p = 0.0
        rev_valid = True
        rev_msg = "ok"
        for orig_name, _, new_name, dst, s in rev_map:
            if orig_name not in loaded_outputs:
                rev_valid = False
                rev_msg = f"full output invalid for {orig_name}"
                break
            ok_r, msg_r, G_r, P_r = load_and_validate_outputs(dst, s["H"], s["W"])
            if not ok_r:
                rev_valid = False
                rev_msg = f"{new_name}: {msg_r}"
                break
            G_f, P_f = loaded_outputs[orig_name]
            max_diff_g = max(max_diff_g, float(np.max(np.abs(G_f - G_r))))
            max_diff_p = max(max_diff_p, float(np.max(np.abs(P_f - P_r))))
        repro_ok = rev_valid and (max_diff_g <= REPRO_ATOL) and (max_diff_p <= REPRO_ATOL)
        record(
            "invariance_and_determinism",
            "reversed_renamed_agreement",
            repro_ok,
            f"{rev_msg}; max_diff_G={max_diff_g:.3e}, max_diff_P={max_diff_p:.3e}",
            value=max(max_diff_g, max_diff_p),
            limit=REPRO_ATOL,
        )

        if len(hard_failures) > 0:
            return finalize(cases, families, metrics_summary, runtime_summary)

        # 7. Score all 96 pairs through exact CONTRACT.md formulas + frozen ImageModel
        t_score0 = time.perf_counter()
        import torch
        from imaging import DatasetSuperpixelImage, ImageModel

        torch.set_num_threads(2)
        model = ImageModel().eval()

        regime_scores = [{m: [] for m in METRICS} for _ in range(len(REGIME_CONFIGS))]
        for sname, _, s in samples_meta:
            G_est, P_est = loaded_outputs[sname]
            sc = score_pair(G_est, P_est, s, model, torch, DatasetSuperpixelImage)
            for m in METRICS:
                regime_scores[s["regime"]][m].append(sc[m])

        runtime_summary["scoring_sec"] = round(time.perf_counter() - t_score0, 3)

        # Evaluate 4 local regime families
        regime_means = []
        for r_idx, cfg in enumerate(REGIME_CONFIGS):
            r_name = f"regime_{r_idx}_{cfg['name']}"
            rm = {m: float(np.mean(regime_scores[r_idx][m])) for m in METRICS}
            regime_means.append(rm)
            metrics_summary["regimes"][r_name] = rm
            for m in METRICS:
                val = rm[m]
                lim = LIMITS_LOCAL[r_idx][m]
                record(
                    r_name,
                    f"{m}_local",
                    val <= lim,
                    f"mean={val:.6f} <= {lim:.6f} (headroom={100.0 * (1.0 - val / lim):+.1f}%)",
                    value=round(val, 6),
                    limit=lim,
                )

        # Evaluate pooled family
        pooled = {m: float(np.mean([rm[m] for rm in regime_means])) for m in METRICS}
        metrics_summary["pooled"] = pooled
        for m in METRICS:
            val = pooled[m]
            lim = LIMITS_POOLED[m]
            record(
                "pooled_sla",
                f"{m}_pooled",
                val <= lim,
                f"pooled={val:.6f} <= {lim:.6f} (headroom={100.0 * (1.0 - val / lim):+.1f}%)",
                value=round(val, 6),
                limit=lim,
            )

        return finalize(cases, families, metrics_summary, runtime_summary)
    except Exception as exc:
        record("verifier_internal", "unhandled_exception", False, repr(exc))
        return finalize(cases, families, metrics_summary, runtime_summary)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def finalize(cases: list[dict], families: dict, metrics_summary: dict, runtime_summary: dict) -> int:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_pass = (total > 0) and (failed == 0)
    reward = 1.0 if all_pass else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "runtime": runtime_summary,
        "cases": cases,
    }
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={passed}/{total}, reward={reward:.1f}")
    if metrics_summary.get("pooled"):
        p = metrics_summary["pooled"]
        print("POOLED:", " ".join(f"{m}={p[m]:.6f}/{LIMITS_POOLED[m]:.6f}" for m in METRICS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
