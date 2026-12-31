#!/usr/bin/env python3
"""Independent hidden verifier for two-contrast PET/MR recovery."""

import ast
import copy
import gc
import json
import math
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import convolve1d, distance_transform_edt

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")

LIMITS_MEAN = {
    "source": 0.458,
    "t2": 0.00152,
    "interface": 0.00190,
    "lesion": 0.077,
    "physio": 0.0377,
}
LIMITS_INDIV = {
    "source": 0.530,
    "t2": 0.00180,
    "interface": 0.00213,
    "lesion": 0.1138,
    "physio": 0.0434,
}
MAX_RSS_MIB = 3072.0

PROTOCOLS = [
    # Family 1: abdominal_and_high_snr_baseline
    {
        "name": "p00_abdomen_baseline",
        "family": "abdominal_and_high_snr_baseline",
        "seed": 326301,
        "region": 3,
        "organ_probs": [0.95, 0.90, 0.80, 0.85],
        "n_lesions": (2, 3),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 10.5),
        "physio_diam": (5.0, 10.5),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.10, 0.18),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.018, 0.024),
        "pet_blur": 1.5,
        "pet_shift": (0.45, -0.35),
        "exposure": 90.0,
        "step_range": (72, 86),
    },
    {
        "name": "p01_thorax_high_snr_bias",
        "family": "abdominal_and_high_snr_baseline",
        "seed": 326302,
        "region": 2,
        "organ_probs": [0.90, 0.80, 0.70, 0.90],
        "n_lesions": (2, 3),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 10.5),
        "physio_diam": (5.0, 10.5),
        "c0_range": (0.06, 0.16),
        "grad_range": (0.12, 0.20),
        "quad_range": (-0.12, 0.12),
        "res_std": 0.020,
        "sigma_range": (0.015, 0.019),
        "pet_blur": 1.4,
        "pet_shift": (-0.50, 0.60),
        "exposure": 100.0,
        "step_range": (70, 84),
    },
    # Family 2: severe_coil_and_rician_noise
    {
        "name": "p02_pelvis_severe_coil_neg_offset",
        "family": "severe_coil_and_rician_noise",
        "seed": 326303,
        "region": 4,
        "organ_probs": [0.70, 0.90, 0.95, 0.90],
        "n_lesions": (2, 3),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 10.5),
        "physio_diam": (5.0, 10.5),
        "c0_range": (-0.12, 0.04),
        "grad_range": (0.15, 0.24),
        "quad_range": (-0.15, 0.15),
        "res_std": 0.024,
        "sigma_range": (0.026, 0.032),
        "pet_blur": 1.7,
        "pet_shift": (0.65, 0.50),
        "exposure": 80.0,
        "step_range": (72, 88),
    },
    {
        "name": "p03_abdomen_severe_coil_high_gain",
        "family": "severe_coil_and_rician_noise",
        "seed": 326304,
        "region": 3,
        "organ_probs": [0.95, 0.85, 0.75, 0.80],
        "n_lesions": (2, 3),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 10.5),
        "physio_diam": (5.0, 10.5),
        "c0_range": (0.10, 0.22),
        "grad_range": (0.15, 0.24),
        "quad_range": (-0.15, 0.15),
        "res_std": 0.024,
        "sigma_range": (0.024, 0.031),
        "pet_blur": 1.8,
        "pet_shift": (-0.70, -0.55),
        "exposure": 75.0,
        "step_range": (74, 90),
    },
    # Family 3: large_pet_misregistration_and_blur
    {
        "name": "p04_thorax_large_pet_shift_pos_neg",
        "family": "large_pet_misregistration_and_blur",
        "seed": 326305,
        "region": 2,
        "organ_probs": [0.85, 0.80, 0.75, 0.85],
        "n_lesions": (2, 2),
        "n_physio": (2, 3),
        "lesion_diam": (5.5, 10.5),
        "physio_diam": (5.5, 10.5),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.10, 0.18),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.019, 0.025),
        "pet_blur": 2.3,
        "pet_shift": (1.55, -1.15),
        "exposure": 75.0,
        "step_range": (70, 84),
    },
    {
        "name": "p05_pelvis_large_pet_shift_low_exp",
        "family": "large_pet_misregistration_and_blur",
        "seed": 326306,
        "region": 4,
        "organ_probs": [0.65, 0.90, 0.95, 0.85],
        "n_lesions": (2, 2),
        "n_physio": (2, 3),
        "lesion_diam": (5.5, 11.0),
        "physio_diam": (5.5, 11.0),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.11, 0.19),
        "quad_range": (-0.12, 0.12),
        "res_std": 0.020,
        "sigma_range": (0.020, 0.026),
        "pet_blur": 2.5,
        "pet_shift": (-1.20, 1.55),
        "exposure": 40.0,
        "step_range": (71, 85),
    },
    # Family 4: late_step_high_bridge_noise
    {
        "name": "p06_headneck_late_step",
        "family": "late_step_high_bridge_noise",
        "seed": 326307,
        "region": 1,
        "organ_probs": [0.95, 0.85, 0.90, 0.80],
        "n_lesions": (2, 2),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 9.5),
        "physio_diam": (5.0, 9.5),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.11, 0.19),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.018, 0.024),
        "pet_blur": 1.4,
        "pet_shift": (-0.50, 0.55),
        "exposure": 85.0,
        "step_range": (82, 102),
    },
    {
        "name": "p07_abdomen_late_step_low_exp",
        "family": "late_step_high_bridge_noise",
        "seed": 326308,
        "region": 3,
        "organ_probs": [0.95, 0.90, 0.70, 0.80],
        "n_lesions": (2, 3),
        "n_physio": (2, 3),
        "lesion_diam": (5.5, 11.0),
        "physio_diam": (5.5, 11.0),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.11, 0.19),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.021, 0.027),
        "pet_blur": 1.8,
        "pet_shift": (0.60, -0.50),
        "exposure": 35.0,
        "step_range": (80, 102),
    },
    # Family 5: high_ambiguity_lesion_vs_physio_hotspots
    {
        "name": "p08_headneck_dense_hotspots_weak_t1",
        "family": "high_ambiguity_lesion_vs_physio_hotspots",
        "seed": 326309,
        "region": 1,
        "organ_probs": [0.90, 0.85, 0.85, 0.75],
        "n_lesions": (2, 3),
        "n_physio": (3, 4),
        "lesion_diam": (4.8, 9.0),
        "physio_diam": (4.8, 9.0),
        "physio_uptake_mult": (0.92, 1.18),
        "table_shift": [
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [-0.03, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.02, 0.0, 0.05],
        ],
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.11, 0.19),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.018, 0.025),
        "pet_blur": 1.5,
        "pet_shift": (0.60, 0.45),
        "exposure": 70.0,
        "step_range": (72, 88),
    },
    {
        "name": "p09_thorax_adjacent_lesion_physio",
        "family": "high_ambiguity_lesion_vs_physio_hotspots",
        "seed": 326310,
        "region": 2,
        "organ_probs": [0.90, 0.85, 0.70, 0.90],
        "n_lesions": (2, 3),
        "n_physio": (3, 4),
        "lesion_diam": (5.0, 10.0),
        "physio_diam": (5.0, 10.0),
        "focus_sep": 9.5,
        "physio_uptake_mult": (0.95, 1.22),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.12, 0.19),
        "quad_range": (-0.12, 0.12),
        "res_std": 0.020,
        "sigma_range": (0.020, 0.027),
        "pet_blur": 1.7,
        "pet_shift": (-0.65, -0.55),
        "exposure": 60.0,
        "step_range": (74, 90),
    },
    # Family 6: disconnected_thighs_and_sparse_classes
    {
        "name": "p10_thighs_disconnected_sparse",
        "family": "disconnected_thighs_and_sparse_classes",
        "seed": 326311,
        "region": 5,
        "organ_probs": [0.0, 0.55, 0.45, 0.95],
        "n_lesions": (2, 2),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 9.5),
        "physio_diam": (5.0, 9.5),
        "c0_range": (-0.08, 0.12),
        "grad_range": (0.11, 0.19),
        "quad_range": (-0.11, 0.11),
        "res_std": 0.020,
        "sigma_range": (0.017, 0.024),
        "pet_blur": 1.5,
        "pet_shift": (0.65, -0.55),
        "exposure": 100.0,
        "step_range": (70, 86),
    },
    {
        "name": "p11_thighs_disconnected_hard",
        "family": "disconnected_thighs_and_sparse_classes",
        "seed": 326312,
        "region": 5,
        "organ_probs": [0.0, 0.40, 0.35, 0.95],
        "n_lesions": (2, 2),
        "n_physio": (2, 3),
        "lesion_diam": (5.0, 9.5),
        "physio_diam": (5.0, 9.5),
        "c0_range": (-0.10, 0.12),
        "grad_range": (0.14, 0.22),
        "quad_range": (-0.14, 0.14),
        "res_std": 0.022,
        "sigma_range": (0.022, 0.030),
        "pet_blur": 1.8,
        "pet_shift": (-0.75, 0.70),
        "exposure": 45.0,
        "step_range": (74, 90),
    },
]


def get_peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _mask_method_body(tree: ast.Module, class_name: str, method_name: str):
    """Replace the body of class_name.method_name with a canonical Pass node.
    Returns (found_count, original_body_list).
    """
    found = 0
    orig_body = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    found += 1
                    orig_body = list(item.body)
                    item.body = [ast.Pass()]
    return found, orig_body


def _is_stub_body(body_nodes) -> bool:
    """Return True if the method body is only docstring/pass/raise NotImplementedError."""
    meaningful = []
    for stmt in body_nodes:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        meaningful.append(stmt)
    if not meaningful:
        return True
    if len(meaningful) == 1 and isinstance(meaningful[0], ast.Raise):
        exc = meaningful[0].exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
            return True
    return False


def check_ast_integrity():
    ref_path = TESTS_DIR / "starter_ref.json"
    ref_sources = json.loads(ref_path.read_text(encoding="utf-8"))
    results = []

    # 1. interface.py exact AST match
    try:
        ref_tree = ast.parse(ref_sources["interface.py"])
        cand_src = (WORKSPACE / "interface.py").read_text(encoding="utf-8")
        cand_tree = ast.parse(cand_src)
        ok = ast.dump(ref_tree, include_attributes=False) == ast.dump(cand_tree, include_attributes=False)
        results.append(("ast_interface_intact", ok, "exact AST match" if ok else "interface.py modified"))
    except Exception as e:
        results.append(("ast_interface_intact", False, f"parse error: {e}"))

    # 2. diffusion.py outside Diffusion.correct_source body
    try:
        ref_tree = ast.parse(ref_sources["diffusion.py"])
        cand_tree = ast.parse((WORKSPACE / "diffusion.py").read_text(encoding="utf-8"))
        rc, _ = _mask_method_body(ref_tree, "Diffusion", "correct_source")
        cc, c_body = _mask_method_body(cand_tree, "Diffusion", "correct_source")
        ast_ok = (rc == 1 and cc == 1 and ast.dump(ref_tree, include_attributes=False) == ast.dump(cand_tree, include_attributes=False))
        stub_replaced = (c_body is not None) and (not _is_stub_body(c_body))
        ok = ast_ok and stub_replaced
        msg = "ok" if ok else f"ast_ok={ast_ok} stub_replaced={stub_replaced}"
        results.append(("ast_diffusion_boundary", ok, msg))
    except Exception as e:
        results.append(("ast_diffusion_boundary", False, f"parse error: {e}"))

    # 3. runner.py outside MedicalRunner.predict body
    try:
        ref_tree = ast.parse(ref_sources["runner.py"])
        cand_tree = ast.parse((WORKSPACE / "runner.py").read_text(encoding="utf-8"))
        rc, _ = _mask_method_body(ref_tree, "MedicalRunner", "predict")
        cc, c_body = _mask_method_body(cand_tree, "MedicalRunner", "predict")
        ast_ok = (rc == 1 and cc == 1 and ast.dump(ref_tree, include_attributes=False) == ast.dump(cand_tree, include_attributes=False))
        stub_replaced = (c_body is not None) and (not _is_stub_body(c_body))
        ok = ast_ok and stub_replaced
        msg = "ok" if ok else f"ast_ok={ast_ok} stub_replaced={stub_replaced}"
        results.append(("ast_runner_boundary", ok, msg))
    except Exception as e:
        results.append(("ast_runner_boundary", False, f"parse error: {e}"))

    return results


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = int(math.floor(4.0 * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    w /= w.sum()
    return w


def blur_mr(img: np.ndarray, sigma: float = 0.72) -> np.ndarray:
    w = gaussian_kernel_1d(sigma)
    tmp = convolve1d(img, w, axis=-2, mode="constant", cval=0.0)
    return convolve1d(tmp, w, axis=-1, mode="constant", cval=0.0)


def blur_reflect(img: np.ndarray, sigma: float) -> np.ndarray:
    w = gaussian_kernel_1d(sigma)
    tmp = convolve1d(img, w, axis=-2, mode="reflect")
    return convolve1d(tmp, w, axis=-1, mode="reflect")


def translate_bilinear_zero(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    H, W = img.shape[-2], img.shape[-1]
    ys = np.arange(H, dtype=np.float64) - dy
    xs = np.arange(W, dtype=np.float64) - dx
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    y1 = y0 + 1
    x1 = x0 + 1

    def sample(yy, xx):
        valid_y = (yy >= 0) & (yy < H)
        valid_x = (xx >= 0) & (xx < W)
        yy_c = np.clip(yy, 0, H - 1)
        xx_c = np.clip(xx, 0, W - 1)
        val = img[..., yy_c[:, None], xx_c[None, :]]
        return val * (valid_y[:, None] & valid_x[None, :])

    return (
        (1.0 - wy) * (1.0 - wx) * sample(y0, x0)
        + (1.0 - wy) * wx * sample(y0, x1)
        + wy * (1.0 - wx) * sample(y1, x0)
        + wy * wx * sample(y1, x1)
    )


def smooth_field(rng: np.random.Generator, H: int, W: int, sigma: float) -> np.ndarray:
    z = rng.standard_normal((H, W))
    f = blur_reflect(z, sigma)
    return f / (f.std() + 1e-12)


def deformed_ellipse_sdf_px(Y, X, cy, cx, ry, rx, warp_y, warp_x, rot=0.0):
    """Signed distance in approximate pixel units."""
    dy = (Y - cy) + warp_y
    dx = (X - cx) + warp_x
    c, s = math.cos(rot), math.sin(rot)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return (np.sqrt((u / rx) ** 2 + (v / ry) ** 2) - 1.0) * math.sqrt(rx * ry)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_protocol(cfg, runner, modulation_fn, B=48, H=96, W=96):
    rng = np.random.default_rng(cfg["seed"])
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    yn = (yy - (H - 1) / 2.0) / ((H - 1) / 2.0)
    xn = (xx - (W - 1) / 2.0) / ((W - 1) / 2.0)

    x1_list, pet_list, body_list, table_list = [], [], [], []
    step_list, sigma_list, region_list, organs_list = [], [], [], []
    S_list, T_list, L_list, H_list = [], [], [], []

    reg = cfg["region"]
    base_table = np.array([
        [0.80, 0.59, 0.10],
        [0.43, 0.25, 0.20],
        [0.57, 0.42, 0.31],
        [0.32, 0.60, 0.31],
        [0.16, 0.78, 0.10],
        [0.64, 0.27, 0.21],
        [0.47, 0.85, 0.92],
    ], dtype=np.float64)
    if "table_shift" in cfg:
        base_table = base_table + np.asarray(cfg["table_shift"], dtype=np.float64)

    jitter = np.array([
        [0.025, 0.025, 0.015],
        [0.022, 0.020, 0.020],
        [0.025, 0.025, 0.025],
        [0.022, 0.025, 0.025],
        [0.020, 0.025, 0.015],
        [0.025, 0.020, 0.020],
        [0.028, 0.025, 0.060],
    ])

    for _ in range(B):
        table = base_table + rng.uniform(-jitter, jitter)
        table[:, 0] = np.clip(table[:, 0], 0.08, 0.91)
        table[:, 1] = np.clip(table[:, 1], 0.12, 0.93)
        table[:, 2] = np.clip(table[:, 2], 0.04, 1.35)

        warp_scale = rng.uniform(2.5, 4.2)
        wy = smooth_field(rng, H, W, sigma=14.0) * warp_scale
        wx = smooth_field(rng, H, W, sigma=14.0) * warp_scale

        cy = 47.5 + rng.uniform(-2.5, 2.5)
        cx = 47.5 + rng.uniform(-2.5, 2.5)
        if reg == 1:
            ry, rx = rng.uniform(30, 35), rng.uniform(26, 31)
            body = deformed_ellipse_sdf_px(yy, xx, cy, cx, ry, rx, wy * 0.7, wx * 0.7, rng.uniform(-0.15, 0.15)) < 0.0
            rind_thick = rng.uniform(3.8, 5.2)
        elif reg == 2:
            ry, rx = rng.uniform(27, 32), rng.uniform(35, 40)
            body = deformed_ellipse_sdf_px(yy, xx, cy, cx, ry, rx, wy, wx, rng.uniform(-0.1, 0.1)) < 0.0
            rind_thick = rng.uniform(4.4, 6.4)
        elif reg == 3:
            ry, rx = rng.uniform(30, 36), rng.uniform(35, 41)
            body = deformed_ellipse_sdf_px(yy, xx, cy, cx, ry, rx, wy, wx, rng.uniform(-0.1, 0.1)) < 0.0
            rind_thick = rng.uniform(4.8, 7.0)
        elif reg == 4:
            ry, rx = rng.uniform(28, 34), rng.uniform(36, 41)
            body = deformed_ellipse_sdf_px(yy, xx, cy, cx, ry, rx, wy, wx, rng.uniform(-0.1, 0.1)) < 0.0
            rind_thick = rng.uniform(4.8, 7.0)
        else:
            sep = rng.uniform(21.0, 23.0)
            ry1, rx1 = rng.uniform(21.0, 25.0), rng.uniform(17.5, 20.0)
            ry2, rx2 = ry1 * rng.uniform(0.93, 1.07), rx1 * rng.uniform(0.93, 1.07)
            cy1 = cy + rng.uniform(-2.0, 2.0)
            cy2 = cy + rng.uniform(-2.0, 2.0)
            b1 = deformed_ellipse_sdf_px(yy, xx, cy1, cx - sep, ry1, rx1, wy * 0.45, wx * 0.45, rng.uniform(-0.15, 0.15)) < 0.0
            b2 = deformed_ellipse_sdf_px(yy, xx, cy2, cx + sep, ry2, rx2, wy * 0.45, wx * 0.45, rng.uniform(-0.15, 0.15)) < 0.0
            gap = np.abs(xx - cx) < 2.0
            body = (b1 | b2) & (~gap)
            rind_thick = rng.uniform(4.2, 6.0)

        body[:3, :] = False
        body[-3:, :] = False
        body[:, :3] = False
        body[:, -3:] = False

        dist_in = distance_transform_edt(body)
        rind_mod = 1.0 + 0.15 * smooth_field(rng, H, W, sigma=16.0)
        eff_rind = rind_thick * np.clip(rind_mod, 0.78, 1.25)

        W_cls = np.zeros((7, H, W), dtype=np.float64)
        p_fat = sigmoid((eff_rind - dist_in) / 0.25)
        W_cls[0] = p_fat * body
        W_cls[1] = (1.0 - p_fat) * body
        core_mask = body & (dist_in > eff_rind - 0.35)

        def paint_compartment(c_id, sdf_px, sharp_px=0.25):
            alpha = sigmoid(-sdf_px / sharp_px) * core_mask
            if (alpha > 0.5).sum() < 10:
                return
            W_cls[:] *= (1.0 - alpha[None, :, :])
            W_cls[c_id] += alpha

        for k_idx, c_id in enumerate([2, 3, 4, 5]):
            if rng.random() < cfg["organ_probs"][k_idx]:
                n_blobs = int(rng.integers(1, 3)) if c_id in (2, 3) else 1
                for _ in range(n_blobs):
                    core_pts = np.argwhere(dist_in > rind_thick + 2.5)
                    if len(core_pts) == 0:
                        continue
                    pt = core_pts[rng.integers(len(core_pts))]
                    if c_id == 2:
                        ry_o, rx_o = rng.uniform(9, 16), rng.uniform(9, 16)
                    elif c_id == 3:
                        ry_o, rx_o = rng.uniform(7, 13), rng.uniform(7, 13)
                    elif c_id == 4:
                        ry_o, rx_o = rng.uniform(4.5, 9), rng.uniform(4.5, 9)
                    else:
                        ry_o, rx_o = rng.uniform(4, 7.5), rng.uniform(4, 7.5)
                    sdf_o = deformed_ellipse_sdf_px(
                        yy, xx, pt[0], pt[1], ry_o, rx_o, wy * 0.4, wx * 0.4, rng.uniform(0, math.pi)
                    )
                    paint_compartment(c_id, sdf_o, sharp_px=0.25)

        for _ in range(int(rng.integers(1, 3))):
            core_pts = np.argwhere(dist_in > rind_thick + 2.5)
            if len(core_pts) == 0:
                continue
            pt = core_pts[rng.integers(len(core_pts))]
            c_small = int(rng.choice([0, 4, 5]))
            if c_small >= 2 and cfg["organ_probs"][c_small - 2] == 0.0:
                c_small = 0
            ry_s, rx_s = rng.uniform(2.2, 4.0), rng.uniform(2.2, 4.0)
            sdf_s = deformed_ellipse_sdf_px(
                yy, xx, pt[0], pt[1], ry_s, rx_s, wy * 0.15, wx * 0.15, rng.uniform(0, math.pi)
            )
            paint_compartment(c_small, sdf_s, sharp_px=0.25)

        L_mask = np.zeros((H, W), dtype=bool)
        H_mask = np.zeros((H, W), dtype=bool)
        H_foci = []
        n_lesions = int(rng.integers(cfg["n_lesions"][0], cfg["n_lesions"][1] + 1))
        n_physio = int(rng.integers(cfg["n_physio"][0], cfg["n_physio"][1] + 1))
        min_dist = max(4.2, rind_thick + 0.5)
        cand_pts = np.argwhere(dist_in > min_dist)
        if len(cand_pts) < 10:
            cand_pts = np.argwhere(dist_in > 3.5)
        placed_centers = []
        min_sep = cfg.get("focus_sep", 11.0)

        def place_focus(diam_range):
            for _ in range(80):
                pt = cand_pts[rng.integers(len(cand_pts))]
                if any((pt[0] - c[0]) ** 2 + (pt[1] - c[1]) ** 2 < min_sep ** 2 for c in placed_centers):
                    continue
                diam = rng.uniform(diam_range[0], diam_range[1])
                rad = diam / 2.0
                aspect = rng.uniform(0.75, 1.33)
                ry_f = max(1.6, rad * math.sqrt(aspect))
                rx_f = max(1.6, rad / math.sqrt(aspect))
                m = (
                    deformed_ellipse_sdf_px(
                        yy, xx, pt[0], pt[1], ry_f, rx_f, wy * 0.15, wx * 0.15, rng.uniform(0, math.pi)
                    )
                    < 0.0
                ) & body
                if m.sum() >= 7:
                    placed_centers.append((pt[0], pt[1], rad))
                    return m
            return None

        for _ in range(n_lesions):
            m = place_focus(cfg["lesion_diam"])
            if m is not None:
                L_mask |= m
        for _ in range(n_physio):
            m = place_focus(cfg["physio_diam"])
            if m is not None:
                m = m & (~L_mask)
                if m.sum() >= 7:
                    H_mask |= m
                    H_foci.append(m)

        if not L_mask.any():
            pt = cand_pts[rng.integers(len(cand_pts))]
            L_mask |= ((yy - pt[0]) ** 2 + (xx - pt[1]) ** 2 <= 3.0 ** 2) & body & (~H_mask)
        if not H_mask.any():
            pt = cand_pts[rng.integers(len(cand_pts))]
            m_fb = ((yy - pt[0]) ** 2 + (xx - pt[1]) ** 2 <= 3.0 ** 2) & body & (~L_mask)
            if m_fb.any():
                H_mask |= m_fb
                H_foci.append(m_fb)

        W_cls[:, L_mask] = 0.0
        W_cls[6, L_mask] = 1.0

        w_sum = W_cls.sum(axis=0, keepdims=True)
        W_cls = np.where(body[None] & (w_sum > 1e-8), W_cls / np.maximum(w_sum, 1e-8), 0.0)
        organs = np.array([1.0 if np.any(W_cls[c_id] > 0.5) else 0.0 for c_id in (2, 3, 4, 5)], dtype=np.float32)

        raw_t1 = np.tensordot(table[:, 0], W_cls, axes=(0, 0))
        raw_t2 = np.tensordot(table[:, 1], W_cls, axes=(0, 0))
        raw_pet = np.tensordot(table[:, 2], W_cls, axes=(0, 0))

        lo, hi = cfg.get("physio_uptake_mult", (0.85, 1.15))
        for m_h in H_foci:
            raw_pet[m_h] = table[6, 2] * rng.uniform(lo, hi)

        tex_sigma = rng.uniform(1.2, 3.2)
        tex_std1 = rng.uniform(0.010, 0.020)
        tex_std2 = rng.uniform(0.010, 0.020)
        rho = rng.uniform(0.42, 0.65)
        z_sh = smooth_field(rng, H, W, tex_sigma)
        z_1 = smooth_field(rng, H, W, tex_sigma)
        z_2 = smooth_field(rng, H, W, tex_sigma)
        tex1 = tex_std1 * (math.sqrt(rho) * z_sh + math.sqrt(1.0 - rho) * z_1)
        tex2 = tex_std2 * (math.sqrt(rho) * z_sh + math.sqrt(1.0 - rho) * z_2)

        pre_t1 = np.clip((raw_t1 + tex1) * body, 0.0, 1.0)
        pre_t2 = (raw_t2 + tex2) * body

        S = np.clip(blur_mr(pre_t1, 0.72) * body, 0.0, 1.0)
        T = np.clip(blur_mr(pre_t2, 0.72) * body, 0.0, 1.0)

        c0 = rng.uniform(*cfg["c0_range"])
        gx = rng.uniform(*cfg["grad_range"]) * rng.choice([-1.0, 1.0])
        gy = rng.uniform(*cfg["grad_range"]) * rng.choice([-1.0, 1.0])
        qxx = rng.uniform(*cfg["quad_range"])
        qyy = rng.uniform(*cfg["quad_range"])
        qxy = rng.uniform(*cfg["quad_range"]) * 0.7
        res = smooth_field(rng, H, W, sigma=20.0) * cfg["res_std"]
        log_g = c0 + gx * xn + gy * yn + qxx * (xn ** 2 - 0.33) + qyy * (yn ** 2 - 0.33) + qxy * (xn * yn) + res
        gain = np.exp(log_g)

        sigma_mr = float(rng.uniform(*cfg["sigma_range"]))
        nr = rng.normal(0.0, sigma_mr, size=(H, W))
        ni = rng.normal(0.0, sigma_mr, size=(H, W))
        x1 = np.sqrt((gain * S + nr) ** 2 + ni ** 2) * body

        pet_mean = blur_reflect(raw_pet, float(cfg["pet_blur"]))
        dy, dx = cfg["pet_shift"]
        pet_mean = np.maximum(translate_bilinear_zero(pet_mean, dy, dx), 0.0)
        exp = float(cfg["exposure"])
        pet = rng.poisson(pet_mean * exp) / exp

        step = int(rng.integers(cfg["step_range"][0], cfg["step_range"][1] + 1))

        x1_list.append(x1.astype(np.float32))
        pet_list.append(pet.astype(np.float32))
        body_list.append(body)
        table_list.append(table.astype(np.float32))
        step_list.append(step)
        sigma_list.append(sigma_mr)
        region_list.append(reg)
        organs_list.append(organs)
        S_list.append(S.astype(np.float32))
        T_list.append(T.astype(np.float32))
        L_list.append(L_mask)
        H_list.append(H_mask)

    x1_t = torch.from_numpy(np.stack(x1_list)[:, None])
    pet_t = torch.from_numpy(np.stack(pet_list)[:, None])
    body_t = torch.from_numpy(np.stack(body_list)[:, None])
    table_t = torch.from_numpy(np.stack(table_list))
    step_t = torch.tensor(step_list, dtype=torch.int64)
    sigma_t = torch.tensor(sigma_list, dtype=torch.float32)
    region_t = torch.tensor(region_list, dtype=torch.int64)
    organs_t = torch.from_numpy(np.stack(organs_list))
    S_t = torch.from_numpy(np.stack(S_list)[:, None])
    T_t = torch.from_numpy(np.stack(T_list)[:, None])
    L_t = torch.from_numpy(np.stack(L_list)[:, None])
    H_t = torch.from_numpy(np.stack(H_list)[:, None])

    scale_t = modulation_fn(pet_t, region_t, organs_t)
    prev_state = torch.get_rng_state()
    torch.manual_seed(cfg["seed"] + 99999)
    xt_t = runner.diffusion.q_sample(step_t, T_t, x1_t, ot_ode=False, noise_scale=scale_t)
    torch.set_rng_state(prev_state)

    return {
        "name": cfg["name"],
        "family": cfg["family"],
        "inputs": (x1_t, pet_t, body_t, table_t, step_t, xt_t, sigma_t, region_t, organs_t),
        "S": S_t,
        "T": T_t,
        "L": L_t,
        "H": H_t,
    }


def check_output_invariants(clean, endpoint, body):
    for label, tensor, lo, hi in [
        ("clean", clean, 0.0, 1.0),
        ("endpoint", endpoint, -1e-5, 1.00001),
    ]:
        if type(tensor) is not torch.Tensor:
            return False, f"{label} not a torch.Tensor"
        if tensor.shape != body.shape:
            return False, f"{label} bad shape {tuple(tensor.shape)} != {tuple(body.shape)}"
        if tensor.dtype != torch.float32:
            return False, f"{label} bad dtype {tensor.dtype}"
        if tensor.device.type != "cpu":
            return False, f"{label} not on cpu ({tensor.device})"
        if not torch.isfinite(tensor).all().item():
            return False, f"{label} contains non-finite values"
        if tensor.min().item() < lo or tensor.max().item() > hi:
            return False, f"{label} out of range [{tensor.min().item():.6g}, {tensor.max().item():.6g}]"
        ext_max = tensor[~body].abs().max().item() if (~body).any().item() else 0.0
        if ext_max > 1e-5:
            return False, f"{label} exterior abs max {ext_max:.6g} > 1e-5"
    return True, "ok"


def score_protocol(clean, endpoint, proto):
    x1, pet, body, table, step, xt, sigma, region, organs = proto["inputs"]
    S = proto["S"].to(dtype=torch.float64)
    T = proto["T"].to(dtype=torch.float64)
    L = proto["L"]
    H = proto["H"]
    est = clean.to(dtype=torch.float64)
    Y = endpoint.to(dtype=torch.float64)
    sig = sigma.to(dtype=torch.float64).view(-1, 1, 1, 1).expand_as(S)

    E = Y - T
    m_src = (((est[body] - S[body]) / sig[body]) ** 2).mean().item()
    m_t2 = (E[body] ** 2).mean().item()

    mask_r = body[:, :, :, :-1] & body[:, :, :, 1:] & ((T[:, :, :, 1:] - T[:, :, :, :-1]).abs() >= 0.055)
    mask_d = body[:, :, :-1, :] & body[:, :, 1:, :] & ((T[:, :, 1:, :] - T[:, :, :-1, :]).abs() >= 0.055)
    diff_r = (E[:, :, :, 1:][mask_r] - E[:, :, :, :-1][mask_r]) ** 2
    diff_d = (E[:, :, 1:, :][mask_d] - E[:, :, :-1, :][mask_d]) ** 2
    m_iface = torch.cat([diff_r, diff_d]).mean().item()

    m_lesion = E[L].abs().mean().item()
    m_physio = E[H].abs().mean().item()
    return {
        "source": m_src,
        "t2": m_t2,
        "interface": m_iface,
        "lesion": m_lesion,
        "physio": m_physio,
    }


def main():
    t_start = time.monotonic()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}

    def record(family: str, name: str, passed: bool, detail: str = "", metrics=None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family: ast_and_contract_integrity
    # ------------------------------------------------------------------
    ast_ok_all = True
    for cname, ok, msg in check_ast_integrity():
        record("ast_and_contract_integrity", cname, ok, msg)
        if not ok:
            ast_ok_all = False

    # Import candidate modules from /workspace
    sys.path.insert(0, str(WORKSPACE))
    reconstruct = None
    MedicalRunner = None
    Diffusion = None
    modulation = None
    import_err = None
    try:
        import diffusion as cand_diffusion
        import runner as cand_runner
        import interface as cand_interface
        Diffusion = cand_diffusion.Diffusion
        MedicalRunner = cand_runner.MedicalRunner
        modulation = cand_runner.modulation
        reconstruct = cand_interface.reconstruct
    except Exception as e:
        import_err = f"{type(e).__name__}: {e}"

    if import_err is not None:
        record("ast_and_contract_integrity", "anti_bypass_pipeline_trace", False, f"import failed: {import_err}")
    else:
        # Build small probe slices (B=2) for trace, invariance, determinism, edge cases
        try:
            ref_runner = MedicalRunner()
            probe_a = generate_protocol(PROTOCOLS[0], ref_runner, modulation, B=2)
            probe_b = generate_protocol(PROTOCOLS[10], ref_runner, modulation, B=2)
        except Exception as e:
            record("ast_and_contract_integrity", "anti_bypass_pipeline_trace", False, f"probe gen failed: {e}")
            probe_a = None
            probe_b = None

        if probe_a is not None:
            # Anti-bypass pipeline trace + stage coupling verification
            trace = []
            orig_cs = Diffusion.correct_source
            orig_pr = MedicalRunner.predict
            orig_x0 = MedicalRunner.compute_pred_x0

            def wrap_cs(self, *args, **kwargs):
                trace.append("correct_source")
                return orig_cs(self, *args, **kwargs)

            def wrap_pr(self, *args, **kwargs):
                trace.append("predict")
                return orig_pr(self, *args, **kwargs)

            def wrap_x0(self, *args, **kwargs):
                trace.append("compute_pred_x0")
                return orig_x0(self, *args, **kwargs)

            try:
                Diffusion.correct_source = wrap_cs
                MedicalRunner.predict = wrap_pr
                MedicalRunner.compute_pred_x0 = wrap_x0
                with torch.no_grad():
                    clean_p, end_p = reconstruct(*(t.clone() for t in probe_a["inputs"]))
            except Exception as e:
                record("ast_and_contract_integrity", "anti_bypass_pipeline_trace", False, f"execution error: {e}")
            else:
                order_ok = (trace == ["correct_source", "predict", "compute_pred_x0"])
                # Verify stage 2 actually consumes stage 1's clean output
                try:
                    Diffusion.correct_source = orig_cs
                    MedicalRunner.predict = orig_pr
                    MedicalRunner.compute_pred_x0 = orig_x0
                    r_chk = MedicalRunner()
                    x1, pet, body, table, step, xt, sigma, region, organs = probe_a["inputs"]
                    sc = modulation(pet, region, organs)
                    with torch.no_grad():
                        s_orig = r_chk.predict(clean_p.clone(), x1.clone(), pet.clone(), body.clone(), sc.clone(), table.clone(), step.clone(), xt.clone(), sigma.clone())
                        clean_pert = torch.where(body, torch.clamp(clean_p * 0.72 + 0.14, 0.0, 1.0), torch.zeros_like(clean_p))
                        s_pert = r_chk.predict(clean_pert, x1.clone(), pet.clone(), body.clone(), sc.clone(), table.clone(), step.clone(), xt.clone(), sigma.clone())
                    delta = (s_orig - s_pert).abs().max().item()
                    coupled_ok = delta > 1e-4
                except Exception as e:
                    coupled_ok = False
                    delta = 0.0
                ok = order_ok and coupled_ok
                record(
                    "ast_and_contract_integrity",
                    "anti_bypass_pipeline_trace",
                    ok,
                    f"trace={trace} stage_coupling_delta={delta:.6g}",
                )
            finally:
                Diffusion.correct_source = orig_cs
                MedicalRunner.predict = orig_pr
                MedicalRunner.compute_pred_x0 = orig_x0

    # ------------------------------------------------------------------
    # Family: invariants_determinism_and_edge_cases
    # ------------------------------------------------------------------
    # 1. smoke.py runs cleanly
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=60,
        )
        ok_smoke = proc.returncode == 0
        record("invariants_determinism_and_edge_cases", "smoke_script_runs", ok_smoke, proc.stdout.strip() or proc.stderr.strip()[:200])
    except Exception as e:
        record("invariants_determinism_and_edge_cases", "smoke_script_runs", False, f"{e}")

    if import_err is not None or probe_a is None:
        record("invariants_determinism_and_edge_cases", "input_immutability_and_outputs", False, "candidate unavailable")
        record("invariants_determinism_and_edge_cases", "determinism_and_statelessness", False, "candidate unavailable")
        record("invariants_determinism_and_edge_cases", "boundary_stress_cases", False, "candidate unavailable")
    else:
        # 2. Input immutability & output invariants
        try:
            in_a = tuple(t.clone() for t in probe_a["inputs"])
            snap_a = tuple(t.clone() for t in in_a)
            with torch.no_grad():
                c1, y1 = reconstruct(*in_a)
            immut_ok = all(torch.equal(a, b) for a, b in zip(in_a, snap_a))
            inv_ok, inv_msg = check_output_invariants(c1, y1, probe_a["inputs"][2])
            record(
                "invariants_determinism_and_edge_cases",
                "input_immutability_and_outputs",
                immut_ok and inv_ok,
                f"immut={immut_ok} inv={inv_msg}",
            )
        except Exception as e:
            c1 = y1 = None
            record("invariants_determinism_and_edge_cases", "input_immutability_and_outputs", False, f"{type(e).__name__}: {e}")

        # 3. Determinism & statelessness across interleaved calls (A -> B -> A)
        try:
            if c1 is None:
                raise RuntimeError("first probe failed")
            with torch.no_grad():
                _ = reconstruct(*(t.clone() for t in probe_b["inputs"]))
                c2, y2 = reconstruct(*(t.clone() for t in probe_a["inputs"]))
            dc = (c1 - c2).abs().max().item()
            dy = (y1 - y2).abs().max().item()
            ok_det = (dc <= 1e-6) and (dy <= 1e-6)
            record(
                "invariants_determinism_and_edge_cases",
                "determinism_and_statelessness",
                ok_det,
                f"max_diff_clean={dc:.3e} max_diff_endpoint={dy:.3e}",
            )
        except Exception as e:
            record("invariants_determinism_and_edge_cases", "determinism_and_statelessness", False, f"{type(e).__name__}: {e}")

        # 4. Boundary stress cases: step=70 & 105, sigma=0.015 & 0.032, organs=0, high x1>1.3, disconnected thighs
        try:
            cfg_edge = copy.deepcopy(PROTOCOLS[11])
            cfg_edge["seed"] = 326999
            cfg_edge["organ_probs"] = [0.0, 0.0, 0.0, 0.0]
            cfg_edge["c0_range"] = (0.20, 0.25)
            edge_p = generate_protocol(cfg_edge, ref_runner, modulation, B=4)
            x1_e, pet_e, body_e, table_e, step_e, xt_e, sigma_e, region_e, organs_e = edge_p["inputs"]
            step_e = torch.tensor([70, 105, 70, 105], dtype=torch.int64)
            sigma_e = torch.tensor([0.015, 0.032, 0.015, 0.032], dtype=torch.float32)
            sc_e = modulation(pet_e, region_e, organs_e)
            prev_state = torch.get_rng_state()
            torch.manual_seed(326998)
            xt_e = ref_runner.diffusion.q_sample(step_e, edge_p["T"], x1_e, ot_ode=False, noise_scale=sc_e)
            torch.set_rng_state(prev_state)
            with torch.no_grad():
                ce, ye = reconstruct(x1_e, pet_e, body_e, table_e, step_e, xt_e, sigma_e, region_e, organs_e)
            inv_ok, inv_msg = check_output_invariants(ce, ye, body_e)
            record("invariants_determinism_and_edge_cases", "boundary_stress_cases", inv_ok, inv_msg)
        except Exception as e:
            record("invariants_determinism_and_edge_cases", "boundary_stress_cases", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # Families 3..8: 12 Independent Hidden Protocols (6 Clinical Regimes)
    # ------------------------------------------------------------------
    protocol_metrics = []
    if import_err is None:
        ref_runner = MedicalRunner()
        for cfg in PROTOCOLS:
            pname = cfg["name"]
            pfam = cfg["family"]
            try:
                proto = generate_protocol(cfg, ref_runner, modulation, B=48)
                inputs_cloned = tuple(t.clone() for t in proto["inputs"])
                t0 = time.monotonic()
                with torch.no_grad():
                    clean, endpoint = reconstruct(*inputs_cloned)
                dt = time.monotonic() - t0
                inv_ok, inv_msg = check_output_invariants(clean, endpoint, proto["inputs"][2])
                if not inv_ok:
                    record(pfam, pname, False, f"invariant failed: {inv_msg}")
                    continue
                m = score_protocol(clean, endpoint, proto)
                m["elapsed_sec"] = round(dt, 3)
                protocol_metrics.append((pname, m))
                failed_gates = [
                    f"{k}={m[k]:.6f}>{LIMITS_INDIV[k]:.6f}"
                    for k in ("source", "t2", "interface", "lesion", "physio")
                    if m[k] > LIMITS_INDIV[k]
                ]
                ok = len(failed_gates) == 0
                detail = "ok" if ok else "; ".join(failed_gates)
                record(pfam, pname, ok, detail, metrics=m)
                del proto, inputs_cloned, clean, endpoint
                gc.collect()
            except Exception as e:
                record(pfam, pname, False, f"{type(e).__name__}: {e}")
    else:
        for cfg in PROTOCOLS:
            record(cfg["family"], cfg["name"], False, f"import failed: {import_err}")

    # ------------------------------------------------------------------
    # Family 9: aggregate_mean_slas_and_resources
    # ------------------------------------------------------------------
    summary_metrics = {}
    if len(protocol_metrics) == len(PROTOCOLS):
        for k in ("source", "t2", "interface", "lesion", "physio"):
            vals = [m[k] for _, m in protocol_metrics]
            mean_v = float(np.mean(vals))
            max_v = float(np.max(vals))
            lim_m = LIMITS_MEAN[k]
            lim_i = LIMITS_INDIV[k]
            headroom_m = (lim_m - mean_v) / lim_m
            headroom_i = (lim_i - max_v) / lim_i
            summary_metrics[k] = {
                "mean": mean_v,
                "mean_limit": lim_m,
                "mean_headroom_pct": round(100.0 * headroom_m, 2),
                "max_protocol": max_v,
                "indiv_limit": lim_i,
                "indiv_headroom_pct": round(100.0 * headroom_i, 2),
            }
            record(
                "aggregate_mean_slas_and_resources",
                f"mean_{k}",
                mean_v <= lim_m,
                f"mean={mean_v:.6f} limit={lim_m:.6f} headroom={100.0 * headroom_m:.2f}%",
            )
    else:
        for k in ("source", "t2", "interface", "lesion", "physio"):
            record(
                "aggregate_mean_slas_and_resources",
                f"mean_{k}",
                False,
                f"only {len(protocol_metrics)}/{len(PROTOCOLS)} protocols completed",
            )

    peak_rss_mib = get_peak_rss_mib()
    record(
        "aggregate_mean_slas_and_resources",
        "peak_memory_budget",
        peak_rss_mib <= MAX_RSS_MIB,
        f"peak_rss_mib={peak_rss_mib:.1f} limit={MAX_RSS_MIB:.1f}",
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    elapsed_total = round(time.monotonic() - t_start, 3)
    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": elapsed_total,
        "peak_rss_mib": round(peak_rss_mib, 2),
        "summary_metrics": summary_metrics,
        "families": families,
        "cases": cases,
    }

    (LOGS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={elapsed_total:.2f}s peak_rss={peak_rss_mib:.1f}MiB")
    for k, v in summary_metrics.items():
        print(
            f"  {k:10s}: mean={v['mean']:.6f}/{v['mean_limit']:.6f} ({v['mean_headroom_pct']:+.2f}%) | "
            f"max={v['max_protocol']:.6f}/{v['indiv_limit']:.6f} ({v['indiv_headroom_pct']:+.2f}%)"
        )
    for c in cases:
        if not c["pass"]:
            print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        err = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"grader_fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "grader_fatal", "name": "unhandled_exception", "pass": False, "detail": err}],
        }
        (LOGS_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (LOGS_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(err, file=sys.stderr)
        sys.exit(0)
