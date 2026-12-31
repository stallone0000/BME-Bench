"""Independent hidden simulator and verifier for quantitative coronal PET dosimetry.

Strictly derived from CONTRACT.md. Evaluates candidate data_load.py and model_load.py
via the unmodified extract.py and training.py across 12 diverse clinical/physical sites
(2 cohorts per site) plus interface, immutability, batch-independence, and boundary checks.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import convolve1d

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Shipped immutable SHA-256 digests (from PUBLIC-HANDOFF.md)
EXPECTED_IMMUTABLE_SHA256 = {
    "extract.py": "b1764d30008a3fb0712583bbeb6c858160cc8c5deffb4d215e93d3a1cd551e53",
    "training.py": "74cdeff2420d2f39a6afeaa52bc34ac7f06e058931fe5accc45943411771c2db",
    "smoke.py": "4c46fe594ca160f94e7d0b652cd75ecf7371a647dd4be1cd3b44edd7c198f3d5",
}
STARTER_EDITABLE_SHA256 = {
    "data_load.py": "0e84d73f5fdc245f3c67b874ea83d5a461af32694f83d115c01a322e5f35475d",
    "model_load.py": "bafefccbb8fb3e75bbf6059def918f5ad06c58fd3606a9f5a39fac2273deffc4",
}

H, W = 56, 40
N_ORGANS = 6
ORGAN_NAMES = ("liver", "kidneys", "spleen", "pancreas", "salivary", "bladder")
BULK_IDX = np.array([0, 1, 2, 5], dtype=int)
SMALL_IDX = np.array([3, 4], dtype=int)
ABDOMINAL_IDX = (0, 1, 2, 3)

# CONTRACT.md ceilings (inclusive, float64)
POOLED_CEILING = {
    "bulk": 7.4,
    "small": 20.7,
    "tails": 9.0,
    "repeat": 13.6,
    "balance": 10.5,
}
SITE_CEILING = {
    "bulk": 10.138,
    "small": 28.359,
    "tails": 14.4,
    "repeat": 18.632,
    "balance": 14.385,
}
JOINT_SITE_LIMIT = 1.28
METRIC_KEYS = ("bulk", "small", "tails", "repeat", "balance")

# Physical constants for 7.4 GBq Lu-177 local energy deposition, 0..480 h
LAMBDA_PHYS = float(np.log(2.0) / 159.5)  # h^-1 (T_1/2 = 6.647 days)
T_HORIZON = 480.0  # h
ADMIN_MBQ = 7400.0  # 7.4 GBq
DELTA_LOCAL = 8.5e-5  # Gy * L / (MBq * h)

# Precomputed pixel grid
RR, CC = np.meshgrid(
    np.arange(H, dtype=np.float64),
    np.arange(W, dtype=np.float64),
    indexing="ij",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = int(np.floor(4.0 * sigma + 0.5))
    if radius <= 0:
        return np.array([1.0], dtype=np.float64)
    d = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return w / w.sum()


def blur_separable(img: np.ndarray, sigma_r: float, sigma_c: float) -> np.ndarray:
    kr = gaussian_kernel_1d(float(sigma_r))
    kc = gaussian_kernel_1d(float(sigma_c))
    tmp = convolve1d(img, kr, axis=0, mode="constant", cval=0.0)
    return convolve1d(tmp, kc, axis=1, mode="constant", cval=0.0)


def shift_2d(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    if dr == 0 and dc == 0:
        return img.copy()
    out = np.zeros_like(img)
    rs0 = max(0, -dr)
    rs1 = min(H, H - dr)
    cs0 = max(0, -dc)
    cs1 = min(W, W - dc)
    if rs0 < rs1 and cs0 < cs1:
        out[rs0 + dr : rs1 + dr, cs0 + dc : cs1 + dc] = img[rs0:rs1, cs0:cs1]
    return out


def ellipsoid_path(
    r0: float,
    c0: float,
    sr: float,
    sc: float,
    thickness: float,
    angle: float = 0.0,
) -> np.ndarray:
    """Projected coronal path length (cm) through a 3D ellipsoid."""
    dr = RR - r0
    dc = CC - c0
    if angle != 0.0:
        ca, sa = np.cos(angle), np.sin(angle)
        u = ca * dr + sa * dc
        v = -sa * dr + ca * dc
    else:
        u, v = dr, dc
    q = (u / sr) ** 2 + (v / sc) ** 2
    inside = np.maximum(0.0, 1.0 - q)
    return thickness * np.sqrt(inside)


@dataclass(frozen=True)
class SiteConfig:
    name: str
    family: str
    seed: int
    # Reference acquisition parameters
    ref_exposure: tuple[float, float]
    ref_sigma_r: tuple[float, float]
    ref_sigma_c: tuple[float, float]
    ref_floor: tuple[float, float]
    ref_global_shift_p: float
    ref_resp_max: int
    # Deployment acquisition parameters
    dep_exposure: tuple[float, float]
    dep_sigma_r: tuple[float, float]
    dep_sigma_c: tuple[float, float]
    dep_floor: tuple[float, float]
    dep_global_shift_max: int
    dep_resp_max: int
    dep_resp_diff_p: float
    # Overlap and focal contamination
    overlap_strength: float  # 0.0 = mild, 1.0 = heavy
    focal_rate: float  # mean number of abdominal focal lesions per subject
    focal_amp_range: tuple[float, float]  # projected signal amplitude (%IA/L * cm)
    # Physiology & biokinetics shift
    renal_scale: float
    bg_scale: float
    organ_uptake_mult: tuple[float, float, float, float, float, float]
    # Deployment smooth tissue-dependent recovery: a * c_ref * (c/c_ref)^gamma / (1 + beta*(c/c_ref - 1))
    dep_rec_a: tuple[float, float, float, float, float, float]
    dep_rec_gamma: tuple[float, float, float, float, float, float]
    dep_rec_beta: tuple[float, float, float, float, float, float]
    dep_bg_mult: float


SITES: tuple[SiteConfig, ...] = (
    SiteConfig(
        name="site_01_nominal",
        family="nominal_reference",
        seed=10101,
        ref_exposure=(5.0, 7.5),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.5, 1.1),
        ref_global_shift_p=0.45,
        ref_resp_max=1,
        dep_exposure=(1.4, 2.4),
        dep_sigma_r=(1.35, 1.75),
        dep_sigma_c=(1.30, 1.70),
        dep_floor=(0.9, 1.7),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.55,
        overlap_strength=0.35,
        focal_rate=0.6,
        focal_amp_range=(14.0, 30.0),
        renal_scale=1.00,
        bg_scale=1.00,
        organ_uptake_mult=(1.00, 1.00, 1.00, 1.00, 1.00, 1.00),
        dep_rec_a=(0.92, 1.08, 0.95, 0.88, 0.85, 1.05),
        dep_rec_gamma=(0.97, 1.03, 0.98, 0.95, 0.96, 1.02),
        dep_rec_beta=(0.03, 0.04, 0.02, 0.03, 0.05, 0.02),
        dep_bg_mult=1.06,
    ),
    SiteConfig(
        name="site_02_low_counts",
        family="count_statistics",
        seed=20202,
        ref_exposure=(3.8, 5.8),
        ref_sigma_r=(0.90, 1.25),
        ref_sigma_c=(0.90, 1.25),
        ref_floor=(0.7, 1.4),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(0.65, 1.05),
        dep_sigma_r=(1.30, 1.65),
        dep_sigma_c=(1.25, 1.60),
        dep_floor=(1.3, 2.3),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.55,
        overlap_strength=0.35,
        focal_rate=0.6,
        focal_amp_range=(14.0, 28.0),
        renal_scale=1.05,
        bg_scale=1.10,
        organ_uptake_mult=(1.05, 0.95, 1.00, 1.05, 1.08, 0.96),
        dep_rec_a=(1.06, 0.91, 1.08, 0.92, 0.87, 0.94),
        dep_rec_gamma=(1.02, 0.96, 1.03, 0.97, 0.95, 0.99),
        dep_rec_beta=(0.03, 0.05, 0.03, 0.02, 0.04, 0.03),
        dep_bg_mult=0.93,
    ),
    SiteConfig(
        name="site_03_broad_anisotropic_psf",
        family="spatial_resolution",
        seed=30303,
        ref_exposure=(4.8, 7.0),
        ref_sigma_r=(0.80, 1.10),
        ref_sigma_c=(0.80, 1.10),
        ref_floor=(0.5, 1.1),
        ref_global_shift_p=0.45,
        ref_resp_max=1,
        dep_exposure=(1.4, 2.4),
        dep_sigma_r=(1.95, 2.45),
        dep_sigma_c=(1.45, 1.95),
        dep_floor=(0.8, 1.6),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.55,
        overlap_strength=0.40,
        focal_rate=0.6,
        focal_amp_range=(12.0, 26.0),
        renal_scale=0.95,
        bg_scale=0.95,
        organ_uptake_mult=(0.98, 1.04, 1.02, 1.08, 1.12, 1.00),
        dep_rec_a=(0.94, 0.89, 1.05, 0.82, 0.78, 1.06),
        dep_rec_gamma=(0.98, 0.97, 1.01, 0.94, 0.93, 1.02),
        dep_rec_beta=(0.02, 0.04, 0.02, 0.04, 0.06, 0.02),
        dep_bg_mult=1.08,
    ),
    SiteConfig(
        name="site_04_heavy_overlap",
        family="anatomical_overlap",
        seed=40404,
        ref_exposure=(4.8, 7.2),
        ref_sigma_r=(0.85, 1.20),
        ref_sigma_c=(0.85, 1.20),
        ref_floor=(0.6, 1.2),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(1.3, 2.2),
        dep_sigma_r=(1.45, 1.90),
        dep_sigma_c=(1.35, 1.75),
        dep_floor=(0.9, 1.8),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.65,
        overlap_strength=1.00,
        focal_rate=0.7,
        focal_amp_range=(14.0, 30.0),
        renal_scale=1.00,
        bg_scale=1.05,
        organ_uptake_mult=(1.12, 0.94, 1.05, 0.96, 1.00, 1.02),
        dep_rec_a=(1.12, 0.86, 0.94, 0.90, 0.95, 1.04),
        dep_rec_gamma=(1.04, 0.95, 0.99, 0.96, 0.98, 1.01),
        dep_rec_beta=(0.04, 0.05, 0.03, 0.03, 0.04, 0.02),
        dep_bg_mult=0.95,
    ),
    SiteConfig(
        name="site_05_strong_respiration",
        family="respiratory_motion",
        seed=50505,
        ref_exposure=(4.5, 6.8),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.6, 1.2),
        ref_global_shift_p=0.65,
        ref_resp_max=2,
        dep_exposure=(1.3, 2.3),
        dep_sigma_r=(1.35, 1.75),
        dep_sigma_c=(1.30, 1.65),
        dep_floor=(0.9, 1.7),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.85,
        overlap_strength=0.50,
        focal_rate=0.7,
        focal_amp_range=(14.0, 30.0),
        renal_scale=0.98,
        bg_scale=1.00,
        organ_uptake_mult=(1.00, 1.05, 0.96, 1.04, 0.98, 1.04),
        dep_rec_a=(0.90, 1.10, 0.93, 1.08, 0.92, 0.95),
        dep_rec_gamma=(0.96, 1.04, 0.98, 1.02, 0.97, 1.00),
        dep_rec_beta=(0.03, 0.04, 0.03, 0.03, 0.04, 0.02),
        dep_bg_mult=1.05,
    ),
    SiteConfig(
        name="site_06_heavy_focal",
        family="focal_contamination",
        seed=60606,
        ref_exposure=(4.8, 7.2),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.5, 1.1),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(1.4, 2.4),
        dep_sigma_r=(1.40, 1.80),
        dep_sigma_c=(1.30, 1.70),
        dep_floor=(0.9, 1.7),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.65,
        overlap_strength=0.50,
        focal_rate=2.2,
        focal_amp_range=(45.0, 105.0),
        renal_scale=1.02,
        bg_scale=1.00,
        organ_uptake_mult=(0.95, 1.02, 1.04, 0.96, 1.00, 1.05),
        dep_rec_a=(1.05, 0.92, 1.06, 0.88, 0.93, 1.08),
        dep_rec_gamma=(1.02, 0.97, 1.01, 0.95, 0.97, 1.03),
        dep_rec_beta=(0.03, 0.04, 0.03, 0.04, 0.04, 0.03),
        dep_bg_mult=0.94,
    ),
    SiteConfig(
        name="site_07_nonlinear_calibration",
        family="calibration_recovery",
        seed=70707,
        ref_exposure=(4.8, 7.2),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.6, 1.2),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(1.4, 2.4),
        dep_sigma_r=(1.40, 1.80),
        dep_sigma_c=(1.35, 1.75),
        dep_floor=(1.0, 1.9),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.60,
        overlap_strength=0.45,
        focal_rate=0.7,
        focal_amp_range=(14.0, 32.0),
        renal_scale=1.00,
        bg_scale=1.05,
        organ_uptake_mult=(1.02, 1.06, 0.98, 1.02, 1.05, 0.98),
        dep_rec_a=(1.26, 0.77, 1.18, 0.80, 0.76, 1.22),
        dep_rec_gamma=(1.08, 0.90, 1.06, 0.91, 0.89, 1.07),
        dep_rec_beta=(0.08, 0.14, 0.07, 0.10, 0.15, 0.06),
        dep_bg_mult=1.20,
    ),
    SiteConfig(
        name="site_08_renal_physiology",
        family="physiology_kinetics",
        seed=80808,
        ref_exposure=(4.6, 7.0),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.6, 1.3),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(1.2, 2.1),
        dep_sigma_r=(1.40, 1.85),
        dep_sigma_c=(1.35, 1.75),
        dep_floor=(1.1, 2.0),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.60,
        overlap_strength=0.55,
        focal_rate=0.8,
        focal_amp_range=(16.0, 34.0),
        renal_scale=0.62,
        bg_scale=1.45,
        organ_uptake_mult=(0.90, 1.25, 1.08, 1.05, 1.10, 0.75),
        dep_rec_a=(0.86, 1.18, 0.94, 1.06, 0.88, 1.12),
        dep_rec_gamma=(0.95, 1.05, 0.99, 1.03, 0.95, 1.04),
        dep_rec_beta=(0.04, 0.09, 0.03, 0.04, 0.08, 0.03),
        dep_bg_mult=0.86,
    ),
    SiteConfig(
        name="site_09_high_floor_bg",
        family="background_floor",
        seed=90909,
        ref_exposure=(4.2, 6.4),
        ref_sigma_r=(0.90, 1.20),
        ref_sigma_c=(0.90, 1.20),
        ref_floor=(1.2, 2.4),
        ref_global_shift_p=0.50,
        ref_resp_max=1,
        dep_exposure=(1.0, 1.8),
        dep_sigma_r=(1.45, 1.85),
        dep_sigma_c=(1.40, 1.80),
        dep_floor=(3.0, 5.5),
        dep_global_shift_max=2,
        dep_resp_max=1,
        dep_resp_diff_p=0.60,
        overlap_strength=0.45,
        focal_rate=0.7,
        focal_amp_range=(14.0, 32.0),
        renal_scale=1.15,
        bg_scale=1.55,
        organ_uptake_mult=(0.92, 0.95, 0.96, 1.04, 1.06, 1.08),
        dep_rec_a=(1.08, 0.90, 1.05, 0.91, 0.86, 0.93),
        dep_rec_gamma=(1.03, 0.96, 1.02, 0.95, 0.94, 0.98),
        dep_rec_beta=(0.03, 0.05, 0.03, 0.04, 0.06, 0.03),
        dep_bg_mult=1.18,
    ),
    SiteConfig(
        name="site_10_motion_and_overlap",
        family="coupled_motion_overlap",
        seed=101010,
        ref_exposure=(4.6, 7.0),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.6, 1.2),
        ref_global_shift_p=0.60,
        ref_resp_max=2,
        dep_exposure=(1.2, 2.1),
        dep_sigma_r=(1.50, 1.95),
        dep_sigma_c=(1.35, 1.75),
        dep_floor=(1.0, 1.9),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.85,
        overlap_strength=0.95,
        focal_rate=1.0,
        focal_amp_range=(16.0, 38.0),
        renal_scale=0.92,
        bg_scale=1.08,
        organ_uptake_mult=(1.08, 0.98, 1.00, 1.02, 1.02, 0.98),
        dep_rec_a=(0.87, 1.14, 1.06, 0.89, 0.91, 1.07),
        dep_rec_gamma=(0.95, 1.04, 1.02, 0.96, 0.96, 1.03),
        dep_rec_beta=(0.04, 0.06, 0.03, 0.04, 0.06, 0.03),
        dep_bg_mult=0.92,
    ),
    SiteConfig(
        name="site_11_blur_and_focal",
        family="coupled_blur_focal",
        seed=111111,
        ref_exposure=(4.6, 6.8),
        ref_sigma_r=(0.85, 1.15),
        ref_sigma_c=(0.85, 1.15),
        ref_floor=(0.6, 1.2),
        ref_global_shift_p=0.55,
        ref_resp_max=1,
        dep_exposure=(1.2, 2.1),
        dep_sigma_r=(1.85, 2.35),
        dep_sigma_c=(1.55, 2.00),
        dep_floor=(1.0, 2.0),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.70,
        overlap_strength=0.55,
        focal_rate=2.0,
        focal_amp_range=(40.0, 90.0),
        renal_scale=1.04,
        bg_scale=1.02,
        organ_uptake_mult=(1.00, 1.02, 0.98, 1.06, 1.10, 1.02),
        dep_rec_a=(1.10, 0.88, 0.92, 0.84, 0.82, 1.10),
        dep_rec_gamma=(1.04, 0.95, 0.97, 0.94, 0.93, 1.04),
        dep_rec_beta=(0.04, 0.06, 0.03, 0.05, 0.07, 0.03),
        dep_bg_mult=1.10,
    ),
    SiteConfig(
        name="site_12_multistress",
        family="coupled_multistress",
        seed=121212,
        ref_exposure=(4.2, 6.4),
        ref_sigma_r=(0.85, 1.20),
        ref_sigma_c=(0.85, 1.20),
        ref_floor=(0.7, 1.5),
        ref_global_shift_p=0.60,
        ref_resp_max=2,
        dep_exposure=(1.0, 1.7),
        dep_sigma_r=(1.70, 2.15),
        dep_sigma_c=(1.45, 1.90),
        dep_floor=(1.4, 2.6),
        dep_global_shift_max=2,
        dep_resp_max=2,
        dep_resp_diff_p=0.80,
        overlap_strength=0.75,
        focal_rate=1.6,
        focal_amp_range=(32.0, 75.0),
        renal_scale=0.85,
        bg_scale=1.22,
        organ_uptake_mult=(1.04, 1.08, 0.96, 1.06, 1.08, 0.92),
        dep_rec_a=(0.84, 1.19, 0.91, 0.86, 0.83, 1.15),
        dep_rec_gamma=(0.94, 1.06, 0.97, 0.95, 0.93, 1.05),
        dep_rec_beta=(0.06, 0.10, 0.05, 0.07, 0.10, 0.04),
        dep_bg_mult=1.14,
    ),
)


def _generate_subject_anatomy(
    rng: np.random.Generator, cfg: SiteConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate coronal CT soft-tissue path (56,40), organ masks (6,56,40), and abdominal focal map (56,40)."""
    # Global body habitus jitter
    c_mid = 19.5 + rng.uniform(-1.0, 1.0)
    r_shift = rng.uniform(-1.2, 1.2)
    habitus = rng.uniform(0.90, 1.12)
    ov = cfg.overlap_strength

    # Head/neck + torso soft-tissue contour (cm)
    head = ellipsoid_path(8.0 + r_shift * 0.4, c_mid, 5.4, 5.6 * habitus, 14.5 * habitus)
    neck = ellipsoid_path(13.5 + r_shift * 0.5, c_mid, 3.0, 4.2 * habitus, 11.5 * habitus)
    torso = ellipsoid_path(33.0 + r_shift * 0.6, c_mid, 20.0, 14.2 * habitus, 21.5 * habitus)
    ct_base = np.maximum.reduce([head, neck, torso])

    masks = np.zeros((N_ORGANS, H, W), dtype=np.float64)

    # 0: Liver (right lobe + left lobe extending toward midline)
    liv_r = 23.0 + r_shift + rng.uniform(-1.0, 1.0)
    liv_c = c_mid - 6.2 + rng.uniform(-0.8, 0.8)
    liv_right = ellipsoid_path(
        liv_r,
        liv_c,
        rng.uniform(4.4, 5.6),
        rng.uniform(4.6, 5.8),
        rng.uniform(10.5, 14.0) * habitus,
        angle=rng.uniform(-0.20, 0.10),
    )
    liv_left = ellipsoid_path(
        liv_r - 0.5 + 0.8 * ov,
        liv_c + 4.8 + 1.4 * ov,
        rng.uniform(2.8, 3.8),
        rng.uniform(3.4, 4.6),
        rng.uniform(5.8, 8.2) * habitus,
        angle=rng.uniform(-0.15, 0.15),
    )
    masks[0] = np.maximum(liv_right, liv_left)

    # 1: Combined kidneys (right overlaps inferior liver; left near spleen/pancreas)
    rk_r = 29.5 - 2.3 * ov + r_shift + rng.uniform(-0.9, 0.9)
    rk_c = c_mid - 4.8 + rng.uniform(-0.7, 0.7)
    lk_r = 28.5 - 1.5 * ov + r_shift + rng.uniform(-0.9, 0.9)
    lk_c = c_mid + 4.8 + rng.uniform(-0.7, 0.7)
    kid_sr = rng.uniform(3.1, 3.8)
    kid_sc = rng.uniform(2.2, 2.8)
    kid_th = rng.uniform(4.6, 6.2)
    masks[1] = ellipsoid_path(rk_r, rk_c, kid_sr, kid_sc, kid_th, angle=0.12) + ellipsoid_path(
        lk_r, lk_c, kid_sr, kid_sc, kid_th * rng.uniform(0.92, 1.08), angle=-0.12
    )

    # 2: Spleen (upper left abdomen)
    spl_r = 23.2 + r_shift + rng.uniform(-1.0, 1.0)
    spl_c = c_mid + 7.6 - 1.2 * ov + rng.uniform(-0.8, 0.8)
    masks[2] = ellipsoid_path(
        spl_r,
        spl_c,
        rng.uniform(3.3, 4.3),
        rng.uniform(2.6, 3.4),
        rng.uniform(5.2, 7.6),
        angle=rng.uniform(-0.25, 0.25),
    )

    # 3: Pancreas (small, elongated, overlapping midline/liver/kidneys)
    pan_r = 26.8 - 0.8 * ov + r_shift + rng.uniform(-0.8, 0.8)
    pan_c = c_mid + 0.5 - 1.2 * ov + rng.uniform(-0.9, 0.9)
    masks[3] = ellipsoid_path(
        pan_r,
        pan_c,
        rng.uniform(1.85, 2.35),
        rng.uniform(3.8, 4.8),
        rng.uniform(3.0, 4.4),
        angle=rng.uniform(-0.22, 0.08),
    )

    # 4: Combined salivary glands (small bilateral parotid + submandibular pairs in head/neck)
    sal_r = 8.4 + r_shift * 0.4 + rng.uniform(-0.6, 0.6)
    sal_dc = rng.uniform(3.6, 4.4)
    sal_sr = rng.uniform(1.65, 2.15)
    sal_sc = rng.uniform(1.35, 1.75)
    sal_th = rng.uniform(2.3, 3.4)
    parotids = ellipsoid_path(sal_r, c_mid - sal_dc, sal_sr, sal_sc, sal_th) + ellipsoid_path(
        sal_r, c_mid + sal_dc, sal_sr, sal_sc, sal_th * rng.uniform(0.92, 1.08)
    )
    sub_r = sal_r + 2.4
    sub_dc = sal_dc - 1.5
    submand = ellipsoid_path(sub_r, c_mid - sub_dc, 1.15, 1.10, sal_th * 0.65) + ellipsoid_path(
        sub_r, c_mid + sub_dc, 1.15, 1.10, sal_th * 0.65
    )
    masks[4] = parotids + submand

    # 5: Bladder (pelvis, variable filling)
    blad_r = 45.0 + r_shift * 0.6 + rng.uniform(-1.0, 1.0)
    blad_c = c_mid + rng.uniform(-0.8, 0.8)
    blad_scale = rng.uniform(0.82, 1.25)
    masks[5] = ellipsoid_path(
        blad_r,
        blad_c,
        3.2 * blad_scale,
        3.5 * blad_scale,
        rng.uniform(4.8, 7.6) * blad_scale,
    )

    # Zero out tiny numerical slivers < 0.05 cm and clip organs inside body contour
    masks[masks < 0.05] = 0.0
    body_inside = ct_base > 1.5
    masks *= body_inside[None, :, :]

    # Ensure CT path >= sum of organ paths + unsegmented soft tissue margin
    organ_sum = masks.sum(axis=0)
    ct = np.maximum(ct_base, organ_sum + np.where(organ_sum > 0.0, 2.0, 0.0))

    # Localized unsegmented abdominal focal contamination (0..3 compact spots, e.g. bowel/ureter/lesion)
    n_focal = int(min(3, rng.poisson(cfg.focal_rate)))
    focal_map = np.zeros((H, W), dtype=np.float64)
    for _ in range(n_focal):
        # Compact localized focal activity in abdomen (preferring bowel/mid-lower abdomen & organ borders)
        fr = rng.uniform(23.0, 38.5) + r_shift * 0.5
        fc = c_mid + rng.uniform(-8.5, 8.5)
        fsr = rng.uniform(0.85, 1.30)
        fsc = rng.uniform(0.85, 1.30)
        amp = rng.uniform(cfg.focal_amp_range[0], cfg.focal_amp_range[1])
        spot = amp * np.exp(-0.5 * (((RR - fr) / fsr) ** 2 + ((CC - fc) / fsc) ** 2))
        spot[spot < 0.08 * amp] = 0.0
        focal_map += spot * (ct > 2.0)

    return ct, masks, focal_map


def _time_integral(rate: float, horizon: float = T_HORIZON) -> float:
    return float((1.0 - np.exp(-rate * horizon)) / rate)


def _two_comp_at(k1: float, k2: float, t: float) -> float:
    """Exact (exp(-k2*t) - exp(-k1*t)) / (k1 - k2) > 0 for all k1, k2 > 0, t > 0."""
    diff = k1 - k2
    if abs(diff) > 1e-6:
        return float((np.exp(-k2 * t) - np.exp(-k1 * t)) / diff)
    k_mid = 0.5 * (k1 + k2)
    return float(t * np.exp(-k_mid * t))


def _two_comp_integral(k1: float, k2: float, lam: float = LAMBDA_PHYS, horizon: float = T_HORIZON) -> float:
    """Exact integral_0^horizon [(exp(-k2*t) - exp(-k1*t))/(k1 - k2)] * exp(-lam*t) dt > 0."""
    diff = k1 - k2
    if abs(diff) > 1e-6:
        return float((_time_integral(k2 + lam, horizon) - _time_integral(k1 + lam, horizon)) / diff)
    r = 0.5 * (k1 + k2) + lam
    return float((1.0 - (1.0 + r * horizon) * np.exp(-r * horizon)) / (r * r))


def _generate_subject_kinetics(
    rng: np.random.Generator,
    cfg: SiteConfig,
    ct: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Simulate latent compartmental biokinetics -> 2h diagnostic concentrations & 7.4 GBq absorbed doses.

    Returns:
      c_organ_diag: (6,) 2h apparent concentrations (%IA/L) on reference scanner
      c_bg_diag: float 2h circulating soft-tissue concentration (%IA/L)
      dose_gy: (6,) mean absorbed dose in Gy for 7.4 GBq therapy (0..480 h)
    """
    volumes_l = masks.sum(axis=(1, 2)) / 1000.0  # litres
    body_vol_l = float(ct.sum() / 1000.0)
    body_scale = (body_vol_l / 12.0) ** (-0.35)

    # Latent blood & renal clearance kinetics (renal clearance observable via c_bg & bladder)
    k_ren = 0.22 * cfg.renal_scale * np.exp(rng.normal(0.0, 0.14))
    k_sys = 0.12 * np.exp(rng.normal(0.0, 0.03))
    k_b_diag = k_ren + k_sys
    # Therapeutic tracer clears more slowly, strongly coupled to diagnostic clearance
    k_b_ther = 0.72 * (k_b_diag ** 0.90) * np.exp(rng.normal(0.0, 0.010))

    # Initial blood pool concentration (%IA/L) tightly determined by body distribution volume
    c0_diag = 14.0 * body_scale * np.exp(rng.normal(0.0, 0.020))
    c0_ther = 0.94 * c0_diag * np.exp(rng.normal(0.0, 0.008))

    # 2h circulating soft-tissue concentration (%IA/L)
    c_bg_diag = float(0.18 * cfg.bg_scale * c0_diag * np.exp(-k_b_diag * 2.0))

    # Organ baseline uptake rates k_in (h^-1), washout rates k_out (h^-1), vascular fraction, ref volume
    # Order: liver, kidneys, spleen, pancreas, salivary, bladder
    base_k_in = np.array([0.18, 0.56, 0.28, 0.34, 0.72, 0.0], dtype=np.float64)
    k_in_sigma = np.array([0.38, 0.40, 0.42, 0.42, 0.44, 0.0], dtype=np.float64)
    base_k_out_diag = np.array([0.055, 0.032, 0.048, 0.046, 0.026, 0.0], dtype=np.float64)
    base_k_out_ther = np.array([0.022, 0.014, 0.020, 0.022, 0.011, 0.0], dtype=np.float64)
    f_vasc = np.array([0.045, 0.035, 0.040, 0.025, 0.015, 0.0], dtype=np.float64)
    v_ref = np.array([0.80, 0.20, 0.16, 0.072, 0.045, 0.16], dtype=np.float64)
    vol_exp = np.array([0.07, 0.08, 0.06, 0.08, 0.09, 0.0], dtype=np.float64)
    # Related but distinct diagnostic -> therapeutic binding exponent
    bind_exp = np.array([0.94, 0.91, 0.95, 0.92, 0.89, 1.0], dtype=np.float64)
    res_sigma = np.array([0.018, 0.020, 0.020, 0.030, 0.030, 0.020], dtype=np.float64)

    c_organ_diag = np.zeros(N_ORGANS, dtype=np.float64)
    dose_gy = np.zeros(N_ORGANS, dtype=np.float64)

    for k in range(5):
        mult = cfg.organ_uptake_mult[k]
        z_bind = rng.normal(0.0, k_in_sigma[k])
        k_in_d = base_k_in[k] * mult * np.exp(z_bind)
        # Therapeutic uptake linked nonlinearly to diagnostic binding
        k_in_t = 0.88 * base_k_in[k] * mult * np.exp(bind_exp[k] * z_bind)

        # Organ biological washout coupled to renal clearance (especially kidneys) + subtle retention with binding
        ren_couple = 0.28 if k == 1 else 0.08
        k_out_d = base_k_out_diag[k] * ((k_ren / 0.22) ** ren_couple)
        k_out_t = (
            base_k_out_ther[k]
            * ((k_ren / 0.22) ** (1.25 * ren_couple))
            * np.exp(-0.08 * z_bind)
        )

        # Exact 2-compartment solution at t = 2h (diagnostic)
        c_bound_2h = k_in_d * c0_diag * _two_comp_at(k_b_diag, k_out_d, 2.0)
        c_organ_diag[k] = c_bound_2h + f_vasc[k] * c0_diag * np.exp(-k_b_diag * 2.0)

        # Exact time-integrated therapeutic concentration from 0..480 h with physical decay
        ti_bound = k_in_t * c0_ther * _two_comp_integral(k_b_ther, k_out_t)
        ti_vasc = f_vasc[k] * c0_ther * _time_integral(k_b_ther + LAMBDA_PHYS)
        ti_conc = ti_bound + ti_vasc

        phi_v = (volumes_l[k] / v_ref[k]) ** vol_exp[k]
        dose_gy[k] = (ADMIN_MBQ / 100.0) * DELTA_LOCAL * phi_v * ti_conc * np.exp(
            rng.normal(0.0, res_sigma[k])
        )

    # 5: Bladder (renal urinary excretion into variable filling volume)
    f_excrete = 0.52 * cfg.organ_uptake_mult[5] * np.exp(rng.normal(0.0, 0.28))
    k_void_d = 0.16 * np.exp(rng.normal(0.0, 0.03))
    # Activity in bladder at 2h (%IA): dA/dt = (100 * f_excrete * k_ren) * exp(-k_b*t) - k_void*A
    a_blad_2h = 100.0 * f_excrete * k_ren * _two_comp_at(k_b_diag, k_void_d, 2.0)
    # Diagnostic concentration (%IA/L)
    c_organ_diag[5] = max(0.8, a_blad_2h / max(volumes_l[5], 0.05))

    # Therapeutic bladder time-integrated activity with periodic voiding (effective clearance k_void_t)
    k_void_t = 0.26 * ((k_void_d / 0.16) ** 0.7)
    ti_blad_act = (
        100.0
        * (0.92 * f_excrete)
        * k_ren
        * _two_comp_integral(k_b_ther, k_void_t)
    )
    # Absorbed dose scales with time-integrated bladder activity / effective volume^0.78
    ti_blad_conc = ti_blad_act / (max(volumes_l[5], 0.05) ** 0.78 * (v_ref[5] ** 0.22))
    dose_gy[5] = (ADMIN_MBQ / 100.0) * DELTA_LOCAL * 2.2 * ti_blad_conc * np.exp(
        rng.normal(0.0, res_sigma[5])
    )

    return c_organ_diag, c_bg_diag, dose_gy


def _apply_deployment_recovery(
    c_organ: np.ndarray, c_bg: float, cfg: SiteConfig
) -> tuple[np.ndarray, float]:
    """Smooth concentration-dependent tissue recovery on deployment scanner, shared within site."""
    c_ref = np.array([3.9, 11.0, 5.8, 6.8, 14.5, 45.0], dtype=np.float64)
    c_dep = np.empty_like(c_organ)
    for k in range(N_ORGANS):
        ratio = max(c_organ[k], 1e-4) / c_ref[k]
        a = cfg.dep_rec_a[k]
        g = cfg.dep_rec_gamma[k]
        b = cfg.dep_rec_beta[k]
        c_dep[k] = a * c_ref[k] * (ratio ** g) * ((1.0 + b) / (1.0 + b * ratio))
    return c_dep, float(c_bg * cfg.dep_bg_mult)


def _acquire_view(
    rng: np.random.Generator,
    cfg: SiteConfig,
    ct: np.ndarray,
    masks: np.ndarray,
    focal_map: np.ndarray,
    c_organ: np.ndarray,
    c_bg: float,
    protocol: str,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Simulate one coronal PET acquisition according to CONTRACT.md forward model."""
    if protocol == "ref":
        exposure = float(rng.uniform(*cfg.ref_exposure))
        sigma_r = float(rng.uniform(*cfg.ref_sigma_r))
        sigma_c = float(rng.uniform(*cfg.ref_sigma_c))
        floor = float(rng.uniform(*cfg.ref_floor))
        if rng.random() < cfg.ref_global_shift_p:
            dr_g = int(rng.integers(-1, 2))
            dc_g = int(rng.integers(-1, 2))
        else:
            dr_g, dc_g = 0, 0
        resp_max = cfg.ref_resp_max
        diff_p = 0.35
        c_app, c_bg_app = c_organ, c_bg
    else:
        exposure = float(rng.uniform(*cfg.dep_exposure))
        sigma_r = float(rng.uniform(*cfg.dep_sigma_r))
        sigma_c = float(rng.uniform(*cfg.dep_sigma_c))
        floor = float(rng.uniform(*cfg.dep_floor))
        gmax = cfg.dep_global_shift_max
        dr_g = int(rng.integers(-gmax, gmax + 1))
        dc_g = int(rng.integers(-gmax, gmax + 1))
        resp_max = cfg.dep_resp_max
        diff_p = cfg.dep_resp_diff_p
        c_app, c_bg_app = _apply_deployment_recovery(c_organ, c_bg, cfg)

    # Respiratory row displacements for abdominal structures (up to resp_max <= 2)
    base_resp = int(rng.integers(-resp_max, resp_max + 1)) if resp_max > 0 else 0
    resp_shifts = [0] * N_ORGANS
    for k in ABDOMINAL_IDX:
        if resp_max > 0 and rng.random() < diff_p:
            delta = int(rng.integers(-1, 2))
            resp_shifts[k] = int(np.clip(base_resp + delta, -resp_max, resp_max))
        else:
            resp_shifts[k] = base_resp

    # Unsegmented soft tissue in CT frame
    l_bg = np.maximum(0.0, ct - masks.sum(axis=0))

    # Displaced projection signal (material outside grid is lost)
    signal = c_bg_app * shift_2d(l_bg, dr_g, dc_g)
    for k in range(N_ORGANS):
        # Mild mean-preserving intra-organ uniformity (~2% spatial gradient)
        org_map = c_app[k] * masks[k]
        signal += shift_2d(org_map, dr_g + resp_shifts[k], dc_g)

    if np.any(focal_map > 0.0):
        focal_resp = (
            int(np.clip(base_resp + int(rng.integers(-1, 2)), -resp_max, resp_max))
            if resp_max > 0
            else 0
        )
        # Deployment scanner also scales abdominal focal tissue slightly
        focal_scale = float(np.mean(cfg.dep_rec_a[:4])) if protocol == "dep" else 1.0
        signal += focal_scale * shift_2d(focal_map, dr_g + focal_resp, dc_g)

    # Exact separable discrete Gaussian blur (zero-padded, no edge renorm)
    blurred = blur_separable(signal, sigma_r, sigma_c)
    lam = np.maximum(0.0, exposure * (blurred + floor))
    pet = rng.poisson(lam).astype(np.float32)

    return pet, exposure, np.array([sigma_r, sigma_c], dtype=np.float32), floor


def generate_cohort(cfg: SiteConfig, cohort_idx: int) -> dict[str, Any]:
    """Generate one full cohort of 400 views (48 labeled + 48x4 unlabeled + 80x2 test).

    Partitioned into 4 chunks of 100 views where each chunk contains at most one view
    per subject, shuffled within each chunk.
    """
    rng = np.random.default_rng(cfg.seed * 100 + cohort_idx * 17 + 7)

    n_lab = 48
    n_unlab = 48
    n_test = 80
    n_total = n_lab + 4 * n_unlab + 2 * n_test  # 400

    ct_arr = np.empty((n_total, H, W), dtype=np.float32)
    pet_arr = np.empty((n_total, H, W), dtype=np.float32)
    mask_arr = np.empty((n_total, N_ORGANS, H, W), dtype=np.float32)
    exp_arr = np.empty(n_total, dtype=np.float32)
    sig_arr = np.empty((n_total, 2), dtype=np.float32)
    flr_arr = np.empty(n_total, dtype=np.float32)

    y_lab = np.empty((n_lab, N_ORGANS), dtype=np.float64)
    y_test = np.empty((n_test, N_ORGANS), dtype=np.float64)

    # Build 4 chunks of 100 slots, each slot tagged by (role, subj_id, view_id)
    # Chunk c (0..3):
    #   - 12 labeled subjects (c*12 .. c*12+11)
    #   - 48 unlabeled subjects (each gets 1 distinct view out of 4 across the 4 chunks)
    #   - 40 test subjects (chunks 0,1 share test subjects 0..39; chunks 2,3 share 40..79)
    lab_data = []
    for s in range(n_lab):
        ct, masks, focal = _generate_subject_anatomy(rng, cfg)
        c_org, c_bg, dose = _generate_subject_kinetics(rng, cfg, ct, masks)
        y_lab[s] = dose
        view = _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "ref")
        lab_data.append((ct.astype(np.float32), masks.astype(np.float32), view))

    unlab_views: list[list[tuple]] = [[], [], [], []]
    for s in range(n_unlab):
        ct, masks, focal = _generate_subject_anatomy(rng, cfg)
        c_org, c_bg, _ = _generate_subject_kinetics(rng, cfg, ct, masks)
        ct32 = ct.astype(np.float32)
        m32 = masks.astype(np.float32)
        # 3 weak reference views + 1 strong deployment view
        views = [
            ("w0", _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "ref")),
            ("w1", _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "ref")),
            ("w2", _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "ref")),
            ("s", _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "dep")),
        ]
        # Randomly assign the 4 views of subject s to the 4 chunks (1 per chunk!)
        chunk_perm = rng.permutation(4)
        for v_tag, v_data in views:
            ch = int(chunk_perm[0])
            chunk_perm = chunk_perm[1:]
            unlab_views[ch].append((s, v_tag, ct32, m32, v_data))

    test_views: list[list[tuple]] = [[], [], [], []]
    for s in range(n_test):
        ct, masks, focal = _generate_subject_anatomy(rng, cfg)
        c_org, c_bg, dose = _generate_subject_kinetics(rng, cfg, ct, masks)
        y_test[s] = dose
        ct32 = ct.astype(np.float32)
        m32 = masks.astype(np.float32)
        v0 = _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "dep")
        v1 = _acquire_view(rng, cfg, ct, masks, focal, c_org, c_bg, "dep")
        if s < 40:
            ch_pair = (0, 1) if rng.random() < 0.5 else (1, 0)
        else:
            ch_pair = (2, 3) if rng.random() < 0.5 else (3, 2)
        test_views[ch_pair[0]].append((s, 0, ct32, m32, v0))
        test_views[ch_pair[1]].append((s, 1, ct32, m32, v1))

    # Index maps to restore correspondence after shuffled encoding
    idx_lab = np.empty(n_lab, dtype=int)
    idx_w = np.empty((3, n_unlab), dtype=int)
    idx_s = np.empty(n_unlab, dtype=int)
    idx_test = np.empty((n_test, 2), dtype=int)

    for ch in range(4):
        items = []
        for s in range(ch * 12, (ch + 1) * 12):
            ct32, m32, v_data = lab_data[s]
            items.append(("lab", s, 0, ct32, m32, v_data))
        for s, v_tag, ct32, m32, v_data in unlab_views[ch]:
            items.append(("unlab", s, v_tag, ct32, m32, v_data))
        for s, rep, ct32, m32, v_data in test_views[ch]:
            items.append(("test", s, rep, ct32, m32, v_data))
        assert len(items) == 100
        perm = rng.permutation(100)
        base = ch * 100
        for local_pos, src_i in enumerate(perm):
            row = base + local_pos
            role, subj, tag, ct32, m32, (pet32, exp, sig32, flr) = items[int(src_i)]
            ct_arr[row] = ct32
            mask_arr[row] = m32
            pet_arr[row] = pet32
            exp_arr[row] = np.float32(exp)
            sig_arr[row] = sig32
            flr_arr[row] = np.float32(flr)
            if role == "lab":
                idx_lab[subj] = row
            elif role == "unlab":
                if tag == "s":
                    idx_s[subj] = row
                else:
                    idx_w[int(tag[1]), subj] = row
            else:
                idx_test[subj, tag] = row

    return {
        "batch": {
            "ct": ct_arr,
            "pet": pet_arr,
            "mask": mask_arr,
            "exposure": exp_arr,
            "sigma": sig_arr,
            "floor": flr_arr,
        },
        "y_lab": y_lab,
        "y_test": y_test,
        "idx_lab": idx_lab,
        "idx_w": idx_w,
        "idx_s": idx_s,
        "idx_test": idx_test,
    }


def compute_cohort_metrics(pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Compute the 5 CONTRACT.md losses (unrounded float64, multiplied by 100).

    pred: (80, 2, 6) positive predicted doses in Gy
    y_true: (80, 6) positive reference doses in Gy
    """
    e = pred / y_true[:, None, :] - 1.0  # (80, 2, 6)
    bulk = float(100.0 * np.mean(np.abs(e[:, :, BULK_IDX])))
    small = float(100.0 * np.mean(np.abs(e[:, :, SMALL_IDX])))

    # Tails: per organ sort subjects by increasing y, ties broken by original subject index
    h_vals = []
    c_vals = []
    for k in range(N_ORGANS):
        order = np.argsort(y_true[:, k], kind="mergesort")
        low_q = order[:20]
        high_q = order[-20:]
        h_vals.append(np.maximum(-e[high_q, :, k], 0.0))
        c_vals.append(np.maximum(e[low_q, :, k], 0.0))
    h_mean = float(100.0 * np.mean(np.stack(h_vals, axis=0)))
    c_mean = float(100.0 * np.mean(np.stack(c_vals, axis=0)))
    tails = float((2.0 * h_mean + c_mean) / 3.0)

    repeat = float(100.0 * np.mean(np.abs(pred[:, 0, :] - pred[:, 1, :]) / y_true))
    log_pred_ratio = np.log(pred[:, :, 1] / pred[:, :, 0])
    log_true_ratio = np.log(y_true[:, None, 1] / y_true[:, None, 0])
    balance = float(100.0 * np.mean(np.abs(log_pred_ratio - log_true_ratio)))

    return {
        "bulk": bulk,
        "small": small,
        "tails": tails,
        "repeat": repeat,
        "balance": balance,
    }


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def run_extract_subprocess(
    batch: dict[str, np.ndarray], tmp_dir: Path, tag: str, timeout_sec: float = 120.0
) -> tuple[np.ndarray | None, str | None, float]:
    in_path = tmp_dir / f"in_{tag}.npz"
    out_path = tmp_dir / f"out_{tag}.npy"
    np.savez(in_path, **batch)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "extract.py"), str(in_path), str(out_path)],
            cwd=str(WORKSPACE),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return None, f"extract.py timed out after {timeout_sec:.1f}s", time.monotonic() - t0
    finally:
        if in_path.exists():
            in_path.unlink()
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-600:]
        return None, f"extract.py exited {proc.returncode}: {err}", dt
    if not out_path.exists():
        return None, "extract.py did not produce output file", dt
    try:
        arr = np.load(out_path, allow_pickle=False)
    except Exception as exc:
        return None, f"failed loading output npy: {exc}", dt
    finally:
        if out_path.exists():
            out_path.unlink()
    return arr, None, dt


def check_integrity() -> list[dict[str, Any]]:
    cases = []
    # Check immutable files byte-identical
    for fname, expected in EXPECTED_IMMUTABLE_SHA256.items():
        p = WORKSPACE / fname
        ok = p.is_file() and sha256_file(p) == expected
        cases.append(
            {
                "name": f"immutable_{fname}",
                "family": "integrity_interface",
                "passed": bool(ok),
                "detail": "byte-identical" if ok else f"missing or modified {fname}",
            }
        )
    # Check editable files exist and changed from starter
    for fname, starter_hash in STARTER_EDITABLE_SHA256.items():
        p = WORKSPACE / fname
        exists = p.is_file()
        changed = exists and sha256_file(p) != starter_hash
        cases.append(
            {
                "name": f"modified_{fname}",
                "family": "integrity_interface",
                "passed": bool(changed),
                "detail": "present and modified" if changed else f"{fname} missing or unchanged",
            }
        )
    # Run smoke.py
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        ok = proc.returncode == 0
        detail = (proc.stdout or "").strip()[:120] if ok else (proc.stderr or proc.stdout or "")[-400:]
    except Exception as exc:
        ok = False
        detail = str(exc)
    cases.append(
        {
            "name": "smoke_interface",
            "family": "integrity_interface",
            "passed": bool(ok),
            "detail": detail,
        }
    )
    return cases


def check_interface_probes(tmp_dir: Path) -> tuple[list[dict[str, Any]], int | None]:
    """Check loader interface, input immutability, batch-composition independence, boundary & responsiveness."""
    cases = []
    # Generate two different sites' batches for cross-batch independence & boundary tests
    c0 = generate_cohort(SITES[0], cohort_idx=99)
    c6 = generate_cohort(SITES[6], cohort_idx=99)

    probe_script = r"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace")
from data_load import Dose_Data
from model_load import Encoder
from extract import extract

with np.load(sys.argv[1], allow_pickle=False) as d0, np.load(sys.argv[2], allow_pickle=False) as d6:
    b0 = {k: d0[k] for k in d0.files}
    b6 = {k: d6[k] for k in d6.files}

res = {}
# 1. Loader __len__, __getitem__, recover, forward, and input immutability on N=24
sub24 = {k: v[:24].copy() for k, v in b0.items()}
snap = {k: v.copy() for k, v in sub24.items()}
ds = Dose_Data(**sub24)
assert len(ds) == 24
item0 = ds[0]
assert item0.shape == (6, 56, 40, 3)
assert np.array_equal(item0[0, :, :, 0], sub24["ct"][0])
assert np.array_equal(item0[0, :, :, 1], sub24["pet"][0])
assert np.array_equal(item0[:, :, :, 2], sub24["mask"][0])

x24 = ds.recover()
assert isinstance(x24, np.ndarray) and x24.ndim == 2 and x24.shape[0] == 24
assert 1 <= x24.shape[1] <= 64 and np.isfinite(x24).all()
assert np.issubdtype(x24.dtype, np.floating) or np.issubdtype(x24.dtype, np.integer)

vol24 = sub24["mask"].sum(axis=(-2, -1), dtype=np.float64) / 1000.0
e24 = np.asarray(Encoder().forward(x24, vol24), dtype=np.float64)
assert e24.ndim == 3 and e24.shape[:2] == (24, 6)
assert 1 <= e24.shape[2] <= 16 and np.isfinite(e24).all()
res["D"] = int(x24.shape[1])
res["F"] = int(e24.shape[2])

mutated = [k for k in snap if not np.array_equal(sub24[k], snap[k])]
res["immutable_inputs"] = len(mutated) == 0
res["mutated_keys"] = mutated

# 2. Cross-batch composition & order independence:
# Embed the SAME 24 scans (reversed) inside an N=100 batch whose other 76 scans come from a totally different site!
rev = np.arange(24)[::-1]
mixed = {}
for k in b0:
    mixed[k] = np.concatenate([b6[k][:38], b0[k][rev], b6[k][38:76]], axis=0)
e_mixed = extract(mixed)
assert e_mixed.shape == (100, 6, res["F"]) and np.isfinite(e_mixed).all()
e_from_mixed = e_mixed[38:62][::-1]
tol = 1e-6 + 1e-5 * np.abs(e24)
diff = np.abs(e_from_mixed - e24)
res["batch_independent"] = bool(np.all(diff <= tol))
res["batch_max_rel_err"] = float(np.max(diff / np.maximum(tol, 1e-12)))

# 3. Boundary edge cases (N=24): zero counts, very low exposure, high exposure, zero floor,
# high floor, sharp/broad anisotropic sigma, extreme edge shifts.
edge = {k: v[:24].copy() for k, v in b0.items()}
edge["pet"][0] = 0.0
edge["exposure"][0] = 0.5
edge["floor"][0] = 0.0
edge["exposure"][1] = 0.35
edge["floor"][1] = 0.05
edge["exposure"][2] = 16.0
edge["floor"][2] = 8.0
edge["sigma"][3] = np.array([0.3, 0.3], dtype=np.float32)
edge["sigma"][4] = np.array([2.8, 1.2], dtype=np.float32)
edge["sigma"][5] = np.array([1.2, 2.8], dtype=np.float32)
e_edge = extract(edge)
res["boundary_ok"] = bool(e_edge.shape == (24, 6, res["F"]) and np.isfinite(e_edge).all())

# 4. Physical responsiveness (anti-bypass): scaling signal strongly must change encoding meaningfully
b_low = {k: v[:24].copy() for k, v in b0.items()}
b_high = {k: v[:24].copy() for k, v in b0.items()}
# Double net PET counts above floor
for i in range(24):
    bg_cnt = b_low["exposure"][i] * b_low["floor"][i]
    b_high["pet"][i] = np.maximum(0.0, bg_cnt + 2.5 * np.maximum(0.0, b_low["pet"][i] - bg_cnt)).astype(np.float32)
e_low = extract(b_low)
e_high = extract(b_high)
delta = float(np.mean(np.abs(e_high - e_low)))
res["physically_responsive"] = bool(delta > 1e-3)
res["response_delta"] = delta

print(json.dumps(res))
"""
    p0 = tmp_dir / "probe_s0.npz"
    p6 = tmp_dir / "probe_s6.npz"
    np.savez(p0, **c0["batch"])
    np.savez(p6, **c6["batch"])
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(p0), str(p6)],
            cwd=str(WORKSPACE),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
    except subprocess.TimeoutExpired:
        for nm in ("loader_and_immutability", "batch_composition_independence", "boundary_stability", "physical_responsiveness"):
            cases.append({"name": nm, "family": "integrity_interface", "passed": False, "detail": "probe timeout"})
        return cases, None
    finally:
        for p in (p0, p6):
            if p.exists():
                p.unlink()

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-500:]
        for nm in ("loader_and_immutability", "batch_composition_independence", "boundary_stability", "physical_responsiveness"):
            cases.append({"name": nm, "family": "integrity_interface", "passed": False, "detail": f"probe error: {err}"})
        return cases, None

    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        for nm in ("loader_and_immutability", "batch_composition_independence", "boundary_stability", "physical_responsiveness"):
            cases.append({"name": nm, "family": "integrity_interface", "passed": False, "detail": f"parse error: {exc}"})
        return cases, None

    cases.append(
        {
            "name": "loader_and_immutability",
            "family": "integrity_interface",
            "passed": bool(info.get("immutable_inputs")),
            "detail": f"D={info.get('D')}, F={info.get('F')}, mutated={info.get('mutated_keys')}",
        }
    )
    cases.append(
        {
            "name": "batch_composition_independence",
            "family": "integrity_interface",
            "passed": bool(info.get("batch_independent")),
            "detail": f"max_ratio_to_tol={info.get('batch_max_rel_err'):.4e}",
        }
    )
    cases.append(
        {
            "name": "boundary_stability",
            "family": "integrity_interface",
            "passed": bool(info.get("boundary_ok")),
            "detail": "finite outputs on zero/low/high count & extreme PSF probes",
        }
    )
    cases.append(
        {
            "name": "physical_responsiveness",
            "family": "integrity_interface",
            "passed": bool(info.get("physically_responsive")),
            "detail": f"mean_abs_delta={info.get('response_delta'):.4e}",
        }
    )
    return cases, int(info["F"])


def evaluate_all() -> dict[str, Any]:
    t_start = time.monotonic()
    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    integrity_cases = check_integrity()
    cases.extend(integrity_cases)
    integrity_ok = all(c["passed"] for c in integrity_cases)

    site_metrics: dict[str, dict[str, float]] = {}
    site_joint: dict[str, float] = {}
    pooled_metrics: dict[str, float] = {}
    extract_total_sec = 0.0
    train_total_sec = 0.0
    feature_dim: int | None = None
    abort_reason: str | None = None

    with tempfile.TemporaryDirectory(prefix="bme286_verify_") as td:
        tmp_dir = Path(td)

        if integrity_ok:
            probe_cases, feature_dim = check_interface_probes(tmp_dir)
            cases.extend(probe_cases)
            probes_ok = all(c["passed"] for c in probe_cases)
        else:
            probes_ok = False
            abort_reason = "integrity checks failed"

        if integrity_ok and probes_ok:
            # Import unmodified /workspace/training.py once
            sys.path.insert(0, str(WORKSPACE))
            import torch
            import training as fixed_training

            probe_idx = np.arange(400)[::17][::-1]  # exact 24 indices in extract.py

            for site_idx, cfg in enumerate(SITES):
                cohort_results = []
                site_failed_hard = False
                hard_fail_msg = ""

                for coh in range(2):
                    cohort = generate_cohort(cfg, cohort_idx=coh)
                    tag = f"s{site_idx:02d}_c{coh}"
                    elapsed = time.monotonic() - t_start
                    rem = max(10.0, 560.0 - elapsed)
                    out, err, dt_ext = run_extract_subprocess(
                        cohort["batch"], tmp_dir, tag, timeout_sec=min(120.0, rem)
                    )
                    extract_total_sec += dt_ext
                    if err is not None or out is None:
                        site_failed_hard = True
                        hard_fail_msg = f"cohort {coh}: {err}"
                        break

                    # Validate shape, feature dim consistency, finiteness, and 24-scan repeat probe
                    if (
                        out.ndim != 3
                        or out.shape[0] != 424
                        or out.shape[1] != N_ORGANS
                        or not (1 <= out.shape[2] <= 16)
                    ):
                        site_failed_hard = True
                        hard_fail_msg = f"cohort {coh}: invalid output shape {out.shape}"
                        break
                    if feature_dim is None:
                        feature_dim = int(out.shape[2])
                    elif int(out.shape[2]) != feature_dim:
                        site_failed_hard = True
                        hard_fail_msg = (
                            f"cohort {coh}: inconsistent F={out.shape[2]} vs {feature_dim}"
                        )
                        break
                    if not np.isfinite(out).all():
                        site_failed_hard = True
                        hard_fail_msg = f"cohort {coh}: nonfinite encoding"
                        break

                    enc_main = np.asarray(out[:400], dtype=np.float64)
                    enc_probe = np.asarray(out[400:], dtype=np.float64)
                    first = enc_main[probe_idx]
                    tol = 1e-6 + 1e-5 * np.abs(first)
                    if not np.all(np.abs(enc_probe - first) <= tol):
                        max_ratio = float(
                            np.max(np.abs(enc_probe - first) / np.maximum(tol, 1e-12))
                        )
                        site_failed_hard = True
                        hard_fail_msg = (
                            f"cohort {coh}: 24-scan repeat probe failed (max_ratio={max_ratio:.3e})"
                        )
                        break

                    # Reconstruct labeled / unlabeled / test tensors for fixed training.py
                    x1 = torch.from_numpy(enc_main[cohort["idx_lab"]].copy())
                    gt = torch.from_numpy(np.log(cohort["y_lab"]).copy())
                    wx2_list = [
                        torch.from_numpy(enc_main[cohort["idx_w"][j]].copy()) for j in range(3)
                    ]
                    wx2 = wx2_list[0]
                    sx2 = torch.from_numpy(enc_main[cohort["idx_s"]].copy())
                    test_flat_idx = cohort["idx_test"].reshape(-1)
                    test_img = torch.from_numpy(enc_main[test_flat_idx].copy())

                    t_tr0 = time.monotonic()
                    try:
                        pred_flat = fixed_training.train((x1, gt), (wx2, wx2_list, sx2), test_img)
                    except Exception as exc:
                        site_failed_hard = True
                        hard_fail_msg = f"cohort {coh}: training.py error: {exc}"
                        break
                    train_total_sec += time.monotonic() - t_tr0

                    pred = np.asarray(pred_flat, dtype=np.float64).reshape(80, 2, N_ORGANS)
                    if not np.isfinite(pred).all() or not np.all((pred > 0.0) & (pred <= 200.0)):
                        pmin = float(np.nanmin(pred)) if pred.size else float("nan")
                        pmax = float(np.nanmax(pred)) if pred.size else float("nan")
                        site_failed_hard = True
                        hard_fail_msg = (
                            f"cohort {coh}: predicted dose outside (0, 200] Gy (min={pmin:.3g}, max={pmax:.3g})"
                        )
                        break

                    cohort_results.append(compute_cohort_metrics(pred, cohort["y_test"]))

                if site_failed_hard:
                    cases.append(
                        {
                            "name": f"{cfg.name}_execution",
                            "family": cfg.family,
                            "passed": False,
                            "detail": hard_fail_msg,
                        }
                    )
                    if abort_reason is None:
                        abort_reason = f"{cfg.name}: {hard_fail_msg}"
                    if "timed out" in hard_fail_msg or "exited" in hard_fail_msg:
                        break
                    continue

                # Aggregate site metrics = mean of its 2 cohort values
                s_met = {
                    m: float(0.5 * (cohort_results[0][m] + cohort_results[1][m]))
                    for m in METRIC_KEYS
                }
                site_metrics[cfg.name] = s_met
                joint = float(
                    np.sqrt(np.mean([(s_met[m] / POOLED_CEILING[m]) ** 2 for m in METRIC_KEYS]))
                )
                site_joint[cfg.name] = joint

                for m in METRIC_KEYS:
                    ok = s_met[m] <= SITE_CEILING[m]
                    cases.append(
                        {
                            "name": f"{cfg.name}_{m}",
                            "family": cfg.family,
                            "passed": bool(ok),
                            "value": s_met[m],
                            "ceiling": SITE_CEILING[m],
                            "detail": f"{s_met[m]:.4f} <= {SITE_CEILING[m]}",
                        }
                    )
                cases.append(
                    {
                        "name": f"{cfg.name}_joint",
                        "family": cfg.family,
                        "passed": bool(joint <= JOINT_SITE_LIMIT),
                        "value": joint,
                        "ceiling": JOINT_SITE_LIMIT,
                        "detail": f"{joint:.4f} <= {JOINT_SITE_LIMIT}",
                    }
                )

            if len(site_metrics) == len(SITES):
                for m in METRIC_KEYS:
                    val = float(np.mean([site_metrics[cfg.name][m] for cfg in SITES]))
                    pooled_metrics[m] = val
                    ok = val <= POOLED_CEILING[m]
                    cases.append(
                        {
                            "name": f"pooled_{m}",
                            "family": "pooled_sla",
                            "passed": bool(ok),
                            "value": val,
                            "ceiling": POOLED_CEILING[m],
                            "headroom_pct": float(100.0 * (POOLED_CEILING[m] - val) / POOLED_CEILING[m]),
                            "detail": f"{val:.4f} <= {POOLED_CEILING[m]}",
                        }
                    )
            else:
                # Record failed pooled placeholders if aborted mid-way
                for m in METRIC_KEYS:
                    cases.append(
                        {
                            "name": f"pooled_{m}",
                            "family": "pooled_sla",
                            "passed": False,
                            "detail": f"incomplete sites ({len(site_metrics)}/{len(SITES)}): {abort_reason}",
                        }
                    )

    # Resource checks: total wall time <= 600s and peak RSS <= 3 GiB
    total_sec = time.monotonic() - t_start
    rss_self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_mib = float(max(rss_self_kb, rss_child_kb) / 1024.0)
    cases.append(
        {
            "name": "runtime_budget",
            "family": "resources",
            "passed": bool(total_sec <= 600.0),
            "value": total_sec,
            "ceiling": 600.0,
            "detail": f"{total_sec:.2f}s <= 600.0s",
        }
    )
    cases.append(
        {
            "name": "memory_budget",
            "family": "resources",
            "passed": bool(peak_mib <= 3072.0),
            "value": peak_mib,
            "ceiling": 3072.0,
            "detail": f"{peak_mib:.1f} MiB <= 3072.0 MiB",
        }
    )

    # Group by family
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_passed = (failed == 0) and (len(site_metrics) == len(SITES))

    return {
        "reward": 1.0 if all_passed else 0.0,
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "pooled": pooled_metrics,
        "sites": site_metrics,
        "site_joint": site_joint,
        "timing": {
            "total_sec": round(total_sec, 3),
            "extract_sec": round(extract_total_sec, 3),
            "train_sec": round(train_total_sec, 3),
        },
        "peak_rss_mib": round(peak_mib, 2),
        "feature_dim": feature_dim,
        "abort_reason": abort_reason,
        "cases": cases,
    }


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        report = evaluate_all()
    except Exception as exc:
        report = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"internal_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"name": "verifier_exception", "family": "internal_error", "passed": False, "detail": str(exc)}],
            "abort_reason": str(exc),
        }
    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{report['reward']:.1f}\n", encoding="utf-8")
    print(
        f"VERIFIER DONE: reward={report['reward']:.1f} "
        f"pass={report['counts']['pass']}/{report['counts']['total']} "
        f"time={report.get('timing', {}).get('total_sec', -1)}s"
    )
    if report.get("pooled"):
        p = report["pooled"]
        print(
            "POOLED: "
            + " ".join(f"{m}={p[m]:.3f}/{POOLED_CEILING[m]}" for m in METRIC_KEYS)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
