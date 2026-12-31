#!/usr/bin/env python3
"""Blind independent verifier for bme-286-physicsinmed-semi-supervised-learn.

Designed strictly from /workspace/CONTRACT.md.
Verifies:
  1. integrity_and_contract: immutable harness SHA-256, modified target modules,
     smoke test, Dose_Data loader contract, anti-bypass hook execution, clean workspace.
  2. invariance_and_determinism: 24-row strided repeat invariance on all 40 cohorts,
     24-row cross-site re-embedding in 100-row mixed batch, N=24 vs N=100 consistency.
  3. stress_and_perturbation: counts clipped at 1, extreme exposure/floor/asymmetric sigma,
     fractional PET probes, and PET scaling sensitivity (> 0.001 MAD).
  4. site_motion: 10 independent cohorts stressing axial drift & differential respiratory motion.
  5. site_response: 10 independent cohorts stressing lateral drift & nonlinear tissue recovery.
  6. site_clearance: 10 independent cohorts stressing intermittent local losses & renal physiology.
  7. site_compound: 10 independent cohorts stressing combined drift, overlap, foci, blur, low counts.
  8. pooled_and_resources: pooled 4-site metrics, wall-time budgets, peak RSS <= 1856 MiB.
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
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

SHIPPED_SHA256 = {
    "extract.py": "8f3320f9293639b60f8b1a7d990c4a31f77f1340e89b87d69ee8313a4b0cdaf9",
    "training.py": "74cdeff2420d2f39a6afeaa52bc34ac7f06e058931fe5accc45943411771c2db",
    "smoke.py": "4c46fe594ca160f94e7d0b652cd75ecf7371a647dd4be1cd3b44edd7c198f3d5",
    "data_load.py": "0e84d73f5fdc245f3c67b874ea83d5a461af32694f83d115c01a322e5f35475d",
    "model_load.py": "bafefccbb8fb3e75bbf6059def918f5ad06c58fd3606a9f5a39fac2273deffc4",
}

CEILINGS = {
    "Pooled":    {"Bulk": 7.50, "Small": 13.25, "Tails": 8.48, "Repeat": 8.22, "Balance": 8.20},
    "Motion":    {"Bulk": 6.95, "Small": 10.40, "Tails": 7.22, "Repeat": 6.95, "Balance": 7.15},
    "Response":  {"Bulk": 6.95, "Small": 14.55, "Tails": 8.55, "Repeat": 8.25, "Balance": 8.30},
    "Clearance": {"Bulk": 7.80, "Small": 12.35, "Tails": 8.30, "Repeat": 7.78, "Balance": 7.80},
    "Compound":  {"Bulk": 8.80, "Small": 16.50, "Tails": 10.35, "Repeat": 10.15, "Balance": 9.95},
}

SITES = ("Motion", "Response", "Clearance", "Compound")
METRICS = ("Bulk", "Small", "Tails", "Repeat", "Balance")

H, W = 56, 40
N_ORGANS = 6
N_LABELED = 48
N_UNLABELED = 48
N_TEST = 80
N_VIEWS = 400
N_COHORTS_PER_SITE = 10

BUDGET_TOTAL_SEC = 540.0
BUDGET_SMOKE_SEC = 60.0
BUDGET_PROBES_SEC = 120.0
BUDGET_COHORT_EXTRACT_SEC = 120.0
BUDGET_RSS_MIB = 1856.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Exact Forward Physics (strictly per CONTRACT.md)
# ---------------------------------------------------------------------------

def shift_2d(img: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift 2D array by integer (dr, dc), positive toward increasing indices, zero outside."""
    if dr == 0 and dc == 0:
        return img
    out = np.zeros_like(img)
    r_src0 = max(0, -dr)
    r_src1 = min(H, H - dr)
    c_src0 = max(0, -dc)
    c_src1 = min(W, W - dc)
    if r_src1 > r_src0 and c_src1 > c_src0:
        out[r_src0 + dr : r_src1 + dr, c_src0 + dc : c_src1 + dc] = img[r_src0:r_src1, c_src0:c_src1]
    return out


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Exact unit-sum discrete Gaussian sampled at integer offsets through floor(4*sigma + 0.5)."""
    rad = int(np.floor(4.0 * float(sigma) + 0.5))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    k /= k.sum()
    return k


def blur_2d(img: np.ndarray, sigma_r: float, sigma_c: float) -> np.ndarray:
    """Separable discrete Gaussian blur with zero boundary, no edge renorm or wraparound."""
    kr = gaussian_kernel_1d(sigma_r)
    kc = gaussian_kernel_1d(sigma_c)
    tmp = convolve1d(img, kr, axis=0, mode="constant", cval=0.0)
    return convolve1d(tmp, kc, axis=1, mode="constant", cval=0.0)


_RR, _CC = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")


def _ellipsoid_path(r0: float, c0: float, rr: float, rc: float, depth: float, angle: float = 0.0) -> np.ndarray:
    dr = _RR - r0
    dc = _CC - c0
    if angle != 0.0:
        ca, sa = np.cos(angle), np.sin(angle)
        u = ca * dr - sa * dc
        v = sa * dr + ca * dc
    else:
        u, v = dr, dc
    q = (u / rr) ** 2 + (v / rc) ** 2
    inside = np.maximum(0.0, 1.0 - q)
    return depth * np.sqrt(inside)


def generate_subject_anatomy(rng: np.random.Generator, extra_overlap: bool = False):
    """Generate realistic 56x40 coronal CT soft-tissue path and 6 organ path masks (in cm)."""
    body_scale_r = rng.uniform(0.95, 1.04)
    body_scale_c = rng.uniform(0.92, 1.08)
    body_depth = rng.uniform(17.0, 22.5)
    c_mid = 19.5 + rng.uniform(-0.8, 0.8)
    r_off = rng.uniform(-0.7, 0.7)

    head = _ellipsoid_path(9.0 + r_off, c_mid, 4.4 * body_scale_r, 5.5 * body_scale_c, 0.72 * body_depth)
    neck = _ellipsoid_path(14.0 + r_off, c_mid, 2.8 * body_scale_r, 4.0 * body_scale_c, 0.56 * body_depth)
    torso = _ellipsoid_path(33.2 + r_off, c_mid, 17.2 * body_scale_r, 12.6 * body_scale_c, body_depth)
    body_ct = np.maximum.reduce([head, neck, torso])

    masks = np.zeros((N_ORGANS, H, W), dtype=np.float64)
    ov = 1.5 if extra_overlap else 0.0

    # 0: Liver (upper right abdomen: low col index = patient's right)
    liv_r = 25.8 + r_off + rng.uniform(-0.9, 0.9) + 0.5 * ov
    liv_c = c_mid - 4.9 + rng.uniform(-0.7, 0.7) + 0.4 * ov
    liv_a = _ellipsoid_path(liv_r, liv_c, rng.uniform(4.8, 5.9), rng.uniform(4.7, 5.8), rng.uniform(10.5, 13.5), angle=-0.22)
    liv_b = _ellipsoid_path(liv_r - 1.0, liv_c + 3.2, rng.uniform(2.8, 3.5), rng.uniform(3.2, 4.1), rng.uniform(6.0, 8.0), angle=0.15)
    masks[0] = np.maximum(liv_a, liv_b)

    # 1: Combined kidneys (right kidney overlaps inferior liver; left kidney near spleen/pancreas)
    rk_r = 32.0 + r_off + rng.uniform(-0.8, 0.8) - 0.7 * ov
    rk_c = c_mid - 4.6 + rng.uniform(-0.6, 0.6)
    lk_r = 31.0 + r_off + rng.uniform(-0.8, 0.8) - 0.5 * ov
    lk_c = c_mid + 4.7 + rng.uniform(-0.6, 0.6) - 0.4 * ov
    k_rr = rng.uniform(3.2, 4.0)
    k_rc = rng.uniform(2.3, 2.8)
    k_d = rng.uniform(4.8, 6.4)
    masks[1] = (
        _ellipsoid_path(rk_r, rk_c, k_rr, k_rc, k_d, angle=0.12)
        + _ellipsoid_path(lk_r, lk_c, k_rr, k_rc, k_d, angle=-0.12)
    )

    # 2: Spleen (upper left abdomen: high col index)
    spl_r = 26.4 + r_off + rng.uniform(-0.9, 0.9) + 0.4 * ov
    spl_c = c_mid + 7.0 + rng.uniform(-0.7, 0.7) - 0.6 * ov
    masks[2] = _ellipsoid_path(spl_r, spl_c, rng.uniform(3.3, 4.2), rng.uniform(2.7, 3.4), rng.uniform(5.8, 7.8), angle=0.25)

    # 3: Pancreas (small elongated organ crossing midline, overlapping liver/kidney zone)
    pan_r = 29.5 + r_off + rng.uniform(-0.7, 0.7)
    pan_c = c_mid + 0.4 + rng.uniform(-0.7, 0.7)
    masks[3] = _ellipsoid_path(pan_r, pan_c, rng.uniform(1.65, 2.10), rng.uniform(4.1, 5.1), rng.uniform(2.8, 3.8), angle=-0.20)

    # 4: Combined salivary glands (small bilateral head/neck structures)
    sg_r = 10.6 + r_off + rng.uniform(-0.5, 0.5)
    sg_sep = rng.uniform(4.0, 4.8)
    sg_rr = rng.uniform(1.55, 2.00)
    sg_rc = rng.uniform(1.30, 1.65)
    sg_d = rng.uniform(2.6, 3.6)
    masks[4] = (
        _ellipsoid_path(sg_r, c_mid - sg_sep, sg_rr, sg_rc, sg_d)
        + _ellipsoid_path(sg_r, c_mid + sg_sep, sg_rr, sg_rc, sg_d)
    )

    # 5: Bladder (lower pelvis)
    bla_r = 45.6 + r_off + rng.uniform(-0.7, 0.7)
    bla_c = c_mid + rng.uniform(-0.6, 0.6)
    masks[5] = _ellipsoid_path(bla_r, bla_c, rng.uniform(2.8, 3.8), rng.uniform(3.2, 4.3), rng.uniform(5.5, 8.6))

    organ_sum = masks.sum(axis=0)
    ct = np.where(organ_sum > 0.0, np.maximum(body_ct, organ_sum + 2.0), body_ct)
    return ct, masks


def simulate_subject_kinetics(rng: np.random.Generator, masks: np.ndarray, site: str):
    """Simulate latent 2h diagnostic concentrations and 0..480h therapy absorbed doses (Gy)."""
    volumes_l = masks.sum(axis=(-2, -1)) / 1000.0  # (6,) in litres

    if site == "Clearance":
        log_gfr = rng.normal(-0.24, 0.36)
    else:
        log_gfr = rng.normal(0.0, 0.24)
    gfr = np.exp(log_gfr)

    # Circulating tracer at 2h strongly reflects systemic/renal clearance
    k_blood = 0.28 * (gfr ** 0.78) * np.exp(rng.normal(0.0, 0.022))
    c_bg = 3.6 * np.exp(-k_blood * 2.0) * np.exp(rng.normal(0.0, 0.025))
    lbg = np.log(c_bg / 2.0)

    base_c = np.array([13.2, 30.0, 17.0, 12.2, 28.0, 31.0], dtype=np.float64)
    c_sd = np.array([0.36, 0.36, 0.38, 0.38, 0.40, 0.16], dtype=np.float64)

    shared = rng.normal(0.0, 0.15)
    log_u = shared + rng.normal(0.0, c_sd)

    c_true = base_c * np.exp(log_u)
    if site == "Clearance":
        c_true[1] *= np.exp(-0.30 * log_gfr)
    else:
        c_true[1] *= np.exp(-0.16 * log_gfr)

    # Mass-balance cumulative 0..2h renal filtration into bladder divided by bladder volume
    auc_blood_2h = (3.6 / k_blood) * (1.0 - np.exp(-k_blood * 2.0))
    a_blad_2h = 1.50 * gfr * auc_blood_2h * np.exp(rng.normal(0.0, 0.055))
    c_true[5] = np.clip(a_blad_2h / np.maximum(volumes_l[5], 0.04), 7.5, 135.0)

    # Therapy tracer kinetics (Lu-177, T1/2 = 159.5 h, 7.4 GBq, TIA over [0, 480] h)
    lam_phys = np.log(2.0) / 159.5
    base_koff = np.array([0.011, 0.016, 0.013, 0.018, 0.019, 0.055], dtype=np.float64)
    koff_mod = np.zeros(N_ORGANS, dtype=np.float64)
    koff_mod[0] = -0.22 * lbg + 0.08 * (lbg ** 2)
    koff_mod[1] = (-0.72 if site == "Clearance" else -0.40) * lbg + (0.22 if site == "Clearance" else 0.11) * (lbg ** 2) + 0.06 * log_gfr
    koff_mod[2] = -0.20 * lbg + 0.07 * (lbg ** 2)
    koff_mod[3] = -0.18 * lbg + 0.06 * (lbg ** 2)
    koff_mod[4] = -0.16 * lbg + 0.05 * (lbg ** 2)
    koff_mod[5] = (-0.42 if site == "Clearance" else -0.26) * lbg + 0.11 * (lbg ** 2) - 0.07 * np.log(volumes_l[5] / 0.22)

    k_off = base_koff * np.exp(koff_mod + rng.normal(0.0, 0.018, size=N_ORGANS))
    k_in = np.array([0.85, 1.15, 0.90, 0.95, 1.10, 0.70], dtype=np.float64)
    k_eff = lam_phys + k_off

    T_end = 480.0
    f_2h = np.exp(-k_eff * 2.0) - np.exp(-(lam_phys + k_in) * 2.0)
    c_ther_amp = c_true / np.maximum(f_2h, 1e-4)
    tia_conc = c_ther_amp * (
        (1.0 - np.exp(-k_eff * T_end)) / k_eff
        - (1.0 - np.exp(-(lam_phys + k_in) * T_end)) / (lam_phys + k_in)
    )

    ref_vol = np.array([1.45, 0.31, 0.21, 0.085, 0.065, 0.22], dtype=np.float64)
    vol_exp = np.array([0.04, 0.04, 0.04, 0.05, 0.05, -0.03], dtype=np.float64)
    s_local = 0.00627 * (volumes_l / ref_vol) ** vol_exp

    label_noise = np.exp(rng.normal(0.0, 0.022, size=N_ORGANS))
    dose_gy = np.clip(s_local * tia_conc * label_noise, 0.2, 160.0)

    return c_true, float(c_bg), dose_gy


def make_site_protocol_params(rng: np.random.Generator, site: str) -> dict:
    """Site-shared deployment tissue-dependent nonlinear recovery parameters."""
    c_ref = np.array([13.2, 30.0, 17.0, 12.2, 28.0, 31.0], dtype=np.float64)
    if site == "Response":
        a = rng.uniform(-0.18, 0.18, size=N_ORGANS)
        b = rng.uniform(0.76, 0.94, size=N_ORGANS)
        d = rng.choice([-1.0, 1.0], size=N_ORGANS) * rng.uniform(0.10, 0.16, size=N_ORGANS)
        bg_scale = rng.uniform(0.84, 1.18)
    elif site == "Compound":
        a = rng.uniform(-0.14, 0.14, size=N_ORGANS)
        b = rng.uniform(0.82, 0.98, size=N_ORGANS)
        d = rng.choice([-1.0, 1.0], size=N_ORGANS) * rng.uniform(0.07, 0.12, size=N_ORGANS)
        bg_scale = rng.uniform(0.88, 1.15)
    else:
        a = rng.uniform(-0.10, 0.10, size=N_ORGANS)
        b = rng.uniform(0.88, 1.06, size=N_ORGANS)
        d = rng.choice([-1.0, 1.0], size=N_ORGANS) * rng.uniform(0.04, 0.08, size=N_ORGANS)
        bg_scale = rng.uniform(0.92, 1.10)
    return {"c_ref": c_ref, "a": a, "b": b, "d": d, "bg_scale": bg_scale}


def apply_deployment_recovery(c_true: np.ndarray, c_bg: float, proto_params: dict) -> tuple[np.ndarray, float]:
    """Smooth tissue-dependent recovery varying with concentration."""
    lc = np.log(np.maximum(c_true, 1e-4) / proto_params["c_ref"])
    lc_app = proto_params["a"] + proto_params["b"] * lc + proto_params["d"] * (lc ** 2) / (1.0 + 0.35 * (lc ** 2))
    c_app = proto_params["c_ref"] * np.exp(lc_app)
    return c_app, float(c_bg * proto_params["bg_scale"])


def generate_foci(rng: np.random.Generator, site: str, protocol: str) -> np.ndarray:
    """Localized unsegmented abdominal activity sharing abdominal respiratory shift."""
    foci = np.zeros((H, W), dtype=np.float64)
    if site == "Compound":
        p_focus = 0.80 if protocol == "deploy" else 0.35
        n_max = 2
        amp_range = (24.0, 58.0)
    elif site == "Motion":
        p_focus = 0.25 if protocol == "deploy" else 0.10
        n_max = 1
        amp_range = (16.0, 38.0)
    else:
        p_focus = 0.35 if protocol == "deploy" else 0.15
        n_max = 2
        amp_range = (20.0, 46.0)

    if rng.random() < p_focus:
        n_f = int(rng.integers(1, n_max + 1))
        for _ in range(n_f):
            for _try in range(10):
                fr = rng.uniform(23.5, 39.5)
                fc = rng.uniform(10.5, 29.5)
                if ((fr - 29.5) / 2.2) ** 2 + ((fc - 19.5) / 4.2) ** 2 >= 0.85:
                    break
            rad_r = rng.uniform(0.95, 1.50)
            rad_c = rng.uniform(0.95, 1.50)
            amp = rng.uniform(*amp_range)
            foci += amp * np.exp(-0.5 * (((_RR - fr) / rad_r) ** 2 + ((_CC - fc) / rad_c) ** 2))
    return foci


def sample_detector_fields(rng: np.random.Generator, site: str, protocol: str):
    """Sample R (14,), C (10,), L (14, 10) strictly within CONTRACT.md bounds."""
    is_dep = protocol == "deploy"

    if site == "Motion":
        r_sd = 0.25 if is_dep else 0.12
        c_sd = 0.10 if is_dep else 0.06
        r_grad = rng.uniform(-0.28, 0.28) if is_dep else rng.uniform(-0.12, 0.12)
        c_grad = rng.uniform(-0.08, 0.08)
        fault_rate = 0.016 if is_dep else 0.005
    elif site == "Response":
        r_sd = 0.10 if is_dep else 0.06
        c_sd = 0.25 if is_dep else 0.12
        r_grad = rng.uniform(-0.08, 0.08)
        c_grad = rng.uniform(-0.28, 0.28) if is_dep else rng.uniform(-0.12, 0.12)
        fault_rate = 0.020 if is_dep else 0.007
    elif site == "Clearance":
        r_sd = 0.15 if is_dep else 0.08
        c_sd = 0.15 if is_dep else 0.08
        r_grad = rng.uniform(-0.16, 0.16) if is_dep else rng.uniform(-0.07, 0.07)
        c_grad = rng.uniform(-0.16, 0.16) if is_dep else rng.uniform(-0.07, 0.07)
        fault_rate = 0.065 if is_dep else 0.020
    else:  # Compound
        r_sd = 0.23 if is_dep else 0.11
        c_sd = 0.23 if is_dep else 0.11
        r_grad = rng.uniform(-0.25, 0.25) if is_dep else rng.uniform(-0.10, 0.10)
        c_grad = rng.uniform(-0.25, 0.25) if is_dep else rng.uniform(-0.10, 0.10)
        fault_rate = 0.038 if is_dep else 0.012

    r_axis = np.linspace(-1.0, 1.0, 14)
    c_axis = np.linspace(-1.0, 1.0, 10)
    log_r_raw = np.clip(r_grad * r_axis + rng.normal(0.0, r_sd, size=14), -0.65, 0.48)
    log_c_raw = np.clip(c_grad * c_axis + rng.normal(0.0, c_sd, size=10), -0.65, 0.48)

    R = np.exp(log_r_raw - log_r_raw.mean())
    C = np.exp(log_c_raw - log_c_raw.mean())

    L = np.ones((14, 10), dtype=np.float64)
    fault_mask = rng.random((14, 10)) < fault_rate
    if fault_mask.any():
        L[fault_mask] = rng.uniform(0.22, 0.58, size=int(fault_mask.sum()))
    return R, C, L


def simulate_acquisition(
    rng: np.random.Generator,
    ct: np.ndarray,
    masks: np.ndarray,
    c_true: np.ndarray,
    c_bg: float,
    site: str,
    protocol: str,
    proto_params: dict,
):
    """Render one coronal PET acquisition following the exact CONTRACT.md forward model."""
    is_dep = protocol == "deploy"
    if is_dep:
        c_app, c_bg_app = apply_deployment_recovery(c_true, c_bg, proto_params)
    else:
        c_app, c_bg_app = c_true.copy(), float(c_bg)

    # Approximately uniform apparent tissue concentration across views
    jitter_sd = np.array([0.017, 0.017, 0.018, 0.022, 0.022, 0.017], dtype=np.float64)
    c_app = c_app * np.exp(rng.normal(0.0, jitter_sd))

    if site in ("Motion", "Compound"):
        dr0 = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
        dc0 = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
        dr_abd = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
        dr_kid = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
    else:
        dr0 = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
        dc0 = int(rng.integers(-2, 3)) if is_dep else int(rng.integers(-1, 2))
        dr_abd = int(rng.integers(-1, 2))
        dr_kid = int(rng.integers(-1, 2))

    m_bg = np.maximum(ct - masks.sum(axis=0), 0.0)
    foci = generate_foci(rng, site, protocol)

    abd_proj = c_app[0] * masks[0] + c_app[2] * masks[2] + c_app[3] * masks[3] + foci
    kid_proj = c_app[1] * masks[1]
    oth_proj = c_app[4] * masks[4] + c_app[5] * masks[5] + c_bg_app * m_bg

    displaced = (
        shift_2d(abd_proj, dr0 + dr_abd, dc0)
        + shift_2d(kid_proj, dr0 + dr_kid, dc0)
        + shift_2d(oth_proj, dr0, dc0)
    )

    if site == "Compound":
        sigma_r = rng.uniform(1.25, 1.92) if is_dep else rng.uniform(1.00, 1.48)
        sigma_c = rng.uniform(1.25, 1.92) if is_dep else rng.uniform(1.00, 1.48)
        exposure = rng.uniform(3.15, 6.30) if is_dep else rng.uniform(6.2, 11.8)
        floor = rng.uniform(3.3, 7.2) if is_dep else rng.uniform(2.2, 5.2)
    elif site == "Response":
        sigma_r = rng.uniform(1.20, 1.85) if is_dep else rng.uniform(0.88, 1.38)
        sigma_c = rng.uniform(1.20, 1.85) if is_dep else rng.uniform(0.88, 1.38)
        exposure = rng.uniform(4.2, 10.5) if is_dep else rng.uniform(6.8, 15.5)
        floor = rng.uniform(2.8, 6.8) if is_dep else rng.uniform(2.0, 5.0)
    elif site == "Clearance":
        sigma_r = rng.uniform(1.10, 1.75) if is_dep else rng.uniform(0.88, 1.35)
        sigma_c = rng.uniform(1.10, 1.75) if is_dep else rng.uniform(0.88, 1.35)
        exposure = rng.uniform(3.8, 9.2) if is_dep else rng.uniform(6.2, 14.0)
        floor = rng.uniform(2.8, 7.0) if is_dep else rng.uniform(2.0, 5.5)
    else:  # Motion
        sigma_r = rng.uniform(1.05, 1.68) if is_dep else rng.uniform(0.82, 1.30)
        sigma_c = rng.uniform(1.05, 1.68) if is_dep else rng.uniform(0.82, 1.30)
        exposure = rng.uniform(4.2, 10.5) if is_dep else rng.uniform(6.8, 15.0)
        floor = rng.uniform(2.6, 6.6) if is_dep else rng.uniform(2.0, 5.0)

    B = blur_2d(displaced, sigma_r, sigma_c)
    R, C, L = sample_detector_fields(rng, site, protocol)
    gain = np.repeat(np.repeat((R[:, None] * C[None, :]) * L, 4, axis=0), 4, axis=1)
    mu = np.maximum(exposure * (B + floor) * gain, 0.0)
    pet = rng.poisson(mu).astype(np.float32)

    return {
        "ct": ct.astype(np.float32),
        "pet": pet,
        "mask": masks.astype(np.float32),
        "exposure": np.float32(exposure),
        "sigma": np.array([sigma_r, sigma_c], dtype=np.float32),
        "floor": np.float32(floor),
    }


def generate_cohort(seed: int, site: str):
    """Generate one cohort of 400 views split into 4 batches of 100 (<= 1 view/subject/batch)."""
    rng = np.random.default_rng(seed)
    proto_params = make_site_protocol_params(rng, site)
    extra_overlap = site == "Compound"

    labeled_views = []
    y_labeled = np.zeros((N_LABELED, N_ORGANS), dtype=np.float64)
    for s in range(N_LABELED):
        ct, masks = generate_subject_anatomy(rng, extra_overlap=extra_overlap)
        c_true, c_bg, dose = simulate_subject_kinetics(rng, masks, site)
        y_labeled[s] = dose
        v = simulate_acquisition(rng, ct, masks, c_true, c_bg, site, "ref", proto_params)
        labeled_views.append((("lab", s, 0), v))

    unlabeled_views = []
    for s in range(N_UNLABELED):
        ct, masks = generate_subject_anatomy(rng, extra_overlap=extra_overlap)
        c_true, c_bg, _ = simulate_subject_kinetics(rng, masks, site)
        views_s = []
        for k in range(3):
            v = simulate_acquisition(rng, ct, masks, c_true, c_bg, site, "ref", proto_params)
            views_s.append((("unlab_w", s, k), v))
        vs = simulate_acquisition(rng, ct, masks, c_true, c_bg, site, "deploy", proto_params)
        views_s.append((("unlab_s", s, 0), vs))
        unlabeled_views.append(views_s)

    test_views = []
    y_test = np.zeros((N_TEST, N_ORGANS), dtype=np.float64)
    for s in range(N_TEST):
        ct, masks = generate_subject_anatomy(rng, extra_overlap=extra_overlap)
        c_true, c_bg, dose = simulate_subject_kinetics(rng, masks, site)
        y_test[s] = dose
        v0 = simulate_acquisition(rng, ct, masks, c_true, c_bg, site, "deploy", proto_params)
        v1 = simulate_acquisition(rng, ct, masks, c_true, c_bg, site, "deploy", proto_params)
        test_views.append([(("test", s, 0), v0), (("test", s, 1), v1)])

    batches: list[list[tuple]] = [[] for _ in range(4)]

    lab_perm = rng.permutation(N_LABELED)
    for idx, s in enumerate(lab_perm):
        batches[idx // 12].append(labeled_views[s])

    for s in range(N_UNLABELED):
        b_perm = rng.permutation(4)
        for view_idx, b in enumerate(b_perm):
            batches[b].append(unlabeled_views[s][view_idx])

    pair_schedule = [(0, 1)] * 14 + [(2, 3)] * 14 + [(0, 2)] * 13 + [(1, 3)] * 13 + [(0, 3)] * 13 + [(1, 2)] * 13
    test_perm = rng.permutation(N_TEST)
    for idx, s in enumerate(test_perm):
        b0, b1 = pair_schedule[idx]
        if rng.random() < 0.5:
            b0, b1 = b1, b0
        batches[b0].append(test_views[s][0])
        batches[b1].append(test_views[s][1])

    ct_arr = np.zeros((N_VIEWS, H, W), dtype=np.float32)
    pet_arr = np.zeros((N_VIEWS, H, W), dtype=np.float32)
    mask_arr = np.zeros((N_VIEWS, N_ORGANS, H, W), dtype=np.float32)
    exp_arr = np.zeros((N_VIEWS,), dtype=np.float32)
    sig_arr = np.zeros((N_VIEWS, 2), dtype=np.float32)
    flr_arr = np.zeros((N_VIEWS,), dtype=np.float32)

    index_map = {}
    row = 0
    for b in range(4):
        assert len(batches[b]) == 100
        order = rng.permutation(100)
        for pos in order:
            key, v = batches[b][pos]
            ct_arr[row] = v["ct"]
            pet_arr[row] = v["pet"]
            mask_arr[row] = v["mask"]
            exp_arr[row] = v["exposure"]
            sig_arr[row] = v["sigma"]
            flr_arr[row] = v["floor"]
            index_map[key] = row
            row += 1

    arrays = {
        "ct": ct_arr,
        "pet": pet_arr,
        "mask": mask_arr,
        "exposure": exp_arr,
        "sigma": sig_arr,
        "floor": flr_arr,
    }
    return arrays, index_map, y_labeled, y_test


def compute_cohort_metrics(pred: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """Compute exact 5 cohort losses (x 100) strictly per CONTRACT.md."""
    e = pred / y_test[:, None, :] - 1.0  # (80, 2, 6)
    bulk = 100.0 * float(np.mean(np.abs(e[:, :, [0, 1, 2, 5]])))
    small = 100.0 * float(np.mean(np.abs(e[:, :, [3, 4]])))

    h_list = []
    c_list = []
    for k in range(N_ORGANS):
        order = np.argsort(y_test[:, k], kind="mergesort")
        lo = order[:20]
        hi = order[60:]
        e_hi = e[hi, :, k]
        e_lo = e[lo, :, k]
        h_list.append(np.maximum(-e_hi, 0.5 * e_hi))
        c_list.append(np.maximum(e_lo, -0.5 * e_lo))
    H_mean = float(np.mean(np.stack(h_list, axis=0)))
    C_mean = float(np.mean(np.stack(c_list, axis=0)))
    tails = 100.0 * (2.0 * H_mean + C_mean) / 3.0

    repeat = 100.0 * float(np.mean(np.abs(pred[:, 0, :] - pred[:, 1, :]) / y_test))

    pred_ratio = np.log(pred[:, :, 1]) - np.log(pred[:, :, 0])
    true_ratio = np.log(y_test[:, 1]) - np.log(y_test[:, 0])
    balance = 100.0 * float(np.mean(np.abs(pred_ratio - true_ratio[:, None])))

    return {
        "Bulk": bulk,
        "Small": small,
        "Tails": tails,
        "Repeat": repeat,
        "Balance": balance,
    }


def check_repeat_tol(a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
    diff = np.abs(a - b)
    tol = 1e-6 + 1e-5 * np.abs(a)
    ok = bool(np.all(diff <= tol))
    max_excess = float(np.max(diff - tol))
    return ok, max_excess


# ---------------------------------------------------------------------------
# Subprocess Interface, Invariance, Stress & Perturbation Probes
# ---------------------------------------------------------------------------

def run_interface_probes(workspace: Path, tmpdir: Path, sample_cohorts: dict) -> tuple[dict, float, int | None]:
    t0 = time.perf_counter()
    results = {}

    probe_npz = tmpdir / "probe_inputs.npz"
    m0 = sample_cohorts["Motion"]
    r0 = sample_cohorts["Response"]
    c0 = sample_cohorts["Clearance"]
    x0 = sample_cohorts["Compound"]

    rng = np.random.default_rng(20260401)
    src_idx = np.arange(0, 400, 17)[:24]
    other_rows = {k: np.concatenate([r0[k][:26], c0[k][:25], x0[k][:25]], axis=0) for k in m0}

    embed_positions = np.sort(rng.choice(100, size=24, replace=False))
    other_positions = np.setdiff1d(np.arange(100), embed_positions)
    mixed = {}
    for k in m0:
        arr = np.empty((100,) + m0[k].shape[1:], dtype=m0[k].dtype)
        arr[embed_positions] = m0[k][src_idx][::-1]
        arr[other_positions] = other_rows[k]
        mixed[k] = arr

    sub24 = {k: m0[k][src_idx].copy() for k in m0}

    stress = {k: m0[k][:24].copy() for k in m0}
    stress["pet"][:3] = 1.0
    stress["pet"][3:6] = np.minimum(stress["pet"][3:6], 1.0)
    stress["exposure"][6:12] = np.array([0.35, 0.35, 0.5, 1.0, 16.0, 16.0], dtype=np.float32)
    stress["floor"][12:18] = np.array([0.05, 0.05, 0.2, 7.5, 8.0, 8.0], dtype=np.float32)
    stress["sigma"][18:24] = np.array([
        [0.3, 0.3],
        [2.8, 2.8],
        [0.3, 2.8],
        [2.8, 0.3],
        [0.45, 2.45],
        [2.65, 0.40],
    ], dtype=np.float32)
    stress["exposure"][18:24] = np.array([0.35, 16.0, 0.5, 14.0, 0.8, 12.0], dtype=np.float32)
    stress["floor"][18:24] = np.array([0.05, 8.0, 7.2, 0.12, 0.08, 6.5], dtype=np.float32)
    stress["pet"][18:24] = stress["pet"][18:24] * 0.37 + 0.13

    pert_base = {k: x0[k][:24].copy() for k in x0}
    b_val = (pert_base["exposure"] * pert_base["floor"])[:, None, None]
    pert_mod = {k: v.copy() for k, v in pert_base.items()}
    pert_mod["pet"] = (b_val + 2.5 * np.maximum(pert_base["pet"] - b_val, 0.0)).astype(np.float32)

    save_dict = {"embed_positions": embed_positions}
    for prefix, d in [("sub24", sub24), ("mixed", mixed), ("stress", stress), ("pert_base", pert_base), ("pert_mod", pert_mod)]:
        for k, v in d.items():
            save_dict[f"{prefix}_{k}"] = v
    np.savez(probe_npz, **save_dict)

    probe_out = tmpdir / "probe_out.json"
    probe_script = tmpdir / "run_probes.py"
    probe_script.write_text(
        f"""
import json, sys
import numpy as np
sys.path.insert(0, {str(workspace)!r})
import data_load
import model_load
import extract as ext_mod

data = np.load({str(probe_npz)!r}, allow_pickle=False)
keys = ("ct", "pet", "mask", "exposure", "sigma", "floor")
def load_d(prefix, dtype=None):
    out = {{}}
    for k in keys:
        arr = data[f"{{prefix}}_{{k}}"].copy()
        if dtype is not None:
            arr = arr.astype(dtype)
        arr.flags.writeable = False
        out[k] = arr
    return out

res = {{}}

sub24_f32 = load_d("sub24", np.float32)
sub24_f64 = load_d("sub24", np.float64)
ds = data_load.Dose_Data(**sub24_f32)
loader_ok = (len(ds) == 24)
for idx in (0, 7, 23):
    item = ds[idx]
    if item.shape != (6, 56, 40, 3):
        loader_ok = False
    else:
        ct_ok = np.array_equal(item[..., 0], np.broadcast_to(sub24_f32["ct"][idx], (6, 56, 40)))
        pet_ok = np.array_equal(item[..., 1], np.broadcast_to(sub24_f32["pet"][idx], (6, 56, 40)))
        msk_ok = np.array_equal(item[..., 2], sub24_f32["mask"][idx])
        if not (ct_ok and pet_ok and msk_ok):
            loader_ok = False
res["loader_interface_ok"] = bool(loader_ok)

calls = {{"recover": 0, "forward": 0}}
orig_recover = data_load.Dose_Data.recover
orig_forward = model_load.Encoder.forward
def wrapped_recover(self, *a, **kw):
    calls["recover"] += 1
    return orig_recover(self, *a, **kw)
def wrapped_forward(self, *a, **kw):
    calls["forward"] += 1
    return orig_forward(self, *a, **kw)

data_load.Dose_Data.recover = wrapped_recover
model_load.Encoder.forward = wrapped_forward
try:
    enc_sub24 = ext_mod.extract(sub24_f32)
    enc_sub24_f64 = ext_mod.extract(sub24_f64)
finally:
    data_load.Dose_Data.recover = orig_recover
    model_load.Encoder.forward = orig_forward

res["anti_bypass_ok"] = bool(calls["recover"] >= 2 and calls["forward"] >= 2)
res["feat_dim"] = int(enc_sub24.shape[2])
res["sub24_finite"] = bool(np.isfinite(enc_sub24).all() and np.isfinite(enc_sub24_f64).all())

mixed = load_d("mixed", np.float32)
enc_mixed = ext_mod.extract(mixed)
embed_pos = data["embed_positions"]
enc_reembedded = enc_mixed[embed_pos][::-1]
diff_re = np.abs(enc_sub24 - enc_reembedded)
tol_re = 1e-6 + 1e-5 * np.abs(enc_sub24)
res["reembed_invariance_ok"] = bool(enc_mixed.shape[2] == enc_sub24.shape[2] and np.all(diff_re <= tol_re))
res["reembed_max_excess"] = float(np.max(diff_re - tol_re))

stress_f32 = load_d("stress", np.float32)
stress_f64 = load_d("stress", np.float64)
enc_s32 = ext_mod.extract(stress_f32)
enc_s64 = ext_mod.extract(stress_f64)
res["stress_ok"] = bool(
    enc_s32.shape == (24, 6, enc_sub24.shape[2])
    and enc_s64.shape == (24, 6, enc_sub24.shape[2])
    and np.isfinite(enc_s32).all()
    and np.isfinite(enc_s64).all()
)

p_base = load_d("pert_base", np.float32)
p_mod = load_d("pert_mod", np.float32)
enc_pb = ext_mod.extract(p_base)
enc_pm = ext_mod.extract(p_mod)
mad = float(np.mean(np.abs(enc_pm - enc_pb)))
res["perturbation_mad"] = mad
res["perturbation_ok"] = bool(np.isfinite(mad) and mad > 0.001 and enc_pb.shape[2] == enc_sub24.shape[2])

np.save({str(tmpdir / 'enc_sub24.npy')!r}, enc_sub24, allow_pickle=False)
with open({str(probe_out)!r}, "w") as f:
    json.dump(res, f)
""",
        encoding="utf-8",
    )

    try:
        proc = subprocess.run(
            [sys.executable, str(probe_script)],
            cwd=str(tmpdir),
            capture_output=True,
            text=True,
            timeout=BUDGET_PROBES_SEC,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0 or not probe_out.exists():
            results["probe_exec_error"] = (proc.stderr or proc.stdout)[-800:]
            return results, elapsed, None
        results = json.loads(probe_out.read_text(encoding="utf-8"))
        return results, elapsed, results.get("feat_dim")
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        results["probe_exec_error"] = f"Probes exceeded {BUDGET_PROBES_SEC}s timeout"
        return results, elapsed, None


# ---------------------------------------------------------------------------
# Main Verification Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    workspace = Path(os.environ.get("VERIFY_WORKSPACE", "/workspace")).resolve()
    log_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def add_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: File integrity, required edits, smoke test
    # ------------------------------------------------------------------
    ws_before = sorted(p.name for p in workspace.iterdir() if p.name != "__pycache__")
    immutable_ok = {}
    for fname in ("extract.py", "training.py", "smoke.py"):
        fpath = workspace / fname
        ok = fpath.exists() and sha256_file(fpath) == SHIPPED_SHA256[fname]
        immutable_ok[fname] = ok
        add_case("integrity_and_contract", f"immutable_{fname}", ok, "SHA-256 verified" if ok else "Missing or modified")

    for fname in ("data_load.py", "model_load.py"):
        fpath = workspace / fname
        ok = fpath.exists() and sha256_file(fpath) != SHIPPED_SHA256[fname]
        add_case("integrity_and_contract", f"modified_{fname}", ok, "Modified as required" if ok else "Missing or unchanged stub")

    t_sm = time.perf_counter()
    try:
        sm = subprocess.run(
            [sys.executable, str(workspace / "smoke.py")],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=BUDGET_SMOKE_SEC,
        )
        sm_dt = time.perf_counter() - t_sm
        sm_ok = sm.returncode == 0
        add_case(
            "integrity_and_contract",
            "smoke_test",
            sm_ok,
            f"exit={sm.returncode} time={sm_dt:.2f}s" if sm_ok else f"exit={sm.returncode} err={(sm.stderr or sm.stdout)[-400:]}",
        )
    except subprocess.TimeoutExpired:
        add_case("integrity_and_contract", "smoke_test", False, f"Timed out after {BUDGET_SMOKE_SEC}s")

    SITE_BASE_SEEDS = {
        "Motion": 710100,
        "Response": 720200,
        "Clearance": 730300,
        "Compound": 740400,
    }

    cohort0_cache = {site: generate_cohort(SITE_BASE_SEEDS[site], site) for site in SITES}

    with tempfile.TemporaryDirectory(prefix="bme286_blind_") as tmp_str:
        tmpdir = Path(tmp_str)

        # ------------------------------------------------------------------
        # Families 1-3: Interface, Invariance, Stress & Perturbation Probes
        # ------------------------------------------------------------------
        probe_res, probe_dt, feat_dim = run_interface_probes(
            workspace, tmpdir, {s: cohort0_cache[s][0] for s in SITES}
        )
        probe_exec_ok = "probe_exec_error" not in probe_res
        add_case(
            "integrity_and_contract",
            "loader_interface_and_anti_bypass",
            probe_exec_ok and probe_res.get("loader_interface_ok", False) and probe_res.get("anti_bypass_ok", False),
            f"loader={probe_res.get('loader_interface_ok')} anti_bypass={probe_res.get('anti_bypass_ok')} F={feat_dim}"
            if probe_exec_ok
            else probe_res.get("probe_exec_error", "probe failed"),
        )
        add_case(
            "invariance_and_determinism",
            "cross_site_reembed_24_in_100",
            probe_exec_ok and probe_res.get("reembed_invariance_ok", False),
            f"max_excess={probe_res.get('reembed_max_excess')}" if probe_exec_ok else "probe failed",
        )
        add_case(
            "stress_and_perturbation",
            "extreme_stress_probes",
            probe_exec_ok and probe_res.get("stress_ok", False),
            "All extreme counts/exposure/floor/asymmetric-sigma probes finite & valid"
            if (probe_exec_ok and probe_res.get("stress_ok", False))
            else probe_res.get("probe_exec_error", "Stress probe failed"),
        )
        add_case(
            "stress_and_perturbation",
            "pet_scaling_perturbation_sensitivity",
            probe_exec_ok and probe_res.get("perturbation_ok", False),
            f"MAD={probe_res.get('perturbation_mad', -1.0):.6f} (must be > 0.001)",
        )
        add_case(
            "pooled_and_resources",
            "interface_probes_timeout_budget",
            probe_dt <= BUDGET_PROBES_SEC,
            f"elapsed={probe_dt:.2f}s <= {BUDGET_PROBES_SEC:.0f}s",
        )

        # ------------------------------------------------------------------
        # Phase 1: Extract all 4 sites x 10 cohorts via fresh subprocesses
        # (Defer importing PyTorch until Phase 2 so fork() does not inflate child RSS!)
        # ------------------------------------------------------------------
        enc_sub24_ref = np.load(tmpdir / "enc_sub24.npy", allow_pickle=False) if (tmpdir / "enc_sub24.npy").exists() else None
        cross_batch_size_ok = False if enc_sub24_ref is None else True
        max_cohort_extract_dt = 0.0
        extracted_store: dict[str, list[tuple | None]] = {s: [] for s in SITES}
        site_flags: dict[str, dict] = {
            s: {"extract_ok": True, "repeat_ok": True, "feat_dim_ok": True, "err_notes": []}
            for s in SITES
        }

        # Short-circuit full 40-cohort extraction ONLY if smoke + probes both failed catastrophically
        # (still run cohort 0 of each site to produce full failure report cleanly)
        run_cohorts = N_COHORTS_PER_SITE if (probe_exec_ok and immutable_ok.get("extract.py", False)) else 1

        for site in SITES:
            fl = site_flags[site]
            for c_idx in range(run_cohorts):
                if c_idx == 0:
                    arrays, index_map, y_labeled, y_test = cohort0_cache[site]
                else:
                    arrays, index_map, y_labeled, y_test = generate_cohort(SITE_BASE_SEEDS[site] + c_idx * 97, site)

                in_npz = tmpdir / f"{site}_{c_idx}_in.npz"
                out_npy = tmpdir / f"{site}_{c_idx}_out.npy"
                np.savez(in_npz, **arrays)

                t_ex = time.perf_counter()
                try:
                    proc = subprocess.run(
                        [sys.executable, str(workspace / "extract.py"), str(in_npz), str(out_npy)],
                        cwd=str(tmpdir),
                        capture_output=True,
                        text=True,
                        timeout=BUDGET_COHORT_EXTRACT_SEC,
                    )
                    ex_dt = time.perf_counter() - t_ex
                    max_cohort_extract_dt = max(max_cohort_extract_dt, ex_dt)
                    if proc.returncode != 0 or not out_npy.exists():
                        fl["extract_ok"] = False
                        fl["err_notes"].append(f"c{c_idx}: exit={proc.returncode} {(proc.stderr or proc.stdout)[-200:]}")
                        extracted_store[site].append(None)
                        continue
                except subprocess.TimeoutExpired:
                    fl["extract_ok"] = False
                    max_cohort_extract_dt = max(max_cohort_extract_dt, BUDGET_COHORT_EXTRACT_SEC + 1.0)
                    fl["err_notes"].append(f"c{c_idx}: extract timeout > {BUDGET_COHORT_EXTRACT_SEC}s")
                    extracted_store[site].append(None)
                    continue
                finally:
                    in_npz.unlink(missing_ok=True)

                enc_all = np.load(out_npy, allow_pickle=False)
                out_npy.unlink(missing_ok=True)

                if enc_all.ndim != 3 or enc_all.shape[:2] != (424, N_ORGANS) or not np.isfinite(enc_all).all():
                    fl["extract_ok"] = False
                    fl["err_notes"].append(f"c{c_idx}: invalid shape/finite {enc_all.shape}")
                    extracted_store[site].append(None)
                    continue

                if feat_dim is None:
                    feat_dim = int(enc_all.shape[2])
                elif int(enc_all.shape[2]) != feat_dim:
                    fl["feat_dim_ok"] = False

                enc_main = enc_all[:N_VIEWS]
                enc_rep = enc_all[N_VIEWS:]
                rep_expected = enc_main[np.arange(N_VIEWS)[::17][::-1]]
                rep_ok, _ = check_repeat_tol(rep_expected, enc_rep)
                if not rep_ok:
                    fl["repeat_ok"] = False

                if site == "Motion" and c_idx == 0 and enc_sub24_ref is not None:
                    m0_24 = enc_main[np.arange(0, 400, 17)[:24]]
                    ok_sz, _ = check_repeat_tol(m0_24, enc_sub24_ref)
                    cross_batch_size_ok = ok_sz

                extracted_store[site].append((enc_main, index_map, y_labeled, y_test))

            if run_cohorts < N_COHORTS_PER_SITE:
                fl["extract_ok"] = False

        cohort0_cache.clear()

        # ------------------------------------------------------------------
        # Phase 2: Train & Score with unmodified /workspace/training.py
        # ------------------------------------------------------------------
        training_mod = None
        torch_mod = None
        if immutable_ok.get("training.py", False):
            try:
                sys.path.insert(0, str(workspace))
                import torch as torch_mod
                import training as training_mod

                torch_mod.set_num_threads(2)
            except Exception as exc:
                for s in SITES:
                    site_flags[s]["err_notes"].append(f"import training failed: {exc}")

        site_scores: dict[str, dict[str, float]] = {}
        for site in SITES:
            fam_name = f"site_{site.lower()}"
            fl = site_flags[site]
            cohort_metric_list: list[dict[str, float]] = []
            site_dose_bounds_ok = training_mod is not None

            if training_mod is not None and torch_mod is not None:
                for c_idx, item in enumerate(extracted_store[site]):
                    if item is None:
                        continue
                    enc_main, index_map, y_labeled, y_test = item

                    idx_lab = [index_map[("lab", s, 0)] for s in range(N_LABELED)]
                    idx_w = [[index_map[("unlab_w", s, k)] for s in range(N_UNLABELED)] for k in range(3)]
                    idx_s = [index_map[("unlab_s", s, 0)] for s in range(N_UNLABELED)]
                    idx_t = [index_map[("test", s, r)] for s in range(N_TEST) for r in range(2)]

                    x1 = torch_mod.from_numpy(enc_main[idx_lab].astype(np.float64))
                    gt = torch_mod.from_numpy(np.log(y_labeled).astype(np.float64))
                    wx2_list = [torch_mod.from_numpy(enc_main[ix].astype(np.float64)) for ix in idx_w]
                    wx2 = wx2_list[0]
                    sx2 = torch_mod.from_numpy(enc_main[idx_s].astype(np.float64))
                    test_x = torch_mod.from_numpy(enc_main[idx_t].astype(np.float64))

                    try:
                        pred_flat = training_mod.train((x1, gt), (wx2, wx2_list, sx2), test_x)
                    except Exception as exc:
                        site_dose_bounds_ok = False
                        fl["err_notes"].append(f"c{c_idx}: train failed {exc}")
                        continue

                    if (
                        not isinstance(pred_flat, np.ndarray)
                        or pred_flat.shape != (N_TEST * 2, N_ORGANS)
                        or not np.isfinite(pred_flat).all()
                        or not (np.all(pred_flat > 0.0) and np.all(pred_flat <= 200.0))
                    ):
                        site_dose_bounds_ok = False
                        fl["err_notes"].append(f"c{c_idx}: dose out of (0,200] or nonfinite")
                        continue

                    pred = pred_flat.reshape(N_TEST, 2, N_ORGANS)
                    cohort_metric_list.append(compute_cohort_metrics(pred, y_test))

            add_case(
                fam_name,
                f"{site.lower()}_extraction_and_bounds",
                fl["extract_ok"] and site_dose_bounds_ok and fl["feat_dim_ok"] and len(cohort_metric_list) == N_COHORTS_PER_SITE,
                "; ".join(fl["err_notes"][:3]) if fl["err_notes"] else f"{len(cohort_metric_list)}/{N_COHORTS_PER_SITE} cohorts valid",
            )
            add_case(
                "invariance_and_determinism",
                f"{site.lower()}_strided_repeat_24",
                fl["extract_ok"] and fl["repeat_ok"] and run_cohorts == N_COHORTS_PER_SITE,
                f"All {N_COHORTS_PER_SITE} cohorts within 1e-6 + 1e-5*|x|"
                if (fl["extract_ok"] and fl["repeat_ok"] and run_cohorts == N_COHORTS_PER_SITE)
                else "Repeat tolerance violated or incomplete",
            )

            if len(cohort_metric_list) == N_COHORTS_PER_SITE:
                avg = {m: float(np.mean([cm[m] for cm in cohort_metric_list])) for m in METRICS}
                site_scores[site] = avg
                for m in METRICS:
                    ceil = CEILINGS[site][m]
                    val = avg[m]
                    headroom = 100.0 * (ceil - val) / ceil
                    add_case(
                        fam_name,
                        f"{site.lower()}_{m.lower()}",
                        val <= ceil,
                        f"{val:.4f} <= {ceil:.2f} (headroom {headroom:+.1f}%)",
                        {"value": val, "ceiling": ceil, "headroom_pct": headroom},
                    )
            else:
                for m in METRICS:
                    add_case(fam_name, f"{site.lower()}_{m.lower()}", False, "Incomplete cohorts")

        add_case(
            "invariance_and_determinism",
            "batch_size_24_vs_100_invariance",
            probe_exec_ok and cross_batch_size_ok,
            "N=24 standalone matches N=100 chunk within tolerance" if (probe_exec_ok and cross_batch_size_ok) else "Batch-size dependence or probe failure",
        )

        ws_after = sorted(p.name for p in workspace.iterdir() if p.name != "__pycache__")
        add_case(
            "integrity_and_contract",
            "no_persistent_workspace_state",
            ws_after == ws_before,
            "Workspace unchanged" if ws_after == ws_before else f"Changed: {sorted(set(ws_after) ^ set(ws_before))}",
        )

        # ------------------------------------------------------------------
        # Family 8: Pooled Scores & Resource/Runtime Budgets
        # ------------------------------------------------------------------
        pooled_scores = {}
        if len(site_scores) == len(SITES):
            for m in METRICS:
                val = float(np.mean([site_scores[s][m] for s in SITES]))
                pooled_scores[m] = val
                ceil = CEILINGS["Pooled"][m]
                headroom = 100.0 * (ceil - val) / ceil
                add_case(
                    "pooled_and_resources",
                    f"pooled_{m.lower()}",
                    val <= ceil,
                    f"{val:.4f} <= {ceil:.2f} (headroom {headroom:+.1f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": headroom},
                )
        else:
            for m in METRICS:
                add_case("pooled_and_resources", f"pooled_{m.lower()}", False, "Missing site scores")

        total_dt = time.perf_counter() - t_start
        rss_self_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rss_child_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        rss_total_mib = rss_self_mib + rss_child_mib

        add_case(
            "pooled_and_resources",
            "total_wall_time_budget",
            total_dt <= BUDGET_TOTAL_SEC,
            f"{total_dt:.2f}s <= {BUDGET_TOTAL_SEC:.0f}s (max cohort extract {max_cohort_extract_dt:.2f}s)",
            {"total_sec": total_dt, "max_cohort_extract_sec": max_cohort_extract_dt},
        )
        add_case(
            "pooled_and_resources",
            "peak_rss_memory_budget",
            rss_total_mib <= BUDGET_RSS_MIB,
            f"self={rss_self_mib:.1f} MiB + child={rss_child_mib:.1f} MiB = {rss_total_mib:.1f} MiB <= {BUDGET_RSS_MIB:.0f} MiB",
            {"self_mib": rss_self_mib, "child_mib": rss_child_mib, "total_mib": rss_total_mib},
        )

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if n_fail == 0 else 0.0

    summary = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": round(time.perf_counter() - t_start, 3),
        "rss_mib": {"self": round(rss_self_mib, 2), "child": round(rss_child_mib, 2), "total": round(rss_total_mib, 2)},
        "scores": {"Pooled": pooled_scores, **site_scores},
        "families": families,
        "cases": cases,
    }
    (log_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        log_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()[-1000:]
        summary = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"grader_runtime": {"pass": 0, "fail": 1, "total": 1}},
            "cases": [{"family": "grader_runtime", "name": "verifier_crash", "passed": False, "detail": tb}],
        }
        (log_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        raise SystemExit(0)
