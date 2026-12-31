#!/usr/bin/env python3
"""Independent hidden verifier for thoracic residual registration."""

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

SHAPE = (32, 32, 32)
SMOKE_SHAPE = (16, 16, 16)

EXPECTED_IMMUTABLE_SHA256 = {
    "backbone.py": "d94ecc1cc75861a94e547d3cc80b4025d43a2c2157cf1ca893b29baf2abcfd6f",
    "layers.py": "e3d9442b61a91b227d095b271deb193c68df44e7ca27946d9a2ba27bc118b2ec",
    "parameters.f32": "6f1481784d19991f05c3593b17eb52c28c531f4620050797a44745f7c1ae5092",
}
NETWORKS_PREFIX_LEN = 1767
NETWORKS_PREFIX_SHA256 = "f8e3bad6aacb3a0c0f72bed7036062bc664cf98a106576d6d093c82534572aac"
NETWORKS_STARTER_SHA256 = "05ff2d91b9c08a0f7fb01e0403ecbe0d67a7895309dc254ab644aff8e1abfc1f"

POOLED_LIMITS = {
    "normal_mm": 3.12,
    "tubular_mm": 2.53,
    "perilesional_mm": 4.75,
    "lung_err": 0.00335,
    "lesion_dist": 0.0142,
    "bending": 0.0596,
}

REGIME_LIMITS = {
    "normal_mm": 3.70,
    "tubular_mm": 3.18,
    "perilesional_mm": 5.95,
    "lung_err": 0.00430,
    "lesion_dist": 0.0220,
    "bending": 0.0810,
}

DET_MIN = 0.15
DET_MAX = 3.2
SINGLE_LESION_DIST_MAX = 0.045
BINARY_LUNG_DICE_MIN = 0.80
MAX_RSS_KIB = 3 * 1024 * 1024
MAX_RUNTIME_SEC = 590.0

REGIMES = [
    (
        "R01_baseline_contralateral",
        dict(
            rot_deg=3.0, stretch=0.035, shear=0.02, trans=1.2,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.75, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.03, bias_add=0.01, gain=0.06, offset=0.02,
            streak=0.0, noise=0.008,
            les_mode="contralateral", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R02_projected_overlap",
        dict(
            rot_deg=3.0, stretch=0.035, shear=0.02, trans=1.2,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.75, harm_amp=0.20,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.04, bias_add=0.01, gain=0.06, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="overlap", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R03_large_rigid_stretch",
        dict(
            rot_deg=6.0, stretch=0.065, shear=0.035, trans=1.9,
            n_bumps=2, bump_sig=(6.5, 8.5), bump_amp=0.65, harm_amp=0.20,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.04, bias_add=0.01, gain=0.07, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="contralateral", les_rad=(1.7, 2.1), les_kind="solid",
        ),
    ),
    (
        "R04_strong_focal_warp",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=3, bump_sig=(5.2, 7.0), bump_amp=1.25, harm_amp=0.35,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.04, bias_add=0.01, gain=0.06, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="contralateral", les_rad=(1.8, 2.1), les_kind="solid",
        ),
    ),
    (
        "R05_juxtavascular_masses",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.04, bias_add=0.01, gain=0.06, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="juxtavascular", les_rad=(1.7, 2.1), les_kind="solid",
        ),
    ),
    (
        "R06_pleural_masses",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.04, bias_add=0.01, gain=0.06, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="pleural", les_rad=(1.7, 2.0), les_kind="solid",
        ),
    ),
    (
        "R07_gain_spatial_bias",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.14, bias_add=0.035, gain=0.18, offset=0.045,
            streak=0.0, noise=0.010,
            les_mode="contralateral", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R08_anisotropic_blur_pv",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.50), blur_z=(0.30, 0.78),
            bias_mul=0.05, bias_add=0.015, gain=0.08, offset=0.02,
            streak=0.0, noise=0.010,
            les_mode="contralateral", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R09_low_dose_noise",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.05, bias_add=0.015, gain=0.08, offset=0.02,
            streak=0.0, noise=0.028,
            les_mode="contralateral", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R10_streak_artifacts",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.05, bias_add=0.015, gain=0.08, offset=0.02,
            streak=0.032, noise=0.012,
            les_mode="contralateral", les_rad=(1.8, 2.2), les_kind="solid",
        ),
    ),
    (
        "R11_irregular_hetero_lesion",
        dict(
            rot_deg=3.5, stretch=0.04, shear=0.02, trans=1.3,
            n_bumps=2, bump_sig=(6.0, 8.0), bump_amp=0.85, harm_amp=0.25,
            blur_xy=(0.25, 0.35), blur_z=(0.30, 0.45),
            bias_mul=0.05, bias_add=0.015, gain=0.08, offset=0.02,
            streak=0.0, noise=0.012,
            les_mode="bifocal", les_rad=(1.7, 2.1), les_kind="irregular",
        ),
    ),
    (
        "R12_combined_compound",
        dict(
            rot_deg=5.0, stretch=0.055, shear=0.03, trans=1.6,
            n_bumps=3, bump_sig=(5.5, 7.5), bump_amp=1.05, harm_amp=0.30,
            blur_xy=(0.30, 0.55), blur_z=(0.35, 0.85),
            bias_mul=0.11, bias_add=0.025, gain=0.14, offset=0.035,
            streak=0.022, noise=0.020,
            les_mode="overlap", les_rad=(1.7, 2.1), les_kind="part_solid",
        ),
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


# --- Independent reference float32 service numerics ---

def ref_warp_f32(src: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    shape = flow.shape[2:]
    vectors = [torch.arange(0, s, dtype=torch.float32) for s in shape]
    grid = torch.stack(torch.meshgrid(*vectors, indexing="ij"), dim=0)[None]
    new_locs = grid + flow
    for i, s in enumerate(shape):
        new_locs[:, i, ...] = 2.0 * (new_locs[:, i, ...] / (s - 1) - 0.5)
    new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
    return F.grid_sample(src, new_locs, align_corners=True, mode="bilinear", padding_mode="border")


def ref_integrate_f32(vel: torch.Tensor, nsteps: int = 7) -> torch.Tensor:
    vec = vel * (1.0 / (2 ** nsteps))
    for _ in range(nsteps):
        vec = vec + ref_warp_f32(vec, vec)
    return vec


def ref_advance_f32(pull: torch.Tensor, push: torch.Tensor, v: torch.Tensor):
    pos = ref_integrate_f32(v, 7)
    neg = ref_integrate_f32(-v, 7)
    return pos + ref_warp_f32(pull, pos), push + ref_warp_f32(neg, push)


# --- Float64 evaluation numerics per CONTRACT.md ---

def warp_scalar_f64(vol: np.ndarray, disp: np.ndarray) -> np.ndarray:
    v_t = torch.from_numpy(vol.astype(np.float64))[None, None]
    d_t = torch.from_numpy(disp.astype(np.float64))[None]
    shape = vol.shape
    grids = torch.meshgrid(
        *[torch.arange(s, dtype=torch.float64) for s in shape], indexing="ij"
    )
    grid = torch.stack(grids, dim=0)[None]
    locs = grid + d_t
    for i, s in enumerate(shape):
        locs[:, i] = 2.0 * (locs[:, i] / (s - 1) - 0.5)
    locs = locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
    out = F.grid_sample(v_t, locs, align_corners=True, mode="bilinear", padding_mode="border")
    return out[0, 0].numpy()


def integrate_svf_f64(vel: np.ndarray, nsteps: int = 10) -> np.ndarray:
    shape = vel.shape[1:]
    v = torch.from_numpy(vel.astype(np.float64))[None] / (2.0 ** nsteps)
    grids = torch.meshgrid(
        *[torch.arange(s, dtype=torch.float64) for s in shape], indexing="ij"
    )
    grid = torch.stack(grids, dim=0)[None]
    for _ in range(nsteps):
        locs = grid + v
        for i, s in enumerate(shape):
            locs[:, i] = 2.0 * (locs[:, i] / (s - 1) - 0.5)
        locs = locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        v = v + F.grid_sample(v, locs, align_corners=True, mode="bilinear", padding_mode="border")
    return v[0].numpy()


def jacobian_f64(u: np.ndarray):
    J = np.zeros((3, 3) + u.shape[1:], dtype=np.float64)
    for i in range(3):
        for j in range(3):
            J[i, j] = np.gradient(u[i], axis=j, edge_order=1) + (1.0 if i == j else 0.0)
    J = np.moveaxis(J, (0, 1), (-2, -1))
    det = np.linalg.det(J)
    jtj = np.matmul(np.swapaxes(J, -1, -2), J) - np.eye(3, dtype=np.float64)
    frob = np.linalg.norm(jtj, axis=(-2, -1))
    dist = np.abs(det - 1.0) + 0.5 * frob
    return det, dist


def bending_f64(f: np.ndarray, mask_c: np.ndarray) -> float:
    d2_0 = f[:, 2:, 1:-1, 1:-1] + f[:, :-2, 1:-1, 1:-1] - 2.0 * f[:, 1:-1, 1:-1, 1:-1]
    d2_1 = f[:, 1:-1, 2:, 1:-1] + f[:, 1:-1, :-2, 1:-1] - 2.0 * f[:, 1:-1, 1:-1, 1:-1]
    d2_2 = f[:, 1:-1, 1:-1, 2:] + f[:, 1:-1, 1:-1, :-2] - 2.0 * f[:, 1:-1, 1:-1, 1:-1]
    frob = np.sqrt(np.sum(d2_0 * d2_0 + d2_1 * d2_1 + d2_2 * d2_2, axis=0))
    return float(np.mean(frob[mask_c[1:-1, 1:-1, 1:-1]]))


def score_pair(f_t: torch.Tensor, b_t: torch.Tensor, gt: dict) -> dict:
    f = f_t[0].detach().cpu().numpy().astype(np.float64)
    b = b_t[0].detach().cpu().numpy().astype(np.float64)
    r = gt["r"]
    Lf = gt["Lf"]
    Lm = gt["Lm"]
    T = gt["T"]
    m_f = gt["m_f"] > 0.5
    m_m = gt["m_m"] > 0.5

    dm = distance_transform_edt(~m_m)
    df = distance_transform_edt(~m_f)
    d = np.minimum(df, warp_scalar_f64(dm, r))

    interior = np.zeros(SHAPE, dtype=bool)
    interior[2:30, 2:30, 2:30] = True
    H = interior & (d > 1.0)
    R = H & ((Lf > 0.15) | (T > 0.15))
    V = H & (T > 0.18)
    S = H & (d <= 3.25)
    C = R & (~S)

    for name, m in [("H", H), ("R", R), ("V", V), ("S", S), ("C", C), ("m_f", m_f), ("m_m", m_m)]:
        if not m.any():
            raise RuntimeError(f"Empty evaluation region {name}")

    err_mm = 10.0 * np.linalg.norm(f - r, axis=0)
    normal_mm = float(np.mean(err_mm[R]))
    tubular_mm = float(np.mean(err_mm[V]))
    perilesional_mm = float(np.mean(err_mm[S]))

    A = warp_scalar_f64(Lm, f)
    lung_err = float(1.0 - 2.0 * np.sum(A * Lf) / np.sum(A * A + Lf * Lf))
    Ab = A >= 0.5
    Lfb = Lf >= 0.5
    lung_dice = float(2.0 * np.sum(Ab & Lfb) / (np.sum(Ab) + np.sum(Lfb)))

    det_f, dist_f = jacobian_f64(f)
    det_b, dist_b = jacobian_f64(b)
    dist_fixed = float(np.mean(dist_f[m_f]))
    dist_moving = float(np.mean(dist_b[m_m]))
    lesion_dist = 0.5 * (dist_fixed + dist_moving)

    bend = bending_f64(f, C)
    return {
        "normal_mm": normal_mm,
        "tubular_mm": tubular_mm,
        "perilesional_mm": perilesional_mm,
        "lung_err": lung_err,
        "lesion_dist": lesion_dist,
        "dist_fixed": dist_fixed,
        "dist_moving": dist_moving,
        "bending": bend,
        "det_f_min": float(det_f.min()),
        "det_f_max": float(det_f.max()),
        "det_b_min": float(det_b.min()),
        "det_b_max": float(det_b.max()),
        "lung_dice": lung_dice,
    }


# --- Independent thoracic CT phantom & deformation generator ---

def smooth_step(sdf: np.ndarray, width: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(sdf / max(width, 1e-4), -40.0, 40.0)))


def dist_to_segment(X, Y, Z, p0, p1):
    vx, vy, vz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    v2 = vx * vx + vy * vy + vz * vz + 1e-12
    wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
    t = np.clip((wx * vx + wy * vy + wz * vz) / v2, 0.0, 1.0)
    dx = wx - t * vx
    dy = wy - t * vy
    dz = wz - t * vz
    return np.sqrt(dx * dx + dy * dy + dz * dz), t


def build_anatomy_params(rng: np.random.Generator) -> dict:
    cx = 15.5 + rng.uniform(-0.6, 0.6)
    cy = 15.5 + rng.uniform(-0.6, 0.6)
    cz = 15.5 + rng.uniform(-0.5, 0.5)
    body_rx = rng.uniform(12.2, 13.4)
    body_ry = rng.uniform(9.5, 10.6)

    lung_sep = rng.uniform(5.2, 5.9)
    l_rx = rng.uniform(4.4, 5.0)
    r_rx = rng.uniform(4.6, 5.2)
    lung_ry = rng.uniform(5.8, 6.5)
    lung_rz = rng.uniform(9.8, 10.8)
    dome_r = rng.uniform(0.3, 1.1)
    pv_w = rng.uniform(0.58, 0.72)

    vessels = []
    for side, hx in [(-1.0, cx - 2.9), (1.0, cx + 2.9)]:
        hy = cy + rng.uniform(-0.3, 0.5)
        hz = cz + (0.8 if side < 0 else 1.2) + rng.uniform(-0.4, 0.4)
        targets = [
            (side * 5.8, -3.5, 6.2),
            (side * 5.5, 3.2, 6.8),
            (side * 6.8, -2.8, 0.8),
            (side * 6.6, 3.5, 1.0),
            (side * 6.0, -2.5, -5.8),
            (side * 5.8, 3.8, -6.2),
            (side * 7.2, 0.2, -3.2),
        ]
        for tx, ty, tz in targets:
            jx = tx + rng.uniform(-0.9, 0.9)
            jy = ty + rng.uniform(-0.9, 0.9)
            jz = tz + rng.uniform(-0.9, 0.9)
            p0 = np.array([hx, hy, hz])
            p2 = np.array([cx + jx, cy + jy, cz + jz])
            pm = 0.5 * (p0 + p2) + rng.uniform(-1.0, 1.0, size=3)
            r_base = rng.uniform(0.85, 1.05)
            r_mid = rng.uniform(0.62, 0.78)
            r_tip = rng.uniform(0.45, 0.58)
            vessels.append((p0, pm, r_base, r_mid))
            vessels.append((pm, p2, r_mid, r_tip))

    carina = np.array([
        cx + rng.uniform(-0.3, 0.3),
        cy + 0.8 + rng.uniform(-0.3, 0.3),
        cz + 3.8 + rng.uniform(-0.4, 0.4),
    ])
    trach_top = np.array([carina[0] + rng.uniform(-0.3, 0.3), carina[1] - 0.3, cz + 12.5])
    r_bronch = np.array([cx - 3.6, cy + 0.7, carina[2] - 2.6])
    l_bronch = np.array([cx + 3.8, cy + 0.8, carina[2] - 2.9])
    airways = [
        (trach_top, carina, 1.05, 0.95),
        (carina, r_bronch, 0.88, 0.72),
        (carina, l_bronch, 0.85, 0.70),
        (r_bronch, r_bronch + np.array([-2.2, -1.0, 2.5]), 0.65, 0.48),
        (r_bronch, r_bronch + np.array([-2.0, 1.2, -3.5]), 0.65, 0.48),
        (l_bronch, l_bronch + np.array([2.2, -0.8, 2.5]), 0.65, 0.48),
        (l_bronch, l_bronch + np.array([2.0, 1.3, -3.5]), 0.65, 0.48),
    ]

    n_waves = 10
    freqs = rng.uniform(0.35, 0.85, size=(n_waves, 3)) * rng.choice([-1.0, 1.0], size=(n_waves, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_waves)
    amps = rng.uniform(0.012, 0.024, size=n_waves)

    return {
        "center": (cx, cy, cz),
        "body_rx": body_rx,
        "body_ry": body_ry,
        "lung_sep": lung_sep,
        "l_rx": l_rx,
        "r_rx": r_rx,
        "lung_ry": lung_ry,
        "lung_rz": lung_rz,
        "dome_r": dome_r,
        "pv_w": pv_w,
        "vessels": vessels,
        "airways": airways,
        "freqs": freqs,
        "phases": phases,
        "amps": amps,
        "rib_phase": rng.uniform(0, 2 * np.pi),
        "rib_freq": rng.uniform(1.15, 1.45),
    }


def eval_anatomy(X, Y, Z, ap: dict):
    cx, cy, cz = ap["center"]
    zt = (Z - cz) / 14.0
    rx_b = ap["body_rx"] * (1.0 - 0.08 * zt)
    ry_b = ap["body_ry"] * (1.0 - 0.06 * zt)
    body_r = np.sqrt(((X - cx) / rx_b) ** 2 + ((Y - cy) / ry_b) ** 2)
    body_sdf = (body_r - 1.0) * 10.0
    body_occ = smooth_step(body_sdf, 0.45)
    inner_body_occ = smooth_step((body_r - 0.84) * 10.0, 0.45)

    z_norm = (Z - cz) / ap["lung_rz"]
    taper = np.clip(1.0 - 0.22 * np.maximum(z_norm, 0.0), 0.65, 1.15)

    rcx = cx - ap["lung_sep"]
    r_z_shift = ap["dome_r"] * 0.5 * (1.0 - np.clip(((X - rcx) / ap["r_rx"]) ** 2, 0.0, 1.0))
    r_ell = np.sqrt(
        ((X - rcx) / (ap["r_rx"] * taper)) ** 2
        + ((Y - (cy + 0.3)) / (ap["lung_ry"] * taper)) ** 2
        + ((Z - (cz + r_z_shift)) / ap["lung_rz"]) ** 2
    )
    r_dome = (
        cz - ap["lung_rz"] * 0.72 + ap["dome_r"]
        + 1.5 * np.exp(-0.12 * ((X - rcx) ** 2 + (Y - cy) ** 2))
    ) - Z
    r_sdf = np.maximum((r_ell - 1.0) * 5.2, r_dome * 0.9)

    lcx = cx + ap["lung_sep"]
    l_ell = np.sqrt(
        ((X - lcx) / (ap["l_rx"] * taper)) ** 2
        + ((Y - (cy + 0.4)) / (ap["lung_ry"] * taper)) ** 2
        + ((Z - cz) / ap["lung_rz"]) ** 2
    )
    l_dome = (
        cz - ap["lung_rz"] * 0.78
        + 1.3 * np.exp(-0.12 * ((X - lcx) ** 2 + (Y - cy) ** 2))
    ) - Z
    heart_ell = np.sqrt(
        ((X - (cx + 2.2)) / 3.9) ** 2
        + ((Y - (cy - 2.6)) / 3.7) ** 2
        + ((Z - (cz - 2.6)) / 4.4) ** 2
    )
    heart_sdf = (heart_ell - 1.0) * 3.8
    l_sdf = np.maximum(np.maximum((l_ell - 1.0) * 5.2, l_dome * 0.9), -heart_sdf)

    lung_sdf = np.minimum(r_sdf, l_sdf)
    L = smooth_step(lung_sdf, ap["pv_w"])

    spine_ell = np.sqrt(((X - cx) / 1.9) ** 2 + ((Y - (cy + 6.8)) / 2.2) ** 2)
    spine_occ = smooth_step((spine_ell - 1.0) * 2.0, 0.35) * (0.85 + 0.15 * np.sin(Z * 1.45))
    sternum_occ = smooth_step(
        (np.sqrt(((X - cx) / 1.8) ** 2 + ((Y - (cy - 8.0)) / 1.0) ** 2 + ((Z - (cz + 1.0)) / 8.0) ** 2) - 1.0) * 2.0,
        0.35,
    )
    rib_ring = (
        np.exp(-0.5 * ((body_r - 0.87) / 0.045) ** 2)
        * (0.5 + 0.5 * np.cos(Z * ap["rib_freq"] + 0.18 * (Y - cy) + ap["rib_phase"])) ** 2
    )
    rib_occ = rib_ring * (np.abs(X - cx) > 2.2) * (np.abs(Z - cz) < 12.5)

    heart_occ = smooth_step(heart_sdf, 0.45)
    aorta_d = np.sqrt((X - (cx + 1.3 + 0.3 * np.sin((Z - cz) * 0.2))) ** 2 + (Y - (cy + 4.3)) ** 2)
    aorta_occ = np.exp(-0.5 * (aorta_d / 1.05) ** 2)

    vessel_resp = np.zeros_like(X)
    for p0, p1, r0, r1 in ap["vessels"]:
        dist, t = dist_to_segment(X, Y, Z, p0, p1)
        rad = r0 * (1.0 - t) + r1 * t
        resp = np.exp(-0.5 * (dist / rad) ** 2)
        vessel_resp = np.maximum(vessel_resp, resp)

    airway_lumen = np.zeros_like(X)
    airway_wall = np.zeros_like(X)
    airway_resp = np.zeros_like(X)
    for p0, p1, r0, r1 in ap["airways"]:
        dist, t = dist_to_segment(X, Y, Z, p0, p1)
        rad = r0 * (1.0 - t) + r1 * t
        lumen = smooth_step(dist - rad * 0.65, 0.28)
        wall = np.exp(-0.5 * ((dist - rad * 0.95) / (0.35 * rad + 0.18)) ** 2)
        resp = np.exp(-0.5 * (dist / (rad * 1.05)) ** 2)
        airway_lumen = np.maximum(airway_lumen, lumen)
        airway_wall = np.maximum(airway_wall, wall)
        airway_resp = np.maximum(airway_resp, resp)

    T = np.clip(
        np.maximum(np.maximum(vessel_resp * (0.25 + 0.75 * L), airway_resp), 0.75 * aorta_occ),
        0.0,
        1.0,
    )

    tex = np.zeros_like(X)
    for k in range(len(ap["amps"])):
        fx, fy, fz = ap["freqs"][k]
        tex += ap["amps"][k] * np.sin(fx * (X - cx) + fy * (Y - cy) + fz * (Z - cz) + ap["phases"][k])
    fissure_r = np.exp(-0.5 * (((Z - cz) - 0.55 * (Y - cy) + 0.5) / 0.55) ** 2) * (X < cx)
    fissure_l = np.exp(-0.5 * (((Z - cz) - 0.60 * (Y - cy) - 0.3) / 0.55) ** 2) * (X >= cx)
    fissure = 0.055 * np.maximum(fissure_r, fissure_l)
    grav = 0.025 * np.clip((Y - cy) / 7.0, -1.0, 1.0)
    parenchyma = np.clip(0.115 + grav + tex + fissure, 0.03, 0.26)

    soft_tissue = 0.455 + 0.068 * inner_body_occ
    ct = body_occ * soft_tissue
    ct = ct * (1.0 - L) + parenchyma * L
    ct = np.maximum(ct, heart_occ * 0.535)
    ct = ct + 0.09 * aorta_occ * (1.0 - L * 0.5)
    ct = np.maximum(ct, spine_occ * 0.74)
    ct = np.maximum(ct, sternum_occ * 0.68)
    ct = np.maximum(ct, rib_occ * 0.68)
    ct = ct + L * vessel_resp * 0.34
    ct = ct + airway_wall * 0.22 * (1.0 - airway_lumen)
    ct = ct * (1.0 - 0.85 * airway_lumen) + 0.02 * airway_lumen
    return np.clip(ct, 0.0, 1.0), L, T


def build_deformation(rng: np.random.Generator, cfg: dict):
    g = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    X, Y, Z = [a.astype(np.float64) for a in g]
    c = np.array([15.5, 15.5, 15.5], dtype=np.float64)

    ax, ay, az = rng.uniform(-cfg["rot_deg"], cfg["rot_deg"], size=3) * (np.pi / 180.0)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    sx, sy, sz = 1.0 + rng.uniform(-cfg["stretch"], cfg["stretch"], size=3)
    sh_xy, sh_xz, sh_yz = rng.uniform(-cfg["shear"], cfg["shear"], size=3)
    S_mat = np.array([[sx, sh_xy, sh_xz], [0.0, sy, sh_yz], [0.0, 0.0, sz]])
    A = R @ S_mat
    A_inv = np.linalg.inv(A)
    t = rng.uniform(-cfg["trans"], cfg["trans"], size=3)

    vel = np.zeros((3, 32, 32, 32), dtype=np.float64)
    for _ in range(cfg["n_bumps"]):
        bc = np.array([rng.uniform(7, 24), rng.uniform(8, 23), rng.uniform(7, 24)])
        sig = rng.uniform(cfg["bump_sig"][0], cfg["bump_sig"][1])
        amp = rng.uniform(-cfg["bump_amp"], cfg["bump_amp"], size=3)
        w = np.exp(-0.5 * ((X - bc[0]) ** 2 + (Y - bc[1]) ** 2 + (Z - bc[2]) ** 2) / (sig * sig))
        for k in range(3):
            vel[k] += amp[k] * w

    if cfg["harm_amp"] > 0:
        for k in range(3):
            f1 = rng.uniform(0.12, 0.22, size=3)
            ph = rng.uniform(0, 2 * np.pi)
            vel[k] += rng.uniform(-cfg["harm_amp"], cfg["harm_amp"]) * np.sin(
                f1[0] * (X - 15.5) + f1[1] * (Y - 15.5) + f1[2] * (Z - 15.5) + ph
            )

    pos_nl = integrate_svf_f64(vel, nsteps=10)
    neg_nl = integrate_svf_f64(-vel, nsteps=10)

    P = np.stack([X, Y, Z], axis=0)
    Pn = P + pos_nl
    Phi_r = (
        np.einsum("ij,jxyz->ixyz", A, Pn - c[:, None, None, None])
        + c[:, None, None, None]
        + t[:, None, None, None]
    )
    r = Phi_r - P

    Y_coord = (
        np.einsum("ij,jxyz->ixyz", A_inv, P - c[:, None, None, None] - t[:, None, None, None])
        + c[:, None, None, None]
    )
    inv_disp = np.zeros_like(P)
    for k in range(3):
        inv_disp[k] = map_coordinates(neg_nl[k], [Y_coord[0], Y_coord[1], Y_coord[2]], order=3, mode="nearest")
    Phi_inv = Y_coord + inv_disp
    return r, Phi_r, Phi_inv


def insert_lesion(ct, rng, center, radius, kind="solid", extra_center=None):
    g = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    X, Y, Z = [a.astype(np.float64) for a in g]
    ax = rng.uniform(0.85, 1.20, size=3)
    dx = (X - center[0]) / (radius * ax[0])
    dy = (Y - center[1]) / (radius * ax[1])
    dz = (Z - center[2]) / (radius * ax[2])
    rad_n = np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
    if kind == "irregular":
        ang = 0.14 * np.sin(3 * np.arctan2(dy, dx + 1e-6)) * np.cos(
            2 * np.arctan2(dz, np.sqrt(dx * dx + dy * dy) + 1e-6)
        )
        rad_n = rad_n / (1.0 + ang)
    sdf = (rad_n - 1.0) * radius
    if extra_center is not None:
        r2 = radius * 0.85
        d2 = np.sqrt(
            (X - extra_center[0]) ** 2 + (Y - extra_center[1]) ** 2 + (Z - extra_center[2]) ** 2
        ) - r2
        sdf = np.minimum(sdf, d2)

    occ = smooth_step(sdf, 0.35)
    mask = (sdf <= 0.0).astype(np.float32)
    if mask.sum() < 8:
        mask = (sdf <= np.sort(sdf.ravel())[15]).astype(np.float32)

    if kind == "part_solid":
        core = smooth_step(sdf + 0.55 * radius, 0.30)
        lesion_hu = 0.34 + 0.19 * core
    elif kind == "necrotic":
        core = smooth_step(sdf + 0.55 * radius, 0.30)
        lesion_hu = 0.53 - 0.14 * core
    else:
        lesion_hu = rng.uniform(0.49, 0.56)

    ct_out = ct * (1.0 - occ) + lesion_hu * occ
    return np.clip(ct_out, 0.0, 1.0), mask


def apply_acquisition(ct, rng, cfg, is_moving=True):
    out = ct.copy()
    sxy = cfg["blur_xy"][1 if is_moving else 0]
    sz = cfg["blur_z"][1 if is_moving else 0]
    if sxy > 0 or sz > 0:
        out = gaussian_filter(out, sigma=(sxy, sxy, sz))

    g = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), indexing="ij")
    xn, yn, zn = g
    if cfg["bias_mul"] > 0:
        c = rng.uniform(-cfg["bias_mul"], cfg["bias_mul"], size=4)
        bias = 1.0 + c[0] * xn + c[1] * yn + c[2] * zn + c[3] * (xn * xn + yn * yn - 0.5)
        out = out * bias
    if cfg["bias_add"] > 0:
        c = rng.uniform(-cfg["bias_add"], cfg["bias_add"], size=3)
        out = out + c[0] * xn + c[1] * yn + c[2] * zn

    if is_moving:
        gain = 1.0 + rng.uniform(-cfg["gain"], cfg["gain"])
        off = rng.uniform(-cfg["offset"], cfg["offset"])
        out = out * gain + off

    if cfg["streak"] > 0:
        for _ in range(3):
            th = rng.uniform(0, np.pi)
            freq = rng.uniform(0.7, 1.5)
            ph = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.4, 1.0) * cfg["streak"]
            z_mod = np.exp(-0.5 * ((np.arange(32) - rng.uniform(8, 24)) / rng.uniform(4, 9)) ** 2)
            plane = np.sin(freq * (np.cos(th) * (xn * 16) + np.sin(th) * (yn * 16)) + ph)
            out = out + amp * plane * z_mod[None, None, :]

    if cfg["noise"] > 0:
        sig = cfg["noise"] * (0.7 + 0.6 * np.clip(out, 0, 1))
        out = out + rng.normal(0.0, 1.0, size=out.shape) * sig

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def pick_lung_center(lung_occ, T, rng, mode="interior", side=None, ref_pt=None):
    g = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    X, Y, Z = g
    valid = (lung_occ > 0.85) & (X >= 5) & (X <= 26) & (Y >= 7) & (Y <= 24) & (Z >= 6) & (Z <= 25)
    if side == "right":
        valid &= X < 14
    elif side == "left":
        valid &= X > 17

    if mode == "juxtavascular":
        cand = valid & (T > 0.25) & (T < 0.75)
        if cand.sum() > 5:
            valid = cand
    elif mode == "pleural":
        cand = (
            (lung_occ > 0.45) & (lung_occ < 0.90)
            & (X >= 5) & (X <= 26) & (Y >= 7) & (Y <= 24) & (Z >= 6) & (Z <= 25)
        )
        if side == "right":
            cand &= X < 14
        elif side == "left":
            cand &= X > 17
        if cand.sum() > 5:
            valid = cand
    elif mode == "overlap" and ref_pt is not None:
        dist = np.sqrt((X - ref_pt[0]) ** 2 + (Y - ref_pt[1]) ** 2 + (Z - ref_pt[2]) ** 2)
        cand = valid & (dist >= 0.8) & (dist <= 2.0)
        if cand.sum() > 3:
            valid = cand

    pts = np.argwhere(valid)
    idx = rng.integers(0, len(pts))
    return pts[idx].astype(np.float64) + rng.uniform(-0.3, 0.3, size=3)


def generate_pair(seed: int, cfg: dict):
    rng = np.random.default_rng(seed)
    ap = build_anatomy_params(rng)
    g = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    X, Y, Z = [a.astype(np.float64) for a in g]

    ct_f_clean, Lf, T = eval_anatomy(X, Y, Z, ap)
    r, Phi_r, Phi_inv = build_deformation(rng, cfg)
    ct_m_clean, Lm, Tm = eval_anatomy(Phi_inv[0], Phi_inv[1], Phi_inv[2], ap)

    mode = cfg["les_mode"]
    rad_f = rng.uniform(*cfg["les_rad"])
    rad_m = rng.uniform(*cfg["les_rad"])
    extra_f = extra_m = None

    if mode == "contralateral":
        s1, s2 = ("right", "left") if rng.random() < 0.5 else ("left", "right")
        cf = pick_lung_center(Lf, T, rng, "interior", side=s1)
        cm = pick_lung_center(Lm, Tm, rng, "interior", side=s2)
    elif mode == "overlap":
        s1 = "right" if rng.random() < 0.5 else "left"
        cf = pick_lung_center(Lf, T, rng, "interior", side=s1)
        cf_mov = np.array([
            map_coordinates(Phi_r[k], [[cf[0]], [cf[1]], [cf[2]]], order=1, mode="nearest")[0]
            for k in range(3)
        ])
        cm = pick_lung_center(Lm, Tm, rng, "overlap", side=s1, ref_pt=cf_mov)
    elif mode == "juxtavascular":
        s1, s2 = ("right", "left") if rng.random() < 0.5 else ("left", "right")
        cf = pick_lung_center(Lf, T, rng, "juxtavascular", side=s1)
        cm = pick_lung_center(Lm, Tm, rng, "juxtavascular", side=s2)
    elif mode == "pleural":
        s1, s2 = ("right", "left") if rng.random() < 0.5 else ("left", "right")
        cf = pick_lung_center(Lf, T, rng, "pleural", side=s1)
        cm = pick_lung_center(Lm, Tm, rng, "pleural", side=s2)
    elif mode == "bifocal":
        # Contiguous bilobed irregular mass in one lung per patient
        s1, s2 = ("right", "left") if rng.random() < 0.5 else ("left", "right")
        cf = pick_lung_center(Lf, T, rng, "interior", side=s1)
        cm = pick_lung_center(Lm, Tm, rng, "interior", side=s2)
        d_f = rng.normal(size=3)
        d_f = d_f / (np.linalg.norm(d_f) + 1e-8) * rng.uniform(1.1, 1.6)
        d_m = rng.normal(size=3)
        d_m = d_m / (np.linalg.norm(d_m) + 1e-8) * rng.uniform(1.1, 1.6)
        extra_f = np.clip(cf + d_f, 5.0, 26.0)
        extra_m = np.clip(cm + d_m, 5.0, 26.0)
    else:
        raise ValueError(mode)

    kind_f = cfg["les_kind"]
    kind_m = "necrotic" if cfg["les_kind"] == "irregular" else cfg["les_kind"]
    ct_f_les, m_f = insert_lesion(ct_f_clean, rng, cf, rad_f, kind=kind_f, extra_center=extra_f)
    ct_m_les, m_m = insert_lesion(ct_m_clean, rng, cm, rad_m, kind=kind_m, extra_center=extra_m)

    ct_f = apply_acquisition(ct_f_les, rng, cfg, is_moving=False)
    ct_m = apply_acquisition(ct_m_les, rng, cfg, is_moving=True)

    data = torch.from_numpy(np.stack([ct_m, ct_f, m_m, m_f])[None].astype(np.float32))
    gt = {"r": r, "Lf": Lf, "Lm": Lm, "T": T, "m_f": m_f, "m_m": m_m}
    return data, gt


# --- Verification orchestration ---

class Recorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def add(self, family: str, name: str, passed: bool, detail: str = "", metrics: dict = None):
        rec = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            rec["metrics"] = metrics
        self.cases.append(rec)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def counts(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        return {"total": total, "pass": passed, "fail": total - passed}


def snapshot_state(net):
    return (
        [p.detach().clone() for p in net.parameters()],
        [b.detach().clone() for b in net.buffers()],
    )


def state_unchanged(net, snap) -> bool:
    ps, bs = snap
    cur_p = list(net.parameters())
    cur_b = list(net.buffers())
    if len(cur_p) != len(ps) or len(cur_b) != len(bs):
        return False
    if net.training:
        return False
    for a, b in zip(cur_p, ps):
        if not torch.equal(a.detach(), b):
            return False
    for a, b in zip(cur_b, bs):
        if not torch.equal(a.detach(), b):
            return False
    return True


def validate_output(out, expected_shape):
    if type(out) is not tuple or len(out) != 2:
        return False, f"expected tuple of length 2, got {type(out).__name__}"
    for idx, x in enumerate(out):
        if not isinstance(x, torch.Tensor):
            return False, f"element {idx} is not torch.Tensor ({type(x).__name__})"
        if x.device.type != "cpu":
            return False, f"element {idx} device is {x.device}, expected cpu"
        if x.dtype != torch.float32:
            return False, f"element {idx} dtype is {x.dtype}, expected float32"
        if tuple(x.shape) != tuple(expected_shape):
            return False, f"element {idx} shape is {tuple(x.shape)}, expected {tuple(expected_shape)}"
        if not torch.isfinite(x).all():
            return False, f"element {idx} contains non-finite values"
        max_abs = float(x.detach().abs().max().item())
        if max_abs > 10.0:
            return False, f"element {idx} exceeds [-10, 10] bound (max_abs={max_abs:.4f})"
    return True, "ok"


def run_verification(workspace: Path) -> dict:
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    rec = Recorder()

    # --- Family F00: File integrity & anti-bypass ---
    integrity_ok = True
    for fname, expected_hash in EXPECTED_IMMUTABLE_SHA256.items():
        fpath = workspace / fname
        if not fpath.is_file():
            rec.add("F00_integrity_contract", f"immutable_{fname}", False, "file missing")
            integrity_ok = False
        else:
            actual = sha256_file(fpath)
            ok = actual == expected_hash
            rec.add("F00_integrity_contract", f"immutable_{fname}", ok, f"sha256={actual[:12]}")
            integrity_ok &= ok

    net_path = workspace / "networks.py"
    if not net_path.is_file():
        rec.add("F00_integrity_contract", "networks_prefix_unchanged", False, "networks.py missing")
        rec.add("F00_integrity_contract", "networks_modified_from_starter", False, "networks.py missing")
        integrity_ok = False
    else:
        raw = net_path.read_bytes()
        prefix_ok = len(raw) >= NETWORKS_PREFIX_LEN and sha256_bytes(raw[:NETWORKS_PREFIX_LEN]) == NETWORKS_PREFIX_SHA256
        rec.add(
            "F00_integrity_contract",
            "networks_prefix_unchanged",
            prefix_ok,
            f"len={len(raw)} prefix_sha={sha256_bytes(raw[:NETWORKS_PREFIX_LEN])[:12]}",
        )
        changed_ok = sha256_bytes(raw) != NETWORKS_STARTER_SHA256
        rec.add(
            "F00_integrity_contract",
            "networks_modified_from_starter",
            changed_ok,
            "networks.py modified" if changed_ok else "networks.py identical to starter",
        )
        integrity_ok &= prefix_ok and changed_ok

    if not integrity_ok:
        return build_report(rec, {}, {}, time.perf_counter() - t_start)

    # Import candidate Registration from /workspace
    sys.path.insert(0, str(workspace))
    try:
        import networks  # noqa: E402
        Registration = networks.Registration
    except Exception as exc:
        rec.add("F00_integrity_contract", "import_registration", False, f"{type(exc).__name__}: {exc}")
        return build_report(rec, {}, {}, time.perf_counter() - t_start)
    rec.add("F00_integrity_contract", "import_registration", True, "imported Registration")

    # Instantiate 16^3 smoke test & check interface compatibility
    try:
        net16 = Registration(SMOKE_SHAPE).eval()
        torch.manual_seed(0)
        d16 = torch.zeros(1, 4, *SMOKE_SHAPE, dtype=torch.float32)
        d16[:, :2, 4:12, 4:12, 4:12] = 0.4
        d16[:, 2, 5:8, 7:10, 4:7] = 1.0
        d16[:, 3, 7:10, 5:8, 7:10] = 1.0
        with torch.no_grad():
            f16, b16 = net16(d16)
        snap16 = snapshot_state(net16)
        with torch.enable_grad():
            out16 = net16.refine(d16, f16, b16)
        ok16, msg16 = validate_output(out16, f16.shape)
        if ok16 and not state_unchanged(net16, snap16):
            ok16, msg16 = False, "model state mutated on 16^3 check"
        rec.add("F01_interface_and_invariants", "smoke_16_interface", ok16, msg16)
        del net16
    except Exception as exc:
        rec.add("F01_interface_and_invariants", "smoke_16_interface", False, f"{type(exc).__name__}: {exc}")

    # Instantiate single reused 32^3 service instance
    try:
        net = Registration(SHAPE).eval()
    except Exception as exc:
        rec.add("F00_integrity_contract", "instantiate_32", False, f"{type(exc).__name__}: {exc}")
        return build_report(rec, {}, {}, time.perf_counter() - t_start)

    snap_master = snapshot_state(net)

    # Anti-override verification of advance & forward on a probe volume
    try:
        probe_data = torch.zeros(1, 4, *SHAPE, dtype=torch.float32)
        probe_data[:, :2, 6:26, 6:26, 6:26] = 0.35
        with torch.no_grad():
            p_pull, p_push = net(probe_data)
            # Independent reference forward using net's frozen submodules
            orig, targ, msk, fmsk = probe_data.split(1, dim=1)
            src, mmsk = orig, msk
            rp = rb = torch.zeros_like(probe_data[:, :3])
            h = c = None
            for _ in range(2):
                x = torch.cat([src, targ, mmsk, fmsk], dim=1)
                x, h, c = net.unet_model(x, h, c)
                vel = net.fullsize(net.resize(net.flow(x))) * 5.0
                rp, rb = ref_advance_f32(rp, rb, vel)
                src = ref_warp_f32(orig, rp)
                mmsk = ref_warp_f32(msk, rp)
            fwd_diff = max(float((p_pull - rp).abs().max()), float((p_push - rb).abs().max()))
            test_v = torch.full((1, 3, *SHAPE), 0.15, dtype=torch.float32)
            a1, b1 = net.advance(p_pull, p_push, test_v)
            a2, b2 = ref_advance_f32(p_pull, p_push, test_v)
            adv_diff = max(float((a1 - a2).abs().max()), float((b1 - b2).abs().max()))
        ok_ov = fwd_diff <= 1e-5 and adv_diff <= 1e-5
        rec.add(
            "F00_integrity_contract",
            "service_numerics_unmodified",
            ok_ov,
            f"fwd_diff={fwd_diff:.2e} adv_diff={adv_diff:.2e}",
        )
    except Exception as exc:
        rec.add("F00_integrity_contract", "service_numerics_unmodified", False, f"{type(exc).__name__}: {exc}")
        return build_report(rec, {}, {}, time.perf_counter() - t_start)

    # --- Evaluate all 12 hidden regimes (2 pairs each = 24 pairs) ---
    regime_summaries = {}
    all_regime_means = []
    first_pair_cache = None
    immutability_ok = True
    immutability_msg = "ok"
    threads_ok = True

    for ri, (rname, cfg) in enumerate(REGIMES):
        pair_metrics = []
        for pi in range(2):
            seed = 77000 + ri * 100 + pi * 17
            data, gt = generate_pair(seed, cfg)

            with torch.no_grad():
                pull0, push0 = net(data)

            data_ref = data.clone()
            pull_ref = pull0.clone()
            push_ref = push0.clone()

            try:
                with torch.enable_grad():
                    out = net.refine(data, pull0, push0)
            except Exception as exc:
                rec.add(rname, f"pair_{pi}_execution", False, f"{type(exc).__name__}: {exc}")
                continue

            ok_out, msg_out = validate_output(out, pull0.shape)
            if not ok_out:
                rec.add(rname, f"pair_{pi}_output_valid", False, msg_out)
                continue

            if not (
                torch.equal(data, data_ref)
                and torch.equal(pull0, pull_ref)
                and torch.equal(push0, push_ref)
                and state_unchanged(net, snap_master)
            ):
                immutability_ok = False
                immutability_msg = f"mutation detected at {rname} pair {pi}"

            if torch.get_num_threads() > 2:
                threads_ok = False

            v, w = out[0].detach().clone(), out[1].detach().clone()
            if first_pair_cache is None:
                first_pair_cache = (data_ref, pull_ref, push_ref, v.clone(), w.clone())

            # Replay strictly from original estimates via reference advance
            with torch.no_grad():
                f1, b1 = ref_advance_f32(pull_ref, push_ref, v)
                f2, b2 = ref_advance_f32(f1, b1, w)

            m = score_pair(f2, b2, gt)
            pair_metrics.append(m)

            # Individual pair checks per CONTRACT.md
            det_ok = (
                m["det_f_min"] >= DET_MIN and m["det_f_max"] <= DET_MAX
                and m["det_b_min"] >= DET_MIN and m["det_b_max"] <= DET_MAX
            )
            les_ind_ok = (
                m["dist_fixed"] <= SINGLE_LESION_DIST_MAX
                and m["dist_moving"] <= SINGLE_LESION_DIST_MAX
            )
            dice_ok = m["lung_dice"] >= BINARY_LUNG_DICE_MIN
            pair_ok = det_ok and les_ind_ok and dice_ok
            detail = (
                f"norm={m['normal_mm']:.2f} tub={m['tubular_mm']:.2f} peri={m['perilesional_mm']:.2f} "
                f"lung={m['lung_err']:.5f} ldist=({m['dist_fixed']:.4f},{m['dist_moving']:.4f}) "
                f"bend={m['bending']:.4f} det_f=[{m['det_f_min']:.3f},{m['det_f_max']:.3f}] "
                f"det_b=[{m['det_b_min']:.3f},{m['det_b_max']:.3f}] dice={m['lung_dice']:.4f}"
            )
            rec.add(rname, f"pair_{pi}_safety_and_metrics", pair_ok, detail, metrics=m)

        if len(pair_metrics) == 2:
            rmean = {
                k: 0.5 * (pair_metrics[0][k] + pair_metrics[1][k])
                for k in POOLED_LIMITS.keys()
            }
            regime_summaries[rname] = rmean
            all_regime_means.append(rmean)
            for metric_key, lim in REGIME_LIMITS.items():
                val = rmean[metric_key]
                rec.add(
                    rname,
                    f"regime_sla_{metric_key}",
                    val <= lim,
                    f"{val:.6f} <= {lim:.6f}",
                )
        else:
            rec.add(rname, "regime_complete", False, f"only {len(pair_metrics)}/2 pairs evaluated")

    # Re-evaluate pair 0 on same reused instance to verify determinism & zero cross-case leakage
    if first_pair_cache is not None:
        d0, p0, q0, v0, w0 = first_pair_cache
        try:
            with torch.enable_grad():
                out_rep = net.refine(d0.clone(), p0.clone(), q0.clone())
            ok_rep, msg_rep = validate_output(out_rep, p0.shape)
            if ok_rep:
                dv = float((out_rep[0].detach() - v0).abs().max().item())
                dw = float((out_rep[1].detach() - w0).abs().max().item())
                det_rep_ok = max(dv, dw) <= 1e-4
                rec.add(
                    "F01_interface_and_invariants",
                    "determinism_and_no_cross_case_state",
                    det_rep_ok,
                    f"max_diff_v={dv:.2e} max_diff_w={dw:.2e}",
                )
            else:
                rec.add("F01_interface_and_invariants", "determinism_and_no_cross_case_state", False, msg_rep)
        except Exception as exc:
            rec.add(
                "F01_interface_and_invariants",
                "determinism_and_no_cross_case_state",
                False,
                f"{type(exc).__name__}: {exc}",
            )
    else:
        rec.add("F01_interface_and_invariants", "determinism_and_no_cross_case_state", False, "no pair completed")

    rec.add("F01_interface_and_invariants", "inputs_and_model_immutable", immutability_ok, immutability_msg)
    rec.add(
        "F01_interface_and_invariants",
        "cpu_thread_limit",
        threads_ok,
        f"torch_threads={torch.get_num_threads()}",
    )

    # Pooled SLAs across all 12 regimes
    pooled = {}
    if len(all_regime_means) == len(REGIMES):
        for metric_key, lim in POOLED_LIMITS.items():
            val = float(np.mean([rm[metric_key] for rm in all_regime_means]))
            pooled[metric_key] = val
            rec.add(
                "F13_pooled_slas",
                f"pooled_sla_{metric_key}",
                val <= lim,
                f"{val:.6f} <= {lim:.6f}",
            )
    else:
        rec.add("F13_pooled_slas", "all_regimes_present", False, f"{len(all_regime_means)}/{len(REGIMES)} regimes")

    elapsed = time.perf_counter() - t_start
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rec.add(
        "F01_interface_and_invariants",
        "memory_budget_3gib",
        rss_kib <= MAX_RSS_KIB,
        f"peak_rss_mb={rss_kib / 1024.0:.1f} <= 3072.0",
    )
    rec.add(
        "F01_interface_and_invariants",
        "runtime_budget",
        elapsed <= MAX_RUNTIME_SEC,
        f"runtime_sec={elapsed:.2f} <= {MAX_RUNTIME_SEC:.1f}",
    )

    return build_report(rec, pooled, regime_summaries, elapsed, rss_kib)


def build_report(rec: Recorder, pooled: dict, regimes: dict, elapsed: float, rss_kib: int = None) -> dict:
    if rss_kib is None:
        rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "counts": rec.counts(),
        "families": rec.families,
        "pooled": pooled,
        "pooled_limits": POOLED_LIMITS,
        "regimes": regimes,
        "regime_limits": REGIME_LIMITS,
        "runtime_sec": round(elapsed, 3),
        "peak_rss_mb": round(rss_kib / 1024.0, 2),
        "cases": rec.cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    out_json = Path(args.out_json)
    out_reward = Path(args.out_reward)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_reward.parent.mkdir(parents=True, exist_ok=True)

    try:
        report = run_verification(Path(args.workspace))
    except Exception as exc:
        report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F00_crash": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "pooled": {},
            "regimes": {},
            "cases": [{
                "family": "F00_crash",
                "name": "unhandled_exception",
                "passed": False,
                "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }],
        }

    counts = report["counts"]
    reward = 1.0 if (counts["total"] > 0 and counts["fail"] == 0 and counts["pass"] == counts["total"]) else 0.0
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={counts['pass']}/{counts['total']} fail={counts['fail']} reward={reward:.1f}")
    if report.get("pooled"):
        for k, v in report["pooled"].items():
            lim = POOLED_LIMITS[k]
            hr = (lim - v) / lim * 100.0
            print(f"  pooled {k:16s}: {v:.6f} / {lim:.6f} (headroom {hr:+.1f}%)")


if __name__ == "__main__":
    main()
