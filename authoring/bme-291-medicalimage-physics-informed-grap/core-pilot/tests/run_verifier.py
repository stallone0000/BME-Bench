"""Hidden verifier for peak-systolic 3D carotid flow reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import pwd
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

MARKER = b"# --- implementation ---\n"
EXPECTED_PREFIX_SHA256 = {
    "main.py": "ec0da93976892dd23ed64fac1b023485c1d808f96e18807467592f92839d08eb",
    "transforms/fem.py": "af20e75de42b0d4d071d290ac8d749919176b4b33ccff2852bf2ba573ad66920",
}
EXPECTED_INTACT_SHA256 = {
    "transforms/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "smoke.py": "ddf0009b22e417ae3c15b454b7ed9ed81d0ee62ce1c30991caa4d3c5b16ce0ea",
    "CONTRACT.md": "c1b37f50bbc2fcfacb737410ddebe1f63b869a192814b32629432494d5b4c3bf",
}

METRIC_NAMES = ("Jet", "Secondary", "Wall", "Continuity", "Momentum", "Blind")

# Exact 42 ceilings from CONTRACT.md
LIMITS = {
    "R01": (0.0097882, 0.0095423, 0.0117582, 0.0015368, 0.0051628, 0.0164419),
    "R02": (0.0112567, 0.0109353, 0.0136068, 0.0017589, 0.0058372, 0.0180541),
    "R03": (0.008827, 0.0086007, 0.0107332, 0.0014791, 0.0042199, 0.0146376),
    "R04": (0.0108247, 0.0104116, 0.0126713, 0.0017041, 0.0057877, 0.0176149),
    "R05": (0.0113292, 0.0108971, 0.0133735, 0.0017289, 0.0057654, 0.0182621),
    "R06": (0.0122092, 0.0121382, 0.0149777, 0.00199, 0.0063638, 0.0204461),
}
POOLED_LIMITS = (0.0105228, 0.0102427, 0.0126337, 0.0016706, 0.0054284, 0.0172757)

SEED = 23081347
CASES_PER_REGIME = 80
TIME_BUDGET_SEC = 580.0
RSS_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB

# Six distinct adversarial physical/clinical regimes strictly inside CONTRACT.md ranges
REGIMES = {
    "R01": dict(
        label="Nominal curved tapered carotid with dual-VENC wrapping, partial volume, and slab jumps",
        seed=910101,
        curv=1.05, R0=(0.0030, 0.0038), taper=1.02, stenosis=(-0.10, 0.10), U0=(0.73, 0.89),
        asym=1.02, ax3=0.75, swirl=1.00, bg_scale=1.02, M_stat=(190, 255),
        stat_sig=(0.005, 0.010), stat_out=(0.08, 0.15),
        venc=(0.34, 0.45), high=(0.88, 1.08),
        t_mag=(0.09, 0.22), b_mag=(0.11, 0.17),
        gain_center=(0.64, 0.78), gain_drop=(0.22, 0.33), sigma_range=(0.11, 0.165),
        phase_out=(0.05, 0.10), miss0=0.13, miss1=0.39,
        n_gaps=2, gap_rad=0.0022,
    ),
    "R02": dict(
        label="Severe partial-volume wall distortion and slab moving-fraction bias",
        seed=910202,
        curv=1.05, R0=(0.0030, 0.0038), taper=1.02, stenosis=(-0.10, 0.10), U0=(0.73, 0.89),
        asym=1.05, ax3=0.78, swirl=1.00, bg_scale=1.02, M_stat=(185, 250),
        stat_sig=(0.005, 0.011), stat_out=(0.09, 0.16),
        venc=(0.34, 0.45), high=(0.86, 1.06),
        t_mag=(0.10, 0.22), b_mag=(0.13, 0.18),
        gain_center=(0.62, 0.76), gain_drop=(0.23, 0.34), sigma_range=(0.11, 0.165),
        phase_out=(0.05, 0.10), miss0=0.13, miss1=0.39,
        n_gaps=2, gap_rad=0.00215,
    ),
    "R03": dict(
        label="High-velocity stenotic jet with tight low-VENC multi-period wrapping",
        seed=910303,
        curv=1.15, R0=(0.0028, 0.0035), taper=1.25, stenosis=(-0.18, -0.04), U0=(0.73, 0.89),
        asym=1.05, ax3=0.78, swirl=0.95, bg_scale=1.05, M_stat=(195, 260),
        stat_sig=(0.005, 0.010), stat_out=(0.08, 0.15),
        venc=(0.30, 0.39), high=(0.85, 1.02),
        t_mag=(0.10, 0.24), b_mag=(0.12, 0.17),
        gain_center=(0.64, 0.78), gain_drop=(0.21, 0.33), sigma_range=(0.105, 0.16),
        phase_out=(0.05, 0.10), miss0=0.13, miss1=0.39,
        n_gaps=2, gap_rad=0.00215,
    ),
    "R04": dict(
        label="Strong curvature, Dean secondary circulation, beat jumps, and wide blind gaps",
        seed=910404,
        curv=1.45, R0=(0.0030, 0.0038), taper=1.15, stenosis=(-0.12, 0.12), U0=(0.72, 0.88),
        asym=1.15, ax3=0.82, swirl=1.25, bg_scale=1.12, M_stat=(180, 245),
        stat_sig=(0.006, 0.012), stat_out=(0.10, 0.17),
        venc=(0.33, 0.44), high=(0.86, 1.08),
        t_mag=(0.12, 0.25), b_mag=(0.12, 0.17),
        gain_center=(0.63, 0.77), gain_drop=(0.22, 0.34), sigma_range=(0.11, 0.17),
        phase_out=(0.06, 0.11), miss0=0.14, miss1=0.41,
        n_gaps=2, gap_rad=0.0023,
    ),
    "R05": dict(
        label="Heavy phase outliers, corrupted static tissue, strong background, sparse high-VENC",
        seed=910505,
        curv=1.08, R0=(0.0030, 0.0038), taper=1.05, stenosis=(-0.10, 0.10), U0=(0.73, 0.89),
        asym=1.05, ax3=0.78, swirl=1.00, bg_scale=1.35, M_stat=(175, 235),
        stat_sig=(0.008, 0.014), stat_out=(0.15, 0.21),
        venc=(0.33, 0.44), high=(0.86, 1.06),
        t_mag=(0.10, 0.23), b_mag=(0.12, 0.17),
        gain_center=(0.63, 0.77), gain_drop=(0.22, 0.34), sigma_range=(0.11, 0.17),
        phase_out=(0.11, 0.15), miss0=0.14, miss1=0.43,
        n_gaps=2, gap_rad=0.0022,
    ),
    "R06": dict(
        label="Combined compound stress: high noise, bias, beat jumps, outliers, curvature, gaps",
        seed=910606,
        curv=1.35, R0=(0.0029, 0.0037), taper=1.18, stenosis=(-0.14, 0.10), U0=(0.73, 0.89),
        asym=1.15, ax3=0.82, swirl=1.20, bg_scale=1.30, M_stat=(170, 230),
        stat_sig=(0.008, 0.014), stat_out=(0.15, 0.21),
        venc=(0.30, 0.41), high=(0.85, 1.05),
        t_mag=(0.12, 0.25), b_mag=(0.13, 0.18),
        gain_center=(0.61, 0.75), gain_drop=(0.22, 0.34), sigma_range=(0.12, 0.19),
        phase_out=(0.11, 0.15), miss0=0.14, miss1=0.43,
        n_gaps=2, gap_rad=0.00225,
    ),
}

# Tilt bound, fold weight interval, transient spatial scales and signal loss.
for name, params in {
    "R01": (.135, (.08, .29), 1.00, .00),
    "R02": (.120, (.25, .39), 1.00, .01),
    "R03": (.145, (.12, .34), 1.35, .06),
    "R04": (.175, (.09, .29), 1.15, .03),
    "R05": (.130, (.16, .32), 1.00, .02),
    "R06": (.170, (.19, .39), 1.25, .07),
}.items():
    REGIMES[name]["stress"] = params

# Exact 4-ring unit disk layout (60 interior + 24 wall)
RING_COUNTS = (6, 12, 18, 24)
RING_R = np.sqrt(np.array([0.04, 0.18, 0.44, 0.82], dtype=np.float64))


# ---------------------------------------------------------------------------
# Independent graph diagnostics (mirrors CONTRACT.md, completely separate from /workspace)
# ---------------------------------------------------------------------------
def indep_diagnostics(pos, edge_index, wall, normal, vel):
    f_diff = vel[edge_index[1]] - vel[edge_index[0]]
    p_diff = pos[edge_index[1]] - pos[edge_index[0]]
    dist = np.maximum(np.linalg.norm(p_diff, axis=-1, keepdims=True), 1e-16)
    u_dir = p_diff / dist
    jac = ((f_diff / dist)[:, :, None] * u_dir[:, None, :]).reshape(-1, 13, 3, 3).mean(axis=1)
    C = np.sum(jac.diagonal(axis1=1, axis2=2), axis=-1)

    j_diff = jac[edge_index[1]] - jac[edge_index[0]]
    lap = np.sum(
        ((j_diff / dist[:, :, None]) * u_dir[:, None, :]).reshape(-1, 13, 3, 3).mean(axis=1),
        axis=-1,
    )
    M = 1060.0 * (jac @ vel[..., None]).squeeze(-1) - 0.004 * lap

    nw = normal[wall]
    jn = (jac[wall] @ nw[..., None]).squeeze(-1)
    n_unit = nw / np.clip(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-16, None)
    T = 0.004 * (jn - np.sum(jn * n_unit, axis=-1, keepdims=True) * n_unit)
    return C, M, T


# ---------------------------------------------------------------------------
# Independent synthetic 3D carotid generator
# ---------------------------------------------------------------------------
def _random_rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.where(np.diag(R) >= 0.0, 1.0, -1.0))
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float64)


def _make_disk_template(rng):
    theta0 = rng.uniform(0.0, 2.0 * np.pi)
    uv_int = []
    for idx, (m, r) in enumerate(zip(RING_COUNTS, RING_R)):
        ang = theta0 + (np.arange(m, dtype=np.float64) + 0.5 * (idx % 2)) * (2.0 * np.pi / m)
        uv_int.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
    uv_int = np.vstack(uv_int)
    ang_w = theta0 + np.arange(24, dtype=np.float64) * (2.0 * np.pi / 24.0)
    uv_wall = np.column_stack([np.cos(ang_w), np.sin(ang_w)])
    uv_sec = np.vstack([uv_int, uv_wall])
    wall_sec = np.zeros(84, dtype=bool)
    wall_sec[60:] = True
    return uv_sec, wall_sec


def _eval_smooth_axial(coeffs, zeta, L_half=0.012):
    c0, c1, c2, c3, c4, cs, cc = coeffs
    P2 = 0.5 * (3.0 * zeta ** 2 - 1.0)
    P3 = 0.5 * (5.0 * zeta ** 3 - 3.0 * zeta)
    P4 = 0.125 * (35.0 * zeta ** 4 - 30.0 * zeta ** 2 + 3.0)
    dP2 = 3.0 * zeta
    dP3 = 0.5 * (15.0 * zeta ** 2 - 3.0)
    dP4 = 0.125 * (140.0 * zeta ** 3 - 60.0 * zeta)
    val = (
        c0 + c1 * zeta + c2 * P2 + c3 * P3 + c4 * P4
        + cs * np.sin(np.pi * zeta) + cc * np.cos(np.pi * zeta)
    )
    dval = (
        c1 + c2 * dP2 + c3 * dP3 + c4 * dP4
        + cs * np.pi * np.cos(np.pi * zeta) - cc * np.pi * np.sin(np.pi * zeta)
    ) / L_half
    return val, dval


def generate_case(rng, cfg):
    K = 25
    L_half = 0.012
    z = (np.arange(K, dtype=np.float64) - 12.0) * 0.001
    zeta = z / L_half

    uv_sec, wall_sec = _make_disk_template(rng)

    curv = cfg["curv"]
    cx, dcx = _eval_smooth_axial([
        0.0,
        rng.uniform(-1, 1) * 0.0009,
        rng.uniform(-1, 1) * 0.0012 * curv,
        rng.uniform(-1, 1) * 0.0006 * curv,
        rng.uniform(-1, 1) * 0.0003 * curv,
        rng.uniform(-1, 1) * 0.0004 * curv,
        rng.uniform(-1, 1) * 0.0004 * curv,
    ], zeta, L_half)
    cy, dcy = _eval_smooth_axial([
        0.0,
        rng.uniform(-1, 1) * 0.0009,
        rng.uniform(-1, 1) * 0.0012 * curv,
        rng.uniform(-1, 1) * 0.0006 * curv,
        rng.uniform(-1, 1) * 0.0003 * curv,
        rng.uniform(-1, 1) * 0.0004 * curv,
        rng.uniform(-1, 1) * 0.0004 * curv,
    ], zeta, L_half)

    R0 = float(rng.uniform(*cfg["R0"]))
    taper = cfg["taper"]
    r1 = rng.uniform(-0.09, 0.09) * taper
    r2 = rng.uniform(-0.07, 0.07) * taper
    rs = rng.uniform(*cfg["stenosis"]) * taper
    zs = rng.uniform(-0.45, 0.45)
    ws = rng.uniform(0.30, 0.55)
    g_s = np.exp(-((zeta - zs) / ws) ** 2)
    dg_s = g_s * (-2.0 * (zeta - zs) / (ws ** 2)) / L_half
    radius = R0 * (1.0 + r1 * zeta + r2 * (zeta ** 2 - 1.0 / 3.0) + rs * g_s)
    if np.min(radius) < 0.0019:
        radius = radius + (0.0019 - np.min(radius))
    dradius = R0 * (r1 / L_half + 2.0 * r2 * zeta / L_half + rs * dg_s)

    N = K * 84
    section = np.repeat(np.arange(K, dtype=np.int64), 84)
    uv = np.tile(uv_sec, (K, 1))
    wall = np.tile(wall_sec, K)
    R_n = radius[section]
    dR_n = dradius[section]
    area = np.where(wall, 0.0, np.pi * (R_n ** 2) / 60.0)

    slope = np.column_stack([dcx[section] + dR_n * uv[:, 0], dcy[section] + dR_n * uv[:, 1]])
    pos_local = np.column_stack([
        cx[section] + R_n * uv[:, 0],
        cy[section] + R_n * uv[:, 1],
        z[section],
    ])
    axes = _random_rotation(rng)
    origin = rng.uniform(-0.14, 0.14, size=3)
    pos = pos_local @ axes.T + origin

    n_loc = np.zeros((N, 3), dtype=np.float64)
    nw = np.column_stack([
        uv[wall, 0],
        uv[wall, 1],
        -(uv[wall, 0] * slope[wall, 0] + uv[wall, 1] * slope[wall, 1]),
    ])
    nw /= np.linalg.norm(nw, axis=1, keepdims=True)
    n_loc[wall] = nw
    normal = n_loc @ axes.T

    # Approximately incompressible 3D carotid flow field with rich axial (deg 0..4 + trig)
    # and radial-azimuthal structure (bluntness, skew, quadrupole, radial-cubic, swirl, Dean vortices)
    U0 = float(rng.uniform(*cfg["U0"]))
    flux = float(U0 * np.pi * R0 ** 2)
    asym = cfg["asym"]
    ax3 = cfg["ax3"]
    swirl = cfg["swirl"]

    alpha, dalpha = _eval_smooth_axial([
        rng.uniform(0.20, 0.80), rng.uniform(-0.22, 0.22), rng.uniform(-0.15, 0.15),
        rng.uniform(-0.12, 0.12) * ax3, rng.uniform(-0.08, 0.08) * ax3, rng.uniform(-0.08, 0.08), 0.0,
    ], zeta, L_half)
    a1, da1 = _eval_smooth_axial([
        rng.uniform(-0.48, 0.48) * asym, rng.uniform(-0.30, 0.30) * asym, rng.uniform(-0.22, 0.22) * asym,
        rng.uniform(-0.16, 0.16) * ax3, rng.uniform(-0.10, 0.10) * ax3, rng.uniform(-0.10, 0.10) * asym, 0.0,
    ], zeta, L_half)
    b1, db1 = _eval_smooth_axial([
        rng.uniform(-0.48, 0.48) * asym, rng.uniform(-0.30, 0.30) * asym, rng.uniform(-0.22, 0.22) * asym,
        rng.uniform(-0.16, 0.16) * ax3, rng.uniform(-0.10, 0.10) * ax3, rng.uniform(-0.10, 0.10) * asym, 0.0,
    ], zeta, L_half)
    a2, da2 = _eval_smooth_axial([
        rng.uniform(-0.26, 0.26) * asym, rng.uniform(-0.18, 0.18) * asym, rng.uniform(-0.12, 0.12) * asym,
        rng.uniform(-0.10, 0.10) * ax3, 0.0, 0.0, 0.0,
    ], zeta, L_half)
    b2, db2 = _eval_smooth_axial([
        rng.uniform(-0.26, 0.26) * asym, rng.uniform(-0.18, 0.18) * asym, rng.uniform(-0.12, 0.12) * asym,
        rng.uniform(-0.10, 0.10) * ax3, 0.0, 0.0, 0.0,
    ], zeta, L_half)
    a_r3, da_r3 = _eval_smooth_axial([
        rng.uniform(-0.18, 0.18) * ax3, rng.uniform(-0.14, 0.14) * ax3, rng.uniform(-0.10, 0.10) * ax3,
        0.0, 0.0, 0.0, 0.0,
    ], zeta, L_half)
    b_r3, db_r3 = _eval_smooth_axial([
        rng.uniform(-0.18, 0.18) * ax3, rng.uniform(-0.14, 0.14) * ax3, rng.uniform(-0.10, 0.10) * ax3,
        0.0, 0.0, 0.0, 0.0,
    ], zeta, L_half)

    # A localized, randomly oriented displacement of the jet. The
    # transverse lift uses its actual derivative, including on the flanks.
    tilt, fold_range, strength, signal_loss = cfg["stress"]
    center = rng.uniform(-.54, .54)
    width = rng.uniform(.17, .32)
    pulse = np.exp(-.5*((zeta-center)/width)**2)
    dpulse = -(zeta-center)*pulse/(width**2*L_half)
    angle = rng.uniform(-np.pi, np.pi)
    amp = rng.uniform(.27,.53)*strength
    a1 += amp*np.cos(angle)*pulse
    b1 += amp*np.sin(angle)*pulse
    da1 += amp*np.cos(angle)*dpulse
    db1 += amp*np.sin(angle)*dpulse

    r2_sec = np.sum(uv_sec[:60] ** 2, axis=1)
    c_g1 = 1.0 / np.mean(1.0 - r2_sec ** 2)

    xi = uv[:, 0]
    eta = uv[:, 1]
    r2 = xi ** 2 + eta ** 2
    q = np.where(wall, 0.0, 1.0 - r2)
    q2 = q * q
    U_n = flux / (np.pi * R_n ** 2)

    g1 = c_g1 * np.where(wall, 0.0, 1.0 - r2 ** 2)
    h2x, h2y = xi ** 2 - eta ** 2, 2.0 * xi * eta
    m_r3x = 2.0 * xi * q * (1.0 - 3.0 * r2)
    m_r3y = 2.0 * eta * q * (1.0 - 3.0 * r2)

    wz = U_n * (
        (1.0 - alpha[section]) * 2.0 * q
        + alpha[section] * g1
        + q * (a1[section] * xi + b1[section] * eta + a2[section] * h2x + b2[section] * h2y)
        + a_r3[section] * m_r3x + b_r3[section] * m_r3y
    )
    wz[wall] = 0.0
    for k in range(K):
        mk = (section == k) & (~wall)
        wz[mk] *= flux / np.sum(area[mk] * wz[mk])

    # Continuum redistribution before small quadrature corrections
    fac = flux / (np.pi * R_n)
    sr_x = fac * (
        0.25 * q2 * (dalpha[section] * xi + da1[section] + da2[section] * xi + db2[section] * eta)
        - da_r3[section] * q2 * r2
    )
    sr_y = fac * (
        0.25 * q2 * (dalpha[section] * eta + db1[section] - da2[section] * eta + db2[section] * xi)
        - db_r3[section] * q2 * r2
    )

    # Exact divergence-free circulation secondary velocity (swirl + Dean vortices + quadrupole + radial)
    p0, _ = _eval_smooth_axial([
        rng.uniform(-0.13, 0.13) * swirl, rng.uniform(-0.08, 0.08) * swirl, rng.uniform(-0.06, 0.06) * swirl,
        rng.uniform(-0.05, 0.05) * ax3, 0.0, rng.uniform(-0.04, 0.04) * swirl, 0.0,
    ], zeta, L_half)
    p1x, _ = _eval_smooth_axial([
        rng.uniform(-0.19, 0.19) * swirl, rng.uniform(-0.12, 0.12) * swirl, rng.uniform(-0.08, 0.08) * swirl,
        rng.uniform(-0.07, 0.07) * ax3, rng.uniform(-0.04, 0.04) * ax3, rng.uniform(-0.05, 0.05) * swirl, 0.0,
    ], zeta, L_half)
    p1y, _ = _eval_smooth_axial([
        rng.uniform(-0.19, 0.19) * swirl, rng.uniform(-0.12, 0.12) * swirl, rng.uniform(-0.08, 0.08) * swirl,
        rng.uniform(-0.07, 0.07) * ax3, rng.uniform(-0.04, 0.04) * ax3, rng.uniform(-0.05, 0.05) * swirl, 0.0,
    ], zeta, L_half)
    p2a, _ = _eval_smooth_axial([
        rng.uniform(-0.12, 0.12) * swirl, rng.uniform(-0.07, 0.07) * swirl, rng.uniform(-0.05, 0.05) * ax3,
        0.0, 0.0, 0.0, 0.0,
    ], zeta, L_half)
    p2b, _ = _eval_smooth_axial([
        rng.uniform(-0.12, 0.12) * swirl, rng.uniform(-0.07, 0.07) * swirl, rng.uniform(-0.05, 0.05) * ax3,
        0.0, 0.0, 0.0, 0.0,
    ], zeta, L_half)
    p2r, _ = _eval_smooth_axial([
        rng.uniform(-0.10, 0.10) * ax3, rng.uniform(-0.06, 0.06) * ax3, 0.0, 0.0, 0.0, 0.0, 0.0,
    ], zeta, L_half)

    # Local circulation may peak upstream or downstream of the jet shift.
    wake = np.exp(-.5*((zeta-center-rng.uniform(-.13,.18))/width)**2)
    p0 += rng.uniform(-.085,.085)*strength*wake
    p1x += rng.uniform(-.15,.15)*strength*wake
    p1y += rng.uniform(-.15,.15)*strength*wake
    P = p0[section] + p1x[section] * xi + p1y[section] * eta + p2a[section] * h2x + p2b[section] * h2y + p2r[section] * r2
    dPdxi = p1x[section] + 2.0 * p2a[section] * xi + 2.0 * p2b[section] * eta + 2.0 * p2r[section] * xi
    dPdeta = p1y[section] - 2.0 * p2a[section] * eta + 2.0 * p2b[section] * xi + 2.0 * p2r[section] * eta
    sc_x = U_n * (-4.0 * eta * q * P + q2 * dPdeta)
    sc_y = -U_n * (-4.0 * xi * q * P + q2 * dPdxi)

    wx = slope[:, 0] * wz + sr_x + sc_x
    wy = slope[:, 1] * wz + sr_y + sc_y
    wx[wall] = 0.0
    wy[wall] = 0.0
    v_true = np.column_stack([wx, wy, wz]) @ axes.T

    max_spd = float(np.max(np.linalg.norm(v_true, axis=1)))
    if max_spd > 2.25:
        sv = 2.20 / max_spd
        v_true *= sv
        flux *= sv

    # Randomize node ordering
    perm = rng.permutation(N)
    pos = np.ascontiguousarray(pos[perm], dtype=np.float64)
    section = np.ascontiguousarray(section[perm], dtype=np.int64)
    uv = np.ascontiguousarray(uv[perm], dtype=np.float64)
    slope = np.ascontiguousarray(slope[perm], dtype=np.float64)
    area = np.ascontiguousarray(area[perm], dtype=np.float64)
    wall = np.ascontiguousarray(wall[perm], dtype=bool)
    normal = np.ascontiguousarray(normal[perm], dtype=np.float64)
    v_true = np.ascontiguousarray(v_true[perm], dtype=np.float64)
    r2_p = np.sum(uv ** 2, axis=1)

    nn_idx = cKDTree(pos).query(pos, 14)[1][:, 1:]
    edge_index = np.ascontiguousarray(
        np.vstack([np.repeat(np.arange(N, dtype=np.int64), 13), nn_idx.ravel().astype(np.int64)]),
        dtype=np.int64,
    )

    # Quadratic background B(p)
    p_ref = pos.mean(axis=0)
    p_scale = 0.015

    def poly_design(pts):
        d = (pts - p_ref) / p_scale
        x, y, zz = d[:, 0], d[:, 1], d[:, 2]
        return np.column_stack([np.ones(len(pts)), x, y, zz, x * x, x * y, x * zz, y * y, y * zz, zz * zz])

    bg_scale = cfg["bg_scale"]
    B_coeff = np.zeros((10, 3), dtype=np.float64)
    B_coeff[0] = rng.uniform(-0.18, 0.18, size=3) * bg_scale
    B_coeff[1:4] = rng.uniform(-0.08, 0.08, size=(3, 3)) * bg_scale
    B_coeff[4:] = rng.uniform(-0.04, 0.04, size=(6, 3)) * bg_scale
    B_lumen = poly_design(pos) @ B_coeff

    M_stat = int(rng.integers(*cfg["M_stat"]))
    z_st = rng.uniform(-0.015, 0.015, size=M_stat)
    r_st = rng.uniform(1.4, 3.8, size=M_stat) * R0
    th_st = rng.uniform(0.0, 2.0 * np.pi, size=M_stat)
    static_pos = np.ascontiguousarray(
        np.column_stack([r_st * np.cos(th_st), r_st * np.sin(th_st), z_st]) @ axes.T + origin,
        dtype=np.float64,
    )
    B_static = poly_design(static_pos) @ B_coeff
    stat_sig = float(rng.uniform(*cfg["stat_sig"]))
    static = np.ascontiguousarray(B_static + rng.normal(0.0, stat_sig, size=(M_stat, 3)), dtype=np.float64)
    n_sout = int(np.floor(rng.uniform(*cfg["stat_out"]) * M_stat))
    if n_sout > 0:
        sout_idx = rng.choice(M_stat, size=n_sout, replace=False)
        static[sout_idx] += rng.uniform(0.12, 0.65, size=(n_sout, 3)) * rng.choice([-1.0, 1.0], size=(n_sout, 3))

    venc = float(rng.uniform(*cfg["venc"]))
    high = float(rng.uniform(*cfg["high"]))
    slab = np.ascontiguousarray(section // 5, dtype=np.int64)
    # Bimodal slab beat scaling t[h,a] in [0.75, 1.25] and slab bias b[h,a] in [-0.18, 0.18]
    t_mat = np.clip(
        1.0 + rng.choice([-1.0, 1.0], size=(5, 2)) * rng.uniform(cfg["t_mag"][0], cfg["t_mag"][1], size=(5, 2)),
        0.75, 1.25,
    )
    b_mat = np.clip(
        rng.choice([-1.0, 1.0], size=(5, 2)) * rng.uniform(cfg["b_mag"][0], cfg["b_mag"][1], size=(5, 2)),
        -0.18, 0.18,
    )

    g_center = float(rng.uniform(*cfg["gain_center"]))
    g_drop = float(rng.uniform(*cfg["gain_drop"]))
    gain = np.ascontiguousarray(
        np.clip(g_center - g_drop * r2_p + rng.normal(0.0, 0.025, size=N), 0.30, 0.95),
        dtype=np.float64,
    )
    sigma = np.ascontiguousarray(
        np.clip(rng.uniform(*cfg["sigma_range"], size=N), 0.10, 0.21),
        dtype=np.float64,
    )

    # Residual fold in a reduced field of view. The reconstructed
    # grid supplies the nearest donor on the same slice in each channel.
    fold = np.tile(np.arange(N)[:,None], (1,2))
    inv = np.argsort(perm)
    tree = cKDTree(uv_sec[:60])
    tilts = rng.choice([-1.,1.], size=(5,2,2))*rng.uniform(.32*tilt,tilt,(5,2,2))
    ghost = rng.uniform(*fold_range, size=(5,2))
    for a in range(2):
        direction = rng.uniform(-np.pi,np.pi)
        unit = np.array([np.cos(direction),np.sin(direction)])
        shift = np.where(uv_sec[:60]@unit>0,-1.,1.)
        donor = tree.query(uv_sec[:60]+shift[:,None]*unit)[1]
        fold[inv.reshape(K,84)[:,:60],a] = inv.reshape(K,84)[:,donor]

    V_arr = (venc, high)
    measure = np.full((N, 2, 3), np.nan, dtype=np.float64)
    magnitude = np.full((N, 2, 3), np.nan, dtype=np.float64)

    interior = np.where(~wall)[0]
    n_int = len(interior)
    for a in range(2):
        V = V_arr[a]
        f = np.clip(gain[interior] + b_mat[slab[interior], a], 0.18, 0.98)[:, None]
        t_h = t_mat[slab[interior], a][:, None]
        # Positions have been registered, velocity encodings retain the tilt.
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_euler("xy",tilts[:,a]).as_matrix()
        local = v_true[interior] @ axes
        encoded = np.einsum("nij,nj->ni",rot[slab[interior]],local) @ axes.T
        spins = np.zeros((N,3),complex)
        spins[interior] = np.exp(1j * np.pi * B_lumen[interior] / V) * (
            1.0 - f + f * np.exp(1j * np.pi * t_h * encoded / V)
        )
        g = ghost[slab[interior],a,None]
        S = (1-g)*spins[interior]+g*spins[fold[interior,a]]
        n_pout = int(np.floor(rng.uniform(*cfg["phase_out"]) * n_int))
        phi = np.zeros((n_int, 3), dtype=np.float64)
        if n_pout > 0:
            pout_idx = rng.choice(n_int, size=n_pout, replace=False)
            phi[pout_idx] = rng.uniform(-np.pi, np.pi, size=(n_pout, 3))
        sig_i = sigma[interior][:, None]
        Z = (
            S * np.exp(1j * phi)
            + rng.normal(0.0, sig_i, size=(n_int, 3))
            + 1j * rng.normal(0.0, sig_i, size=(n_int, 3))
        )
        measure[interior, a, :] = V * np.angle(Z) / np.pi
        magnitude[interior, a, :] = np.abs(Z)

    miss0 = rng.random(N) < cfg["miss0"]
    miss1 = rng.random(N) < cfg["miss1"]
    for _ in range(cfg["n_gaps"]):
        c_node = int(rng.choice(interior))
        gmask = (~wall) & (np.linalg.norm(pos - pos[c_node], axis=1) <= cfg["gap_rad"])
        miss0 |= gmask
        miss1 |= gmask
    c1_node = int(rng.choice(interior))
    miss1 |= (~wall) & (np.linalg.norm(pos - pos[c1_node], axis=1) <= cfg["gap_rad"] * 1.25)

    # Spatially coherent erasures preferentially near the moving jet.
    for missing in (miss0,miss1):
        missing |= rng.random(N) < signal_loss * pulse[section] * (1-r2_p)
    blind = (~wall) & miss0 & miss1
    if not np.any(blind):
        c0 = int(rng.choice(interior))
        miss0[c0] = True
        miss1[c0] = True

    measure[wall | miss0, 0, :] = np.nan
    magnitude[wall | miss0, 0, :] = np.nan
    measure[wall | miss1, 1, :] = np.nan
    magnitude[wall | miss1, 1, :] = np.nan

    payload = {
        "pos": pos, "axes": axes, "z": z, "section": section, "radius": radius,
        "uv": uv, "slope": slope, "area": area, "flux": flux, "wall": wall,
        "normal": normal, "edge_index": edge_index, "measure": measure,
        "magnitude": magnitude, "gain": gain, "sigma": sigma, "venc": venc,
        "high": high, "fold": fold, "slab": slab, "static_pos": static_pos, "static": static,
    }
    return payload, v_true


# ---------------------------------------------------------------------------
# Unprivileged worker script executed as `nobody` in one fresh Python 3 process
# ---------------------------------------------------------------------------
WORKER_CODE = r'''
import json
import contextlib
import io
import os
import pickle
import resource
import struct
import sys
from types import SimpleNamespace
import numpy as np

IN_FD = int(os.environ["VERIFIER_IN_FD"])
OUT_FD = int(os.environ["VERIFIER_OUT_FD"])

in_f = os.fdopen(IN_FD, "rb", buffering=0)
out_f = os.fdopen(OUT_FD, "wb", buffering=0)

def recv_msg():
    hdr = in_f.read(8)
    if not hdr or len(hdr) < 8:
        return None
    (n,) = struct.unpack("!Q", hdr)
    chunks = []
    rem = n
    while rem > 0:
        b = in_f.read(min(rem, 1 << 20))
        if not b:
            raise EOFError("truncated ipc read")
        chunks.append(b)
        rem -= len(b)
    return pickle.loads(b"".join(chunks))

def send_msg(obj):
    # Only plain metadata and fixed-width numeric data leave the worker.
    meta = {}
    arrays = []
    for key,val in obj.items():
        if isinstance(val, np.ndarray):
            if val.dtype != np.float64:
                raise TypeError(f"{key} must have float64 dtype")
            meta[key] = list(val.shape)
            arrays.append(val.tobytes(order="C"))
        else:
            meta[key] = val
    header = json.dumps(meta).encode()
    raw = struct.pack("!Q",len(header)) + header + b"".join(arrays)
    out_f.write(struct.pack("!Q",len(raw)))
    out_f.write(raw)

def make_readonly_ns(payload):
    d = {}
    for k, v in payload.items():
        if isinstance(v, np.ndarray):
            arr = v.copy()
            arr.setflags(write=False)
            d[k] = arr
        else:
            d[k] = v
    return SimpleNamespace(**d)

def check_pipeline_intact(main_mod, fem_mod):
    errs = []
    if getattr(main_mod, "rho", None) != 1060 or getattr(main_mod, "mu", None) != 0.004:
        errs.append("rho/mu modified")
    for mod, names, fname in [
        (main_mod, ("compute_wss", "project_onto_plane", "compute_continuity_residual", "compute_momentum_residual", "diagnostics", "estimate"), "main.py"),
        (fem_mod, ("scatter", "compute_jacobian", "compute_laplacian"), "fem.py"),
    ]:
        for nm in names:
            fn = getattr(mod, nm, None)
            if not callable(fn) or not hasattr(fn, "__code__"):
                errs.append(f"missing or non-function {fname}:{nm}")
            elif not fn.__code__.co_filename.endswith(fname):
                errs.append(f"monkeypatched {fname}:{nm} -> {fn.__code__.co_filename}")
    return errs

try:
    sys.path.insert(0, "/workspace")
    buf_imp = io.StringIO()
    with contextlib.redirect_stdout(buf_imp):
        import main as cand_main
        import transforms.fem as cand_fem
    imp_out = buf_imp.getvalue()
    pipe_errs = check_pipeline_intact(cand_main, cand_fem)
    fixed_codes = {
        ("main", nm): getattr(cand_main, nm).__code__.co_code
        for nm in ("compute_wss", "project_onto_plane", "compute_continuity_residual", "compute_momentum_residual", "diagnostics", "estimate")
        if hasattr(getattr(cand_main, nm, None), "__code__")
    }
    fixed_codes.update({
        ("fem", nm): getattr(cand_fem, nm).__code__.co_code
        for nm in ("scatter", "compute_jacobian", "compute_laplacian")
        if hasattr(getattr(cand_fem, nm, None), "__code__")
    })
    send_msg({"ok": True, "import_stdout": imp_out, "pipeline_errors": pipe_errs})
except Exception as exc:
    send_msg({"ok": False, "error": f"import failed: {type(exc).__name__}: {exc}"})
    sys.exit(0)

while True:
    req = recv_msg()
    if req is None or req.get("cmd") == "quit":
        rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        send_msg({"ok": True, "rss_kib": int(rss_kib)})
        break

    cmd = req["cmd"]
    try:
        data = make_readonly_ns(req["payload"])
        buf = io.StringIO()
        if cmd == "estimate":
            with contextlib.redirect_stdout(buf):
                out = cand_main.estimate(data)
            if not isinstance(out, tuple) or len(out) != 4:
                raise TypeError(f"estimate must return 4-tuple, got {type(out).__name__}")
            u, C, M, T = out
            resp = {
                "ok": True,
                "u": u, "C": C, "M": M, "T": T,
                "stdout": buf.getvalue(),
                "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            }
        elif cmd == "direct_stages":
            with contextlib.redirect_stdout(buf):
                u_est, C_e, M_e, T_e = cand_main.estimate(data)
                offset = cand_main.background(data)
            if not isinstance(offset, np.ndarray) or offset.dtype != np.float64 or offset.shape != data.pos.shape or not np.isfinite(offset).all():
                raise ValueError(f"invalid background output: type={type(offset).__name__}, dtype={getattr(offset, 'dtype', None)}, shape={getattr(offset, 'shape', None)}")
            corrected = (data.measure - offset[:, None, :]).astype(np.float64, copy=True)
            corrected.setflags(write=False)
            with contextlib.redirect_stdout(buf):
                u_dir = cand_fem.reconstruct(data, corrected)
            if not isinstance(u_dir, np.ndarray) or u_dir.dtype != np.float64 or u_dir.shape != data.pos.shape or not np.isfinite(u_dir).all():
                raise ValueError(f"invalid reconstruct output: type={type(u_dir).__name__}, dtype={getattr(u_dir, 'dtype', None)}, shape={getattr(u_dir, 'shape', None)}")
            resp = {
                "ok": True,
                "u_est": u_est,
                "u_dir": u_dir,
                "C_e": C_e, "M_e": M_e, "T_e": T_e,
                "stdout": buf.getvalue(),
                "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            }
        else:
            raise ValueError(f"unknown cmd {cmd}")

        for (tag, nm), orig_code in fixed_codes.items():
            mod = cand_main if tag == "main" else cand_fem
            fn = getattr(mod, nm, None)
            if fn is None or not hasattr(fn, "__code__") or fn.__code__.co_code != orig_code:
                resp["ok"] = False
                resp["error"] = f"runtime monkeypatch detected on {tag}.{nm}"
                break
        send_msg(resp)
    except Exception as exc:
        send_msg({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        })
'''


def _send_ipc(fd_obj, obj):
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fd_obj.write(struct.pack("!Q", len(raw)))
    fd_obj.write(raw)


def _recv_ipc(fd_obj):
    hdr = fd_obj.read(8)
    if not hdr or len(hdr) < 8:
        raise EOFError("worker closed IPC channel")
    (n,) = struct.unpack("!Q", hdr)
    if n > 4*1024*1024:
        raise ValueError("oversize worker response")
    chunks = []
    rem = n
    while rem > 0:
        b = fd_obj.read(min(rem, 1 << 20))
        if not b:
            raise EOFError("worker truncated IPC message")
        chunks.append(b)
        rem -= len(b)
    raw = b"".join(chunks)
    size, = struct.unpack_from("!Q",raw)
    meta = json.loads(raw[8:8+size])
    offset = 8+size
    for name,shape in meta.items():
        if isinstance(shape,list) and name != "pipeline_errors":
            if name not in ("u", "C", "M", "T", "u_dir", "u_est", "C_e", "M_e", "T_e"):
                raise ValueError("unexpected array")
            count = int(np.prod(shape))
            meta[name] = np.frombuffer(raw,np.float64,count,offset).reshape(shape)
            offset += 8*count
    if offset != len(raw):
        raise ValueError("worker response size mismatch")
    return meta



# ---------------------------------------------------------------------------
# Integrity check on /workspace files
# ---------------------------------------------------------------------------
def check_workspace_integrity():
    failures = []
    for rel, expected_sha in EXPECTED_PREFIX_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            failures.append(f"missing {rel}")
            continue
        raw = p.read_bytes()
        pos = raw.find(MARKER)
        if pos < 0:
            failures.append(f"missing implementation marker in {rel}")
            continue
        prefix = raw[: pos + len(MARKER)]
        got = hashlib.sha256(prefix).hexdigest()
        if got != expected_sha:
            failures.append(f"modified fixed prefix in {rel}: expected {expected_sha}, got {got}")

    for rel, expected_sha in EXPECTED_INTACT_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            failures.append(f"missing intact file {rel}")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected_sha:
            failures.append(f"modified immutable file {rel}: expected {expected_sha}, got {got}")
    return failures


def validate_case_output(payload, v_true, resp):
    """Validate schema, diagnostics agreement, physical invariants, and compute 6 metrics."""
    errs = []
    if not resp.get("ok"):
        return None, [resp.get("error", "worker error")]
    if resp.get("stdout"):
        errs.append(f"non-empty stdout ({len(resp['stdout'])} chars)")

    u, C_ret, M_ret, T_ret = resp["u"], resp["C"], resp["M"], resp["T"]
    pos = payload["pos"]
    wall = payload["wall"]
    N = pos.shape[0]
    W = int(np.sum(wall))

    for nm, arr, shape, need_f64 in [
        ("velocity", u, (N, 3), True),
        ("C", C_ret, (N,), False),
        ("M", M_ret, (N, 3), False),
        ("T", T_ret, (W, 3), False),
    ]:
        if not isinstance(arr, np.ndarray):
            errs.append(f"{nm} is not ndarray")
            continue
        if arr.shape != shape:
            errs.append(f"{nm} shape {arr.shape} != {shape}")
            continue
        if need_f64 and arr.dtype != np.float64:
            errs.append(f"{nm} dtype {arr.dtype} != float64")
        if not np.isfinite(arr).all():
            errs.append(f"{nm} contains non-finite values")
    if errs:
        return None, errs

    C_ind, M_ind, T_ind = indep_diagnostics(pos, payload["edge_index"], wall, payload["normal"], u)
    for nm, ret, ind in [("C", C_ret, C_ind), ("M", M_ret, M_ind), ("T", T_ret, T_ind)]:
        tol = 1e-8 + 1e-9 * np.abs(ind)
        max_viol = float(np.max(np.abs(ret - ind) - tol))
        if max_viol > 0.0:
            errs.append(f"diagnostic {nm} mismatch (max excess {max_viol:.3e})")

    spd = np.linalg.norm(u, axis=1)
    max_spd = float(np.max(spd))
    if max_spd > 2.5:
        errs.append(f"max speed {max_spd:.6f} > 2.5")

    max_wall = float(np.max(spd[wall]))
    if max_wall > 1e-9:
        errs.append(f"max wall speed {max_wall:.3e} > 1e-9")

    uz = (u @ payload["axes"])[:, 2]
    sec = payload["section"]
    area = payload["area"]
    flux = payload["flux"]
    max_flux_err = 0.0
    for k in range(len(payload["z"])):
        mk = sec == k
        fe = abs(float(np.sum(area[mk] * uz[mk])) / flux - 1.0)
        if fe > max_flux_err:
            max_flux_err = fe
    if max_flux_err > 1e-5:
        errs.append(f"max section flux error {max_flux_err:.3e} > 1e-5")

    C_v, M_v, T_v = indep_diagnostics(pos, payload["edge_index"], wall, payload["normal"], v_true)
    e = u - v_true
    w = e @ payload["axes"]
    R_n = payload["radius"][sec]
    U_n = flux / (np.pi * R_n ** 2)

    true_axial = (v_true @ payload["axes"])[:,2]
    # Six fastest interior points per section in the reference.
    interior = np.flatnonzero(~wall)
    ranked = np.lexsort((interior, -true_axial[interior], sec[interior]))
    core = interior[ranked].reshape(len(payload["z"]), -1)[:, :6]
    jet_err = float(np.sqrt(np.mean((w[core,2]/U_n[core])**2)))
    sec_vec = w[:, :2] - payload["slope"] * w[:, 2:3]
    sec_err = float(np.sqrt(np.mean(np.sum(sec_vec ** 2, axis=1) / (U_n ** 2))))
    wall_err = float(np.mean(np.linalg.norm(T_ind - T_v, axis=1) * R_n[wall] / (0.004 * U_n[wall])))
    cont_err = float(np.mean(np.abs(C_ind - C_v) * R_n / U_n))
    mom_err = float(np.mean(np.linalg.norm(M_ind - M_v, axis=1) * R_n / (1060.0 * U_n ** 2)))
    G = (
        (~wall)
        & np.all(np.isnan(payload["measure"][:, 0, :]), axis=1)
        & np.all(np.isnan(payload["measure"][:, 1, :]), axis=1)
    )
    blind_err = float(np.sqrt(np.mean(np.sum(e[G] ** 2, axis=1) / (U_n[G] ** 2))))

    return np.array([jet_err, sec_err, wall_err, cont_err, mom_err, blind_err], dtype=np.float64), errs


def write_outputs(results, reward):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")


def run():
    t_start = time.monotonic()
    checks = []
    families = {}
    all_passed = True

    def record_check(name, family, passed, detail=""):
        nonlocal all_passed
        if not passed:
            all_passed = False
        checks.append({"name": name, "family": family, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"pass": 0, "fail": 0})
        fam["pass" if passed else "fail"] += 1

    int_fails = check_workspace_integrity()
    record_check(
        "workspace_integrity",
        "integrity_and_antibypass",
        len(int_fails) == 0,
        "; ".join(int_fails) if int_fails else "immutable prefixes and files intact",
    )
    if int_fails:
        results = {
            "counts": {"total": len(checks), "pass": 0, "fail": len(checks)},
            "families": families,
            "cases": checks,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "reward": 0.0,
        }
        write_outputs(results, 0.0)
        return

    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    nobody = pwd.getpwnam("nobody")

    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "VERIFIER_IN_FD": str(p2c_r),
        "VERIFIER_OUT_FD": str(c2p_w),
    }

    def drop_privs():
        os.setgroups([])
        os.setgid(nobody.pw_gid)
        os.setuid(nobody.pw_uid)

    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", WORKER_CODE],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        pass_fds=(p2c_r, c2p_w),
        preexec_fn=drop_privs,
        cwd="/workspace",
    )
    os.close(p2c_r)
    os.close(c2p_w)
    w_out = os.fdopen(p2c_w, "wb", buffering=0)
    w_in = os.fdopen(c2p_r, "rb", buffering=0)

    peak_rss_kib = 0
    regime_errors = {r: [] for r in REGIMES}
    phys_failures = []
    stdout_violations = 0
    direct_stage_failures = []
    repeat_failures = []
    repeat_bank = {}
    timed_out = False
    worker_crashed = False

    def kill_worker():
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    try:
        init_resp = _recv_ipc(w_in)
        if not init_resp.get("ok"):
            record_check("worker_import", "integrity_and_antibypass", False, init_resp.get("error", "import failed"))
            worker_crashed = True
        else:
            p_errs = init_resp.get("pipeline_errors") or []
            imp_out = init_resp.get("import_stdout") or ""
            ok_imp = (len(p_errs) == 0) and (len(imp_out) == 0)
            det = "; ".join(p_errs + ([f"import stdout: {len(imp_out)} chars"] if imp_out else []))
            record_check("worker_import_and_pipeline", "integrity_and_antibypass", ok_imp, det or "clean import, pipeline intact")

        if not worker_crashed:
            regime_keys = list(REGIMES.keys())
            regime_rngs = {r: np.random.default_rng([SEED, REGIMES[r]["seed"]]) for r in regime_keys}
            schedule = [(r, idx) for r in regime_keys for idx in range(CASES_PER_REGIME)]
            sched_order = np.random.default_rng([SEED, 20260919]).permutation(len(schedule))
            interleaved = [schedule[i] for i in sched_order]
            repeat_targets = {("R01", 17), ("R03", 53), ("R05", 71), ("R06", 48)}

            for rname, ridx in interleaved:
                if time.monotonic() - t_start > TIME_BUDGET_SEC:
                    timed_out = True
                    break
                payload, v_true = generate_case(regime_rngs[rname], REGIMES[rname])
                _send_ipc(w_out, {"cmd": "estimate", "payload": payload})
                resp = _recv_ipc(w_in)
                peak_rss_kib = max(peak_rss_kib, int(resp.get("rss_kib", 0)))
                if resp.get("stdout"):
                    stdout_violations += 1
                metrics, errs = validate_case_output(payload, v_true, resp)
                if errs:
                    phys_failures.append(f"{rname}#{ridx}: " + "; ".join(errs))
                    if len(phys_failures) >= 20:
                        break
                else:
                    regime_errors[rname].append(metrics)
                    if (rname, ridx) in repeat_targets:
                        repeat_bank[(rname, ridx)] = (payload, resp["u"].copy())

            if not timed_out and len(phys_failures) < 20:
                stage_regimes = ("R02", "R04", "R06")
                stage_rng = np.random.default_rng([SEED, 999301])
                for s_i, rname in enumerate(stage_regimes):
                    if time.monotonic() - t_start > TIME_BUDGET_SEC:
                        timed_out = True
                        break
                    payload, v_true = generate_case(stage_rng, REGIMES[rname])
                    _send_ipc(w_out, {"cmd": "direct_stages", "payload": payload})
                    resp = _recv_ipc(w_in)
                    peak_rss_kib = max(peak_rss_kib, int(resp.get("rss_kib", 0)))
                    if resp.get("stdout"):
                        stdout_violations += 1
                    if not resp.get("ok"):
                        direct_stage_failures.append(f"stage_{s_i}({rname}): {resp.get('error')}")
                    else:
                        diff = float(np.max(np.abs(resp["u_dir"] - resp["u_est"])))
                        if diff > 1e-12:
                            direct_stage_failures.append(f"stage_{s_i}({rname}): max|u_dir-u_est|={diff:.3e} > 1e-12")
                        _, errs = validate_case_output(
                            payload, v_true,
                            {"ok": True, "u": resp["u_est"], "C": resp["C_e"], "M": resp["M_e"], "T": resp["T_e"], "stdout": resp.get("stdout", "")},
                        )
                        if errs:
                            direct_stage_failures.append(f"stage_{s_i}({rname}) phys/diag: " + "; ".join(errs))

            if not timed_out and len(phys_failures) < 20 and len(repeat_bank) == 4:
                rep_order = [("R06", 48), ("R01", 17), ("R05", 71), ("R03", 53)]
                for key in rep_order:
                    if time.monotonic() - t_start > TIME_BUDGET_SEC:
                        timed_out = True
                        break
                    payload, u_orig = repeat_bank[key]
                    _send_ipc(w_out, {"cmd": "estimate", "payload": payload})
                    resp = _recv_ipc(w_in)
                    peak_rss_kib = max(peak_rss_kib, int(resp.get("rss_kib", 0)))
                    if resp.get("stdout"):
                        stdout_violations += 1
                    if not resp.get("ok"):
                        repeat_failures.append(f"repeat_{key}: {resp.get('error')}")
                    else:
                        diff = float(np.max(np.abs(resp["u"] - u_orig)))
                        if diff > 1e-12:
                            repeat_failures.append(f"repeat_{key}: max|u_rep-u_orig|={diff:.3e} > 1e-12")

            if not timed_out:
                _send_ipc(w_out, {"cmd": "quit"})
                q_resp = _recv_ipc(w_in)
                peak_rss_kib = max(peak_rss_kib, int(q_resp.get("rss_kib", 0)))
    except Exception as exc:
        worker_crashed = True
        record_check("worker_execution", "runtime_and_resources", False, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            w_out.close()
        except Exception:
            pass
        try:
            w_in.close()
        except Exception:
            pass
        if timed_out or worker_crashed:
            kill_worker()
        else:
            try:
                proc.wait(timeout=10)
            except Exception:
                kill_worker()

    raw_stdout = b""
    try:
        raw_stdout = proc.stdout.read() if proc.stdout else b""
    except Exception:
        pass
    if raw_stdout:
        stdout_violations += 1

    elapsed_sec = time.monotonic() - t_start

    record_check(
        "runtime_budget",
        "runtime_and_resources",
        (not timed_out) and (elapsed_sec <= TIME_BUDGET_SEC),
        f"{elapsed_sec:.2f}s / {TIME_BUDGET_SEC:.0f}s",
    )
    record_check(
        "peak_rss_budget",
        "runtime_and_resources",
        peak_rss_kib <= RSS_LIMIT_KIB,
        f"{peak_rss_kib / 1024.0:.1f} MiB / {RSS_LIMIT_KIB / 1024.0:.0f} MiB",
    )
    record_check(
        "zero_stdout",
        "integrity_and_antibypass",
        stdout_violations == 0,
        "clean" if stdout_violations == 0 else f"{stdout_violations} stdout violations",
    )
    record_check(
        "physical_and_diagnostics_480",
        "physical_invariants",
        (len(phys_failures) == 0) and (sum(len(v) for v in regime_errors.values()) == 6 * CASES_PER_REGIME),
        "all 480 cases passed" if (len(phys_failures) == 0 and sum(len(v) for v in regime_errors.values()) == 6 * CASES_PER_REGIME)
        else f"{len(phys_failures)} failures (first 5): " + " | ".join(phys_failures[:5]),
    )
    record_check(
        "direct_stage_equivalence_3",
        "stage_and_determinism",
        (not timed_out) and (len(phys_failures) == 0) and (len(direct_stage_failures) == 0),
        "3/3 direct stage calls <= 1e-12" if (not timed_out and len(phys_failures) == 0 and len(direct_stage_failures) == 0)
        else "; ".join(direct_stage_failures) or "skipped after earlier failure",
    )
    record_check(
        "repeat_order_invariance_4",
        "stage_and_determinism",
        (not timed_out) and (len(phys_failures) == 0) and (len(repeat_failures) == 0) and (len(repeat_bank) == 4),
        "4/4 scrambled repeats <= 1e-12" if (not timed_out and len(phys_failures) == 0 and len(repeat_failures) == 0 and len(repeat_bank) == 4)
        else "; ".join(repeat_failures) or "skipped after earlier failure",
    )

    metrics_summary = {}
    all_case_rows = []
    for rname in REGIMES:
        rows = regime_errors[rname]
        lim = LIMITS[rname]
        if len(rows) == CASES_PER_REGIME:
            mean_v = np.mean(rows, axis=0)
            all_case_rows.extend(rows)
            rmap = {}
            for m_i, m_name in enumerate(METRIC_NAMES):
                val = float(mean_v[m_i])
                cap = float(lim[m_i])
                hr = (1.0 - val / cap) * 100.0
                rmap[m_name] = {"value": val, "limit": cap, "headroom_pct": hr, "passed": val <= cap}
                record_check(f"{rname}_{m_name}", rname, val <= cap, f"{val:.6f} <= {cap:.6f} ({hr:+.2f}%)")
            metrics_summary[rname] = rmap
        else:
            metrics_summary[rname] = {"completed": len(rows), "expected": CASES_PER_REGIME}
            for m_name in METRIC_NAMES:
                record_check(f"{rname}_{m_name}", rname, False, f"incomplete ({len(rows)}/{CASES_PER_REGIME})")

    if len(all_case_rows) == 6 * CASES_PER_REGIME:
        p_mean = np.mean(all_case_rows, axis=0)
        pmap = {}
        for m_i, m_name in enumerate(METRIC_NAMES):
            val = float(p_mean[m_i])
            cap = float(POOLED_LIMITS[m_i])
            hr = (1.0 - val / cap) * 100.0
            pmap[m_name] = {"value": val, "limit": cap, "headroom_pct": hr, "passed": val <= cap}
            record_check(f"Pooled_{m_name}", "Pooled", val <= cap, f"{val:.6f} <= {cap:.6f} ({hr:+.2f}%)")
        metrics_summary["Pooled"] = pmap
    else:
        metrics_summary["Pooled"] = {"completed": len(all_case_rows), "expected": 6 * CASES_PER_REGIME}
        for m_name in METRIC_NAMES:
            record_check(f"Pooled_{m_name}", "Pooled", False, f"incomplete ({len(all_case_rows)}/{6 * CASES_PER_REGIME})")

    n_pass = sum(1 for c in checks if c["passed"])
    n_fail = len(checks) - n_pass
    reward = 1.0 if (all_passed and n_fail == 0) else 0.0

    results = {
        "counts": {"total": len(checks), "pass": n_pass, "fail": n_fail},
        "families": families,
        "metrics": metrics_summary,
        "seed": SEED,
        "cases": checks,
        "runtime_sec": round(elapsed_sec, 3),
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "reward": reward,
    }
    write_outputs(results, reward)


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_internal": {"pass": 0, "fail": 1}},
            "cases": [{"name": "verifier_crash", "family": "verifier_internal", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
            "reward": 0.0,
        }
        write_outputs(err_res, 0.0)
        sys.exit(0)
