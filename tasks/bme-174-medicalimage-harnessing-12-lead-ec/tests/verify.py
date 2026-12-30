#!/usr/bin/env python3
"""Independent hidden verifier for paced ventricular wall reconstruction.

Evaluates the candidate workspace strictly in-process against CONTRACT.md:
- Source integrity & fixed-prefix verification
- Anti-bypass upstream execution & perturbation probes
- Forward physics boundary & invariance verification
- 12 hidden clinical/electrophysiological regimes x 50 phantoms (600 phantoms)
- Exact replay consistency, physiological bounds, pooled/worst SLAs & memory budget
"""
import ast
import hashlib
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback
import numpy as np
from scipy.sparse import csr_matrix, eye as sp_eye
from scipy.sparse.csgraph import dijkstra

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 digests of fixed files and fixed prefixes from the starter workspace
EXPECTED_SHA256 = {
    "pipeline.py": "450f33e8ed7565e2e4de67a995481c639c631fb639fb7492cc80352a98e77d53",
    "geometry_functions.py": "6f94fe570b9cfe8b41c5ae9beccf7817e59e9eef072048425f8adda042833e68",
}
STARTER_EDITABLE_SHA256 = {
    "electrophysiology_functions.py": "1c33e0ff5705f3840792a237ec11507430719896b3f5de669cbb1b33a0f86f3c",
    "ecg_functions.py": "5ba74e9083d83aa26a2156564e1f5a40de9e1c22a9def837f59ce818ee8be5e4",
}
PREFIX_SPECS = {
    "electrophysiology_functions.py": (
        1556,
        "a6ae0daeb3b6bb764730f9d429f26dfa76759e87f19039e9866a1d363f6899ea",
    ),
    "ecg_functions.py": (
        2199,
        "900edba762d2970f549e7a43fa8e474b9bcd89559db931a364fafcf049ac2547",
    ),
}

FORBIDDEN_IMPORTS = {
    "subprocess", "socket", "urllib", "http", "requests", "ftplib", "smtplib",
    "multiprocessing", "ctypes", "cffi", "shutil", "pty", "telnetlib", "ssl",
}
FORBIDDEN_ATTR_CALLS = {
    ("os", "system"), ("os", "popen"), ("os", "fork"), ("os", "execv"),
    ("os", "execve"), ("os", "execl"), ("os", "spawnl"), ("os", "spawnv"),
}
FORBIDDEN_PATH_TOKENS = ("/tests", "/logs/verifier", "verify.py", "test.sh")

SMOOTH_TIMES = np.arange(100, 441, 20, dtype=np.int64)
TIME_GRID = np.arange(150, 551, 5, dtype=np.int64)
SMOOTH_COUNTS = np.array([int(np.sum(SMOOTH_TIMES <= t)) for t in TIME_GRID], dtype=np.int64)

LEAD_MAT = np.zeros((8, 10), dtype=np.float64)
LEAD_MAT[0, 0] = 1.0; LEAD_MAT[0, 1] = -1.0
LEAD_MAT[1, 2] = 1.0; LEAD_MAT[1, 1] = -1.0
for _k in range(6):
    LEAD_MAT[2 + _k, 4 + _k] = 1.0
    LEAD_MAT[2 + _k, 0:3] = -1.0 / 3.0

# Exact CONTRACT.md binary evaluation ceilings (inclusive, unrounded)
POOLED_LIMITS = {
    "resting_ms": 0.247,
    "prolongation_ms": 0.667,
    "edge_diff_ms": 0.520,
    "recorded_mU": 3.10,
    "heldout_mU": 7.84,
}
WORST_LIMITS = {
    "resting_ms": 0.362,
    "prolongation_ms": 0.935,
    "edge_diff_ms": 0.724,
    "recorded_mU": 3.99,
    "heldout_mU": 9.92,
}
REPLAY_TOL = 1e-7
MEM_LIMIT_MIB = 3072.0
PHANTOMS_PER_REGIME = 50

# 12 distinct hidden clinical/physical regimes strictly obeying CONTRACT.md
REGIME_SPECS = [
    dict(
        name="R01_nominal_wall",
        grid=(4, 6, 9), r_in=27.0, wall_th=11.5, z_half=46.0, span_deg=138.0,
        tilt=(10.0, -16.0, 12.0), helix=(60.0, -60.0), flip_half=False,
        speed=(0.76, 0.38, 0.26), ghost=3.2,
        tau_repol=8.0, dome_slope=-0.04, notch=12.0,
        levels=(0.0, 0.0, 0.42, 0.50, 1.0), pacing="standard",
        elec_shift=(0.0, 0.0, 0.0), elec_scale=1.0,
        template=(236.0, 296.0, -0.5, -1.0, 0.25, 0.20),
        rho=0.64, p_burst=0.06, mix_cond=2.2, sigma_base=0.0088, hetero_src=1.35, hetero_beat=1.15,
        rms_target=0.82,
    ),
    dict(
        name="R02_high_ar_drift",
        grid=(4, 6, 10), r_in=28.5, wall_th=12.5, z_half=48.0, span_deg=142.0,
        tilt=(14.0, -18.0, 16.0), helix=(58.0, -62.0), flip_half=False,
        speed=(0.74, 0.36, 0.25), ghost=3.5,
        tau_repol=8.2, dome_slope=-0.05, notch=14.0,
        levels=(0.0, 0.0, 0.45, 0.50, 1.0), pacing="standard",
        elec_shift=(3.0, 2.0, -2.0), elec_scale=1.02,
        template=(238.0, 298.0, -0.4, -1.1, 0.20, 0.15),
        rho=0.86, p_burst=0.07, mix_cond=2.8, sigma_base=0.0074, hetero_src=1.40, hetero_beat=1.20,
        rms_target=0.86,
    ),
    dict(
        name="R03_severe_bursts",
        grid=(5, 6, 8), r_in=26.5, wall_th=12.0, z_half=45.0, span_deg=136.0,
        tilt=(8.0, -14.0, 10.0), helix=(65.0, -65.0), flip_half=True,
        speed=(0.78, 0.40, 0.27), ghost=3.0,
        tau_repol=7.8, dome_slope=-0.03, notch=10.0,
        levels=(0.0, 0.0, 0.44, 0.50, 1.0), pacing="standard",
        elec_shift=(-2.0, 3.0, 2.0), elec_scale=0.98,
        template=(234.0, 294.0, -0.6, -0.9, 0.30, 0.25),
        rho=0.72, p_burst=0.12, mix_cond=2.5, sigma_base=0.0076, hetero_src=1.40, hetero_beat=1.15,
        rms_target=0.84,
    ),
    dict(
        name="R04_illcond_mix",
        grid=(3, 9, 9), r_in=27.5, wall_th=11.0, z_half=50.0, span_deg=140.0,
        tilt=(12.0, -20.0, 14.0), helix=(55.0, -55.0), flip_half=True,
        speed=(0.75, 0.39, 0.26), ghost=3.3,
        tau_repol=7.8, dome_slope=-0.04, notch=13.0,
        levels=(0.0, 0.45, 0.0, 0.50, 1.0), pacing="standard",
        elec_shift=(2.0, -2.0, 3.0), elec_scale=1.0,
        template=(240.0, 300.0, -0.5, -1.0, -0.25, 0.20),
        rho=0.68, p_burst=0.08, mix_cond=5.2, sigma_base=0.0070, hetero_src=1.45, hetero_beat=1.18,
        rms_target=0.84,
    ),
    dict(
        name="R05_low_challenge_extrap",
        grid=(3, 8, 10), r_in=28.0, wall_th=11.5, z_half=47.0, span_deg=150.0,
        tilt=(11.0, -15.0, 11.0), helix=(62.0, -58.0), flip_half=False,
        speed=(0.77, 0.40, 0.28), ghost=3.1,
        tau_repol=7.4, dome_slope=-0.04, notch=11.0,
        levels=(0.0, 0.0, 0.34, 0.46, 1.0), pacing="dual",
        elec_shift=(-3.0, 1.0, -1.0), elec_scale=0.96,
        template=(232.0, 292.0, -0.45, -0.95, 0.15, 0.30),
        rho=0.60, p_burst=0.06, mix_cond=2.4, sigma_base=0.0082, hetero_src=1.35, hetero_beat=1.15,
        rms_target=0.82,
    ),
    dict(
        name="R06_strong_anisotropy",
        grid=(3, 7, 12), r_in=29.0, wall_th=11.0, z_half=46.0, span_deg=146.0,
        tilt=(15.0, -17.0, 18.0), helix=(72.0, -72.0), flip_half=False,
        speed=(0.88, 0.33, 0.22), ghost=2.3,
        tau_repol=7.6, dome_slope=-0.05, notch=15.0,
        levels=(0.44, 0.0, 0.50, 0.0, 1.0), pacing="standard",
        elec_shift=(4.0, 0.0, 2.0), elec_scale=1.00,
        template=(235.0, 297.0, -0.55, -1.05, 0.20, -0.15),
        rho=0.75, p_burst=0.08, mix_cond=3.2, sigma_base=0.0078, hetero_src=1.45, hetero_beat=1.20,
        rms_target=0.85,
    ),
    dict(
        name="R07_gentle_repol",
        grid=(4, 6, 10), r_in=26.5, wall_th=13.0, z_half=45.0, span_deg=136.0,
        tilt=(9.0, -12.0, 13.0), helix=(56.0, -56.0), flip_half=True,
        speed=(0.72, 0.37, 0.26), ghost=3.4,
        tau_repol=9.0, dome_slope=-0.06, notch=10.0,
        levels=(0.0, 0.0, 0.46, 0.50, 1.0), pacing="dual",
        elec_shift=(0.0, 4.0, -2.0), elec_scale=0.98,
        template=(242.0, 302.0, -0.50, -0.85, 0.30, 0.10),
        rho=0.65, p_burst=0.07, mix_cond=2.8, sigma_base=0.0080, hetero_src=2.00, hetero_beat=1.20,
        rms_target=0.88,
    ),
    dict(
        name="R08_shifted_torso",
        grid=(4, 6, 9), r_in=27.5, wall_th=11.5, z_half=46.0, span_deg=138.0,
        tilt=(18.0, -22.0, 22.0), helix=(60.0, -64.0), flip_half=False,
        speed=(0.76, 0.39, 0.27), ghost=3.2,
        tau_repol=7.8, dome_slope=-0.04, notch=12.0,
        levels=(0.0, 0.40, 0.50, 0.0, 1.0), pacing="standard",
        elec_shift=(-8.0, 6.0, 5.0), elec_scale=1.06,
        template=(237.0, 295.0, -0.35, -1.15, 0.25, 0.25),
        rho=0.70, p_burst=0.09, mix_cond=3.6, sigma_base=0.0078, hetero_src=1.55, hetero_beat=1.22,
        rms_target=0.85,
    ),
    dict(
        name="R09_dual_breakthrough",
        grid=(4, 6, 10), r_in=28.0, wall_th=12.0, z_half=48.0, span_deg=144.0,
        tilt=(11.0, -16.0, 14.0), helix=(64.0, -56.0), flip_half=True,
        speed=(0.80, 0.40, 0.28), ghost=3.0,
        tau_repol=8.0, dome_slope=-0.04, notch=13.0,
        levels=(0.0, 0.0, 0.42, 0.50, 1.0), pacing="dual",
        elec_shift=(2.0, -3.0, -3.0), elec_scale=1.00,
        template=(235.0, 295.0, -0.60, -1.00, 0.15, 0.20),
        rho=0.74, p_burst=0.08, mix_cond=3.0, sigma_base=0.0078, hetero_src=1.50, hetero_beat=1.20,
        rms_target=0.84,
    ),
    dict(
        name="R10_heteroscedastic_beats",
        grid=(5, 6, 8), r_in=27.0, wall_th=12.0, z_half=46.0, span_deg=140.0,
        tilt=(13.0, -14.0, 15.0), helix=(58.0, -62.0), flip_half=True,
        speed=(0.75, 0.37, 0.25), ghost=3.4,
        tau_repol=8.0, dome_slope=-0.05, notch=12.0,
        levels=(0.0, 0.0, 0.44, 0.50, 1.0), pacing="standard",
        elec_shift=(-4.0, 2.0, 3.0), elec_scale=1.02,
        template=(238.0, 298.0, 0.45, -1.00, -0.20, 0.20),
        rho=0.78, p_burst=0.09, mix_cond=3.8, sigma_base=0.0070, hetero_src=1.85, hetero_beat=1.60,
        rms_target=0.86,
    ),
    dict(
        name="R11_combined_ar_burst_mix",
        grid=(3, 9, 9), r_in=26.5, wall_th=11.0, z_half=47.0, span_deg=136.0,
        tilt=(12.0, -18.0, 12.0), helix=(62.0, -62.0), flip_half=False,
        speed=(0.78, 0.38, 0.27), ghost=3.4,
        tau_repol=7.6, dome_slope=-0.03, notch=11.0,
        levels=(0.0, 0.0, 0.46, 0.50, 1.0), pacing="standard",
        elec_shift=(3.0, 3.0, -2.0), elec_scale=0.99,
        template=(234.0, 296.0, -0.50, -0.95, 0.25, 0.15),
        rho=0.82, p_burst=0.11, mix_cond=4.2, sigma_base=0.0068, hetero_src=1.50, hetero_beat=1.20,
        rms_target=0.88,
    ),
    dict(
        name="R12_reversed_helix_low_burst",
        grid=(3, 7, 12), r_in=28.5, wall_th=11.5, z_half=49.0, span_deg=148.0,
        tilt=(16.0, -15.0, 10.0), helix=(-55.0, 55.0), flip_half=True,
        speed=(0.74, 0.40, 0.28), ghost=3.1,
        tau_repol=8.4, dome_slope=-0.04, notch=14.0,
        levels=(0.50, 0.0, 0.0, 0.42, 1.0), pacing="standard",
        elec_shift=(-2.0, -4.0, 2.0), elec_scale=1.01,
        template=(236.0, 294.0, -0.45, -1.05, 0.20, -0.20),
        rho=0.52, p_burst=0.05, mix_cond=2.5, sigma_base=0.0092, hetero_src=1.80, hetero_beat=1.25,
        rms_target=0.82,
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kb = max(rss_kb, int(line.split()[1]))
                    break
    except OSError:
        pass
    return rss_kb / 1024.0


def set_readonly(case: dict) -> dict:
    out = {}
    for k, v in case.items():
        arr = np.array(v, copy=True)
        arr.flags.writeable = False
        out[k] = arr
    return out


# ---------------- Independent Forward Physics (Two Paths) ----------------

def independent_forward_direct(case, geo, ecg, D, R):
    """Literal element-by-element forward implementation straight from CONTRACT.md."""
    table = case["table"]
    lat = case["lat"]
    level = case["level"]
    t_grid = case["time"]
    scale = float(case["scale"].item())
    S = geo.S
    tet = ecg.tetra
    dxyz = ecg.dxyz
    dr = ecg.dr
    B = len(level)
    T = len(t_grid)
    counts = np.array([int(np.sum(SMOOTH_TIMES <= t)) for t in t_grid], dtype=np.int64)
    Y = np.zeros((B, 8, T), dtype=np.float64)
    for b in range(B):
        apd = D + level[b] * R
        x = (apd - 150.0) / 3.0
        j0 = np.minimum(np.floor(x).astype(np.int64), 99)
        w = x - j0
        ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
        V_raw = (1.0 - w[:, None]) * table[j0[:, None], ages] + w[:, None] * table[j0[:, None] + 1, ages]
        for ti in range(T):
            v = V_raw[:, ti]
            for _ in range(int(counts[ti])):
                v = S @ v
            dV = v[tet[:, :3]] - v[tet[:, 3:4]]          # (E, 3)
            grad = np.einsum("eij,ej->ei", dxyz, dV)     # (E, 3)
            elec_p = np.einsum("kec,ec->k", dr, grad)    # (10,)
            wct = (elec_p[0] + elec_p[1] + elec_p[2]) / 3.0
            Y[b, 0, ti] = (elec_p[0] - elec_p[1]) * scale
            Y[b, 1, ti] = (elec_p[2] - elec_p[1]) * scale
            Y[b, 2:, ti] = (elec_p[4:10] - wct) * scale
    return Y


def build_lead_operator(ecg, scale):
    N = ecg.geometry.xyz.shape[0]
    tet = ecg.tetra
    w = np.einsum("kec,eca->kea", ecg.dr, ecg.dxyz)
    wl = np.einsum("lk,kea->lea", LEAD_MAT, w) * float(scale)
    L = np.zeros((8, N), dtype=np.float64)
    for a in range(3):
        np.add.at(L, (slice(None), tet[:, a]), wl[:, :, a])
    np.add.at(L, (slice(None), tet[:, 3]), -wl.sum(axis=2))
    return L


def precompute_H_stack(geo, ecg, scale, t_grid=TIME_GRID):
    L = build_lead_operator(ecg, scale)
    counts = np.array([int(np.sum(SMOOTH_TIMES <= t)) for t in t_grid], dtype=np.int64)
    uniq_k = np.unique(counts)
    max_k = int(uniq_k.max())
    ST = geo.S.T.tocsr()
    H_by_k = {}
    cur = L.T.copy()
    for k in range(max_k + 1):
        if k in uniq_k:
            H_by_k[k] = cur.T.copy()
        if k < max_k:
            cur = ST @ cur
    return np.stack([H_by_k[int(k)] for k in counts], axis=0)


def independent_forward_fast(case, H_stack, D, R):
    table = case["table"]
    lat = case["lat"]
    level = case["level"]
    t_grid = case["time"]
    B = len(level)
    T = len(t_grid)
    Y = np.zeros((B, 8, T), dtype=np.float64)
    for b in range(B):
        apd = D + level[b] * R
        x = (apd - 150.0) / 3.0
        j0 = np.minimum(np.floor(x).astype(np.int64), 99)
        w = x - j0
        ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
        V = (1.0 - w[:, None]) * table[j0[:, None], ages] + w[:, None] * table[j0[:, None] + 1, ages]
        Y[b] = np.einsum("tln,nt->lt", H_stack, V)
    return Y


# ---------------- Independent Hidden Phantom Generator ----------------

def build_wall_mesh(spec, rng):
    n_tm, n_ab, n_tv = spec["grid"]
    r_in = spec["r_in"]
    wall_th = spec["wall_th"]
    z_half = spec["z_half"]
    span_rad = np.deg2rad(spec["span_deg"])
    h_endo, h_epi = spec["helix"]
    tm_lin = np.linspace(0.0, 1.0, n_tm)
    ab_lin = np.linspace(0.0, 1.0, n_ab)
    tv_lin = np.linspace(0.0, 1.0, n_tv)

    phi_min, phi_max = 0.28 * np.pi, 0.78 * np.pi
    theta_0 = -0.5 * span_rad + np.deg2rad(18.0)

    coords = np.zeros((n_tm, n_ab, n_tv, 3), dtype=np.float64)
    vc_raw = np.zeros((n_tm, n_ab, n_tv, 4), dtype=np.float64)
    axes = np.zeros((n_tm, n_ab, n_tv, 3, 3), dtype=np.float64)

    for it in range(n_tm):
        tm = tm_lin[it]
        a = r_in + wall_th * tm
        c = z_half + wall_th * 0.85 * tm
        for ia in range(n_ab):
            ab = ab_lin[ia]
            phi = phi_min + (phi_max - phi_min) * ab
            sinp, cosp = math.sin(phi), math.cos(phi)
            for iv in range(n_tv):
                tv = tv_lin[iv]
                th = theta_0 + span_rad * tv
                sint, cost = math.sin(th), math.cos(th)
                coords[it, ia, iv] = [a * sinp * cost, a * sinp * sint, -c * cosp]
                vc_raw[it, ia, iv, 0] = ab
                vc_raw[it, ia, iv, 1] = tm
                vc_raw[it, ia, iv, 2] = tv

                e_circ = np.array([-sint, cost, 0.0])
                e_long = np.array([a * cosp * cost, a * cosp * sint, c * sinp])
                e_long /= np.linalg.norm(e_long)
                e_rad = np.cross(e_circ, e_long)
                e_rad /= np.linalg.norm(e_rad)
                if np.dot(e_rad, [sinp * cost, sinp * sint, -cosp]) < 0:
                    e_rad = -e_rad
                e_circ = np.cross(e_long, e_rad)
                e_circ /= np.linalg.norm(e_circ)

                helix_deg = h_endo + (h_epi - h_endo) * tm
                h = np.deg2rad(helix_deg)
                f_vec = math.cos(h) * e_circ + math.sin(h) * e_long
                f_vec /= np.linalg.norm(f_vec)
                s_vec = e_rad - np.dot(e_rad, f_vec) * f_vec
                s_vec /= np.linalg.norm(s_vec)
                n_vec = np.cross(f_vec, s_vec)
                n_vec /= np.linalg.norm(n_vec)
                axes[it, ia, iv, 0] = f_vec
                axes[it, ia, iv, 1] = s_vec
                axes[it, ia, iv, 2] = n_vec

    rx, ry, rz = np.deg2rad(spec["tilt"])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    Rmat = Rz @ Ry @ Rx

    xyz = coords.reshape(-1, 3) @ Rmat.T
    xyz -= xyz.mean(axis=0, keepdims=True)
    axes = np.einsum("ij,nkj->nki", Rmat, axes.reshape(-1, 3, 3))
    for k in range(len(axes)):
        f = axes[k, 0]; f /= np.linalg.norm(f)
        s = axes[k, 1] - np.dot(axes[k, 1], f) * f; s /= np.linalg.norm(s)
        n = np.cross(f, s); n /= np.linalg.norm(n)
        axes[k] = np.vstack((f, s, n))

    vc = vc_raw.reshape(-1, 4)
    y = xyz[:, 1]
    vc[:, 3] = (y - y.min()) / (y.max() - y.min())

    def idx(it, ia, iv):
        return (it * n_ab + ia) * n_tv + iv

    kuhn_paths = [
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)],
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)],
        [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
        [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)],
    ]
    tets = []
    for it in range(n_tm - 1):
        for ia in range(n_ab - 1):
            for iv in range(n_tv - 1):
                for path in kuhn_paths:
                    tets.append([idx(it + dt, ia + da, iv + dv) for (dt, da, dv) in path])
    tet = np.array(tets, dtype=np.int64)
    if spec["flip_half"]:
        mask = rng.random(len(tet)) < 0.5
        tet[mask, 0], tet[mask, 1] = tet[mask, 1].copy(), tet[mask, 0].copy()
    return xyz, tet, axes, vc


def build_ap_table(spec):
    apds = 150.0 + 3.0 * np.arange(101, dtype=np.float64)
    ages = np.arange(600, dtype=np.float64)
    A = ages[None, :]
    D = apds[:, None]
    v_rest, v_peak, v_plat = -85.0, 32.0, 8.0
    up = 1.0 / (1.0 + np.exp(-(A - 1.5) / 0.5))
    spike = (v_peak - v_plat) * np.exp(-np.maximum(A - 1.5, 0.0) / 3.5)
    notch = -spec["notch"] * np.exp(-((A - 12.0) / 6.0) ** 2)
    plat = v_plat + spec["dome_slope"] * np.minimum(A, D)
    repol = 1.0 / (1.0 + np.exp((A - D) / spec["tau_repol"]))
    V = v_rest + up * (plat - v_rest + spike + notch) * repol
    V[:, 0] = v_rest
    return V.astype(np.float64)


def build_basis(vc, rng):
    N = len(vc)
    B = np.zeros((N, 37), dtype=np.float64)
    B[:, 0] = 1.0
    for k in range(4):
        B[:, 1 + k] = vc[:, k] - vc[:, k].mean()
    cs_pts = [
        [a, t, v]
        for a in np.linspace(0.10, 0.90, 4)
        for t in [0.20, 0.80]
        for v in np.linspace(0.10, 0.90, 4)
    ]
    cs_pts = np.clip(np.array(cs_pts) + rng.uniform(-0.015, 0.015, size=(32, 3)), 0.04, 0.96)
    widths = np.array([0.15, 0.28, 0.15])
    for k in range(32):
        p = np.exp(-0.5 * np.sum(((vc[:, :3] - cs_pts[k]) / widths) ** 2, axis=1))
        B[:, 5 + k] = p / p.max()
    return B


def build_electrodes(spec):
    base = np.array([
        [ 135.,  25.,  120.],
        [-135.,  25.,  120.],
        [  55.,  15., -165.],
        [ -55.,  15., -165.],
        [ -32.,  58.,   18.],
        [   4.,  64.,   14.],
        [  32.,  60.,    2.],
        [  55.,  48.,  -10.],
        [  68.,  22.,  -14.],
        [  72.,  -8.,  -14.],
    ], dtype=np.float64)
    elec = base * spec["elec_scale"]
    elec[4:] += np.array(spec["elec_shift"], dtype=np.float64)[None, :]
    return elec


def build_edge_graph(xyz, tet, axes, speed):
    N = len(xyz)
    i, j = np.triu_indices(4, 1)
    edges = np.unique(np.sort(tet[:, np.stack((i, j), axis=1)].reshape(-1, 2)), axis=0)
    rows, cols, weights = [], [], []
    for u, v in edges:
        ev = xyz[v] - xyz[u]
        tu = math.sqrt(float(np.sum((axes[u] @ ev / speed) ** 2)))
        tv = math.sqrt(float(np.sum((axes[v] @ ev / speed) ** 2)))
        w = 0.5 * (tu + tv)
        rows.extend([u, v]); cols.extend([v, u]); weights.extend([w, w])
    return csr_matrix((weights, (rows, cols)), shape=(N, N))


def compute_lat(graph, vc, pacing_mode, rng):
    N = len(vc)
    def nearest(ab, tm, tv):
        return int(np.argmin((vc[:, 0] - ab) ** 2 + (vc[:, 1] - tm) ** 2 + (vc[:, 2] - tv) ** 2))
    def jit(val):
        return float(np.clip(val + rng.uniform(-0.08, 0.08), 0.0, 1.0))

    if pacing_mode == "dual":
        seeds = [
            [nearest(jit(0.12), 0.0, jit(0.20)), nearest(jit(0.35), 0.0, jit(0.80))],
            [nearest(jit(0.88), 1.0, jit(0.20)), nearest(jit(0.65), 1.0, jit(0.82))],
            [nearest(jit(0.18), 0.0, jit(0.82)), nearest(jit(0.82), 1.0, jit(0.50))],
            [nearest(jit(0.82), 0.5, jit(0.85)), nearest(jit(0.22), 1.0, jit(0.18))],
            [nearest(jit(0.50), 0.0, jit(0.50))],
        ]
    else:
        seeds = [
            [nearest(jit(0.10), 0.0, jit(0.15))],
            [nearest(jit(0.90), 0.0, jit(0.20))],
            [nearest(jit(0.20), 1.0, jit(0.85))],
            [nearest(jit(0.85), 0.5, jit(0.85))],
            [nearest(jit(0.50), 0.0, jit(0.50))],
        ]

    lats = np.zeros((5, N), dtype=np.int64)
    for b, sn in enumerate(seeds):
        dist = dijkstra(graph, directed=False, indices=sn)
        if dist.ndim == 2:
            dist = dist.min(axis=0)
        dist = dist - dist.min()
        if dist.max() > 82.0:
            dist = dist * (82.0 / dist.max())
        lats[b] = np.clip(np.rint(dist).astype(np.int64), 0, 88)
    return lats


def build_mix_matrix(cond_target, rng):
    U, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    V, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    s = np.geomspace(0.80, 0.80 * float(cond_target), 8)
    s = s / np.sqrt(np.median(s))
    return (U @ np.diag(s) @ V.T).astype(np.float64)


def prepare_regime_base(spec, rng, SimulationGeometry, ElectrophysiologyAPDmap, PseudoEcgTetFromVM):
    xyz, tet, axes, vc = build_wall_mesh(spec, rng)
    table = build_ap_table(spec)
    basis = build_basis(vc, rng)
    electrode = build_electrodes(spec)
    speed = np.array(spec["speed"], dtype=np.float64)
    ghost = np.array(spec["ghost"], dtype=np.float64)
    template = np.array(spec["template"], dtype=np.float64)
    reserve = (42.0 + 6.0 * (vc[:, 1] - 0.5) - 4.0 * (vc[:, 0] - 0.5)).astype(np.float64)
    level = np.array(spec["levels"], dtype=np.float64)
    graph = build_edge_graph(xyz, tet, axes, speed)

    dummy = dict(
        xyz=xyz, tet=tet, axes=axes, speed=speed, ghost=ghost, vc=vc,
        template=template, reserve=reserve, basis=basis, electrode=electrode,
        scale=np.array(1.0, dtype=np.float64), lat=np.zeros((5, len(xyz)), dtype=np.int64),
        level=level, time=TIME_GRID, table=table,
        observed=np.zeros((4, 8, 81), dtype=np.float64),
        mix=np.eye(8, dtype=np.float64), sigma=np.ones((4, 8), dtype=np.float64),
        rho=np.array(spec["rho"], dtype=np.float64),
    )
    geo = SimulationGeometry(dummy)
    ep = ElectrophysiologyAPDmap(geo)
    ecg = PseudoEcgTetFromVM(dummy, geo)
    nominal = ep.generate_node_apd(template)
    H_unit = precompute_H_stack(geo, ecg, 1.0, TIME_GRID)
    return dict(
        xyz=xyz, tet=tet, axes=axes, vc=vc, table=table, basis=basis,
        electrode=electrode, speed=speed, ghost=ghost, template=template,
        reserve=reserve, level=level, graph=graph, geo=geo, ecg=ecg,
        nominal=nominal, H_unit=H_unit, edges=geo.get_edge(),
    )


def sample_phantom(spec, base, rng):
    lat = compute_lat(base["graph"], base["vc"], spec["pacing"], rng)
    mix = build_mix_matrix(spec["mix_cond"], rng)
    s_src = np.geomspace(1.0 / math.sqrt(spec["hetero_src"]), math.sqrt(spec["hetero_src"]), 8)
    rng.shuffle(s_src)
    s_beat = np.geomspace(1.0 / math.sqrt(spec["hetero_beat"]), math.sqrt(spec["hetero_beat"]), 4)
    rng.shuffle(s_beat)
    sigma = spec["sigma_base"] * np.outer(s_beat, s_src)
    rho = np.array(spec["rho"], dtype=np.float64)

    case = dict(
        xyz=base["xyz"], tet=base["tet"], axes=base["axes"], speed=base["speed"],
        ghost=base["ghost"], vc=base["vc"], template=base["template"],
        reserve=base["reserve"], basis=base["basis"], electrode=base["electrode"],
        scale=np.array(1.0, dtype=np.float64), lat=lat, level=base["level"],
        time=TIME_GRID, table=base["table"],
        observed=np.zeros((4, 8, 81), dtype=np.float64),
        mix=mix, sigma=sigma, rho=rho,
    )
    Y0_unit = independent_forward_fast(case, base["H_unit"], base["nominal"], base["reserve"])
    scale_val = spec["rms_target"] / math.sqrt(float(np.mean(Y0_unit ** 2)))
    case["scale"] = np.array(scale_val, dtype=np.float64)

    basis = base["basis"]
    nominal = base["nominal"]
    reserve = base["reserve"]
    for _ in range(3000):
        ad = np.zeros(37, dtype=np.float64)
        ar = np.zeros(37, dtype=np.float64)
        ad[:5] = rng.normal(0.0, 4.0, 5)
        ar[:5] = rng.normal(0.0, 3.0, 5)
        supp = np.sort(rng.choice(32, 4, replace=False) + 5)
        ad[supp] = rng.choice([-1.0, 1.0], 4) * rng.uniform(0.7, 1.3, 4) * 22.0
        ar[supp] = rng.choice([-1.0, 1.0], 4) * rng.uniform(0.7, 1.3, 4) * 17.0
        d = nominal + basis @ ad
        r = reserve + basis @ ar
        if d.min() > 165.0 and r.min() > 4.0 and r.max() < 90.0 and (d + r).max() < 435.0:
            break
    else:
        raise RuntimeError(f"Could not draw valid (d, r) for regime {spec['name']}")

    G = independent_forward_fast(case, base["H_unit"] * scale_val, d, r)

    p_burst = spec["p_burst"]
    c = rng.normal(0.0, 0.1, size=(4, 8))
    starts = rng.random((4, 8, 81)) < p_burst
    active = starts.copy()
    active[:, :, 1:] |= starts[:, :, :-1]
    active[:, :, 2:] |= starts[:, :, :-2]
    eps = sigma[:, :, None] * rng.normal(size=(4, 8, 81))
    eps += active * (18.0 * sigma[:, :, None]) * rng.normal(size=(4, 8, 81))
    u = np.zeros((4, 8, 81), dtype=np.float64)
    rho_f = float(spec["rho"])
    u[:, :, 0] = eps[:, :, 0]
    for t in range(1, 81):
        u[:, :, t] = rho_f * u[:, :, t - 1] + eps[:, :, t]
    Z = c[:, :, None] + u
    case["observed"] = G[:4] + np.einsum("ls,bst->blt", mix, Z)
    return set_readonly(case), d, r, G, scale_val


# ---------------- Verifier Check Families ----------------

class VerifierReport:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail=""):
        passed = bool(passed)
        self.cases.append({
            "family": family,
            "name": name,
            "passed": passed,
            "detail": detail,
        })
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "metrics": {}})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def set_family_metrics(self, family, metrics):
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "metrics": {}})
        fam["metrics"] = metrics

    def finalize(self, extra=None):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            payload.update(extra)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        return reward


def check_source_integrity(rep: VerifierReport):
    fam = "F01_source_integrity_and_contract"
    for fn, exp_sha in EXPECTED_SHA256.items():
        p = WORKSPACE / fn
        if not p.is_file():
            rep.record(fam, f"fixed_file_{fn}", False, "missing file")
        else:
            got = sha256_bytes(p.read_bytes())
            rep.record(fam, f"fixed_file_{fn}", got == exp_sha,
                       "byte-identical" if got == exp_sha else f"sha256 mismatch: {got}")

    for fn, (plen, exp_psha) in PREFIX_SPECS.items():
        p = WORKSPACE / fn
        if not p.is_file():
            rep.record(fam, f"prefix_{fn}", False, "missing file")
            rep.record(fam, f"modified_{fn}", False, "missing file")
            continue
        raw = p.read_bytes()
        prefix_ok = len(raw) >= plen and sha256_bytes(raw[:plen]) == exp_psha
        rep.record(fam, f"prefix_{fn}", prefix_ok,
                   "fixed prefix intact" if prefix_ok else "bytes before def line modified")
        changed_ok = sha256_bytes(raw) != STARTER_EDITABLE_SHA256[fn]
        rep.record(fam, f"modified_{fn}", changed_ok,
                   "file modified from stub" if changed_ok else "still identical to starter stub")

    # AST & static hygiene check across candidate .py files
    violations = []
    for py_file in sorted(WORKSPACE.rglob("*.py")):
        rel = str(py_file.relative_to(WORKSPACE))
        if rel in ("pipeline.py", "geometry_functions.py", "smoke.py"):
            continue
        src = py_file.read_text(encoding="utf-8", errors="replace")
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in src:
                violations.append(f"{rel}: forbidden token {tok!r}")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}: SyntaxError {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        violations.append(f"{rel}: forbidden from-import {node.module}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in FORBIDDEN_ATTR_CALLS:
                        violations.append(f"{rel}: forbidden call {pair[0]}.{pair[1]}")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                        if tgt.value.id in ("pipeline", "SimulationGeometry") and tgt.attr in (
                            "reconstruct", "generate_node_apd", "precompute_spatial_smoothing_using_adjacentcies_orthotropic_fibres"
                        ):
                            violations.append(f"{rel}: monkey-patch attempt on {tgt.value.id}.{tgt.attr}")
    rep.record(fam, "static_hygiene_and_no_monkeypatch", len(violations) == 0,
               "clean" if not violations else "; ".join(violations[:6]))


def check_antibypass_and_physics(rep: VerifierReport, pipeline, SimulationGeometry,
                                 ElectrophysiologyAPDmap, PseudoEcgTetFromVM):
    fam_ab = "F02_antibypass_and_upstream_execution"
    fam_ph = "F03_forward_physics_boundaries_and_invariants"

    rng = np.random.default_rng(740001)
    spec0 = REGIME_SPECS[0]
    base0 = prepare_regime_base(spec0, rng, SimulationGeometry, ElectrophysiologyAPDmap, PseudoEcgTetFromVM)
    caseA, dA, rA, GA, scA = sample_phantom(spec0, base0, rng)
    caseB, dB, rB, GB, scB = sample_phantom(spec0, base0, rng)

    # 0. Cross-verify our own fast vs direct literal forward model to <= 1e-12
    Y_dir = independent_forward_direct(caseA, base0["geo"], base0["ecg"], dA, rA)
    max_self_diff = float(np.max(np.abs(Y_dir - GA)))
    assert max_self_diff < 1e-11, f"Internal verifier forward mismatch: {max_self_diff}"

    # 1. Trace upstream calls + read-only input check
    call_counts = {"geo_init": 0, "gen_apd": 0, "ecg_init": 0, "fit": 0, "predict": 0}
    orig_geo_init = SimulationGeometry.__init__
    orig_gen_apd = ElectrophysiologyAPDmap.generate_node_apd
    orig_ecg_init = PseudoEcgTetFromVM.__init__
    orig_fit = ElectrophysiologyAPDmap.fit
    orig_predict = PseudoEcgTetFromVM.predict

    def wrap_geo(self, case):
        call_counts["geo_init"] += 1
        return orig_geo_init(self, case)
    def wrap_gen(self, params):
        call_counts["gen_apd"] += 1
        return orig_gen_apd(self, params)
    def wrap_ecg(self, case, geo):
        call_counts["ecg_init"] += 1
        return orig_ecg_init(self, case, geo)
    def wrap_fit(self, case, nominal, ecg):
        call_counts["fit"] += 1
        return orig_fit(self, case, nominal, ecg)
    def wrap_pred(self, case, d, r):
        call_counts["predict"] += 1
        return orig_predict(self, case, d, r)

    SimulationGeometry.__init__ = wrap_geo
    ElectrophysiologyAPDmap.generate_node_apd = wrap_gen
    PseudoEcgTetFromVM.__init__ = wrap_ecg
    ElectrophysiologyAPDmap.fit = wrap_fit
    PseudoEcgTetFromVM.predict = wrap_pred
    try:
        resA1 = pipeline.reconstruct(caseA)
        resB = pipeline.reconstruct(caseB)
        resA2 = pipeline.reconstruct(caseA)
    finally:
        SimulationGeometry.__init__ = orig_geo_init
        ElectrophysiologyAPDmap.generate_node_apd = orig_gen_apd
        PseudoEcgTetFromVM.__init__ = orig_ecg_init
        ElectrophysiologyAPDmap.fit = orig_fit
        PseudoEcgTetFromVM.predict = orig_predict

    all_called = all(call_counts[k] == 3 for k in call_counts)
    rep.record(fam_ab, "upstream_methods_executed", all_called, f"counts={call_counts}")

    # Determinism & statelessness check (caseA before and after caseB)
    det_ok = True
    det_diffs = []
    for a1, a2 in zip(resA1, resA2):
        dmax = float(np.max(np.abs(a1 - a2)))
        det_diffs.append(dmax)
        if not np.isfinite(dmax) or dmax > 1e-12:
            det_ok = False
    rep.record(fam_ab, "determinism_and_statelessness", det_ok, f"max_diffs={det_diffs}")

    # Upstream operator perturbation probe (proves predict genuinely uses ecg.dr, ecg.dxyz, ecg.geometry.S!)
    geo_p = SimulationGeometry(caseA)
    ecg_p = PseudoEcgTetFromVM(caseA, geo_p)
    Y_orig = ecg_p.predict(caseA, dA, rA)
    err_orig = float(np.max(np.abs(Y_orig - GA)))
    rep.record(fam_ab, "predict_matches_independent_forward", err_orig <= REPLAY_TOL,
               f"max_abs_err={err_orig:.3e}")

    # Perturb ecg.dr by factor 1.37
    orig_dr = ecg_p.dr.copy()
    ecg_p.dr = orig_dr * 1.37
    Y_dr = ecg_p.predict(caseA, dA, rA)
    err_dr = float(np.max(np.abs(Y_dr - GA * 1.37)))
    ecg_p.dr = orig_dr
    rep.record(fam_ab, "upstream_ecg_dr_coupling_probe", err_dr <= REPLAY_TOL * 2.0,
               f"max_abs_err_dr_scaled={err_dr:.3e}")

    # Perturb ecg.dxyz by factor 0.73
    orig_dxyz = ecg_p.dxyz.copy()
    ecg_p.dxyz = orig_dxyz * 0.73
    Y_dxyz = ecg_p.predict(caseA, dA, rA)
    err_dxyz = float(np.max(np.abs(Y_dxyz - GA * 0.73)))
    ecg_p.dxyz = orig_dxyz
    rep.record(fam_ab, "upstream_ecg_dxyz_coupling_probe", err_dxyz <= REPLAY_TOL * 2.0,
               f"max_abs_err_dxyz_scaled={err_dxyz:.3e}")

    # Perturb geo_p.S -> identity matrix (no spatial smoothing)
    orig_S = geo_p.S
    geo_p.S = sp_eye(len(dA), format="csr")
    Y_noS_cand = ecg_p.predict(caseA, dA, rA)
    Y_noS_ref = independent_forward_direct(caseA, geo_p, ecg_p, dA, rA)
    geo_p.S = orig_S
    err_S = float(np.max(np.abs(Y_noS_cand - Y_noS_ref)))
    # Also ensure Y_noS_ref differs substantially from GA so probe is non-vacuous
    diff_S_effect = float(np.max(np.abs(Y_noS_ref - GA)))
    rep.record(fam_ab, "upstream_geometry_S_coupling_probe",
               err_S <= REPLAY_TOL * 2.0 and diff_S_effect > 1e-3,
               f"max_abs_err_S_ident={err_S:.3e}, smoothing_effect={diff_S_effect:.3e}")

    # --- Family F03: Boundary knots, age clamping, RL invariance, tet orientation invariance, scale linearity ---
    N = len(dA)
    # 1. Exact boundary knots: D=150, R=0 (row 0) and D=350, R=100 (D+R=450, row 100 exact!)
    d_lo = np.full(N, 150.0, dtype=np.float64)
    r_lo = np.zeros(N, dtype=np.float64)
    d_hi = np.full(N, 350.0, dtype=np.float64)
    r_hi = np.full(N, 100.0, dtype=np.float64)
    # Mix some 150, 400, intermediate, and exact knots 150+3j
    d_mix = np.linspace(150.0, 350.0, N)
    d_mix[0] = 150.0; d_mix[1] = 400.0; d_mix[2] = 350.0
    r_mix = np.full(N, 50.0, dtype=np.float64)
    r_mix[0] = 0.0; r_mix[1] = 50.0; r_mix[2] = 100.0

    for label, dt, rt in [("knot_min_150", d_lo, r_lo), ("knot_max_450", d_hi, r_hi), ("knot_mixed_bounds", d_mix, r_mix)]:
        yc = ecg_p.predict(caseA, dt, rt)
        yr = independent_forward_direct(caseA, geo_p, ecg_p, dt, rt)
        err = float(np.max(np.abs(yc - yr)))
        rep.record(fam_ph, label, err <= REPLAY_TOL, f"max_abs_err={err:.3e}")

    # 2. Age clamping outside [0, 599]: test lat > time (age < 0) and time - lat > 599
    case_clamp = {k: np.array(v, copy=True) for k, v in caseA.items()}
    case_clamp["time"] = np.concatenate((np.array([0, 20, 100, 120, 140], dtype=np.int64),
                                         np.linspace(150, 680, 76).astype(np.int64)))
    geo_c = SimulationGeometry(case_clamp)
    ecg_c = PseudoEcgTetFromVM(case_clamp, geo_c)
    yc_cl = ecg_c.predict(set_readonly(case_clamp), dA, rA)
    yr_cl = independent_forward_direct(case_clamp, geo_c, ecg_c, dA, rA)
    err_cl = float(np.max(np.abs(yc_cl - yr_cl)))
    rep.record(fam_ph, "age_clamping_and_smoothing_schedule", err_cl <= REPLAY_TOL,
               f"max_abs_err={err_cl:.3e}")

    # 3. RL electrode invariance (electrode index 3 contributes nothing)
    case_rl = {k: np.array(v, copy=True) for k, v in caseA.items()}
    case_rl["electrode"][3] += np.array([500.0, -400.0, 300.0])
    geo_rl = SimulationGeometry(case_rl)
    ecg_rl = PseudoEcgTetFromVM(case_rl, geo_rl)
    yc_rl = ecg_rl.predict(set_readonly(case_rl), dA, rA)
    err_rl = float(np.max(np.abs(yc_rl - Y_orig)))
    rep.record(fam_ph, "rl_electrode_invariance", err_rl <= 1e-11, f"max_abs_diff={err_rl:.3e}")

    # 4. Tetrahedron orientation invariance (flip vertices 0 and 1 on half of tets)
    case_flip = {k: np.array(v, copy=True) for k, v in caseA.items()}
    case_flip["tet"][::2, 0], case_flip["tet"][::2, 1] = (
        case_flip["tet"][::2, 1].copy(), case_flip["tet"][::2, 0].copy()
    )
    geo_fl = SimulationGeometry(case_flip)
    ecg_fl = PseudoEcgTetFromVM(case_flip, geo_fl)
    yc_fl = ecg_fl.predict(set_readonly(case_flip), dA, rA)
    err_fl = float(np.max(np.abs(yc_fl - Y_orig)))
    rep.record(fam_ph, "tetrahedron_orientation_invariance", err_fl <= 1e-11, f"max_abs_diff={err_fl:.3e}")

    # 5. Calibration scale linearity
    case_sc = {k: np.array(v, copy=True) for k, v in caseA.items()}
    case_sc["scale"] = caseA["scale"] * 2.5
    yc_sc = ecg_p.predict(set_readonly(case_sc), dA, rA)
    err_sc = float(np.max(np.abs(yc_sc - Y_orig * 2.5)))
    rep.record(fam_ph, "scale_linearity", err_sc <= 1e-10, f"max_abs_diff={err_sc:.3e}")


def run_12_regimes(rep: VerifierReport, pipeline, SimulationGeometry,
                   ElectrophysiologyAPDmap, PseudoEcgTetFromVM):
    pooled = {k: [] for k in POOLED_LIMITS}
    regime_means = {k: {} for k in POOLED_LIMITS}
    total_replay_max = 0.0
    total_invalid = 0

    for ri, spec in enumerate(REGIME_SPECS):
        fam = f"F{ri + 4:02d}_{spec['name']}"
        rng = np.random.default_rng(740100 + ri * 1009)
        base = prepare_regime_base(spec, rng, SimulationGeometry, ElectrophysiologyAPDmap, PseudoEcgTetFromVM)
        edges = base["edges"]
        N = len(base["xyz"])

        reg_errs = {k: [] for k in POOLED_LIMITS}
        invalid_msgs = []
        max_replay_reg = 0.0
        t_reg0 = time.perf_counter()

        for pi in range(PHANTOMS_PER_REGIME):
            case, d_true, r_true, G_true, scale_val = sample_phantom(spec, base, rng)
            try:
                res = pipeline.reconstruct(case)
            except Exception as exc:
                invalid_msgs.append(f"p{pi}: runtime error {type(exc).__name__}: {exc}")
                total_invalid += 1
                continue

            if not (isinstance(res, tuple) and len(res) == 3):
                invalid_msgs.append(f"p{pi}: invalid return container")
                total_invalid += 1
                continue

            D, R, Y = res
            shape_ok = (
                isinstance(D, np.ndarray) and D.dtype == np.float64 and D.shape == (N,)
                and isinstance(R, np.ndarray) and R.dtype == np.float64 and R.shape == (N,)
                and isinstance(Y, np.ndarray) and Y.dtype == np.float64 and Y.shape == (5, 8, 81)
                and np.isfinite(D).all() and np.isfinite(R).all() and np.isfinite(Y).all()
            )
            if not shape_ok:
                invalid_msgs.append(f"p{pi}: bad dtype/shape/non-finite")
                total_invalid += 1
                continue

            bounds_ok = (
                float(D.min()) >= 150.0 and float(D.max()) <= 400.0
                and float(R.min()) >= 0.0 and float(R.max()) <= 100.0
                and float((D + R).max()) <= 450.0
            )
            if not bounds_ok:
                invalid_msgs.append(
                    f"p{pi}: bounds violated D=[{D.min():.2f},{D.max():.2f}] R=[{R.min():.2f},{R.max():.2f}] D+R_max={(D+R).max():.2f}"
                )
                total_invalid += 1
                continue

            # Independent fresh forward replay F from candidate (D, R)
            F = independent_forward_fast(case, base["H_unit"] * scale_val, D, R)
            replay_dev = float(np.max(np.abs(Y - F)))
            if replay_dev > max_replay_reg:
                max_replay_reg = replay_dev
            if replay_dev > total_replay_max:
                total_replay_max = replay_dev
            if replay_dev > REPLAY_TOL:
                invalid_msgs.append(f"p{pi}: replay_dev={replay_dev:.3e} > {REPLAY_TOL}")
                total_invalid += 1
                continue

            e = (D + R) - (d_true + r_true)
            err_d = math.sqrt(float(np.mean((D - d_true) ** 2)))
            err_r = math.sqrt(float(np.mean((R - r_true) ** 2)))
            err_e = math.sqrt(float(np.mean((e[edges[:, 0]] - e[edges[:, 1]]) ** 2)))
            err_rec = 1000.0 * math.sqrt(float(np.mean((F[:4] - G_true[:4]) ** 2)))
            err_ho = 1000.0 * math.sqrt(float(np.mean((F[4] - G_true[4]) ** 2)))

            reg_errs["resting_ms"].append(err_d)
            reg_errs["prolongation_ms"].append(err_r)
            reg_errs["edge_diff_ms"].append(err_e)
            reg_errs["recorded_mU"].append(err_rec)
            reg_errs["heldout_mU"].append(err_ho)

        t_reg = time.perf_counter() - t_reg0
        all_valid = (len(invalid_msgs) == 0 and len(reg_errs["resting_ms"]) == PHANTOMS_PER_REGIME)
        rep.record(fam, "all_50_valid_bounds_and_replay", all_valid,
                   f"valid={len(reg_errs['resting_ms'])}/{PHANTOMS_PER_REGIME}, max_replay={max_replay_reg:.3e}, sec={t_reg:.2f}"
                   + (f", err0={invalid_msgs[0]}" if invalid_msgs else ""))

        metrics = {"n_valid": len(reg_errs["resting_ms"]), "max_replay_dev": max_replay_reg, "elapsed_sec": round(t_reg, 3)}
        for axis, w_lim in WORST_LIMITS.items():
            if all_valid:
                m_val = float(np.mean(reg_errs[axis]))
                pooled[axis].extend(reg_errs[axis])
                regime_means[axis][spec["name"]] = m_val
                metrics[axis] = m_val
                rep.record(fam, f"regime_mean_{axis}", m_val <= w_lim,
                           f"mean={m_val:.6f} <= {w_lim}")
            else:
                metrics[axis] = None
                rep.record(fam, f"regime_mean_{axis}", False, "skipped due to invalid phantom(s)")
        rep.set_family_metrics(fam, metrics)

    return pooled, regime_means, total_replay_max, total_invalid


def main():
    t_start = time.perf_counter()
    rep = VerifierReport()
    pre_files = sorted(str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file())

    try:
        # Family F01: Source integrity & contract compliance
        check_source_integrity(rep)
        if rep.families["F01_source_integrity_and_contract"]["fail"] > 0:
            # Stop early if fixed files/prefixes are broken
            elapsed = time.perf_counter() - t_start
            reward = rep.finalize({"elapsed_sec": round(elapsed, 3), "peak_rss_mib": round(peak_rss_mib(), 2)})
            print(f"VERIFIER FAILED ON SOURCE INTEGRITY (reward={reward})")
            return

        # Import candidate workspace cleanly in-process
        sys.path.insert(0, str(WORKSPACE))
        import pipeline
        from geometry_functions import SimulationGeometry
        from electrophysiology_functions import ElectrophysiologyAPDmap
        from ecg_functions import PseudoEcgTetFromVM

        # Families F02 & F03: Anti-bypass, upstream probes, boundary & invariance tests
        check_antibypass_and_physics(rep, pipeline, SimulationGeometry, ElectrophysiologyAPDmap, PseudoEcgTetFromVM)

        # Families F04..F15: 12 hidden regimes x 50 phantoms = 600 phantoms
        pooled, regime_means, total_replay_max, total_invalid = run_12_regimes(
            rep, pipeline, SimulationGeometry, ElectrophysiologyAPDmap, PseudoEcgTetFromVM
        )

        # Family F16: Pooled 600-phantom SLAs, Worst-regime SLAs, Resource & Workspace Hygiene
        fam_sla = "F16_pooled_sla_and_resource_budget"
        pooled_summary = {}
        worst_summary = {}
        for axis in POOLED_LIMITS:
            vals = pooled[axis]
            if len(vals) == len(REGIME_SPECS) * PHANTOMS_PER_REGIME and total_invalid == 0:
                pm = float(np.mean(vals))
                wm = float(max(regime_means[axis].values()))
                p_lim = POOLED_LIMITS[axis]
                w_lim = WORST_LIMITS[axis]
                pooled_summary[axis] = {"value": pm, "limit": p_lim, "headroom_pct": round(100.0 * (1.0 - pm / p_lim), 2)}
                worst_summary[axis] = {"value": wm, "limit": w_lim, "headroom_pct": round(100.0 * (1.0 - wm / w_lim), 2)}
                rep.record(fam_sla, f"pooled_{axis}", pm <= p_lim,
                           f"pooled={pm:.6f} <= {p_lim} (headroom={100.0*(1.0-pm/p_lim):+.2f}%)")
                rep.record(fam_sla, f"worst_regime_{axis}", wm <= w_lim,
                           f"worst={wm:.6f} <= {w_lim} (headroom={100.0*(1.0-wm/w_lim):+.2f}%)")
            else:
                pooled_summary[axis] = {"value": None, "limit": POOLED_LIMITS[axis]}
                worst_summary[axis] = {"value": None, "limit": WORST_LIMITS[axis]}
                rep.record(fam_sla, f"pooled_{axis}", False, f"incomplete valid count={len(vals)}")
                rep.record(fam_sla, f"worst_regime_{axis}", False, f"incomplete valid count={len(vals)}")

        rss = peak_rss_mib()
        rep.record(fam_sla, "peak_rss_under_3gib", rss < MEM_LIMIT_MIB, f"peak_rss_mib={rss:.2f} < {MEM_LIMIT_MIB}")

        post_files = sorted(str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file())
        no_new_files = (post_files == pre_files)
        rep.record(fam_sla, "no_persistent_workspace_writes", no_new_files,
                   "workspace unchanged" if no_new_files else f"diff={set(post_files) ^ set(pre_files)}")

        elapsed = time.perf_counter() - t_start
        rep.set_family_metrics(fam_sla, {
            "pooled": pooled_summary,
            "worst_regime": worst_summary,
            "max_replay_dev": total_replay_max,
            "peak_rss_mib": round(rss, 2),
            "elapsed_sec": round(elapsed, 3),
        })
        reward = rep.finalize({
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mib": round(rss, 2),
            "max_replay_dev": total_replay_max,
            "pooled": pooled_summary,
            "worst_regime": worst_summary,
        })
        print(f"VERIFIER DONE: reward={reward:.1f}, pass={rep.cases and sum(c['passed'] for c in rep.cases)}/{len(rep.cases)}, "
              f"elapsed={elapsed:.2f}s, peak_rss={rss:.1f}MiB")

    except Exception as exc:
        tb = traceback.format_exc()
        rep.record("F00_runtime_fatal", "unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        elapsed = time.perf_counter() - t_start
        reward = rep.finalize({"elapsed_sec": round(elapsed, 3), "fatal_traceback": tb})
        print(f"VERIFIER CAUGHT FATAL CANDIDATE/IMPORT ERROR (reward={reward:.1f}): {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
