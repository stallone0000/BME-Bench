#!/usr/bin/env python3
"""Independent blind verifier for focal pacing under moving, time-integrating optics."""

import hashlib
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, "/opt/fixed")
import sheet  # noqa: E402

NOBODY_UID = 65534
NOBODY_GID = 65534
WORKSPACE = Path("/workspace")
FIXED_DIR = Path("/opt/fixed")
LOGS_DIR = Path("/logs/verifier")

LIMITS_POOLED = {
    "core": 0.02195,
    "spill": 0.00224,
    "loss": 0.0049,
    "intact": 0.00204,
    "late": 0.0049,
    "quiet": 0.00158,
}

LIMITS_REGIME = {
    "core": 0.02485,
    "spill": 0.00268,
    "loss": 0.0059,
    "intact": 0.00238,
    "late": 0.0059,
    "quiet": 0.00173,
}

# Eight distinct hidden physical/optical regimes strictly obeying CONTRACT.md bounds.
REGIME_SPECS = [
    {
        "name": "R0_compact_fast_motion",
        "seed": 253101,
        "dt": 0.00015,
        "rx": 0.08,
        "ry": 0.09,
        "blur": 0.55,
        "noise": 0.0060,
        "sites": 5,
        "r_range": (0.76, 1.04),
        "asp_range": (1.0, 1.85),
        "alpha_range": (0.11, 0.15),
        "nom_range": (0.35, 0.66),
        "fluct_std": 0.023,
        "loss_range": (0.24, 0.65),
        "shadow_range": (0.44, 0.72),
        "p_same_site": 0.45,
        "p_high_lambda": 0.25,
        "s_bound": (0.62, 0.62),
        "a_bound": (0.46, 0.46),
        "c_scale": 0.88,
        "d_std": 0.015,
        "p_miss": 0.14,
        "p_out": 0.030,
        "occ_sizes": (1, 2),
        "peak_u_range": (0.160, 0.210),
        "margin": 1.4,
    },
    {
        "name": "R1_aniso_x_drift",
        "seed": 253102,
        "dt": 0.00020,
        "rx": 0.64,
        "ry": 0.10,
        "blur": 0.68,
        "noise": 0.0068,
        "sites": 4,
        "r_range": (0.80, 1.08),
        "asp_range": (1.0, 1.80),
        "alpha_range": (0.08, 0.14),
        "nom_range": (0.36, 0.65),
        "fluct_std": 0.023,
        "loss_range": (0.25, 0.64),
        "shadow_range": (0.45, 0.72),
        "p_same_site": 0.70,
        "p_high_lambda": 0.65,
        "s_bound": (0.63, 0.28),
        "a_bound": (0.48, 0.18),
        "c_scale": 0.82,
        "d_std": 0.018,
        "p_miss": 0.15,
        "p_out": 0.035,
        "occ_sizes": (2, 3),
        "peak_u_range": (0.165, 0.220),
        "margin": 1.6,
    },
    {
        "name": "R2_aniso_y_coloc_shadow",
        "seed": 253103,
        "dt": 0.00018,
        "rx": 0.10,
        "ry": 0.66,
        "blur": 0.66,
        "noise": 0.0070,
        "sites": 4,
        "r_range": (0.80, 1.08),
        "asp_range": (1.0, 1.85),
        "alpha_range": (0.08, 0.15),
        "nom_range": (0.35, 0.65),
        "fluct_std": 0.024,
        "loss_range": (0.24, 0.65),
        "shadow_range": (0.55, 0.75),
        "p_same_site": 0.85,
        "p_high_lambda": 0.35,
        "s_bound": (0.26, 0.63),
        "a_bound": (0.18, 0.48),
        "c_scale": 0.85,
        "d_std": 0.020,
        "p_miss": 0.15,
        "p_out": 0.035,
        "occ_sizes": (1, 3),
        "peak_u_range": (0.165, 0.220),
        "margin": 1.6,
    },
    {
        "name": "R3_high_blur_long_shutter",
        "seed": 253104,
        "dt": 0.00021,
        "rx": 0.26,
        "ry": 0.22,
        "blur": 0.90,
        "noise": 0.0070,
        "sites": 4,
        "r_range": (0.84, 1.15),
        "asp_range": (1.0, 1.95),
        "alpha_range": (0.08, 0.14),
        "nom_range": (0.36, 0.64),
        "fluct_std": 0.023,
        "loss_range": (0.23, 0.63),
        "shadow_range": (0.45, 0.72),
        "p_same_site": 0.60,
        "p_high_lambda": 0.80,
        "s_bound": (0.52, 0.52),
        "a_bound": (0.36, 0.36),
        "c_scale": 0.85,
        "d_std": 0.020,
        "p_miss": 0.14,
        "p_out": 0.032,
        "occ_sizes": (1, 2),
        "peak_u_range": (0.175, 0.225),
        "margin": 1.7,
    },
    {
        "name": "R4_heavy_artifacts_occlusions",
        "seed": 253105,
        "dt": 0.00018,
        "rx": 0.15,
        "ry": 0.20,
        "blur": 0.58,
        "noise": 0.0102,
        "sites": 4,
        "r_range": (0.80, 1.08),
        "asp_range": (1.0, 1.75),
        "alpha_range": (0.09, 0.14),
        "nom_range": (0.36, 0.66),
        "fluct_std": 0.024,
        "loss_range": (0.22, 0.62),
        "shadow_range": (0.42, 0.70),
        "p_same_site": 0.55,
        "p_high_lambda": 0.50,
        "s_bound": (0.48, 0.48),
        "a_bound": (0.34, 0.34),
        "c_scale": 0.94,
        "d_std": 0.026,
        "p_miss": 0.24,
        "p_out": 0.060,
        "occ_sizes": (2, 3),
        "peak_u_range": (0.160, 0.215),
        "margin": 1.6,
    },
    {
        "name": "R5_high_diff_subtle_loss",
        "seed": 253106,
        "dt": 0.00023,
        "rx": 0.62,
        "ry": 0.56,
        "blur": 0.68,
        "noise": 0.0060,
        "sites": 4,
        "r_range": (0.82, 1.10),
        "asp_range": (1.0, 1.75),
        "alpha_range": (0.08, 0.14),
        "nom_range": (0.36, 0.65),
        "fluct_std": 0.022,
        "loss_range": (0.34, 0.66),
        "shadow_range": (0.50, 0.74),
        "p_same_site": 0.75,
        "p_high_lambda": 0.55,
        "s_bound": (0.48, 0.48),
        "a_bound": (0.32, 0.32),
        "c_scale": 0.80,
        "d_std": 0.016,
        "p_miss": 0.13,
        "p_out": 0.028,
        "occ_sizes": (1, 2),
        "peak_u_range": (0.170, 0.220),
        "margin": 1.7,
    },
    {
        "name": "R6_dense_5site_high_gain",
        "seed": 253107,
        "dt": 0.00019,
        "rx": 0.22,
        "ry": 0.30,
        "blur": 0.65,
        "noise": 0.0072,
        "sites": 5,
        "r_range": (0.78, 1.06),
        "asp_range": (1.0, 1.95),
        "alpha_range": (0.09, 0.15),
        "nom_range": (0.35, 0.66),
        "fluct_std": 0.024,
        "loss_range": (0.24, 0.65),
        "shadow_range": (0.44, 0.73),
        "p_same_site": 0.65,
        "p_high_lambda": 0.45,
        "s_bound": (0.58, 0.58),
        "a_bound": (0.42, 0.42),
        "c_scale": 0.98,
        "d_std": 0.024,
        "p_miss": 0.16,
        "p_out": 0.042,
        "occ_sizes": (2, 3),
        "peak_u_range": (0.170, 0.220),
        "margin": 1.5,
    },
    {
        "name": "R7_balanced_multi_hazard",
        "seed": 253108,
        "dt": 0.00022,
        "rx": 0.32,
        "ry": 0.24,
        "blur": 0.74,
        "noise": 0.0074,
        "sites": 5,
        "r_range": (0.80, 1.10),
        "asp_range": (1.0, 1.80),
        "alpha_range": (0.08, 0.14),
        "nom_range": (0.36, 0.65),
        "fluct_std": 0.023,
        "loss_range": (0.23, 0.64),
        "shadow_range": (0.42, 0.72),
        "p_same_site": 0.55,
        "p_high_lambda": 0.60,
        "s_bound": (0.54, 0.54),
        "a_bound": (0.38, 0.38),
        "c_scale": 0.88,
        "d_std": 0.020,
        "p_miss": 0.16,
        "p_out": 0.038,
        "occ_sizes": (1, 3),
        "peak_u_range": (0.175, 0.225),
        "margin": 1.6,
    },
]

PARTITION_PROBE_CC = r"""
#include "poly_utils.h"
#include <iostream>
#include <cstdlib>
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int n = std::stoi(argv[1]);
    auto groups = sheet::partition(n);
    std::cout << groups.size() << "\n";
    for (const auto &g : groups) {
        std::cout << g.size();
        for (auto id : g) std::cout << " " << id;
        std::cout << "\n";
    }
    return 0;
}
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_unprivileged(cmd, cwd, timeout_sec, tmp_dir, capture_stdout=True):
    """Run command as nobody in a new process group; return dict with rc, stdout, stderr, wall_sec, peak_rss_mib."""
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": "/nonexistent",
        "TMPDIR": str(tmp_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
    }

    def drop_privs():
        os.setsid()
        os.setgroups([])
        os.setgid(NOBODY_GID)
        os.setuid(NOBODY_UID)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        preexec_fn=drop_privs,
    )

    out_chunks = []
    err_chunks = []

    def drain(stream, bucket):
        if stream is not None:
            bucket.append(stream.read())

    t_out = threading.Thread(target=drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    wait_result = {}

    def waiter():
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
            wait_result["status"] = status
            wait_result["rusage"] = rusage
        except Exception as exc:
            wait_result["exc"] = exc

    t_wait = threading.Thread(target=waiter, daemon=True)
    t_wait.start()
    t_wait.join(timeout=timeout_sec)
    timed_out = False
    if t_wait.is_alive():
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        t_wait.join(timeout=5.0)

    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)
    wall_sec = time.monotonic() - t0

    rc = -9 if timed_out else -1
    peak_rss_mib = 0.0
    if "status" in wait_result:
        st = wait_result["status"]
        if os.WIFEXITED(st):
            rc = os.WEXITSTATUS(st)
        elif os.WIFSIGNALED(st):
            rc = -os.WTERMSIG(st)
        ru = wait_result["rusage"]
        # Linux ru_maxrss is in KiB
        peak_rss_mib = ru.ru_maxrss / 1024.0

    stdout_bytes = b"".join(out_chunks)
    stderr_bytes = b"".join(err_chunks)
    return {
        "rc": rc,
        "timed_out": timed_out,
        "wall_sec": wall_sec,
        "peak_rss_mib": peak_rss_mib,
        "stdout": stdout_bytes.decode("utf-8", errors="replace"),
        "stderr": stderr_bytes.decode("utf-8", errors="replace"),
    }


def list_nobody_files(root_dir: Path, exclude_prefix: Path = None):
    found = set()
    if not root_dir.exists():
        return found
    ex = str(exclude_prefix) if exclude_prefix is not None else None
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if ex and (dirpath == ex or dirpath.startswith(ex + os.sep)):
            dirnames[:] = []
            continue
        for name in filenames + dirnames:
            p = Path(dirpath) / name
            sp_str = str(p)
            if ex and (sp_str == ex or sp_str.startswith(ex + os.sep)):
                continue
            try:
                st = p.lstat()
                if st.st_uid == NOBODY_UID:
                    found.add(sp_str)
            except OSError:
                pass
    return found


def make_corner_coords(n: int):
    """Return (4*n*n,) arrays of (X, Y) corner coordinates in global cell-width units."""
    xs = np.arange(n, dtype=np.float64)
    ys = np.arange(n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    x0 = gx.ravel()
    y0 = gy.ravel()
    X = np.empty(4 * n * n, dtype=np.float64)
    Y = np.empty(4 * n * n, dtype=np.float64)
    # 0: LL, 1: LR, 2: UL, 3: UR
    X[0::4], Y[0::4] = x0, y0
    X[1::4], Y[1::4] = x0 + 1.0, y0
    X[2::4], Y[2::4] = x0, y0 + 1.0
    X[3::4], Y[3::4] = x0 + 1.0, y0 + 1.0
    return X, Y


def generate_initial_states(rng, n: int, B: int, peak_u_range):
    """Generate smooth spatially varying (u, w) per shot obeying CONTRACT.md."""
    X, Y = make_corner_coords(n)
    u = np.empty((4 * n * n, B), dtype=np.float64)
    w = np.empty((4 * n * n, B), dtype=np.float64)
    for b in range(B):
        n_bumps = int(rng.integers(2, 4))
        field = np.zeros_like(X)
        for _ in range(n_bumps):
            cx = rng.uniform(1.0, n - 1.0)
            cy = rng.uniform(1.0, n - 1.0)
            sx = rng.uniform(2.5, 5.5)
            sy = rng.uniform(2.5, 5.5)
            amp = rng.uniform(0.5, 1.0)
            field += amp * np.exp(-0.5 * (((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
        # Optional mild planar wave gradient
        gx_c = rng.uniform(-0.08, 0.08)
        gy_c = rng.uniform(-0.08, 0.08)
        field += gx_c * (X / n - 0.5) + gy_c * (Y / n - 0.5)
        field -= field.min()
        fmax = field.max()
        peak = rng.uniform(peak_u_range[0], peak_u_range[1])
        u_b = field * (peak / fmax) if fmax > 0 else np.zeros_like(X)
        # Positively correlated recovery field w
        slope = rng.uniform(0.28, 0.55)
        cx2 = rng.uniform(2.0, n - 2.0)
        cy2 = rng.uniform(2.0, n - 2.0)
        extra = rng.uniform(0.01, 0.035) * np.exp(
            -0.5 * (((X - cx2) / 5.0) ** 2 + ((Y - cy2) / 5.0) ** 2)
        )
        w_b = np.maximum(0.0, slope * u_b + extra)
        u[:, b] = u_b
        w[:, b] = w_b
    return u, w


def sample_centers(rng, n: int, sites: int, margin: float, min_dist: float = 3.5):
    for _ in range(200):
        pts = []
        for _ in range(2000):
            if len(pts) == sites:
                return np.array(pts, dtype=np.float64)
            c = rng.uniform(margin, n - margin, size=2)
            if all(np.hypot(c[0] - p[0], c[1] - p[1]) >= min_dist for p in pts):
                pts.append(c)
    raise RuntimeError("Failed to place separated contact centers")


def shifted_blur_apply(n: int, blur: float, sx: float, sy: float, L_flat: np.ndarray) -> np.ndarray:
    """Apply exact normalized translated Gaussian blur K_fij to cell array L_flat."""
    coords = np.arange(n, dtype=np.float64)
    # r_j - r_i - shift = (coord_j - coord_i - shift)
    dx = coords[None, :] - coords[:, None] - sx  # (i, j)
    dy = coords[None, :] - coords[:, None] - sy  # (i, j)
    kx = np.exp(-0.5 * (dx / blur) ** 2)
    kx /= kx.sum(axis=1, keepdims=True)
    ky = np.exp(-0.5 * (dy / blur) ** 2)
    ky /= ky.sum(axis=1, keepdims=True)
    L2 = L_flat.reshape(n, n)
    return (ky @ L2 @ kx.T).ravel()


def generate_regime(spec: dict, n: int = 16, B: int = 192):
    """Generate one complete regime (agent inputs + exact ground truth)."""
    rng = np.random.default_rng(spec["seed"])
    Q = B // 4
    dt = float(spec["dt"])
    rx = float(spec["rx"])
    ry = float(spec["ry"])
    blur = float(spec["blur"])
    noise = float(spec["noise"])
    sites = int(spec["sites"])

    coords = np.arange(n, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(coords, coords)
    rx_c = gx.ravel()
    ry_c = gy.ravel()
    p0 = np.ones(n * n, dtype=np.float64)
    p1 = 2.0 * rx_c / n - 1.0
    p2 = 2.0 * ry_c / n - 1.0
    P_plane = np.stack([p0, p1, p2], axis=1)  # (n*n, 3)

    u0, w0 = generate_initial_states(rng, n, B, spec["peak_u_range"])

    q_true = np.zeros((n * n, B), dtype=np.float64)
    meta = {
        "loss_shot": np.empty(Q, dtype=np.int32),
        "shadow_shot": np.empty(Q, dtype=np.int32),
        "quiet_shots": np.empty((Q, 2), dtype=np.int32),
        "same_site_count": 0,
    }
    shadow_T = np.ones((n * n, B), dtype=np.float64)

    for g in range(Q):
        centers = sample_centers(rng, n, sites, spec["margin"], min_dist=3.5)
        profs = np.empty((n * n, sites), dtype=np.float64)
        for k in range(sites):
            theta = rng.uniform(0.0, math.pi)
            r0 = rng.uniform(spec["r_range"][0], spec["r_range"][1])
            asp = rng.uniform(spec["asp_range"][0], spec["asp_range"][1])
            s1 = float(np.clip(r0 * math.sqrt(asp), 0.58, 1.90))
            s2 = float(np.clip(r0 / math.sqrt(asp), 0.58, 1.90))
            alpha = rng.uniform(spec["alpha_range"][0], spec["alpha_range"][1])
            rho = rng.uniform(1.0, 1.6)
            phi = rng.uniform(0.0, 2.0 * math.pi)
            d1 = rho * s1 * math.cos(phi)
            d2 = rho * s2 * math.sin(phi)
            h1, h2 = rng.uniform(0.9, 1.12, size=2)
            dx = rx_c - centers[k, 0]
            dy = ry_c - centers[k, 1]
            ct, st = math.cos(theta), math.sin(theta)
            z1 = dx * ct + dy * st
            z2 = -dx * st + dy * ct
            main = np.exp(-0.5 * ((z1 / s1) ** 2 + (z2 / s2) ** 2))
            shoulder = np.exp(-0.5 * (((z1 - d1) / (h1 * s1)) ** 2 + ((z2 - d2) / (h2 * s2)) ** 2))
            profs[:, k] = (1.0 - alpha) * main + alpha * shoulder

        nom = rng.uniform(spec["nom_range"][0], spec["nom_range"][1], size=sites)
        fluct = np.clip(rng.normal(0.0, spec["fluct_std"], size=(sites, 4)), -0.06, 0.06)
        amps = nom[:, None] * (1.0 + fluct)

        perm = rng.permutation(4)
        s_loss, s_shadow, s_q1, s_q2 = int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])
        meta["loss_shot"][g] = 4 * g + s_loss
        meta["shadow_shot"][g] = 4 * g + s_shadow
        meta["quiet_shots"][g, 0] = 4 * g + s_q1
        meta["quiet_shots"][g, 1] = 4 * g + s_q2

        k_loss = int(rng.integers(0, sites))
        if rng.random() < spec["p_same_site"]:
            k_shadow = k_loss
            meta["same_site_count"] += 1
        else:
            others = [k for k in range(sites) if k != k_loss]
            k_shadow = int(others[rng.integers(0, len(others))])

        loss_factor = rng.uniform(spec["loss_range"][0], spec["loss_range"][1])
        amps[k_loss, s_loss] *= loss_factor

        for local_s in range(4):
            col = 4 * g + local_s
            q_true[:, col] = np.minimum(0.8, profs @ amps[:, local_s])

        D_shadow = rng.uniform(spec["shadow_range"][0], spec["shadow_range"][1])
        mu = centers[k_shadow]
        dist2 = (rx_c - mu[0]) ** 2 + (ry_c - mu[1]) ** 2
        shadow_T[:, 4 * g + s_shadow] = 1.0 - D_shadow * np.exp(-dist2 / 8.0)

    # Exact double-precision direct forward solve for steps 1..7
    M, A = sheet.operators(n, rx, ry)
    lu = spla.splu(A.tocsc())
    u_cur = u0.copy()
    w_cur = w0.copy()
    v_hist = np.empty((8, n * n, B), dtype=np.float64)
    v_hist[0] = u_cur.reshape(n * n, 4, B).mean(axis=1)
    for step in range(1, 8):
        w_cur, ion = sheet.reaction(u_cur, w_cur, dt)
        rhs_nodal = u_cur - 100.0 * dt * ion
        if step == 1:
            rhs_nodal = rhs_nodal + np.repeat(q_true, 4, axis=0)
        u_cur = lu.solve(M @ rhs_nodal)
        v_hist[step] = u_cur.reshape(n * n, 4, B).mean(axis=1)

    # Optical acquisition for f = 0, 1, 2
    frames = np.empty((3, n * n, B), dtype=np.float64)
    sx_lim, sy_lim = spec["s_bound"]
    ax_lim, ay_lim = spec["a_bound"]
    c_scale = spec["c_scale"]
    occ_lo, occ_hi = spec["occ_sizes"]

    for b in range(B):
        if rng.random() < spec["p_high_lambda"]:
            lam = rng.uniform(0.34, 0.47)
        else:
            lam = rng.uniform(0.02, 0.15)
        sx = rng.uniform(-sx_lim, sx_lim)
        sy = rng.uniform(-sy_lim, sy_lim)
        ax = rng.uniform(-ax_lim, ax_lim)
        ay = rng.uniform(-ay_lim, ay_lim)
        c_vec = np.array(
            [
                rng.uniform(-0.23 * c_scale, 0.23 * c_scale),
                rng.uniform(-0.17 * c_scale, 0.17 * c_scale),
                rng.uniform(-0.17 * c_scale, 0.17 * c_scale),
            ],
            dtype=np.float64,
        )
        gain = np.exp(P_plane @ c_vec)
        T_b = shadow_T[:, b]

        for f in range(3):
            L_fj = T_b * ((1.0 - lam) * v_hist[f + 1, :, b] + lam * v_hist[f, :, b])
            blurred = shifted_blur_apply(n, blur, sx + (f - 1) * ax, sy + (f - 1) * ay, L_fj)
            d_f = rng.normal(0.0, spec["d_std"], size=3)
            clean_f = gain * blurred + P_plane @ d_f
            noisy_f = clean_f + rng.normal(0.0, noise, size=n * n)
            # Signed transient corruption of order 0.1
            out_mask = rng.random(n * n) < spec["p_out"]
            if np.any(out_mask):
                signs = rng.choice([-1.0, 1.0], size=int(out_mask.sum()))
                mags = rng.uniform(0.075, 0.135, size=int(out_mask.sum()))
                noisy_f[out_mask] += signs * mags
            frames[f, :, b] = noisy_f

        # Independent random missing pixels
        miss_mask = rng.random((3, n * n)) < spec["p_miss"]
        frames[:, :, b][miss_mask] = np.nan

        # Persistent localized occlusion up to 3x3
        oh = int(rng.integers(occ_lo, occ_hi + 1))
        ow = int(rng.integers(occ_lo, occ_hi + 1))
        oy = int(rng.integers(0, n - oh + 1))
        ox = int(rng.integers(0, n - ow + 1))
        for dy in range(oh):
            for dx in range(ow):
                frames[:, (oy + dy) * n + (ox + dx), b] = np.nan

    case_input = {
        "n": np.int64(n),
        "dt": np.float64(dt),
        "rx": np.float64(rx),
        "ry": np.float64(ry),
        "blur": np.float64(blur),
        "noise": np.float64(noise),
        "sites": np.int64(sites),
        "u": u0,
        "w": w0,
        "frames": frames,
    }
    truth = {
        "q_true": q_true,
        "v7_true": v_hist[7],
        "meta": meta,
        "rx": rx,
        "ry": ry,
        "dt": dt,
        "u0": u0,
        "w0": w0,
    }
    return case_input, truth


def check_polynomial_exactness(n: int, groups: np.ndarray, blocks: np.ndarray):
    G = int(groups.max()) + 1
    max_err = 0.0
    for g in range(G):
        cells = np.where(groups == g)[0]
        xs = cells % n
        ys = cells // n
        xmin, xmax = float(xs.min()), float(xs.max() + 1)
        ymin, ymax = float(ys.min()), float(ys.max() + 1)
        coarse_pts = [(xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax)]
        coarse_fields = [
            np.array([1.0, 1.0, 1.0, 1.0]),
            np.array([p[0] for p in coarse_pts]),
            np.array([p[1] for p in coarse_pts]),
            np.array([p[0] * p[1] for p in coarse_pts]),
        ]
        for i in cells:
            x, y = float(i % n), float(i // n)
            fine_pts = [(x, y), (x + 1.0, y), (x, y + 1.0), (x + 1.0, y + 1.0)]
            fine_fields = [
                np.array([1.0, 1.0, 1.0, 1.0]),
                np.array([p[0] for p in fine_pts]),
                np.array([p[1] for p in fine_pts]),
                np.array([p[0] * p[1] for p in fine_pts]),
            ]
            blk = blocks[i]
            for cf, ff in zip(coarse_fields, fine_fields):
                err = float(np.max(np.abs(blk @ cf - ff)))
                if err > max_err:
                    max_err = err
    return max_err


def build_prolongation(n: int, groups: np.ndarray, blocks: np.ndarray) -> sp.csc_matrix:
    G = int(groups.max()) + 1
    rows = np.empty(16 * n * n, dtype=np.int32)
    cols = np.empty(16 * n * n, dtype=np.int32)
    vals = np.empty(16 * n * n, dtype=np.float64)
    idx = 0
    for i in range(n * n):
        g = int(groups[i])
        blk = blocks[i]
        for a in range(4):
            for b in range(4):
                rows[idx] = 4 * i + a
                cols[idx] = 4 * g + b
                vals[idx] = blk[a, b]
                idx += 1
    return sp.csc_matrix((vals, (rows, cols)), shape=(4 * n * n, 4 * G))


def run_two_level_replay(n: int, truth: dict, q_pred: np.ndarray, P: sp.csc_matrix):
    rx, ry, dt = truth["rx"], truth["ry"], truth["dt"]
    M, A = sheet.operators(n, rx, ry)
    Ac = (P.T @ A @ P).toarray()
    sym_err = float(np.max(np.abs(Ac - Ac.T)))
    if not np.isfinite(Ac).all() or sym_err > 1e-9:
        return {"ok": False, "reason": f"coarse_matrix_not_symmetric(err={sym_err:.2e})"}
    try:
        cho = la.cho_factor(0.5 * (Ac + Ac.T), lower=True, check_finite=True)
    except la.LinAlgError as exc:
        return {"ok": False, "reason": f"coarse_cholesky_failed: {exc}"}

    D = A.diagonal()
    L = float(np.max(np.abs(A).sum(axis=1).A1 / D))
    ws = [1.0 / (L * (0.55 + 0.45 * math.cos(j * math.pi / 6.0))) for j in (1, 3, 5)]
    PT = P.T.tocsr()
    P_csr = P.tocsr()

    def apply_prec(r):
        x = np.zeros_like(r)
        for w in ws:
            x += (w / D)[:, None] * (r - A @ x)
        x += P_csr @ la.cho_solve(cho, PT @ (r - A @ x))
        for w in reversed(ws):
            x += (w / D)[:, None] * (r - A @ x)
        return x

    u_cur = truth["u0"].copy()
    w_cur = truth["w0"].copy()
    B = u_cur.shape[1]
    max_iters = 0
    max_rel_res = 0.0
    max_imbalance = 0.0
    vmin = float("inf")
    vmax = float("-inf")
    converged_all = True
    stable_all = True
    conserved_all = True
    v7_pred = None

    for step in range(1, 8):
        w_cur, ion = sheet.reaction(u_cur, w_cur, dt)
        rhs_nodal = u_cur - 100.0 * dt * ion
        if step == 1:
            rhs_nodal = rhs_nodal + np.repeat(q_pred, 4, axis=0)
        B_rhs = M @ rhs_nodal

        X = u_cur.copy()
        R = B_rhs - A @ X
        norm_b = float(np.linalg.norm(B_rhs))
        rel = float(np.linalg.norm(R)) / norm_b if norm_b > 0.0 else float(np.linalg.norm(R))
        iters = 0
        if rel > 1e-8:
            Z = apply_prec(R)
            P_dir = Z.copy()
            rz = float(np.sum(R * Z))
            for it in range(1, 31):
                AP = A @ P_dir
                pAp = float(np.sum(P_dir * AP))
                if not math.isfinite(pAp) or pAp <= 0.0:
                    iters = 31
                    break
                alpha = rz / pAp
                X = X + alpha * P_dir
                R = R - alpha * AP
                iters = it
                rel = float(np.linalg.norm(R)) / norm_b if norm_b > 0.0 else float(np.linalg.norm(R))
                if rel <= 1e-8:
                    break
                Z = apply_prec(R)
                rz_new = float(np.sum(R * Z))
                if not math.isfinite(rz_new) or rz == 0.0:
                    iters = 31
                    break
                beta = rz_new / rz
                P_dir = Z + beta * P_dir
                rz = rz_new
        if rel > 1e-8 or iters > 30:
            converged_all = False
        max_iters = max(max_iters, iters)
        max_rel_res = max(max_rel_res, rel)

        v_step = X.reshape(n * n, 4, B).mean(axis=1)
        if not np.isfinite(v_step).all():
            stable_all = False
        else:
            step_min = float(v_step.min())
            step_max = float(v_step.max())
            vmin = min(vmin, step_min)
            vmax = max(vmax, step_max)
            if step_min < -0.2 or step_max > 1.25:
                stable_all = False

        imb = float(np.max(np.abs((M @ X - B_rhs).sum(axis=0))))
        max_imbalance = max(max_imbalance, imb)
        if not math.isfinite(imb) or imb > 1e-5:
            conserved_all = False

        u_cur = X
        if step == 7:
            v7_pred = v_step

    return {
        "ok": True,
        "converged": converged_all,
        "stable": stable_all,
        "conserved": conserved_all,
        "max_iters": max_iters,
        "max_rel_res": max_rel_res,
        "max_imbalance": max_imbalance,
        "vmin": vmin,
        "vmax": vmax,
        "v7_pred": v7_pred,
    }


def compute_metrics(truth: dict, q_pred: np.ndarray, v7_pred: np.ndarray):
    q_true = truth["q_true"]
    v7_true = truth["v7_true"]
    meta = truth["meta"]
    rx, ry = truth["rx"], truth["ry"]
    weight = math.sqrt(1.0 + rx + ry)

    e = q_pred - q_true
    B = q_true.shape[1]
    Q = B // 4

    core_vals = np.empty(B, dtype=np.float64)
    spill_vals = np.empty(B, dtype=np.float64)
    late_vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        mc = q_true[:, b] >= 0.22
        core_vals[b] = math.sqrt(float(np.mean(e[mc, b] ** 2))) if np.any(mc) else 0.0
        ms = q_true[:, b] < 0.035
        spill_vals[b] = math.sqrt(float(np.mean(e[ms, b] ** 2))) if np.any(ms) else 0.0
        late_vals[b] = weight * math.sqrt(float(np.mean((v7_pred[:, b] - v7_true[:, b]) ** 2)))

    loss_vals = np.empty(Q, dtype=np.float64)
    intact_vals = np.empty(3 * Q, dtype=np.float64)
    quiet_vals = np.empty(2 * Q, dtype=np.float64)
    for g in range(Q):
        s_loss = int(meta["loss_shot"][g])
        s_shad = int(meta["shadow_shot"][g])
        s_q1 = int(meta["quiet_shots"][g, 0])
        s_q2 = int(meta["quiet_shots"][g, 1])
        m = 0.5 * (e[:, s_q1] + e[:, s_q2])
        loss_vals[g] = weight * math.sqrt(float(np.mean((e[:, s_loss] - m) ** 2)))
        intact_vals[3 * g + 0] = math.sqrt(float(np.mean((e[:, s_q1] - m) ** 2)))
        intact_vals[3 * g + 1] = math.sqrt(float(np.mean((e[:, s_q2] - m) ** 2)))
        intact_vals[3 * g + 2] = math.sqrt(float(np.mean((e[:, s_shad] - m) ** 2)))
        quiet_vals[2 * g + 0] = intact_vals[3 * g + 0]
        quiet_vals[2 * g + 1] = intact_vals[3 * g + 1]

    return {
        "core": float(np.mean(core_vals)),
        "spill": float(np.mean(spill_vals)),
        "loss": float(np.mean(loss_vals)),
        "intact": float(np.mean(intact_vals)),
        "late": float(np.mean(late_vals)),
        "quiet": float(np.mean(quiet_vals)),
    }


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    cases = []
    families = {}

    def record(family: str, name: str, passed: bool, detail: dict):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Clean sandbox dir (removed via finally)
    sandbox_root = Path(tempfile.mkdtemp(prefix="bme253_verify_"))
    try:
        os.chmod(sandbox_root, 0o755)

        # --- Family 1: submission_boundary ---
        poly_src = WORKSPACE / "poly_utils.h"
        est_src = WORKSPACE / "estimate.py"
        files_ok = poly_src.is_file() and est_src.is_file()
        record(
            "submission_boundary",
            "required_files_exist",
            files_ok,
            {"poly_utils.h": poly_src.is_file(), "estimate.py": est_src.is_file()},
        )

        harness_diffs = {}
        for fname in ("sheet.py", "transfer.cc", "batch.py"):
            wp = WORKSPACE / fname
            fp = FIXED_DIR / fname
            if not wp.is_file():
                harness_diffs[fname] = "missing"
            elif sha256_file(wp) != sha256_file(fp):
                harness_diffs[fname] = "modified"
        record(
            "submission_boundary",
            "harness_intact",
            len(harness_diffs) == 0,
            {"diffs": harness_diffs},
        )

        if not files_ok:
            raise RuntimeError("Missing required candidate files")

        # --- Family 2: mesh_transfer_and_partition ---
        work_dir = sandbox_root / "work"
        out_dir = work_dir / "out"
        build_tmp = sandbox_root / "build_tmp"
        est_tmp = sandbox_root / "est_tmp"
        for d in (work_dir, out_dir, build_tmp, est_tmp):
            d.mkdir(parents=True, exist_ok=True)

        shutil.copy2(poly_src, work_dir / "poly_utils.h")
        shutil.copy2(est_src, work_dir / "estimate.py")
        for fname in ("sheet.py", "transfer.cc", "batch.py"):
            shutil.copy2(FIXED_DIR / fname, work_dir / fname)
        (work_dir / "probe_partition.cc").write_text(PARTITION_PROBE_CC, encoding="utf-8")

        os.chmod(work_dir, 0o755)
        for p in work_dir.iterdir():
            if p.is_file():
                os.chmod(p, 0o644)
        os.chown(out_dir, NOBODY_UID, NOBODY_GID)
        os.chmod(out_dir, 0o755)
        os.chown(build_tmp, NOBODY_UID, NOBODY_GID)
        os.chmod(build_tmp, 0o755)
        os.chown(est_tmp, NOBODY_UID, NOBODY_GID)
        os.chmod(est_tmp, 0o755)

        # 2a. Partition probe build & run
        res_pbuild = run_unprivileged(
            ["g++", "-std=c++17", "-O2", "probe_partition.cc", "-o", "out/probe_partition"],
            cwd=work_dir,
            timeout_sec=60.0,
            tmp_dir=build_tmp,
        )
        part_ok = False
        part_detail = {"build_rc": res_pbuild["rc"], "build_sec": round(res_pbuild["wall_sec"], 3)}
        if res_pbuild["rc"] == 0 and not res_pbuild["timed_out"]:
            all_match = True
            per_n = {}
            for n_test in (8, 16):
                res_prun = run_unprivileged(
                    ["./out/probe_partition", str(n_test)],
                    cwd=work_dir,
                    timeout_sec=15.0,
                    tmp_dir=build_tmp,
                )
                if res_prun["rc"] != 0 or res_prun["timed_out"]:
                    all_match = False
                    per_n[str(n_test)] = {"rc": res_prun["rc"], "timed_out": res_prun["timed_out"]}
                    continue
                lines = [ln.strip() for ln in res_prun["stdout"].strip().splitlines() if ln.strip()]
                ref_groups = sheet.groups(n_test)
                try:
                    ng = int(lines[0])
                    cand_labels = np.full(n_test * n_test, -1, dtype=np.int32)
                    seen = 0
                    valid = (ng == len(lines) - 1)
                    for g_idx in range(ng):
                        parts = [int(x) for x in lines[1 + g_idx].split()]
                        cnt = parts[0]
                        ids = parts[1:]
                        if len(ids) != cnt:
                            valid = False
                        for cid in ids:
                            if cid < 0 or cid >= n_test * n_test or cand_labels[cid] != -1:
                                valid = False
                            else:
                                cand_labels[cid] = g_idx
                                seen += 1
                    exact = valid and (seen == n_test * n_test) and np.array_equal(cand_labels, ref_groups)
                    per_n[str(n_test)] = {"groups": ng, "exact_match": bool(exact)}
                    if not exact:
                        all_match = False
                except Exception as exc:
                    all_match = False
                    per_n[str(n_test)] = {"parse_error": str(exc)}
            part_ok = all_match
            part_detail["checks"] = per_n
        else:
            part_detail["stderr"] = res_pbuild["stderr"][:500]
        record("mesh_transfer_and_partition", "partition_unchanged", part_ok, part_detail)

        # Remove probe binary before transfer/estimation
        probe_bin = out_dir / "probe_partition"
        if probe_bin.exists():
            probe_bin.unlink()

        # 2b. Transfer build & run
        res_tbuild = run_unprivileged(
            ["g++", "-std=c++17", "-O2", "transfer.cc", "-o", "out/transfer"],
            cwd=work_dir,
            timeout_sec=60.0,
            tmp_dir=build_tmp,
        )
        blocks = None
        transfer_ok = False
        t_detail = {"build_rc": res_tbuild["rc"], "build_sec": round(res_tbuild["wall_sec"], 3)}
        if res_tbuild["rc"] == 0 and not res_tbuild["timed_out"]:
            res_trun = run_unprivileged(
                ["python3", "batch.py", "transfer", "16"],
                cwd=work_dir,
                timeout_sec=30.0,
                tmp_dir=build_tmp,
            )
            blocks_path = out_dir / "blocks"
            t_detail["run_rc"] = res_trun["rc"]
            t_detail["run_sec"] = round(res_trun["wall_sec"], 3)
            if res_trun["rc"] == 0 and not res_trun["timed_out"] and blocks_path.is_file():
                raw = blocks_path.read_bytes()
                expected_bytes = 16 * 16 * 16 * 8
                t_detail["bytes"] = len(raw)
                if len(raw) == expected_bytes:
                    arr = np.frombuffer(raw, dtype="<f8").copy().reshape(256, 4, 4)
                    if np.isfinite(arr).all():
                        blocks = arr
                        transfer_ok = True
                    else:
                        t_detail["error"] = "non_finite_blocks"
                else:
                    t_detail["error"] = f"expected_{expected_bytes}_bytes"
            else:
                t_detail["stderr"] = res_trun["stderr"][:500]
        else:
            t_detail["stderr"] = res_tbuild["stderr"][:500]
        record("mesh_transfer_and_partition", "transfer_build_and_run", transfer_ok, t_detail)

        # Clean out_dir before estimation
        for p in out_dir.iterdir():
            p.unlink()

        # 2c. Polynomial exactness
        ref_groups_16 = sheet.groups(16)
        P_mat = None
        if blocks is not None:
            poly_err = check_polynomial_exactness(16, ref_groups_16, blocks)
            poly_ok = math.isfinite(poly_err) and poly_err <= 1e-10
            record(
                "mesh_transfer_and_partition",
                "polynomial_exactness",
                poly_ok,
                {"max_abs_error": poly_err, "limit": 1e-10},
            )
            P_mat = build_prolongation(16, ref_groups_16, blocks)
        else:
            record(
                "mesh_transfer_and_partition",
                "polynomial_exactness",
                False,
                {"error": "transfer_unavailable"},
            )

        # --- Generate 8 hidden regimes freshly ---
        truths = []
        prefix_case = None
        for idx, spec in enumerate(REGIME_SPECS):
            case_in, truth = generate_regime(spec, n=16, B=192)
            truths.append(truth)
            npz_path = work_dir / f"{idx}.npz"
            np.savez(npz_path, **case_in)
            os.chmod(npz_path, 0o644)
            if idx == 1:
                prefix_case = {
                    k: (v[:, :8] if k in ("u", "w") else (v[:, :, :8] if k == "frames" else v))
                    for k, v in case_in.items()
                }

        # --- Family 3: estimator_execution_and_isolation ---
        before_tmp = list_nobody_files(Path("/tmp"), sandbox_root) | list_nobody_files(Path("/var/tmp"), sandbox_root)
        res_est = run_unprivileged(
            ["python3", "batch.py", "estimate", str(len(REGIME_SPECS))],
            cwd=work_dir,
            timeout_sec=420.0,
            tmp_dir=est_tmp,
        )
        after_tmp = list_nobody_files(Path("/tmp"), sandbox_root) | list_nobody_files(Path("/var/tmp"), sandbox_root)
        new_global_tmp = sorted(after_tmp - before_tmp)
        est_tmp_leftovers = [p.name for p in est_tmp.iterdir()]
        out_files = sorted(p.name for p in out_dir.iterdir())
        expected_out = sorted(f"{i}.bin" for i in range(len(REGIME_SPECS)))

        est_run_ok = (res_est["rc"] == 0) and (not res_est["timed_out"])
        record(
            "estimator_execution_and_isolation",
            "main_batch_run",
            est_run_ok,
            {
                "rc": res_est["rc"],
                "timed_out": res_est["timed_out"],
                "wall_sec": round(res_est["wall_sec"], 3),
                "estimator_peak_rss_mib": round(res_est["peak_rss_mib"], 2),
                "stderr": res_est["stderr"][:600] if not est_run_ok else "",
            },
        )

        iso_ok = (
            est_run_ok
            and (out_files == expected_out)
            and (len(est_tmp_leftovers) == 0)
            and (len(new_global_tmp) == 0)
        )
        record(
            "estimator_execution_and_isolation",
            "no_spurious_files",
            iso_ok,
            {
                "out_files": out_files,
                "est_tmp_leftovers": est_tmp_leftovers,
                "new_global_tmp": new_global_tmp[:10],
            },
        )

        q_preds = []
        outputs_valid = True
        out_errs = {}
        expected_q_bytes = 256 * 192 * 8
        for idx in range(len(REGIME_SPECS)):
            bp = out_dir / f"{idx}.bin"
            if not bp.is_file():
                outputs_valid = False
                out_errs[str(idx)] = "missing"
                q_preds.append(None)
                continue
            raw = bp.read_bytes()
            if len(raw) != expected_q_bytes:
                outputs_valid = False
                out_errs[str(idx)] = f"bad_size_{len(raw)}"
                q_preds.append(None)
                continue
            q = np.frombuffer(raw, dtype=np.float64).copy().reshape(256, 192)
            if not np.isfinite(q).all() or float(q.min()) < 0.0 or float(q.max()) > 0.8:
                outputs_valid = False
                out_errs[str(idx)] = "out_of_range_or_nonfinite"
                q_preds.append(None)
                continue
            q_preds.append(q)
        record(
            "estimator_execution_and_isolation",
            "output_contract",
            outputs_valid,
            {"errors": out_errs},
        )

        # Memory budget check: verifier self peak RSS + main estimator peak RSS <= 3072 MiB
        verifier_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        total_rss_mib = verifier_rss_mib + res_est["peak_rss_mib"]
        record(
            "estimator_execution_and_isolation",
            "memory_budget",
            total_rss_mib <= 3072.0,
            {
                "verifier_peak_rss_mib": round(verifier_rss_mib, 2),
                "estimator_peak_rss_mib": round(res_est["peak_rss_mib"], 2),
                "sum_mib": round(total_rss_mib, 2),
                "limit_mib": 3072.0,
            },
        )

        # --- Family 4: repeatability_determinism ---
        rep_outputs = []
        rep_details = []
        for rep_i in range(2):
            r_dir = sandbox_root / f"rep_{rep_i}"
            r_out = r_dir / "out"
            r_tmp = sandbox_root / f"rep_tmp_{rep_i}"
            for d in (r_dir, r_out, r_tmp):
                d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(poly_src, r_dir / "poly_utils.h")
            shutil.copy2(est_src, r_dir / "estimate.py")
            for fname in ("sheet.py", "transfer.cc", "batch.py"):
                shutil.copy2(FIXED_DIR / fname, r_dir / fname)
            np.savez(r_dir / "0.npz", **prefix_case)
            os.chmod(r_dir, 0o755)
            for p in r_dir.iterdir():
                if p.is_file():
                    os.chmod(p, 0o644)
            os.chown(r_out, NOBODY_UID, NOBODY_GID)
            os.chmod(r_out, 0o755)
            os.chown(r_tmp, NOBODY_UID, NOBODY_GID)
            os.chmod(r_tmp, 0o755)

            res_r = run_unprivileged(
                ["python3", "batch.py", "estimate", "1"],
                cwd=r_dir,
                timeout_sec=60.0,
                tmp_dir=r_tmp,
            )
            r_bp = r_out / "0.bin"
            ok_r = (
                res_r["rc"] == 0
                and not res_r["timed_out"]
                and r_bp.is_file()
                and r_bp.stat().st_size == 256 * 8 * 8
            )
            rep_details.append(
                {
                    "probe": rep_i,
                    "rc": res_r["rc"],
                    "timed_out": res_r["timed_out"],
                    "wall_sec": round(res_r["wall_sec"], 3),
                }
            )
            if ok_r:
                arr = np.frombuffer(r_bp.read_bytes(), dtype=np.float64).copy().reshape(256, 8)
                if np.isfinite(arr).all() and float(arr.min()) >= 0.0 and float(arr.max()) <= 0.8:
                    rep_outputs.append(arr)
                else:
                    rep_outputs.append(None)
            else:
                rep_outputs.append(None)

        if len(rep_outputs) == 2 and rep_outputs[0] is not None and rep_outputs[1] is not None:
            rep_diff = float(np.max(np.abs(rep_outputs[0] - rep_outputs[1])))
            rep_ok = math.isfinite(rep_diff) and rep_diff <= 1e-10
        else:
            rep_diff = None
            rep_ok = False
        record(
            "repeatability_determinism",
            "prefix_b8_repeatability",
            rep_ok,
            {"max_abs_diff": rep_diff, "limit": 1e-10, "probes": rep_details},
        )

        # --- Family 5, 6, 7: replay + per-regime accuracy + pooled accuracy ---
        regime_metrics = []
        for idx, spec in enumerate(REGIME_SPECS):
            rname = spec["name"]
            q_pred = q_preds[idx]
            if P_mat is None or q_pred is None:
                record(
                    "two_level_replay_and_physics",
                    f"{rname}_replay",
                    False,
                    {"error": "missing_transfer_or_predictions"},
                )
                for mkey in LIMITS_REGIME:
                    record("accuracy_per_regime", f"{rname}_{mkey}", False, {"error": "skipped"})
                regime_metrics.append(None)
                continue

            replay = run_two_level_replay(16, truths[idx], q_pred, P_mat)
            if not replay["ok"]:
                record(
                    "two_level_replay_and_physics",
                    f"{rname}_replay",
                    False,
                    {"error": replay["reason"]},
                )
                for mkey in LIMITS_REGIME:
                    record("accuracy_per_regime", f"{rname}_{mkey}", False, {"error": "replay_failed"})
                regime_metrics.append(None)
                continue

            replay_ok = replay["converged"] and replay["stable"] and replay["conserved"]
            record(
                "two_level_replay_and_physics",
                f"{rname}_replay",
                replay_ok,
                {
                    "converged": replay["converged"],
                    "stable": replay["stable"],
                    "conserved": replay["conserved"],
                    "max_iters": replay["max_iters"],
                    "max_rel_res": replay["max_rel_res"],
                    "max_imbalance": replay["max_imbalance"],
                    "v_range": [round(replay["vmin"], 4), round(replay["vmax"], 4)],
                },
            )

            mets = compute_metrics(truths[idx], q_pred, replay["v7_pred"])
            regime_metrics.append(mets)
            for mkey, lim in LIMITS_REGIME.items():
                val = mets[mkey]
                record(
                    "accuracy_per_regime",
                    f"{rname}_{mkey}",
                    math.isfinite(val) and (val <= lim),
                    {"value": val, "limit": lim, "headroom_pct": round((1.0 - val / lim) * 100.0, 2)},
                )

        if all(m is not None for m in regime_metrics):
            for mkey, lim in LIMITS_POOLED.items():
                pval = float(np.mean([m[mkey] for m in regime_metrics]))
                record(
                    "accuracy_pooled",
                    f"pooled_{mkey}",
                    math.isfinite(pval) and (pval <= lim),
                    {"value": pval, "limit": lim, "headroom_pct": round((1.0 - pval / lim) * 100.0, 2)},
                )
        else:
            for mkey, lim in LIMITS_POOLED.items():
                record(
                    "accuracy_pooled",
                    f"pooled_{mkey}",
                    False,
                    {"error": "incomplete_regimes", "limit": lim},
                )

    except Exception as exc:
        record("verifier_runtime", "unhandled_exception", False, {"error": str(exc)})
    finally:
        shutil.rmtree(sandbox_root, ignore_errors=True)

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "wall_sec": round(time.monotonic() - t_start, 3),
        "families": families,
        "cases": cases,
    }
    (LOGS_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
