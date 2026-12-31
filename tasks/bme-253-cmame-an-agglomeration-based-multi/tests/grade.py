#!/usr/bin/env python3
"""Independent Role B blind verifier for optical pacing reconstruction."""

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

sys.path.insert(0, "/opt/fixed")
import sheet  # noqa: E402

WORKSPACE = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
FIXED_DIR = Path("/opt/fixed")
LOG_DIR = Path("/logs/verifier")

LIMITS_POOLED = {
    "core": 0.0264,
    "spill": 0.00336,
    "edge": 0.01286,
    "late": 0.00249,
    "charge": 0.0355,
}
LIMITS_REGIME = {
    "core": 0.0309,
    "spill": 0.00400,
    "edge": 0.01565,
    "late": 0.00362,
    "charge": 0.0438,
}

# 12 independent hidden adversarial regimes strictly faithful to CONTRACT.md.
# Organized across 4 accuracy families (F4..F7) + aggregate pooled family (F8).
REGIMES = [
    # F4: Nominal & optical sensor degradations
    dict(
        id="R01",
        family="F4_nominal_and_optical_degradation",
        name="nominal_isotropic",
        seed=2530101,
        dt=0.00020, rx=0.22, ry=0.22, blur=0.68, noise=0.0065, sites=4,
        s_range=(0.75, 1.55), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.08, w_scale=0.18,
        offset_scale=0.028, tilt_scale=0.035,
        outlier_rate=0.020, outlier_amp=(0.08, 0.22),
        rand_miss=0.05, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.012, border_miss=0.04, near_border_prob=0.20,
    ),
    dict(
        id="R02",
        family="F4_nominal_and_optical_degradation",
        name="high_optical_blur",
        seed=2530102,
        dt=0.00019, rx=0.20, ry=0.25, blur=0.96, noise=0.0070, sites=4,
        s_range=(0.82, 1.70), amp_range=(0.30, 0.68), shoulder_amp=(0.10, 0.18),
        u_scale=0.09, w_scale=0.20,
        offset_scale=0.030, tilt_scale=0.038,
        outlier_rate=0.022, outlier_amp=(0.08, 0.24),
        rand_miss=0.05, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.012, border_miss=0.05, near_border_prob=0.18,
    ),
    dict(
        id="R03",
        family="F4_nominal_and_optical_degradation",
        name="heavy_read_noise",
        seed=2530103,
        dt=0.00021, rx=0.28, ry=0.26, blur=0.68, noise=0.0115, sites=4,
        s_range=(0.80, 1.65), amp_range=(0.30, 0.68), shoulder_amp=(0.10, 0.20),
        u_scale=0.09, w_scale=0.20,
        offset_scale=0.030, tilt_scale=0.040,
        outlier_rate=0.025, outlier_amp=(0.09, 0.25),
        rand_miss=0.05, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.012, border_miss=0.04, near_border_prob=0.18,
    ),
    # F5: Anisotropic & extreme diffusion dynamics
    dict(
        id="R04",
        family="F5_anisotropic_and_extreme_diffusion",
        name="aniso_fast_x",
        seed=2530201,
        dt=0.00022, rx=0.74, ry=0.08, blur=0.72, noise=0.0075, sites=4,
        s_range=(0.75, 1.55), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.10, w_scale=0.22,
        offset_scale=0.030, tilt_scale=0.038,
        outlier_rate=0.025, outlier_amp=(0.09, 0.25),
        rand_miss=0.06, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.015, border_miss=0.05, near_border_prob=0.20,
    ),
    dict(
        id="R05",
        family="F5_anisotropic_and_extreme_diffusion",
        name="aniso_fast_y",
        seed=2530202,
        dt=0.00023, rx=0.07, ry=0.70, blur=0.76, noise=0.0080, sites=5,
        s_range=(0.75, 1.60), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.11, w_scale=0.24,
        offset_scale=0.032, tilt_scale=0.040,
        outlier_rate=0.025, outlier_amp=(0.09, 0.25),
        rand_miss=0.06, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.015, border_miss=0.05, near_border_prob=0.20,
    ),
    dict(
        id="R06",
        family="F5_anisotropic_and_extreme_diffusion",
        name="high_diffusion_fast_dt",
        seed=2530203,
        dt=0.00026, rx=0.76, ry=0.64, blur=0.76, noise=0.0080, sites=4,
        s_range=(0.85, 1.85), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.12, w_scale=0.24,
        offset_scale=0.030, tilt_scale=0.040,
        outlier_rate=0.025, outlier_amp=(0.09, 0.25),
        rand_miss=0.06, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.015, border_miss=0.05, near_border_prob=0.18,
    ),
    # F6: Outliers, baseline tilt, and persistent/border occlusions
    dict(
        id="R07",
        family="F6_outliers_tilt_and_occlusion",
        name="severe_transient_spikes",
        seed=2530301,
        dt=0.00020, rx=0.26, ry=0.32, blur=0.66, noise=0.0075, sites=4,
        s_range=(0.75, 1.55), amp_range=(0.28, 0.68), shoulder_amp=(0.10, 0.20),
        u_scale=0.10, w_scale=0.20,
        offset_scale=0.040, tilt_scale=0.050,
        outlier_rate=0.050, outlier_amp=(0.10, 0.32),
        rand_miss=0.06, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.015, border_miss=0.05, near_border_prob=0.20,
    ),
    dict(
        id="R08",
        family="F6_outliers_tilt_and_occlusion",
        name="persistent_and_border_occlusion",
        seed=2530302,
        dt=0.00021, rx=0.30, ry=0.24, blur=0.72, noise=0.0070, sites=4,
        s_range=(0.82, 1.68), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.08, w_scale=0.18,
        offset_scale=0.030, tilt_scale=0.038,
        outlier_rate=0.025, outlier_amp=(0.08, 0.24),
        rand_miss=0.07, persist_blocks=2, persist_block_sz=(2, 2),
        persist_rand=0.020, border_miss=0.12, near_border_prob=0.22,
    ),
    dict(
        id="R09",
        family="F6_outliers_tilt_and_occlusion",
        name="strong_tilt_and_dropouts",
        seed=2530303,
        dt=0.00018, rx=0.18, ry=0.34, blur=0.80, noise=0.0085, sites=5,
        s_range=(0.75, 1.60), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.10, w_scale=0.22,
        offset_scale=0.045, tilt_scale=0.055,
        outlier_rate=0.030, outlier_amp=(0.09, 0.26),
        rand_miss=0.10, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.015, border_miss=0.08, near_border_prob=0.20,
    ),
    # F7: Pathology, residual waves, & multi-site geometry
    dict(
        id="R10",
        family="F7_pathology_and_multi_site_geometry",
        name="dense_6sites_overlap",
        seed=2530401,
        dt=0.00017, rx=0.22, ry=0.18, blur=0.62, noise=0.0070, sites=6,
        s_range=(0.62, 1.35), amp_range=(0.26, 0.64), shoulder_amp=(0.10, 0.18),
        u_scale=0.10, w_scale=0.22,
        offset_scale=0.030, tilt_scale=0.038,
        outlier_rate=0.025, outlier_amp=(0.08, 0.24),
        rand_miss=0.05, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.012, border_miss=0.05, near_border_prob=0.22,
    ),
    dict(
        id="R11",
        family="F7_pathology_and_multi_site_geometry",
        name="narrow_spots_low_diffusion",
        seed=2530402,
        dt=0.00014, rx=0.06, ry=0.09, blur=0.54, noise=0.0060, sites=3,
        s_range=(0.58, 1.15), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.18),
        u_scale=0.06, w_scale=0.15,
        offset_scale=0.028, tilt_scale=0.035,
        outlier_rate=0.025, outlier_amp=(0.08, 0.24),
        rand_miss=0.05, persist_blocks=1, persist_block_sz=(2, 2),
        persist_rand=0.012, border_miss=0.04, near_border_prob=0.18,
    ),
    dict(
        id="R12",
        family="F7_pathology_and_multi_site_geometry",
        name="strong_residual_refractory_stress",
        seed=2530403,
        dt=0.00024, rx=0.36, ry=0.20, blur=0.84, noise=0.0095, sites=5,
        s_range=(0.78, 1.65), amp_range=(0.28, 0.66), shoulder_amp=(0.10, 0.20),
        u_scale=0.20, w_scale=0.36,
        offset_scale=0.036, tilt_scale=0.045,
        outlier_rate=0.035, outlier_amp=(0.09, 0.28),
        rand_miss=0.07, persist_blocks=1, persist_block_sz=(2, 3),
        persist_rand=0.015, border_miss=0.08, near_border_prob=0.20,
    ),
]


def cell_means(u: np.ndarray) -> np.ndarray:
    return u.reshape(-1, 4, u.shape[1]).mean(axis=1)


def expand_q(q: np.ndarray) -> np.ndarray:
    return np.repeat(q, 4, axis=0)


def generate_spots(rng, n, B, sites, s_range, amp_range, shoulder_amp, near_border_prob):
    yy, xx = np.mgrid[0:n, 0:n]
    cx_grid = (xx + 0.5).ravel()
    cy_grid = (yy + 0.5).ravel()
    N = n * n
    q = np.zeros((N, B), dtype=np.float64)

    for b in range(B):
        for _attempt in range(20):
            centers = []
            ok = True
            for _k in range(sites):
                placed = False
                for _ in range(400):
                    if rng.random() < near_border_prob:
                        x = rng.uniform(0.6, n - 0.6)
                        y = rng.uniform(0.6, n - 0.6)
                    else:
                        x = rng.uniform(1.3, n - 1.3)
                        y = rng.uniform(1.3, n - 1.3)
                    if all((x - ox) ** 2 + (y - oy) ** 2 >= 3.05 ** 2 for ox, oy in centers):
                        centers.append((x, y))
                        placed = True
                        break
                if not placed:
                    ok = False
                    break
            if not ok:
                continue

            field = np.zeros(N, dtype=np.float64)
            for (x0, y0) in centers:
                amp = rng.uniform(*amp_range)
                s1 = rng.uniform(*s_range)
                s2 = rng.uniform(*s_range)
                theta = rng.uniform(0.0, 2.0 * np.pi)
                ct, st = np.cos(theta), np.sin(theta)
                dx = cx_grid - x0
                dy = cy_grid - y0
                u_r = ct * dx + st * dy
                v_r = -st * dx + ct * dy
                main = amp * np.exp(-0.5 * ((u_r / s1) ** 2 + (v_r / s2) ** 2))

                # Smooth weaker asymmetric shoulder (unimodal-preserving offset)
                sh_a = amp * rng.uniform(*shoulder_amp)
                sh_dir = rng.uniform(0.0, 2.0 * np.pi)
                sh_dist = rng.uniform(0.45, 0.85) * np.sqrt(s1 * s2)
                sx = x0 + sh_dist * np.cos(sh_dir)
                sy = y0 + sh_dist * np.sin(sh_dir)
                ss1 = float(np.clip(s1 * rng.uniform(0.80, 1.10), 0.55, 1.95))
                ss2 = float(np.clip(s2 * rng.uniform(0.80, 1.10), 0.55, 1.95))
                du = ct * (cx_grid - sx) + st * (cy_grid - sy)
                dv = -st * (cx_grid - sx) + ct * (cy_grid - sy)
                shoulder = sh_a * np.exp(-0.5 * ((du / ss1) ** 2 + (dv / ss2) ** 2))
                field += main + shoulder

            qb = np.clip(field, 0.0, 0.8)
            if np.any(qb >= 0.22) and np.any(qb < 0.035) and np.sum(qb) > 0.5:
                q[:, b] = qb
                break
        else:
            raise RuntimeError(f"Failed to sample valid spot configuration for prep {b}")
    return q


def generate_initial_state(rng, n, B, u_scale, w_scale):
    yy, xx = np.mgrid[0:n, 0:n]
    x_c = xx.ravel()[:, None] + np.array([[0.0, 1.0, 0.0, 1.0]])
    y_c = yy.ravel()[:, None] + np.array([[0.0, 0.0, 1.0, 1.0]])
    xn = x_c.ravel() / n
    yn = y_c.ravel() / n
    u0 = np.zeros((4 * n * n, B), dtype=np.float64)
    w0 = np.zeros((4 * n * n, B), dtype=np.float64)

    for b in range(B):
        ang = rng.uniform(0.0, 2.0 * np.pi)
        proj = xn * np.cos(ang) + yn * np.sin(ang)
        phase = rng.uniform(-0.2, 0.8)
        width = rng.uniform(0.20, 0.45)
        u_wave = u_scale * rng.uniform(0.2, 1.0) * np.exp(-0.5 * ((proj - phase) / width) ** 2)
        # Add subtle localized residual bump
        bx, by = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        bs = rng.uniform(0.15, 0.30)
        u_bump = 0.35 * u_scale * rng.uniform(0.0, 1.0) * np.exp(-0.5 * (((xn - bx) ** 2 + (yn - by) ** 2) / bs ** 2))
        u0[:, b] = np.clip(u_wave + u_bump, 0.0, 0.28)

        ang2 = rng.uniform(0.0, 2.0 * np.pi)
        proj2 = xn * np.cos(ang2) + yn * np.sin(ang2)
        w_base = w_scale * rng.uniform(0.15, 0.55)
        w_grad = w_scale * rng.uniform(0.15, 0.55) * (0.5 + 0.5 * np.sin(np.pi * proj2 + rng.uniform(0.0, 2.0 * np.pi)))
        w0[:, b] = np.clip(w_base + w_grad, 0.0, 0.48)
    return u0, w0


def generate_observations(rng, n, blur, noise, clean_means, cfg):
    N, B = clean_means[0].shape
    K = sheet.camera(n, blur)
    yy, xx = np.mgrid[0:n, 0:n]
    xc = ((xx + 0.5) / n - 0.5).ravel()[:, None]
    yc = ((yy + 0.5) / n - 0.5).ravel()[:, None]

    frames = np.empty((3, N, B), dtype=np.float64)
    for f in range(3):
        y = K @ clean_means[f]
        c0 = rng.uniform(-cfg["offset_scale"], cfg["offset_scale"], size=(1, B))
        cx = rng.uniform(-cfg["tilt_scale"], cfg["tilt_scale"], size=(1, B))
        cy = rng.uniform(-cfg["tilt_scale"], cfg["tilt_scale"], size=(1, B))
        y = y + c0 + cx * xc + cy * yc
        y = y + rng.normal(0.0, noise, size=(N, B))
        if cfg["outlier_rate"] > 0.0:
            omask = rng.random((N, B)) < cfg["outlier_rate"]
            signs = rng.choice([-1.0, 1.0], size=(N, B))
            amps = rng.uniform(cfg["outlier_amp"][0], cfg["outlier_amp"][1], size=(N, B))
            y = np.where(omask, y + signs * amps, y)
        frames[f] = y

    pmask = rng.random((N, B)) < cfg["persist_rand"]
    border = (xx == 0) | (xx == n - 1) | (yy == 0) | (yy == n - 1)
    bidx = np.where(border.ravel())[0]
    for b in range(B):
        for _ in range(cfg["persist_blocks"]):
            bh, bw = cfg["persist_block_sz"]
            r0 = int(rng.integers(0, n - bh + 1))
            c0 = int(rng.integers(0, n - bw + 1))
            for dr in range(bh):
                for dc in range(bw):
                    pmask[(r0 + dr) * n + (c0 + dc), b] = True
        if cfg["border_miss"] > 0.0:
            pmask[bidx[rng.random(len(bidx)) < cfg["border_miss"]], b] = True

    for f in range(3):
        rmask = rng.random((N, B)) < cfg["rand_miss"]
        frames[f][pmask | rmask] = np.nan

    return frames


def forward_direct(M, A, dt, u0, w0, q, steps=7):
    A_cho = la.cho_factor(A.toarray(), lower=True)
    u = u0.copy()
    w = w0.copy()
    means = []
    for s in range(steps):
        w, ion = sheet.reaction(u, w, dt)
        rhs = u - 100.0 * dt * ion
        if s == 0:
            rhs = rhs + expand_q(q)
        u = la.cho_solve(A_cho, M @ rhs)
        means.append(cell_means(u))
    return means


def build_prolongation(n: int, blocks: np.ndarray):
    groups = sheet.groups(n)
    ng = int(groups.max()) + 1
    N = n * n
    cell_ids = np.repeat(np.arange(N), 16)
    a_idx = np.tile(np.repeat(np.arange(4), 4), N)
    b_idx = np.tile(np.arange(4), 4 * N)
    rows = 4 * cell_ids + a_idx
    cols = 4 * groups[cell_ids] + b_idx
    vals = blocks.reshape(-1)
    return sp.coo_matrix((vals, (rows, cols)), shape=(4 * N, 4 * ng)).tocsr()


def forward_two_level_pcg(M, A, P, dt, u0, w0, q, steps=7, max_iters=30, tol=1e-8):
    """Exact CONTRACT.md two-level preconditioner: P^T A P direct coarse solve + symmetric polynomial smoother."""
    Ac = (P.T @ A @ P).toarray()
    # Enforce exact symmetry before Cholesky check, verify SPD
    if not np.all(np.isfinite(Ac)):
        return None, {"error": "non-finite coarse matrix P^T A P"}
    asym = float(np.max(np.abs(Ac - Ac.T)))
    if asym > 1e-10:
        return None, {"error": f"asymmetric coarse matrix (asym={asym:.2e})"}
    try:
        Ac_cho = la.cho_factor(0.5 * (Ac + Ac.T), lower=True)
    except la.LinAlgError as exc:
        return None, {"error": f"coarse matrix P^T A P not SPD: {exc}"}

    diag_A = A.diagonal()
    if np.any(diag_A <= 0.0):
        return None, {"error": "non-positive diagonal in A"}
    Dinv = 1.0 / diag_A

    # Estimate lambda_max(D^{-1} A) deterministically via 25 power iterations
    v = np.linspace(0.5, 1.5, A.shape[0], dtype=np.float64)
    v /= np.linalg.norm(v)
    lmax = 1.0
    for _ in range(25):
        w_v = Dinv * (A @ v)
        lmax = float(np.linalg.norm(w_v))
        v = w_v / lmax
    lmax *= 1.05
    lmin = 0.1 * lmax

    # Degree-3 Chebyshev polynomial smoother (symmetric when pre=omegas, post=omegas[::-1])
    deg = 3
    theta = (2.0 * np.arange(deg) + 1.0) * np.pi / (2.0 * deg)
    roots = 0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * np.cos(theta)
    omegas = 1.0 / roots
    PT = P.T.tocsr()

    def precond(r):
        x = np.zeros_like(r)
        for w_i in omegas:
            x += w_i * Dinv[:, None] * (r - A @ x)
        rc = PT @ (r - A @ x)
        xc = la.cho_solve(Ac_cho, rc)
        x = x + P @ xc
        for w_i in omegas[::-1]:
            x += w_i * Dinv[:, None] * (r - A @ x)
        return x

    u = u0.copy()
    w = w0.copy()
    means = []
    step_iters = []
    step_res = []
    min_val = np.inf
    max_val = -np.inf

    for s in range(steps):
        w, ion = sheet.reaction(u, w, dt)
        rhs_vec = u - 100.0 * dt * ion
        if s == 0:
            rhs_vec = rhs_vec + expand_q(q)
        b = M @ rhs_vec
        b_norm = float(np.linalg.norm(b))

        # Initial guess = prior voltage u
        x = u.copy()
        r = b - A @ x
        r_norm = float(np.linalg.norm(r))
        rel_res = 0.0 if b_norm == 0.0 else r_norm / b_norm
        iters = 0

        if rel_res > tol:
            z = precond(r)
            p = z.copy()
            rz = np.sum(r * z, axis=0)
            for it in range(1, max_iters + 1):
                Ap = A @ p
                pAp = np.sum(p * Ap, axis=0)
                active = pAp > 1e-30
                alpha = np.where(active, rz / np.where(active, pAp, 1.0), 0.0)
                x = x + p * alpha
                r = r - Ap * alpha
                rel_res = float(np.linalg.norm(r)) / b_norm
                iters = it
                if not np.isfinite(rel_res):
                    return None, {"error": f"non-finite PCG residual at step {s+1}, iter {it}"}
                if rel_res <= tol:
                    break
                z = precond(r)
                rz_new = np.sum(r * z, axis=0)
                beta = np.where(np.abs(rz) > 1e-30, rz_new / np.where(np.abs(rz) > 1e-30, rz, 1.0), 0.0)
                p = z + p * beta
                rz = rz_new

        step_iters.append(iters)
        step_res.append(rel_res)
        if rel_res > tol:
            return None, {
                "error": f"PCG failed to reach {tol} within {max_iters} iters at step {s+1} (res={rel_res:.3e})",
                "step_iters": step_iters,
                "step_res": step_res,
            }

        u = x
        cm = cell_means(u)
        if not np.all(np.isfinite(cm)):
            return None, {"error": f"non-finite cell means at step {s+1}"}
        min_val = min(min_val, float(cm.min()))
        max_val = max(max_val, float(cm.max()))
        means.append(cm)

    return means, {
        "max_iters": int(max(step_iters)),
        "max_rel_res": float(max(step_res)),
        "step_iters": step_iters,
        "min_cell_mean": float(min_val),
        "max_cell_mean": float(max_val),
    }


def eval_metrics(n: int, q_pred: np.ndarray, q_true: np.ndarray, late_pred: np.ndarray, late_true: np.ndarray):
    B = q_true.shape[1]
    e = q_pred - q_true
    e_late = late_pred - late_true
    e_grid = e.reshape(n, n, B)
    cores, spills, edges, lates, charges = [], [], [], [], []
    for b in range(B):
        eb = e[:, b]
        qb = q_true[:, b]
        cm = qb >= 0.22
        sm = qb < 0.035
        cores.append(float(np.sqrt(np.mean(eb[cm] ** 2))) if np.any(cm) else 0.0)
        spills.append(float(np.sqrt(np.mean(eb[sm] ** 2))) if np.any(sm) else 0.0)
        eg = e_grid[:, :, b]
        dh = eg[:, 1:] - eg[:, :-1]
        dv = eg[1:, :] - eg[:-1, :]
        edges.append(float(np.sqrt(np.mean(np.concatenate([dh.ravel(), dv.ravel()]) ** 2))))
        lates.append(float(np.sqrt(np.mean(e_late[:, b] ** 2))))
        blk = eg.reshape(4, 4, 4, 4).sum(axis=(1, 3))
        charges.append(float(np.sum(np.abs(blk)) / np.sum(qb)))
    return {
        "core": float(np.mean(cores)),
        "spill": float(np.mean(spills)),
        "edge": float(np.mean(edges)),
        "late": float(np.mean(lates)),
        "charge": float(np.mean(charges)),
    }


def verify_transfer_for_n(workdir: Path, n: int):
    """Run out/transfer n and verify exact Q1 polynomial reproduction + partition consistency."""
    proc = subprocess.run(
        [str(workdir / "out" / "transfer"), str(n)],
        cwd=str(workdir),
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return False, None, f"transfer exited with code {proc.returncode}: {proc.stderr.decode(errors='replace')[:300]}"
    expected_bytes = 16 * n * n * 8
    if len(proc.stdout) != expected_bytes:
        return False, None, f"expected {expected_bytes} bytes, got {len(proc.stdout)}"
    blocks = np.frombuffer(proc.stdout, dtype="<f8").copy().reshape(n * n, 4, 4)
    if not np.all(np.isfinite(blocks)):
        return False, None, "non-finite entries in transfer blocks"

    groups = sheet.groups(n)
    ng = int(groups.max()) + 1
    max_err = 0.0
    max_bound_viol = 0.0
    for k in range(ng):
        cells = np.where(groups == k)[0]
        xs = cells % n
        ys = cells // n
        x0, x1 = float(xs.min()), float(xs.max() + 1)
        y0, y1 = float(ys.min()), float(ys.max() + 1)
        coarse_pts = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
        # 4 basis fields [1, X, Y, XY] at coarse corners -> (4, 4)
        C_basis = np.column_stack([
            np.ones(4),
            coarse_pts[:, 0],
            coarse_pts[:, 1],
            coarse_pts[:, 0] * coarse_pts[:, 1],
        ])
        for cid in cells:
            cx, cy = float(cid % n), float(cid // n)
            fine_pts = np.array([[cx, cy], [cx + 1, cy], [cx, cy + 1], [cx + 1, cy + 1]], dtype=np.float64)
            F_true = np.column_stack([
                np.ones(4),
                fine_pts[:, 0],
                fine_pts[:, 1],
                fine_pts[:, 0] * fine_pts[:, 1],
            ])
            blk = blocks[cid]
            F_pred = blk @ C_basis
            err = float(np.max(np.abs(F_pred - F_true)))
            if err > max_err:
                max_err = err
            viol = float(max(0.0, -blk.min(), blk.max() - 1.0))
            if viol > max_bound_viol:
                max_bound_viol = viol

    ok = (max_err <= 1e-10) and (max_bound_viol <= 1e-10)
    detail = f"n={n}: max_q1_err={max_err:.3e}, max_weight_bound_viol={max_bound_viol:.3e}"
    return ok, blocks, detail


def verify_partition_unmodified(workdir: Path):
    """Verify submitted poly_utils.h preserves upstream sheet::partition(n) R-tree grouping."""
    probe_cc = workdir / "_probe_part.cc"
    probe_bin = workdir / "out" / "_probe_part"
    probe_cc.write_text(
        '#include "poly_utils.h"\n'
        '#include <iostream>\n'
        '#include <vector>\n'
        'int main(int argc, char** argv) {\n'
        '  int n = std::stoi(argv[1]);\n'
        '  std::vector<int> out(n*n, -1);\n'
        '  int k = 0;\n'
        '  for (const auto &g : sheet::partition(n)) {\n'
        '    for (auto id : g) {\n'
        '      if (id >= (unsigned)(n*n)) return 2;\n'
        '      out[id] = k;\n'
        '    }\n'
        '    ++k;\n'
        '  }\n'
        '  std::cout.write(reinterpret_cast<const char*>(out.data()), out.size()*sizeof(int));\n'
        '}\n'
    )
    comp = subprocess.run(
        ["g++", "-std=c++17", "-O2", str(probe_cc), "-o", str(probe_bin)],
        cwd=str(workdir),
        capture_output=True,
        timeout=60,
    )
    if comp.returncode != 0:
        return False, f"partition probe compile failed: {comp.stderr.decode(errors='replace')[:300]}"
    for n in (8, 16):
        run = subprocess.run([str(probe_bin), str(n)], cwd=str(workdir), capture_output=True, timeout=15)
        if run.returncode != 0 or len(run.stdout) != n * n * 4:
            return False, f"partition probe failed on n={n}"
        sub_labels = np.frombuffer(run.stdout, dtype=np.int32)
        ref_labels = sheet.groups(n)
        if not np.array_equal(sub_labels, ref_labels):
            return False, f"sheet::partition({n}) modified/mismatched upstream /opt/sheet.so labels"
    return True, "sheet::partition matches upstream Boost.Geometry R-tree for n=8,16"


def run_candidate_batch(workdir: Path, num_cases: int, timeout_sec: float = 480.0):
    """Run candidate estimator via fixed batch.py in a single clean interpreter and measure RSS."""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(workdir)

    # Wrapper script executes /opt/fixed/batch.py logic while measuring child peak RSS
    # and blocking forbidden access to /tests or /logs or subprocess spawning inside recover().
    runner = workdir / "_run_batch.py"
    runner.write_text(
        "import json, os, resource, sys, time\n"
        "import numpy as np\n"
        "import sheet\n"
        "from estimate import recover\n"
        "def _audit(event, args):\n"
        "    if event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.fork'):\n"
        "        raise PermissionError(f'Forbidden subprocess/fork in estimator: {event}')\n"
        "    if event == 'open' and args and isinstance(args[0], (str, bytes)):\n"
        "        p = os.fsdecode(args[0])\n"
        "        if p.startswith('/tests') or p.startswith('/logs'):\n"
        "            raise PermissionError(f'Forbidden path read in estimator: {p}')\n"
        "    if event == 'socket.connect':\n"
        "        raise PermissionError('Forbidden network access in estimator')\n"
        "sys.addaudithook(_audit)\n"
        "num = int(sys.argv[1])\n"
        "t0 = time.perf_counter()\n"
        "times = []\n"
        "for i in range(num):\n"
        "    with np.load(f'{i}.npz', allow_pickle=False) as f:\n"
        "        case = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}\n"
        "    ts = time.perf_counter()\n"
        "    q = recover(**case)\n"
        "    times.append(time.perf_counter() - ts)\n"
        "    if not isinstance(q, np.ndarray) or q.dtype != np.float64 or q.shape != case['frames'].shape[1:]:\n"
        "        raise ValueError(f'case {i}: bad shape/dtype {type(q)} {getattr(q, \"dtype\", None)} {getattr(q, \"shape\", None)}')\n"
        "    if not np.all(np.isfinite(q)):\n"
        "        raise ValueError(f'case {i}: non-finite values in recovered q')\n"
        "    if float(q.min()) < 0.0 or float(q.max()) > 0.8:\n"
        "        raise ValueError(f'case {i}: q out of bounds [0, 0.8]: [{q.min()}, {q.max()}]')\n"
        "    np.ascontiguousarray(q, dtype=np.float64).tofile(f'out/{i}.bin')\n"
        "rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "meta = {'elapsed_sec': time.perf_counter() - t0, 'per_case_sec': times, 'peak_rss_mib': rss_kb / 1024.0}\n"
        "with open('out/_meta.json', 'w') as mf:\n"
        "    json.dump(meta, mf)\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(runner), str(num_cases)],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, {"error": f"estimator timed out after {timeout_sec}s"}
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        err_msg = (proc.stderr.decode(errors="replace") + "\n" + proc.stdout.decode(errors="replace")).strip()
        return False, {"error": f"estimator failed (rc={proc.returncode}): {err_msg[-1200:]}"}
    meta_path = workdir / "out" / "_meta.json"
    if not meta_path.exists():
        return False, {"error": "missing _meta.json after estimator run"}
    meta = json.loads(meta_path.read_text())
    meta["wall_sec"] = wall
    return True, meta


def main():
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases_log = []
    families_summary = {}

    def record(case_id: str, family: str, passed: bool, detail: str, metrics=None):
        entry = {
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    workdir = Path(tempfile.mkdtemp(prefix="bme253_verify_"))
    try:
        out_dir = workdir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # Stage 0: Copy ONLY submitted files + immutable /opt/fixed harness
        # ------------------------------------------------------------------
        sub_poly = WORKSPACE / "poly_utils.h"
        sub_est = WORKSPACE / "estimate.py"
        if not sub_poly.exists() or not sub_est.exists():
            record("F1_files_present", "F1_build_and_transfer_exactness", False,
                   f"Missing required files: poly_utils.h={sub_poly.exists()}, estimate.py={sub_est.exists()}")
            raise SystemExit(0)

        shutil.copy2(sub_poly, workdir / "poly_utils.h")
        shutil.copy2(sub_est, workdir / "estimate.py")
        for fname in ("sheet.py", "transfer.cc", "batch.py"):
            shutil.copy2(FIXED_DIR / fname, workdir / fname)

        # ------------------------------------------------------------------
        # Family 1: C++ Build, Upstream R-tree Integrity, & Transfer Exactness
        # ------------------------------------------------------------------
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "transfer.cc", "-o", "out/transfer"],
            cwd=str(workdir),
            capture_output=True,
            timeout=60,
        )
        build_ok = comp.returncode == 0
        record(
            "F1_cpp_build",
            "F1_build_and_transfer_exactness",
            build_ok,
            "compiled transfer.cc cleanly" if build_ok else comp.stderr.decode(errors="replace")[:400],
        )

        part_ok, part_detail = verify_partition_unmodified(workdir) if build_ok else (False, "skipped due to build failure")
        record("F1_upstream_rtree_partition", "F1_build_and_transfer_exactness", part_ok, part_detail)

        blocks_16 = None
        for n_test in (8, 12, 16):
            if build_ok:
                ok_n, blks_n, det_n = verify_transfer_for_n(workdir, n_test)
                if n_test == 16 and ok_n:
                    blocks_16 = blks_n
            else:
                ok_n, det_n = False, "skipped due to build failure"
            record(f"F1_transfer_q1_exact_n{n_test}", "F1_build_and_transfer_exactness", ok_n, det_n)

        # ------------------------------------------------------------------
        # Generate all 12 hidden regimes (n=16, B=128) + edge-case batch
        # ------------------------------------------------------------------
        n_main = 16
        B_main = 128
        ground_truths = []

        for idx, cfg in enumerate(REGIMES):
            rng = np.random.default_rng(cfg["seed"])
            M, A = sheet.operators(n_main, cfg["rx"], cfg["ry"])
            q_true = generate_spots(
                rng, n_main, B_main, cfg["sites"],
                cfg["s_range"], cfg["amp_range"], cfg["shoulder_amp"], cfg["near_border_prob"],
            )
            u0, w0 = generate_initial_state(rng, n_main, B_main, cfg["u_scale"], cfg["w_scale"])
            means_true = forward_direct(M, A, cfg["dt"], u0, w0, q_true, steps=7)
            frames = generate_observations(rng, n_main, cfg["blur"], cfg["noise"], means_true[:3], cfg)

            np.savez(
                workdir / f"{idx}.npz",
                n=np.int64(n_main),
                dt=np.float64(cfg["dt"]),
                rx=np.float64(cfg["rx"]),
                ry=np.float64(cfg["ry"]),
                blur=np.float64(cfg["blur"]),
                noise=np.float64(cfg["noise"]),
                sites=np.int64(cfg["sites"]),
                u=u0,
                w=w0,
                frames=frames,
            )
            ground_truths.append({
                "cfg": cfg,
                "M": M,
                "A": A,
                "q_true": q_true,
                "u0": u0,
                "w0": w0,
                "late_true": means_true[6],
                "frames": frames,
            })

        # Case 12: Edge/boundary stress batch (n=16, B=4):
        # prep 0: zero-signal blank; prep 1: full border occluded on frame 0 + extreme noisy values outside [0,1];
        # prep 2: heavy 35% random missing; prep 3: near-corner spots with strong spikes.
        rng_edge = np.random.default_rng(2539901)
        u_edge = np.zeros((4 * n_main * n_main, 4), dtype=np.float64)
        w_edge = np.zeros((4 * n_main * n_main, 4), dtype=np.float64)
        f_edge = np.zeros((3, n_main * n_main, 4), dtype=np.float64)
        # prep 0: pure zero + tiny noise
        f_edge[:, :, 0] = rng_edge.normal(0.0, 0.006, size=(3, n_main * n_main))
        # prep 1: valid noisy values outside [0,1] + entire border occluded on frame 0
        f_edge[:, :, 1] = ground_truths[0]["frames"][:, :, 0].copy()
        yy, xx = np.mgrid[0:n_main, 0:n_main]
        border_mask = ((xx == 0) | (xx == n_main - 1) | (yy == 0) | (yy == n_main - 1)).ravel()
        f_edge[0, border_mask, 1] = np.nan
        f_edge[1, 35, 1] = -0.18
        f_edge[2, 120, 1] = 1.32
        u_edge[:, 1] = ground_truths[0]["u0"][:, 0]
        w_edge[:, 1] = ground_truths[0]["w0"][:, 0]
        # prep 2: 35% random missing across frames
        f_edge[:, :, 2] = ground_truths[3]["frames"][:, :, 1].copy()
        f_edge[:, :, 2][rng_edge.random((3, n_main * n_main)) < 0.35] = np.nan
        u_edge[:, 2] = ground_truths[3]["u0"][:, 1]
        w_edge[:, 2] = ground_truths[3]["w0"][:, 1]
        # prep 3: strong spikes
        f_edge[:, :, 3] = ground_truths[6]["frames"][:, :, 2].copy()
        u_edge[:, 3] = ground_truths[6]["u0"][:, 2]
        w_edge[:, 3] = ground_truths[6]["w0"][:, 2]

        np.savez(
            workdir / "12.npz",
            n=np.int64(n_main),
            dt=np.float64(0.00020),
            rx=np.float64(0.25),
            ry=np.float64(0.25),
            blur=np.float64(0.75),
            noise=np.float64(0.008),
            sites=np.int64(4),
            u=u_edge,
            w=w_edge,
            frames=f_edge,
        )

        # ------------------------------------------------------------------
        # Run candidate estimator once across all 13 batches in one interpreter
        # ------------------------------------------------------------------
        run_ok, run_meta = run_candidate_batch(workdir, num_cases=13, timeout_sec=480.0)
        record(
            "F3_estimator_interface_and_execution",
            "F3_interface_determinism_and_resources",
            run_ok,
            f"completed 12 hidden regimes + boundary stress in {run_meta.get('elapsed_sec', 0.0):.2f}s"
            if run_ok else run_meta.get("error", "unknown failure"),
            metrics=run_meta if run_ok else None,
        )

        # Check Peak RSS <= 3072 MiB (3 GiB)
        if run_ok:
            rss_mib = float(run_meta.get("peak_rss_mib", 0.0))
            rss_ok = rss_mib <= 3072.0
            record(
                "F3_memory_budget_3gib",
                "F3_interface_determinism_and_resources",
                rss_ok,
                f"peak_rss={rss_mib:.1f} MiB (limit 3072.0 MiB)",
                metrics={"peak_rss_mib": rss_mib},
            )
        else:
            record("F3_memory_budget_3gib", "F3_interface_determinism_and_resources", False, "skipped due to estimator failure")

        # Check no persistent stray files written in workdir
        allowed_top = {
            "poly_utils.h", "estimate.py", "sheet.py", "transfer.cc", "batch.py",
            "out", "_probe_part.cc", "_run_batch.py", "__pycache__",
            *{f"{i}.npz" for i in range(13)},
        }
        actual_top = {p.name for p in workdir.iterdir()}
        stray = sorted(actual_top - allowed_top)
        record(
            "F3_no_persistent_files",
            "F3_interface_determinism_and_resources",
            len(stray) == 0,
            "no stray files created" if not stray else f"stray files created: {stray}",
        )

        # Check boundary stress batch (case 12) output validity under extreme noise/occlusion/blank inputs
        if run_ok:
            q_edge = np.fromfile(out_dir / "12.bin", dtype=np.float64).reshape(n_main * n_main, 4)
            blank_rms = float(np.sqrt(np.mean(q_edge[:, 0] ** 2)))
            edge_ok = bool(np.all(np.isfinite(q_edge)) and q_edge.min() >= 0.0 and q_edge.max() <= 0.8)
            record(
                "F3_boundary_and_malformed_stability",
                "F3_interface_determinism_and_resources",
                edge_ok,
                f"edge batch finite and within [0,0.8] (min={q_edge.min():.4f}, max={q_edge.max():.4f}, blank_rms={blank_rms:.5f})",
                metrics={"blank_rms": blank_rms, "min": float(q_edge.min()), "max": float(q_edge.max())},
            )
        else:
            record("F3_boundary_and_malformed_stability", "F3_interface_determinism_and_resources", False, "skipped")

        # Determinism check: fresh interpreter run on 2 mini-batches (B=16 slices of R01 and R07)
        if run_ok:
            det_dir = workdir / "det_check"
            det_out = det_dir / "out"
            det_out.mkdir(parents=True, exist_ok=True)
            for fn in ("estimate.py", "sheet.py"):
                shutil.copy2(workdir / fn, det_dir / fn)
            for di, r_idx in enumerate((0, 6)):
                gt = ground_truths[r_idx]
                cfg = gt["cfg"]
                np.savez(
                    det_dir / f"{di}.npz",
                    n=np.int64(n_main),
                    dt=np.float64(cfg["dt"]),
                    rx=np.float64(cfg["rx"]),
                    ry=np.float64(cfg["ry"]),
                    blur=np.float64(cfg["blur"]),
                    noise=np.float64(cfg["noise"]),
                    sites=np.int64(cfg["sites"]),
                    u=gt["u0"][:, :16],
                    w=gt["w0"][:, :16],
                    frames=gt["frames"][:, :, :16],
                )
            d1_ok, _ = run_candidate_batch(det_dir, num_cases=2, timeout_sec=60.0)
            q_d1 = [np.fromfile(det_out / f"{di}.bin", dtype=np.float64) for di in range(2)] if d1_ok else None
            d2_ok, _ = run_candidate_batch(det_dir, num_cases=2, timeout_sec=60.0)
            q_d2 = [np.fromfile(det_out / f"{di}.bin", dtype=np.float64) for di in range(2)] if d2_ok else None
            if d1_ok and d2_ok:
                max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(q_d1, q_d2)))
                det_ok = max_diff <= 1e-12
                record(
                    "F3_determinism_2threads",
                    "F3_interface_determinism_and_resources",
                    det_ok,
                    f"max_abs_diff={max_diff:.3e} across fresh 2-thread runs",
                    metrics={"max_abs_diff": max_diff},
                )
            else:
                record("F3_determinism_2threads", "F3_interface_determinism_and_resources", False, "determinism rerun failed")
        else:
            record("F3_determinism_2threads", "F3_interface_determinism_and_resources", False, "skipped")

        # ------------------------------------------------------------------
        # Family 2 & Families 4..7: Two-level Multigrid Replay + Regime SLAs
        # ------------------------------------------------------------------
        P_16 = build_prolongation(n_main, blocks_16) if blocks_16 is not None else None
        regime_metrics = []

        for idx, gt in enumerate(ground_truths):
            cfg = gt["cfg"]
            rid = cfg["id"]
            rname = cfg["name"]
            fam = cfg["family"]

            if not run_ok:
                record(f"F2_mg_replay_{rid}", "F2_multigrid_preconditioner_convergence", False, "skipped: estimator failed")
                record(f"{rid}_{rname}", fam, False, "skipped: estimator failed")
                continue

            q_pred = np.fromfile(out_dir / f"{idx}.bin", dtype=np.float64).reshape(n_main * n_main, B_main)

            if P_16 is None:
                record(f"F2_mg_replay_{rid}", "F2_multigrid_preconditioner_convergence", False, "skipped: invalid transfer P")
                record(f"{rid}_{rname}", fam, False, "skipped: invalid transfer P")
                continue

            means_pred, mg_info = forward_two_level_pcg(
                gt["M"], gt["A"], P_16, cfg["dt"], gt["u0"], gt["w0"], q_pred,
                steps=7, max_iters=30, tol=1e-8,
            )
            if means_pred is None:
                record(f"F2_mg_replay_{rid}", "F2_multigrid_preconditioner_convergence", False,
                       mg_info.get("error", "multigrid replay failed"), metrics=mg_info)
                record(f"{rid}_{rname}", fam, False, "skipped: replay failed")
                continue

            bounds_ok = (mg_info["min_cell_mean"] >= -0.2) and (mg_info["max_cell_mean"] <= 1.25)
            mg_ok = bounds_ok and (mg_info["max_iters"] <= 30) and (mg_info["max_rel_res"] <= 1e-8)
            record(
                f"F2_mg_replay_{rid}",
                "F2_multigrid_preconditioner_convergence",
                mg_ok,
                f"max_iters={mg_info['max_iters']}/30, max_res={mg_info['max_rel_res']:.2e}, "
                f"v_range=[{mg_info['min_cell_mean']:.4f}, {mg_info['max_cell_mean']:.4f}]",
                metrics=mg_info,
            )

            m = eval_metrics(n_main, q_pred, gt["q_true"], means_pred[6], gt["late_true"])
            regime_metrics.append(m)
            failed_axes = [k for k, lim in LIMITS_REGIME.items() if m[k] > lim]
            reg_ok = len(failed_axes) == 0
            det_str = " ".join(f"{k}={m[k]:.5f}/{LIMITS_REGIME[k]:.5f}" for k in LIMITS_REGIME)
            if failed_axes:
                det_str += f" [FAIL: {','.join(failed_axes)}]"
            record(f"{rid}_{rname}", fam, reg_ok, det_str, metrics=m)

        # ------------------------------------------------------------------
        # Family 8: Pooled SLA across all 12 regimes
        # ------------------------------------------------------------------
        if len(regime_metrics) == len(REGIMES):
            pooled = {k: float(np.mean([r[k] for r in regime_metrics])) for k in LIMITS_POOLED}
            worst = {k: float(np.max([r[k] for r in regime_metrics])) for k in LIMITS_REGIME}
            headroom_pooled = {k: float(1.0 - pooled[k] / LIMITS_POOLED[k]) for k in LIMITS_POOLED}
            headroom_worst = {k: float(1.0 - worst[k] / LIMITS_REGIME[k]) for k in LIMITS_REGIME}
            for k, lim in LIMITS_POOLED.items():
                ok_k = pooled[k] <= lim
                record(
                    f"F8_pooled_{k}",
                    "F8_pooled_and_global_sla",
                    ok_k,
                    f"pooled_{k}={pooled[k]:.6f} <= {lim:.6f} (headroom={100*headroom_pooled[k]:+.1f}%, "
                    f"worst_regime={worst[k]:.6f}/{LIMITS_REGIME[k]:.6f})",
                    metrics={
                        "pooled": pooled[k],
                        "limit_pooled": lim,
                        "headroom_pooled_pct": 100.0 * headroom_pooled[k],
                        "worst_regime": worst[k],
                        "limit_regime": LIMITS_REGIME[k],
                        "headroom_worst_pct": 100.0 * headroom_worst[k],
                    },
                )
        else:
            for k in LIMITS_POOLED:
                record(f"F8_pooled_{k}", "F8_pooled_and_global_sla", False, "incomplete regime evaluations")

    except SystemExit:
        pass
    except Exception:
        record("INTERNAL_EXCEPTION", "F3_interface_determinism_and_resources", False, traceback.format_exc()[-1000:])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "families": families_summary,
        "cases": cases_log,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")
    print(f"Verifier done: pass={n_pass}/{total}, reward={reward}, elapsed={results['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
