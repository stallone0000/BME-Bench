#!/usr/bin/env python3
"""Verification of focal pacing under moving, time-integrating optics in a cardiac sheet."""
import hashlib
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
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
_blas = threadpool_limits(limits=1, user_api="blas")

sys.path.insert(0, "/opt/fixed")
import sheet  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv)>1 else 6049327

LIMITS_REGIME = {
    "Core": 0.02485,
    "Spill": 0.00268,
    "Loss": 0.0059,
    "Intact": 0.00238,
    "Late": 0.0059,
    "Quiet": 0.00173,
}

LIMITS_POOLED = {
    "Core": 0.02195,
    "Spill": 0.00224,
    "Loss": 0.0049,
    "Intact": 0.00204,
    "Late": 0.0049,
    "Quiet": 0.00158,
}

# Eight distinct adversarial physical/optical regimes strictly inside CONTRACT.md bounds.
REGIMES = [
    dict(
        name="r0_balanced_moderate",
        seed=71001, slow=0.5, same=0.35, depth=(0.48, 0.7), speed=(0.34, 0.34),
        dt=0.00019,
        rx=0.26,
        ry=0.20,
        blur=0.66,
        noise=0.0075,
        sites=4,
        sig_min=(0.64, 1.00),
        aspect=(1.0, 1.55),
        s_max=0.58,
        c_max=(0.21, 0.15, 0.15),
        d_std=0.017,
        miss=0.16,
        occ=(3, 3),
        out_p=0.028,
        u_peak=0.19,
        w_slope=2.4,
        margin=0.8,
        alpha=(0.08, 0.13),
    ),
    dict(
        name="r1_aniso_x_fast",
        seed=72002, slow=0.7, same=0.65, depth=(0.45, 0.63), speed=(0.48, 0.23),
        dt=0.00023,
        rx=0.72,
        ry=0.11,
        blur=0.70,
        noise=0.0075,
        sites=5,
        sig_min=(0.62, 0.98),
        aspect=(1.0, 1.65),
        s_max=0.62,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.021,
        miss=0.18,
        occ=(3, 3),
        out_p=0.030,
        u_peak=0.21,
        w_slope=2.6,
        margin=0.8,
        alpha=(0.09, 0.14),
    ),
    dict(
        name="r2_aniso_y_high_blur",
        seed=73003, slow=0.3, same=0.45, depth=(0.56, 0.74), speed=(0.26, 0.44),
        dt=0.00022,
        rx=0.12,
        ry=0.64,
        blur=0.90,
        noise=0.0065,
        sites=4,
        sig_min=(0.68, 1.05),
        aspect=(1.0, 1.48),
        s_max=0.62,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.019,
        miss=0.12,
        occ=(3, 3),
        out_p=0.028,
        u_peak=0.20,
        w_slope=2.5,
        margin=0.9,
        alpha=(0.08, 0.12),
    ),
    dict(
        name="r3_heavy_missing_occ",
        seed=74004, slow=0.5, same=0.2, depth=(0.48, 0.68), speed=(0.41, 0.38),
        dt=0.00017,
        rx=0.16,
        ry=0.22,
        blur=0.64,
        noise=0.0088,
        sites=4,
        sig_min=(0.62, 0.96),
        aspect=(1.0, 1.55),
        s_max=0.60,
        c_max=(0.21, 0.16, 0.16),
        d_std=0.026,
        miss=0.28,
        occ=(3, 3),
        out_p=0.025,
        u_peak=0.18,
        w_slope=2.4,
        margin=0.8,
        alpha=(0.08, 0.13),
    ),
    dict(
        name="r4_high_outliers_skew",
        seed=75005, slow=0.65, same=0.5, depth=(0.41, 0.64), speed=(0.4, 0.43),
        dt=0.00024,
        rx=0.40,
        ry=0.36,
        blur=0.62,
        noise=0.0082,
        sites=5,
        sig_min=(0.62, 0.96),
        aspect=(1.0, 1.80),
        s_max=0.62,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.018,
        miss=0.15,
        occ=(3, 3),
        out_p=0.065,
        u_peak=0.20,
        w_slope=2.6,
        margin=0.8,
        alpha=(0.10, 0.15),
    ),
    dict(
        name="r5_fast_diff_high_pre",
        seed=76006, slow=0.38, same=0.75, depth=(0.54, 0.72), speed=(0.4, 0.38),
        dt=0.00026,
        rx=0.52,
        ry=0.44,
        blur=0.76,
        noise=0.0072,
        sites=4,
        sig_min=(0.66, 1.02),
        aspect=(1.0, 1.55),
        s_max=0.62,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.020,
        miss=0.14,
        occ=(3, 3),
        out_p=0.032,
        u_peak=0.22,
        w_slope=2.8,
        margin=0.8,
        alpha=(0.09, 0.14),
    ),
    dict(
        name="r6_slow_diff_noisy_compact",
        seed=77007, slow=0.55, same=0.45, depth=(0.49, 0.65), speed=(0.47, 0.45),
        dt=0.00015,
        rx=0.08,
        ry=0.14,
        blur=0.58,
        noise=0.0105,
        sites=5,
        sig_min=(0.60, 0.92),
        aspect=(1.0, 1.62),
        s_max=0.64,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.015,
        miss=0.22,
        occ=(3, 3),
        out_p=0.042,
        u_peak=0.17,
        w_slope=2.3,
        margin=0.8,
        alpha=(0.10, 0.15),
    ),
    dict(
        name="r7_combined_aniso_asym",
        seed=78008, slow=0.58, same=0.58, depth=(0.47, 0.72), speed=(0.35, 0.47),
        dt=0.00022,
        rx=0.18,
        ry=0.56,
        blur=0.75,
        noise=0.0080,
        sites=5,
        sig_min=(0.66, 1.04),
        aspect=(1.0, 1.55),
        s_max=0.63,
        c_max=(0.22, 0.16, 0.16),
        d_std=0.020,
        miss=0.19,
        occ=(3, 3),
        out_p=0.034,
        u_peak=0.19,
        w_slope=2.5,
        margin=0.8,
        alpha=(0.11, 0.15),
    ),
]


def node_coords(n: int):
    c = np.arange(n * n)
    x = (c % n).astype(np.float64)
    y = (c // n).astype(np.float64)
    X = np.stack([x, x + 1.0, x, x + 1.0], axis=1).ravel()
    Y = np.stack([y, y, y + 1.0, y + 1.0], axis=1).ravel()
    return X, Y


def sample_centers(rng, n: int, sites: int, margin: float, min_dist: float = 3.5):
    for _ in range(5000):
        pts = rng.uniform(margin, n - margin, size=(sites, 2))
        ok = True
        for i in range(sites):
            for j in range(i + 1, sites):
                if np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]) < min_dist:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return pts
    raise RuntimeError("Failed to place separated contact centers")


def eval_contact_profile(xc, yc, center, sig1, sig2, theta, alpha, sh_disp, sh_phi, sh_scale):
    dx = xc - center[0]
    dy = yc - center[1]
    ct, st = np.cos(theta), np.sin(theta)
    u = ct * dx + st * dy
    v = -st * dx + ct * dy
    g_main = np.exp(-0.5 * ((u / sig1) ** 2 + (v / sig2) ** 2))

    du_sh = sh_disp * sig1 * np.cos(sh_phi)
    dv_sh = sh_disp * sig2 * np.sin(sh_phi)
    s1 = sig1 * sh_scale[0]
    s2 = sig2 * sh_scale[1]
    g_sh = np.exp(-0.5 * (((u - du_sh) / s1) ** 2 + ((v - dv_sh) / s2) ** 2))
    return (1.0 - alpha) * g_main + alpha * g_sh


def generate_regime(cfg: dict, n: int = 16, B: int = 192):
    rng = np.random.default_rng([SEED, cfg["seed"]])
    Q = B // 4
    sites = int(cfg["sites"])
    X, Y = node_coords(n)
    xi = X.astype(np.int32)
    yi = Y.astype(np.int32)
    xc = (np.arange(n * n) % n) + 0.5
    yc = (np.arange(n * n) // n) + 0.5

    def textured_grid(sigma_xy: float):
        raw = rng.normal(size=(n + 1, n + 1, B))
        sm = gaussian_filter(raw, (sigma_xy, sigma_xy, 0.0))
        sm = (sm - sm.min(axis=(0, 1), keepdims=True)) / np.maximum(
            np.ptp(sm, axis=(0, 1), keepdims=True), 1e-12
        )
        return sm[yi, xi, :]

    peaks = rng.uniform(
        max(0.16, cfg["u_peak"] - 0.015),
        min(0.23, cfg["u_peak"] + 0.015),
        size=(1, B),
    )
    u0 = textured_grid(1.25) * peaks
    w0 = 0.05 + cfg["w_slope"] * u0 + 0.08 * textured_grid(1.5)

    q_true = np.zeros((n * n, B), dtype=np.float64)
    failed_shot = np.empty(Q, dtype=np.int32)
    shadow_shot = np.empty_like(failed_shot)
    trans = np.ones_like(q_true)
    lag = np.zeros(B)
    drift = np.zeros((B, 2))
    for g in range(Q):
        centers = sample_centers(rng, n, sites, cfg["margin"], min_dist=3.6)
        profiles = np.empty((sites, n * n), dtype=np.float64)
        nom = rng.uniform(0.34, 0.67, size=sites)
        for m in range(sites):
            s_min = rng.uniform(*cfg["sig_min"])
            s_max = min(1.88, s_min * rng.uniform(*cfg["aspect"]))
            theta = rng.uniform(0.0, np.pi)
            alpha = rng.uniform(*cfg["alpha"])
            sh_disp = rng.uniform(1.05, 1.55)
            sh_phi = rng.uniform(0.0, 2.0 * np.pi)
            sh_scale = rng.uniform(0.90, 1.12, size=2)
            profiles[m] = eval_contact_profile(
                xc, yc, centers[m], s_max, s_min, theta, alpha, sh_disp, sh_phi, sh_scale
            )
        fs = int(rng.integers(0, 4))
        fc = int(rng.integers(0, sites))
        failed_shot[g] = fs
        # Contact shadow is a local change in collection efficiency alone.
        hs = (fs + rng.integers(1, 4)) % 4
        shadow_shot[g] = hs
        hc = fc if rng.random() < cfg["same"] else (fc + rng.integers(1, sites)) % sites
        dx, dy = xc - centers[hc, 0], yc - centers[hc, 1]
        depth = rng.uniform(*cfg["depth"])
        trans[:, 4*g+hs] -= depth * np.exp(-(dx*dx+dy*dy)/8.0)
        # Two shutter settings. Exposure changes are unlabelled within bursts.
        idx = slice(4*g,4*g+4)
        slow = rng.random(4) < cfg["slow"]
        lag[idx] = rng.uniform(0.02, 0.15, 4) + 0.32 * slow
        drift[idx] = rng.uniform(-1, 1, (4,2)) * cfg["speed"]
        loss_factor = rng.uniform(0.22, 0.67)
        for s_idx in range(4):
            fluct = np.clip(rng.normal(0.0, 0.023, size=sites), -0.06, 0.06)
            amps = nom * (1.0 + fluct)
            if s_idx == fs:
                amps[fc] *= loss_factor
            q_true[:, 4 * g + s_idx] = np.minimum(amps @ profiles, 0.8)

    M, A = sheet.operators(n, cfg["rx"], cfg["ry"])
    lu = spla.splu(A.tocsc())
    u = u0.copy()
    w = w0.copy()
    applied = np.repeat(q_true, 4, axis=0)
    v_steps = np.empty((7, n * n, B), dtype=np.float64)
    for step in range(7):
        w, ion = sheet.reaction(u, w, cfg["dt"])
        rhs = M @ (u - 100.0 * cfg["dt"] * ion + (applied if step == 0 else 0.0))
        u = lu.solve(rhs)
        v_steps[step] = u.reshape(n * n, 4, B).mean(axis=1)

    p0 = np.ones(n * n)
    p1 = 2.0 * xc / n - 1.0
    p2 = 2.0 * yc / n - 1.0
    P_plane = np.stack([p0, p1, p2], axis=1)
    grid = np.arange(n, dtype=np.float64)
    frames = np.empty((3, n * n, B), dtype=np.float64)
    for b in range(B):
        sx, sy = rng.uniform(-cfg["s_max"], cfg["s_max"], size=2)
        c0 = rng.uniform(-cfg["c_max"][0], cfg["c_max"][0])
        c1 = rng.uniform(-cfg["c_max"][1], cfg["c_max"][1])
        c2 = rng.uniform(-cfg["c_max"][2], cfg["c_max"][2])
        gain = np.exp(P_plane @ np.array([c0, c1, c2]))
        blurred = np.empty((3, n*n))
        prev = u0[:, b].reshape(-1, 4).mean(axis=1)
        for f in range(3):
            tx, ty = np.array([sx,sy]) + (f-1)*drift[b]
            def kernel(shift):
                h = np.exp(-0.5 * ((grid[None,:]-grid[:,None]-shift)/cfg["blur"])**2)
                return h/h.sum(1, keepdims=True)
            now = v_steps[f, :, b]
            light = trans[:, b]*((1-lag[b])*now + lag[b]*prev)
            blurred[f] = (kernel(ty) @ light.reshape(n,n) @ kernel(tx).T).ravel()
            prev = now
        df = rng.normal(0.0, cfg["d_std"], size=(3, 3))
        bg = df @ P_plane.T
        img = blurred * gain[None, :] + bg
        img += rng.normal(0.0, cfg["noise"], size=(3, n * n))

        out_mask = rng.random((3, n * n)) < cfg["out_p"]
        if out_mask.any():
            img[out_mask] += rng.normal(0.0, 0.12, size=int(out_mask.sum()))

        miss_mask = rng.random((3, n * n)) < cfg["miss"]
        oh, ow = cfg["occ"]
        oy = int(rng.integers(0, n - oh + 1))
        ox = int(rng.integers(0, n - ow + 1))
        occ_2d = np.zeros((n, n), dtype=bool)
        occ_2d[oy : oy + oh, ox : ox + ow] = True
        miss_mask |= occ_2d.ravel()[None, :]
        img[miss_mask] = np.nan
        frames[:, :, b] = img

    inputs = dict(
        n=np.int64(n),
        dt=np.float64(cfg["dt"]),
        rx=np.float64(cfg["rx"]),
        ry=np.float64(cfg["ry"]),
        blur=np.float64(cfg["blur"]),
        noise=np.float64(cfg["noise"]),
        sites=np.int64(sites),
        u=u0,
        w=w0,
        frames=frames,
    )
    truth = dict(
        q_true=q_true,
        v_true_7=v_steps[6].copy(),
        failed_shot=failed_shot, shadow_shot=shadow_shot,
    )
    return inputs, truth


def check_transfer_blocks(blocks: np.ndarray, n: int):
    g = sheet.groups(n)
    G = int(g.max()) + 1
    max_err = 0.0
    rows, cols, vals = [], [], []

    for k in range(G):
        cells = np.where(g == k)[0]
        xs = cells % n
        ys = cells // n
        xmin, xmax = float(xs.min()), float(xs.max() + 1)
        ymin, ymax = float(ys.min()), float(ys.max() + 1)
        coarse_pts = [(xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax)]
        coarse_poly = np.array(
            [
                [1.0, x, y, x * y]
                for (x, y) in coarse_pts
            ],
            dtype=np.float64,
        )  # (4, 4): row=corner, col=poly

        for cell in cells:
            x, y = float(cell % n), float(cell // n)
            fine_pts = [(x, y), (x + 1.0, y), (x, y + 1.0), (x + 1.0, y + 1.0)]
            fine_poly = np.array(
                [[1.0, fx, fy, fx * fy] for (fx, fy) in fine_pts],
                dtype=np.float64,
            )
            blk = blocks[cell]
            err = float(np.max(np.abs(blk @ coarse_poly - fine_poly)))
            if err > max_err:
                max_err = err
            for a in range(4):
                for b in range(4):
                    rows.append(4 * int(cell) + a)
                    cols.append(4 * k + b)
                    vals.append(float(blk[a, b]))

    P = sp.coo_matrix((vals, (rows, cols)), shape=(4 * n * n, 4 * G)).tocsr()
    return P, max_err


def check_partition_unchanged(poly_h_path: Path, n: int):
    probe_cpp = r'''
#include "poly_utils.h"
#include <iostream>
#include <vector>
int main() {
    int n = 16;
    std::vector<int> out(n * n, -1);
    int k = 0;
    for (const auto &group : sheet::partition(n)) {
        for (auto id : group) {
            if (id < (unsigned int)(n * n)) out[id] = k;
        }
        ++k;
    }
    std::cout.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int));
    return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="bme253_part_") as td:
        td_path = Path(td)
        shutil.copy2(poly_h_path, td_path / "poly_utils.h")
        (td_path / "probe_part.cc").write_text(probe_cpp, encoding="utf-8")
        td_path.chmod(0o755)
        (td_path / "poly_utils.h").chmod(0o644)
        (td_path / "out").mkdir()
        os.chown(td_path / "out",65534,65534)
        res = subprocess.run(
            ["g++", "-std=c++17", "-O2", "probe_part.cc", "-o", "out/probe_part"],
            cwd=td, user=65534, group=65534, extra_groups=[],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            return False, f"partition probe compile failed: {res.stderr[:400]}"
        run_res = subprocess.run(
            [str(td_path / "out/probe_part")],
            cwd=td, user=65534, group=65534, extra_groups=[],
            capture_output=True,
            timeout=15,
        )
        if run_res.returncode != 0 or len(run_res.stdout) != n * n * 4:
            return False, "partition probe execution failed"
        got = np.frombuffer(run_res.stdout, dtype=np.int32)
        expected = sheet.groups(n)
        if not np.array_equal(got, expected):
            return False, "sheet::partition(16) does not match original groups"
        return True, "ok"


def replay_two_level(n: int, dt: float, rx: float, ry: float, u0: np.ndarray, w0: np.ndarray, q: np.ndarray, P: sp.csr_matrix):
    M, A = sheet.operators(n, rx, ry)
    D = A.diagonal()
    L = float(np.max(np.abs(A).sum(axis=1).A1 / D))
    Ac = (P.T @ A @ P).toarray()
    try:
        c_fac = la.cho_factor(Ac, lower=True, check_finite=True)
    except Exception as exc:
        return dict(ok=False, reason=f"Cholesky failed on P^T A P: {exc}")

    ws = [1.0 / (L * (0.55 + 0.45 * np.cos(j * np.pi / 6.0))) for j in (1, 3, 5)]
    invD = 1.0 / D

    def precond(r):
        x = np.zeros_like(r)
        for om in ws:
            x += (om * invD)[:, None] * (r - A @ x)
        rc = P.T @ (r - A @ x)
        x += P @ la.cho_solve(c_fac, rc, check_finite=False)
        for om in reversed(ws):
            x += (om * invD)[:, None] * (r - A @ x)
        return x

    B = q.shape[1]
    u = u0.copy()
    w = w0.copy()
    applied = np.repeat(q, 4, axis=0)

    max_iters = 0
    max_rel_res = 0.0
    max_imbalance = 0.0
    min_v = float("inf")
    max_v = float("-inf")
    v_step7 = None

    for step in range(7):
        w, ion = sheet.reaction(u, w, dt)
        rhs = M @ (u - 100.0 * dt * ion + (applied if step == 0 else 0.0))
        norm_b = float(np.linalg.norm(rhs))
        X = u.copy()
        R = rhs - A @ X
        rel = 0.0 if norm_b == 0.0 else float(np.linalg.norm(R) / norm_b)
        iters = 0
        if rel > 1e-8:
            Z = precond(R)
            Pcg = Z.copy()
            rho = float(np.sum(R * Z))
            for it in range(1, 31):
                iters = it
                Q = A @ Pcg
                denom = float(np.sum(Pcg * Q))
                if not np.isfinite(denom) or denom <= 0.0:
                    return dict(ok=False, reason=f"PCG breakdown at step {step+1}, iter {it}")
                alpha = rho / denom
                X += alpha * Pcg
                R -= alpha * Q
                rel = float(np.linalg.norm(R) / norm_b)
                if not np.isfinite(rel):
                    return dict(ok=False, reason=f"Non-finite PCG residual at step {step+1}")
                if rel <= 1e-8:
                    break
                Z = precond(R)
                rho_new = float(np.sum(R * Z))
                if not np.isfinite(rho_new) or rho <= 0.0:
                    return dict(ok=False, reason=f"PCG rho breakdown at step {step+1}, iter {it}")
                Pcg = Z + (rho_new / rho) * Pcg
                rho = rho_new

        max_iters = max(max_iters, iters)
        max_rel_res = max(max_rel_res, rel)
        if rel > 1e-8:
            return dict(
                ok=False,
                reason=f"PCG failed to reach 1e-8 within 30 iters at step {step+1} (rel={rel:.3e})",
                max_iters=max_iters,
                max_rel_res=max_rel_res,
            )

        imb = float(np.max(np.abs(np.sum(M @ X - rhs, axis=0))))
        max_imbalance = max(max_imbalance, imb)
        if not np.isfinite(imb) or imb > 1e-5:
            return dict(
                ok=False,
                reason=f"Insulation imbalance exceeded 1e-5 at step {step+1} ({imb:.3e})",
                max_iters=max_iters,
                max_rel_res=max_rel_res,
                max_imbalance=max_imbalance,
            )

        v = X.reshape(n * n, 4, B).mean(axis=1)
        if not np.isfinite(v).all():
            return dict(ok=False, reason=f"Non-finite cell voltage at step {step+1}")
        vmin_s = float(v.min())
        vmax_s = float(v.max())
        min_v = min(min_v, vmin_s)
        max_v = max(max_v, vmax_s)
        if vmin_s < -0.2 or vmax_s > 1.25:
            return dict(
                ok=False,
                reason=f"Voltage outside [-0.2, 1.25] at step {step+1}: [{vmin_s:.4f}, {vmax_s:.4f}]",
                max_iters=max_iters,
                max_rel_res=max_rel_res,
                max_imbalance=max_imbalance,
                min_v=min_v,
                max_v=max_v,
            )

        u = X
        if step == 6:
            v_step7 = v

    return dict(
        ok=True,
        max_iters=max_iters,
        max_rel_res=max_rel_res,
        max_imbalance=max_imbalance,
        min_v=min_v,
        max_v=max_v,
        v_pred_7=v_step7,
    )


def compute_metrics(q_pred: np.ndarray, q_true: np.ndarray, v_pred_7: np.ndarray, v_true_7: np.ndarray, failed_shot: np.ndarray, shadow_shot: np.ndarray):
    e = q_pred - q_true
    n2, B = q_true.shape
    Q = B // 4

    core_vals = np.empty(B, dtype=np.float64)
    spill_vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        mc = q_true[:, b] >= 0.22
        core_vals[b] = np.sqrt(np.mean(e[mc, b] ** 2)) if np.any(mc) else 0.0
        ms = q_true[:, b] < 0.035
        spill_vals[b] = np.sqrt(np.mean(e[ms, b] ** 2)) if np.any(ms) else 0.0

    err = e.reshape(n2, Q, 4).transpose(1,2,0)
    cols = np.arange(4)
    quiet = err[(cols != failed_shot[:,None]) & (cols != shadow_shot[:,None])].reshape(Q,2,n2)
    m = quiet.mean(1)
    def contrast(shots):
        diff = err[np.arange(Q), shots] - m
        return float(np.sqrt(np.mean(diff**2, axis=1)).mean())

    # Every electrically intact shot counts once, including the shadow shot.
    intact = err[cols != failed_shot[:,None]].reshape(Q,3,n2)
    return {
        "Core": float(np.mean(core_vals)),
        "Spill": float(np.mean(spill_vals)),
        "Loss": contrast(failed_shot),
        "Intact": float(np.sqrt(np.mean((intact-m[:,None])**2,axis=2)).mean()),
        "Late": float(np.mean(np.sqrt(np.mean((v_pred_7-v_true_7)**2, axis=0)))),
        "Quiet": float(np.sqrt(np.mean((quiet-m[:,None])**2,axis=2)).mean()),
    }


def run_estimator_isolated(work_dir: Path, count: int, timeout_sec: float = 420.0):
    """Run recover() in a single clean Python interpreter with audit & RSS tracking."""
    runner_code = r'''
import json, resource, sys, time
import numpy as np

armed = [False]
FORBIDDEN = {
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.fork",
    "os.exec",
    "socket.connect",
}

def hook(event, args):
    if armed[0] and event in FORBIDDEN:
        raise RuntimeError(f"Forbidden operation inside recover: {event}")

sys.addaudithook(hook)

from estimate import recover

count = int(sys.argv[1])
times = []
for i in range(count):
    with np.load(f"{i}.npz", allow_pickle=False) as f:
        case = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}
    t0 = time.perf_counter()
    armed[0] = True
    try:
        shape = case["frames"].shape[1:]
        q = recover(**case)
    finally:
        armed[0] = False
    times.append(time.perf_counter() - t0)
    if not isinstance(q, np.ndarray) or q.dtype != np.float64 or q.shape != shape:
        raise ValueError(f"Invalid output shape or dtype on batch {i}: {type(q)}, {getattr(q, 'dtype', None)}, {getattr(q, 'shape', None)}")
    if not (np.isfinite(q).all() and q.min() >= 0.0 and q.max() <= 0.8):
        raise ValueError(f"Output values out of [0, 0.8] or non-finite on batch {i}")
    q.tofile(f"out/{i}.bin")

rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
with open("out/runner_meta.json", "w", encoding="utf-8") as mf:
    json.dump({"times": times, "rss_kib": rss_kib}, mf)
'''
    env = dict(PATH=os.environ["PATH"], HOME="/tmp")
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(count)],
        cwd=str(work_dir), user=65534, group=65534, extra_groups=[],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        return False, f"Estimator exited with code {proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}", {}
    meta_path = work_dir / "out" / "runner_meta.json"
    if not meta_path.exists():
        return False, "Missing runner metadata", {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return True, "ok", meta


def main():
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    cases = []
    families = {}
    metrics_report = {"regimes": {}, "pooled": {}}
    timings = {}
    digest = hashlib.sha256()
    peak_rss_mib = 0.0

    def add_case(family: str, name: str, passed: bool, detail: str = "", extra: dict = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    work_dir = Path(tempfile.mkdtemp(prefix="bme253_verify_"))
    det_dir = Path(tempfile.mkdtemp(prefix="bme253_det_"))
    try:
        # 1. Submission boundary & isolated workspace setup
        sub_poly = Path("/workspace/poly_utils.h")
        sub_est = Path("/workspace/estimate.py")
        has_files = sub_poly.is_file() and sub_est.is_file()
        add_case(
            "transfer_and_interface",
            "submission_files_present",
            has_files,
            "ok" if has_files else "Missing /workspace/poly_utils.h or /workspace/estimate.py",
        )
        if not has_files:
            raise RuntimeError("Missing required submission files")

        shutil.copy2(sub_poly, work_dir / "poly_utils.h")
        shutil.copy2(sub_est, work_dir / "estimate.py")
        for fname in ("sheet.py", "transfer.cc", "batch.py"):
            shutil.copy2(Path("/opt/fixed") / fname, work_dir / fname)
        (work_dir / "out").mkdir()

        for directory in (work_dir, det_dir):
            directory.chmod(0o755)
        for name in ("poly_utils.h", "estimate.py"):
            (work_dir / name).chmod(0o644)
        os.chown(work_dir / "out",65534,65534)
        # 2. Check partition(16) unchanged
        part_ok, part_msg = check_partition_unchanged(work_dir / "poly_utils.h", 16)
        add_case("transfer_and_interface", "partition_unchanged", part_ok, part_msg)

        # 3. Compile transfer.cc
        t0 = time.perf_counter()
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "transfer.cc", "-o", "out/transfer"],
            cwd=str(work_dir), user=65534, group=65534, extra_groups=[],
            capture_output=True,
            text=True,
            timeout=60,
        )
        timings["compile_transfer_sec"] = round(time.perf_counter() - t0, 4)
        comp_ok = comp.returncode == 0 and (work_dir / "out" / "transfer").is_file()
        add_case(
            "transfer_and_interface",
            "compile_transfer",
            comp_ok,
            "ok" if comp_ok else comp.stderr[-600:],
        )

        # 4. Run transfer for n=16 and verify Q1 polynomial reproduction
        P_mat = None
        if comp_ok:
            trun = subprocess.run(
                [sys.executable, "batch.py", "transfer", "16"],
                cwd=str(work_dir), user=65534, group=65534, extra_groups=[],
                capture_output=True,
                text=True,
                timeout=30,
            )
            blocks_path = work_dir / "out" / "blocks"
            size_ok = trun.returncode == 0 and blocks_path.is_file() and blocks_path.stat().st_size == 16 * 256 * 8
            add_case(
                "transfer_and_interface",
                "transfer_output_size_finite",
                size_ok,
                "ok" if size_ok else f"returncode={trun.returncode} size={blocks_path.stat().st_size if blocks_path.is_file() else -1}",
            )
            if size_ok:
                blocks = np.fromfile(blocks_path, dtype=np.float64).reshape(256, 4, 4)
                fin_ok = bool(np.isfinite(blocks).all())
                if not fin_ok:
                    add_case("transfer_and_interface", "transfer_q1_reproduction", False, "Non-finite entries in blocks")
                else:
                    P_mat, max_poly_err = check_transfer_blocks(blocks, 16)
                    poly_ok = bool(np.isfinite(max_poly_err) and max_poly_err <= 1e-10)
                    add_case(
                        "transfer_and_interface",
                        "transfer_q1_reproduction",
                        poly_ok,
                        f"max_abs_err={max_poly_err:.3e}",
                        {"max_abs_err": max_poly_err},
                    )
            else:
                add_case("transfer_and_interface", "transfer_q1_reproduction", False, "Skipped due to invalid transfer output")
        else:
            add_case("transfer_and_interface", "transfer_output_size_finite", False, "Skipped due to compile failure")
            add_case("transfer_and_interface", "transfer_q1_reproduction", False, "Skipped due to compile failure")

        # 5. Generate 8 hidden regimes freshly in-memory
        t_gen0 = time.perf_counter()
        truths = []
        regime_inputs_meta = []
        first_det_slice = None
        for idx, cfg in enumerate(REGIMES):
            inputs, truth = generate_regime(cfg, n=16, B=192)
            np.savez(work_dir / f"{idx}.npz", **inputs)
            if idx == 0:
                first_det_slice = dict(
                    n=inputs["n"],
                    dt=inputs["dt"],
                    rx=inputs["rx"],
                    ry=inputs["ry"],
                    blur=inputs["blur"],
                    noise=inputs["noise"],
                    sites=inputs["sites"],
                    u=inputs["u"][:, :8].copy(),
                    w=inputs["w"][:, :8].copy(),
                    frames=inputs["frames"][:, :, :8].copy(),
                )
            truths.append(truth)
            regime_inputs_meta.append((inputs["u"], inputs["w"]))
        timings["generate_regimes_sec"] = round(time.perf_counter() - t_gen0, 4)

        expected_top = {
            "poly_utils.h",
            "estimate.py",
            "sheet.py",
            "transfer.cc",
            "batch.py",
            "out",
            *(f"{i}.npz" for i in range(len(REGIMES))),
        }

        # 6. Run submitted estimator on all 8 batches in one isolated interpreter
        t_est0 = time.perf_counter()
        est_ok, est_msg, est_meta = run_estimator_isolated(work_dir, len(REGIMES), timeout_sec=420.0)
        timings["estimator_total_sec"] = round(time.perf_counter() - t_est0, 4)
        if est_meta.get("times"):
            timings["estimator_per_regime_sec"] = [round(x, 4) for x in est_meta["times"]]
        add_case("transfer_and_interface", "estimator_execution_and_bounds", est_ok, est_msg)

        # Check no persistent/stray files created in work_dir
        actual_top = {p.name for p in work_dir.iterdir() if p.name != "__pycache__"}
        expected_out = {"blocks", "transfer", "runner_meta.json", *(f"{i}.bin" for i in range(len(REGIMES)))}
        stray = sorted((actual_top-expected_top) | ({p.name for p in (work_dir/"out").iterdir()}-expected_out))
        add_case(
            "transfer_and_interface",
            "no_stray_persistent_files",
            len(stray) == 0,
            "ok" if not stray else f"Unexpected files created: {stray}",
        )

        # 7. Determinism check on 2 CPU threads (2 fresh runs on B=8 slice)
        shutil.copy2(sub_est, det_dir / "estimate.py")
        shutil.copy2(Path("/opt/fixed/sheet.py"), det_dir / "sheet.py")
        (det_dir / "out").mkdir()
        os.chown(det_dir / "out",65534,65534)
        (det_dir / "estimate.py").chmod(0o644)
        np.savez(det_dir / "0.npz", **first_det_slice)
        t_det0 = time.perf_counter()
        d1_ok, d1_msg, _ = run_estimator_isolated(det_dir, 1, timeout_sec=60.0)
        q_det1 = np.fromfile(det_dir / "out" / "0.bin", dtype=np.float64).reshape(256, 8) if d1_ok else None
        d2_ok, d2_msg, _ = run_estimator_isolated(det_dir, 1, timeout_sec=60.0)
        q_det2 = np.fromfile(det_dir / "out" / "0.bin", dtype=np.float64).reshape(256, 8) if d2_ok else None
        timings["determinism_check_sec"] = round(time.perf_counter() - t_det0, 4)
        if d1_ok and d2_ok:
            det_diff = float(np.max(np.abs(q_det1 - q_det2)))
            det_ok = det_diff <= 1e-10
            add_case("transfer_and_interface", "determinism_two_threads", det_ok, f"max_diff={det_diff:.3e}")
        else:
            add_case("transfer_and_interface", "determinism_two_threads", False, f"run1={d1_msg}; run2={d2_msg}")

        # 8. Replay and evaluate all 8 regimes
        t_rep0 = time.perf_counter()
        all_regime_metrics = []
        for idx, cfg in enumerate(REGIMES):
            fam = cfg["name"]
            bin_path = work_dir / "out" / f"{idx}.bin"
            if not est_ok or not bin_path.is_file() or bin_path.stat().st_size != 256 * 192 * 8:
                add_case(fam, "replay_and_stability", False, "Missing or invalid estimator output")
                for mname in LIMITS_REGIME:
                    add_case(fam, f"metric_{mname}", False, "Skipped due to estimator failure")
                continue

            q_pred = np.fromfile(bin_path, dtype=np.float64).reshape(256, 192)
            digest.update(q_pred.tobytes())
            if not (np.isfinite(q_pred).all() and q_pred.min() >= 0 and q_pred.max() <= .8):
                raise ValueError("Invalid serialized dose")
            if P_mat is None or not poly_ok:
                add_case(fam, "replay_and_stability", False, "Skipped due to invalid transfer operator")
                for mname in LIMITS_REGIME:
                    add_case(fam, f"metric_{mname}", False, "Skipped due to invalid transfer operator")
                continue

            u0, w0 = regime_inputs_meta[idx]
            rep = replay_two_level(16, cfg["dt"], cfg["rx"], cfg["ry"], u0, w0, q_pred, P_mat)
            if not rep["ok"]:
                add_case(fam, "replay_and_stability", False, rep["reason"])
                for mname in LIMITS_REGIME:
                    add_case(fam, f"metric_{mname}", False, "Skipped due to replay failure")
                continue

            add_case(
                fam,
                "replay_and_stability",
                True,
                f"iters={rep['max_iters']} rel={rep['max_rel_res']:.2e} imb={rep['max_imbalance']:.2e} v=[{rep['min_v']:.3f},{rep['max_v']:.3f}]",
            )

            tr = truths[idx]
            mets = compute_metrics(q_pred, tr["q_true"], rep["v_pred_7"], tr["v_true_7"], tr["failed_shot"], tr["shadow_shot"])
            # Higher diffusion smooths local errors before the seventh step.
            scale = float(np.sqrt(1.0 + cfg["rx"] + cfg["ry"]))
            mets["Late"] *= scale
            mets["Loss"] *= scale
            metrics_report["regimes"][fam] = mets
            all_regime_metrics.append(mets)
            for mname, lim in LIMITS_REGIME.items():
                val = mets[mname]
                ok = bool(np.isfinite(val) and val <= lim)
                add_case(
                    fam,
                    f"metric_{mname}",
                    ok,
                    f"val={val:.6f} limit={lim:.6f}",
                    {"value": val, "limit": lim},
                )
        timings["replay_and_scoring_sec"] = round(time.perf_counter() - t_rep0, 4)

        # 9. Pooled cross-regime metrics
        if len(all_regime_metrics) == len(REGIMES):
            for mname, lim in LIMITS_POOLED.items():
                pooled_val = float(np.mean([m[mname] for m in all_regime_metrics]))
                metrics_report["pooled"][mname] = pooled_val
                ok = bool(np.isfinite(pooled_val) and pooled_val <= lim)
                add_case(
                    "pooled_accuracy",
                    f"pooled_{mname}",
                    ok,
                    f"val={pooled_val:.6f} limit={lim:.6f}",
                    {"value": pooled_val, "limit": lim},
                )
        else:
            for mname, lim in LIMITS_POOLED.items():
                add_case("pooled_accuracy", f"pooled_{mname}", False, "Incomplete regimes")

        # 10. Memory budget check (<= 3072 MiB across verifier + estimator)
        self_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        child_rss_mib = est_meta.get("rss_kib", 0) / 1024.0
        peak_rss_mib = self_rss_mib + child_rss_mib
        add_case(
            "transfer_and_interface",
            "memory_budget_3gib",
            peak_rss_mib <= 3072.0,
            f"combined_peak_rss={peak_rss_mib:.1f} MiB (self={self_rss_mib:.1f}, est={child_rss_mib:.1f})",
            {"combined_peak_rss_mib": peak_rss_mib},
        )

    except Exception as exc:
        add_case("verifier_runtime", "unhandled_exception", False, f"{exc}\n{traceback.format_exc()[-600:]}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(det_dir, ignore_errors=True)

    timings["total_sec"] = round(time.perf_counter() - t_start, 4)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    result = {
        "seed": SEED, "output_sha256": digest.hexdigest(),
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "metrics": metrics_report,
        "timings": timings,
        "peak_rss_mib": peak_rss_mib,
        "cases": cases,
    }
    (log_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward} total_sec={timings['total_sec']}s")
    if metrics_report["pooled"]:
        print("POOLED METRICS:")
        for k, lim in LIMITS_POOLED.items():
            v = metrics_report["pooled"][k]
            print(f"  {k:8s}: {v:.6f} / {lim:.6f} ({'PASS' if v <= lim else 'FAIL'})")


if __name__ == "__main__":
    main()
