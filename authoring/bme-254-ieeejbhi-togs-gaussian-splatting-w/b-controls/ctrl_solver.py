"""Strong competent baseline solver (C++ analytical adjoint + Huber + smooth bg + L-BFGS-B)."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import tempfile
import numpy as np
from scipy.optimize import minimize

_LIB = None
_SO_PATH = None


def _get_lib():
    global _LIB, _SO_PATH
    if _LIB is not None:
        return _LIB
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adjoint_ctrl.cpp")
    fd, so_path = tempfile.mkstemp(prefix="ctrl_adj_", suffix=".so")
    os.close(fd)
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", src, "-o", so_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _SO_PATH = so_path
    lib = ctypes.CDLL(so_path)
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)
    lib.eval_loss_grad_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dp, dp, dp, ip, dp, dp, dp, dp, dp, dp,
        ctypes.c_double,
        dp, dp, dp, dp, dp, dp,
    ]
    lib.eval_loss_grad_f64.restype = ctypes.c_double
    _LIB = lib
    return lib


def build_bg_basis(H: int) -> np.ndarray:
    """15-term smooth 2D basis: quadratic polynomial + low-freq 2D cosines."""
    g = np.linspace(-1.0, 1.0, H)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    cols = [
        np.ones_like(xx),
        xx, yy,
        xx * xx, yy * yy, xx * yy,
        np.cos(math.pi * 0.5 * xx), np.sin(math.pi * 0.5 * xx),
        np.cos(math.pi * 0.5 * yy), np.sin(math.pi * 0.5 * yy),
        np.cos(math.pi * xx), np.cos(math.pi * yy),
        np.sin(math.pi * xx), np.sin(math.pi * yy),
        np.cos(math.pi * 0.5 * xx) * np.cos(math.pi * 0.5 * yy),
    ]
    B = np.stack([c.ravel() for c in cols], axis=1).astype(np.float64)
    # Orthonormalize for numerical stability
    Q, _ = np.linalg.qr(B)
    return np.ascontiguousarray(Q, dtype=np.float64)


def fit_robust_bg(residual: np.ndarray, Q: np.ndarray, n_irls: int = 3, delta: float = 0.045) -> np.ndarray:
    """Robust IRLS fit of smooth background per frame."""
    F, H, _ = residual.shape
    bg = np.empty_like(residual)
    for f in range(F):
        y = residual[f].ravel()
        c = Q.T @ y
        pred = Q @ c
        for _ in range(n_irls):
            r = y - pred
            ar = np.abs(r)
            w = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
            QW = Q * w[:, None]
            A = QW.T @ Q + 1e-6 * np.eye(Q.shape[1])
            b = QW.T @ y
            c = np.linalg.solve(A, b)
            pred = Q @ c
        bg[f] = pred.reshape(H, H)
    return bg


def build_interp_matrix(times: np.ndarray, K: int) -> np.ndarray:
    F = len(times)
    W = np.zeros((F, K), dtype=np.float64)
    for f, t in enumerate(times):
        s = float(t) * (K - 1)
        x1 = int(s)
        x2 = min(K - 1, math.ceil(s))
        frac = s - x1
        if x1 == x2:
            W[f, x1] = 1.0
        else:
            W[f, x1] = 1.0 - frac
            W[f, x2] = frac
    return W


def prepare_state(scan, uv, axial, radial):
    H = scan["image"].shape[-1]
    K = len(scan["knots"])
    W = build_interp_matrix(scan["time"], K)
    Q = build_bg_basis(H)
    return {
        "uv": np.ascontiguousarray(uv, dtype=np.float64),
        "axial": np.ascontiguousarray(axial, dtype=np.float64),
        "radial": np.ascontiguousarray(radial, dtype=np.float64),
        "W": W,
        "Q": Q,
    }


def solve_study(scan, state, mode: str = "const_ab"):
    """mode='no_memory' (R0 strategy: a=b=0) or mode='const_ab' (strong scalar a,b baseline)."""
    N = scan["xyz"].shape[0]
    K = len(scan["knots"])
    branch = np.ascontiguousarray(scan["branch"], dtype=np.int64)
    B = int(branch.max()) + 1
    F, H, _ = scan["image"].shape
    base = np.ascontiguousarray(scan["base"], dtype=np.float64)
    image = np.ascontiguousarray(scan["image"], dtype=np.float64)

    # Blank / tiny smoke check fast path
    if float(np.max(np.abs(image))) < 1e-12:
        return (
            np.zeros((N, K), dtype=np.float64),
            np.ones(B, dtype=np.float64),
            np.zeros((F, 2), dtype=np.float64),
        )

    lib = _get_lib()
    uv = state["uv"]
    axial = state["axial"]
    radial = state["radial"]
    W = state["W"]
    Q = state["Q"]

    # Check segment block size
    L = N // B if (B > 0 and N % B == 0) else 1

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)

    nP = N * K
    nR = B
    nD = F * 2
    use_const_ab = (mode == "const_ab")
    use_pf_b_const_a = (mode == "perframe_b_const_a")

    P = np.full((N, K), 0.12, dtype=np.float64)
    R = np.ones(B, dtype=np.float64)
    D = np.zeros((F, 2), dtype=np.float64)
    if use_const_ab:
        ab = np.array([0.18, 0.18], dtype=np.float64)
    elif use_pf_b_const_a:
        ab = np.concatenate([[0.18], np.full(F, 0.18, dtype=np.float64)])
    else:
        ab = np.zeros(0, dtype=np.float64)

    bg = fit_robust_bg(image, Q, n_irls=2, delta=0.05)

    # Regularization weights (well-tuned for 60x60 Huber loss)
    lam_t2 = 0.08    # temporal 2nd diff smoothness
    lam_s1 = 0.05    # spatial along-branch 1st diff smoothness
    lam_l1 = 0.0025  # mild quiet sparsity
    huber_delta = 0.045

    out_Y = np.empty((F, H, H), dtype=np.float64)
    g_op = np.empty((F, N), dtype=np.float64)
    g_R = np.empty(B, dtype=np.float64)
    g_D = np.empty((F, 2), dtype=np.float64)
    g_a = np.empty(F, dtype=np.float64)
    g_b = np.empty(F, dtype=np.float64)

    ab_bounds = []
    if use_const_ab:
        ab_bounds = [(0.02, 0.46), (0.02, 0.46)]
    elif use_pf_b_const_a:
        ab_bounds = [(0.02, 0.46)] * (1 + F)

    bounds = (
        [(0.0, 0.8)] * nP
        + [(0.6, 1.4)] * nR
        + [(-2.0, 2.0)] * nD
        + ab_bounds
    )

    # 3 outer alternating cycles: update robust bg, then L-BFGS-B joint optimization
    for outer_it, maxiter in enumerate([35, 45, 50]):
        target = np.ascontiguousarray(image - bg, dtype=np.float64)

        def fun_and_grad(x):
            P_cur = x[:nP].reshape(N, K)
            R_cur = np.ascontiguousarray(x[nP:nP + nR], dtype=np.float64)
            D_cur = np.ascontiguousarray(x[nP + nR:nP + nR + nD].reshape(F, 2), dtype=np.float64)
            if use_const_ab:
                a_vec = np.full(F, x[nP + nR + nD], dtype=np.float64)
                b_vec = np.full(F, x[nP + nR + nD + 1], dtype=np.float64)
            elif use_pf_b_const_a:
                a_vec = np.full(F, x[nP + nR + nD], dtype=np.float64)
                b_vec = np.ascontiguousarray(x[nP + nR + nD + 1:], dtype=np.float64)
            else:
                a_vec = np.zeros(F, dtype=np.float64)
                b_vec = np.zeros(F, dtype=np.float64)

            op = np.ascontiguousarray(base[None, :] + W @ P_cur.T, dtype=np.float64)
            loss = lib.eval_loss_grad_f64(
                F, N, B, H,
                uv.ctypes.data_as(dp),
                axial.ctypes.data_as(dp),
                radial.ctypes.data_as(dp),
                branch.ctypes.data_as(ip),
                target.ctypes.data_as(dp),
                R_cur.ctypes.data_as(dp),
                D_cur.ctypes.data_as(dp),
                op.ctypes.data_as(dp),
                a_vec.ctypes.data_as(dp),
                b_vec.ctypes.data_as(dp),
                huber_delta,
                out_Y.ctypes.data_as(dp),
                g_op.ctypes.data_as(dp),
                g_R.ctypes.data_as(dp),
                g_D.ctypes.data_as(dp),
                g_a.ctypes.data_as(dp),
                g_b.ctypes.data_as(dp),
            )

            # Chain rule op -> P: op[f, i] = base[i] + sum_k W[f, k] P[i, k]
            gP = g_op.T @ W  # [N, K]

            # Temporal 2nd difference smoothness
            d2 = P_cur[:, 2:] - 2.0 * P_cur[:, 1:-1] + P_cur[:, :-2]
            loss += 0.5 * lam_t2 * float(np.sum(d2 * d2))
            gP[:, 2:] += lam_t2 * d2
            gP[:, 1:-1] -= 2.0 * lam_t2 * d2
            gP[:, :-2] += lam_t2 * d2

            # Spatial 1st diff along each branch
            if L > 1:
                Pb = P_cur.reshape(B, L, K)
                ds = Pb[:, 1:, :] - Pb[:, :-1, :]
                loss += 0.5 * lam_s1 * float(np.sum(ds * ds))
                gPb = gP.reshape(B, L, K)
                gPb[:, 1:, :] += lam_s1 * ds
                gPb[:, :-1, :] -= lam_s1 * ds

            # Mild smooth L1 sparsity for quiet entries
            eps_l1 = 0.005
            sq = np.sqrt(P_cur * P_cur + eps_l1 * eps_l1)
            loss += lam_l1 * float(np.sum(sq - eps_l1))
            gP += lam_l1 * (P_cur / sq)

            parts = [gP.ravel(), g_R.copy(), g_D.ravel()]
            if use_const_ab:
                parts.append(np.array([float(np.sum(g_a)), float(np.sum(g_b))], dtype=np.float64))
            elif use_pf_b_const_a:
                # Edge-preserving TV regularization on per-frame b_vec
                db = np.diff(b_vec)
                rt = np.sqrt(db * db + 0.015 ** 2)
                loss += 0.04 * float(np.sum(rt))
                gb_tot = g_b.copy()
                gb_tot[1:] += 0.04 * db / rt
                gb_tot[:-1] -= 0.04 * db / rt
                parts.append(np.concatenate([[float(np.sum(g_a))], gb_tot]))
            return float(loss), np.concatenate(parts)

        x0 = np.concatenate([P.ravel(), R, D.ravel(), ab])
        res = minimize(
            fun_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-7},
        )
        x = res.x
        P = x[:nP].reshape(N, K).copy()
        R = x[nP:nP + nR].copy()
        D = x[nP + nR:nP + nR + nD].reshape(F, 2).copy()
        if use_const_ab or use_pf_b_const_a:
            ab = x[nP + nR + nD:].copy()

        # Re-evaluate Y to update robust background
        fun_and_grad(x)
        bg = fit_robust_bg(image - out_Y, Q, n_irls=3, delta=huber_delta)

    P = np.clip(P, 0.0, 0.8).astype(np.float64)
    R = np.clip(R, 0.6, 1.4).astype(np.float64)
    D = np.clip(D, -2.0, 2.0).astype(np.float64)
    return P, R, D
