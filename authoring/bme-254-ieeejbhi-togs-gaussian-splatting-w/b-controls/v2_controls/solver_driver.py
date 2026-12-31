"""Configurable blind solver for calibration and strong wrong controls."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize

_LIB_CACHE = None
_TMP_DIR_REF = None


def _get_lib():
    global _LIB_CACHE, _TMP_DIR_REF
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    _TMP_DIR_REF = tempfile.TemporaryDirectory(prefix="bme254_ctrl_core_")
    cpp = Path(__file__).resolve().parent / "solver_core.cpp"
    so = os.path.join(_TMP_DIR_REF.name, "libsolver_core.so")
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp), "-o", so],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    lib = ctypes.CDLL(so)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.eval_loss_and_grad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i64_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        ctypes.c_double,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
    ]
    lib.eval_loss_and_grad.restype = ctypes.c_double
    _LIB_CACHE = lib
    return lib


def _make_bg_basis(H: int) -> np.ndarray:
    """2D low-frequency cosine basis (16 smooth modes) of shape (M, H, H)."""
    coords = np.arange(H, dtype=np.float64)
    u = (coords + 0.5) * math.pi / H
    modes = []
    for ky in range(4):
        cy = np.cos(ky * u)
        for kx in range(4):
            if kx + ky <= 4:
                cx = np.cos(kx * u)
                m = np.outer(cy, cx)
                m /= max(np.linalg.norm(m), 1e-12)
                modes.append(m)
    return np.ascontiguousarray(np.stack(modes, axis=0), dtype=np.float64)


def solve_study(
    scan: Dict[str, np.ndarray],
    uv: np.ndarray,
    axial: np.ndarray,
    radial: np.ndarray,
    use_flex: bool = True,
    ab_mode: str = "per_frame_two_bank",  # "none", "const_single", "const_two_bank", "per_frame_two_bank"
    use_bg: bool = True,
    huber_delta: float = 0.04,
    maxiter_stage1: int = 45,
    maxiter_stage2: int = 120,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _get_lib()
    image = np.ascontiguousarray(scan["image"], dtype=np.float64)
    F, H, _ = image.shape
    N = int(scan["xyz"].shape[0])
    K = int(scan["knots"].shape[0])
    branch = np.ascontiguousarray(scan["branch"], dtype=np.int64)
    B = int(np.max(branch)) + 1
    base = np.ascontiguousarray(scan["base"], dtype=np.float64)
    time_arr = np.ascontiguousarray(scan["time"], dtype=np.float64)

    uv_c = np.ascontiguousarray(uv, dtype=np.float64)
    axial_nodet = np.ascontiguousarray(axial - 0.3 * np.eye(2)[None, None, :, :], dtype=np.float64)
    radial_c = np.ascontiguousarray(radial, dtype=np.float64)

    # Trivial / tiny smoke case
    if N < 12 or H < 20 or float(np.max(np.abs(image))) < 1e-12:
        return (
            np.zeros((N, K), dtype=np.float64),
            np.ones((B,), dtype=np.float64),
            np.zeros((F, 2), dtype=np.float64),
        )

    L = N // B
    bg_basis = _make_bg_basis(H)
    M_bg = bg_basis.shape[0] if use_bg else 0

    # Parameter packing layout:
    # P: (N, K), R: (B,), D: (F, 2)
    # optional g: (F,), h: (F,)
    # optional a, b depending on ab_mode
    # optional bg_coeff: (F, M_bg)
    n_P = N * K
    n_R = B
    n_D = F * 2
    n_gh = (2 * F) if use_flex else 0
    if ab_mode == "none":
        n_ab = 0
    elif ab_mode == "const_single":
        n_ab = 2
    elif ab_mode == "const_two_bank":
        n_ab = 4
    elif ab_mode == "per_frame_single_bank_unidir":
        n_ab = 2 * F
    elif ab_mode == "per_frame_two_bank":
        n_ab = 4 * F
    else:
        raise ValueError(ab_mode)
    n_bg = F * M_bg

    # Offsets
    o_P = 0
    o_R = o_P + n_P
    o_D = o_R + n_R
    o_gh = o_D + n_D
    o_ab = o_gh + n_gh
    o_bg = o_ab + n_ab
    n_tot = o_bg + n_bg

    # Bounds
    lb = np.full(n_tot, -np.inf, dtype=np.float64)
    ub = np.full(n_tot, np.inf, dtype=np.float64)
    lb[o_P:o_R] = 0.0
    ub[o_P:o_R] = 0.8
    lb[o_R:o_D] = 0.6
    ub[o_R:o_D] = 1.4
    lb[o_D:o_gh] = -2.0
    ub[o_D:o_gh] = 2.0
    if use_flex:
        lb[o_gh : o_gh + F] = -0.075
        ub[o_gh : o_gh + F] = 0.075
        lb[o_gh + F : o_ab] = -0.12
        ub[o_gh + F : o_ab] = 0.12
    if n_ab > 0:
        lb[o_ab:o_bg] = 0.02
        ub[o_ab:o_bg] = 0.46
    if n_bg > 0:
        lb[o_bg:n_tot] = -2.0
        ub[o_bg:n_tot] = 2.0
    bounds = list(zip(lb.tolist(), ub.tolist()))

    # Buffers for C++ call
    grad_P = np.empty((N, K), dtype=np.float64)
    grad_R = np.empty((B,), dtype=np.float64)
    grad_D = np.empty((F, 2), dtype=np.float64)
    grad_g = np.empty((F,), dtype=np.float64)
    grad_h = np.empty((F,), dtype=np.float64)
    grad_a = np.empty((F, 2), dtype=np.float64)
    grad_b = np.empty((F, 2), dtype=np.float64)
    grad_bg_img = np.empty((F, H, H), dtype=np.float64)
    bg_img = np.zeros((F, H, H), dtype=np.float64)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    def unpack(x: np.ndarray):
        P = np.ascontiguousarray(x[o_P:o_R].reshape(N, K))
        R = np.ascontiguousarray(x[o_R:o_D])
        D = np.ascontiguousarray(x[o_D:o_gh].reshape(F, 2))
        if use_flex:
            g = np.ascontiguousarray(x[o_gh : o_gh + F])
            h = np.ascontiguousarray(x[o_gh + F : o_ab])
        else:
            g = np.zeros(F, dtype=np.float64)
            h = np.zeros(F, dtype=np.float64)
        if ab_mode == "none":
            a = np.zeros((F, 2), dtype=np.float64)
            b = np.zeros((F, 2), dtype=np.float64)
        elif ab_mode == "const_single":
            a = np.full((F, 2), x[o_ab], dtype=np.float64)
            b = np.full((F, 2), x[o_ab + 1], dtype=np.float64)
        elif ab_mode == "const_two_bank":
            a = np.tile(x[o_ab : o_ab + 2], (F, 1))
            b = np.tile(x[o_ab + 2 : o_ab + 4], (F, 1))
        elif ab_mode == "per_frame_single_bank_unidir":
            a = np.repeat(x[o_ab : o_ab + F, None], 2, axis=1)
            b = np.repeat(x[o_ab + F : o_bg, None], 2, axis=1)
        else:
            a = np.ascontiguousarray(x[o_ab : o_ab + 2 * F].reshape(F, 2))
            b = np.ascontiguousarray(x[o_ab + 2 * F : o_bg].reshape(F, 2))
        bg_c = x[o_bg:n_tot].reshape(F, M_bg) if use_bg else None
        return P, R, D, g, h, a, b, bg_c

    def make_obj(delta: float, w_sp: float, w_tp: float, w_l1: float, w_ab_tv: float, w_bg_reg: float):
        def obj_and_grad(x: np.ndarray):
            P, R, D, g, h, a, b, bg_c = unpack(x)
            if use_bg:
                np.einsum("fm,mhw->fhw", bg_c, bg_basis, out=bg_img)
            else:
                bg_img.fill(0.0)

            loss = lib.eval_loss_and_grad(
                F, N, B, K, H,
                branch.ctypes.data_as(i64_p),
                base.ctypes.data_as(dbl_p),
                time_arr.ctypes.data_as(dbl_p),
                uv_c.ctypes.data_as(dbl_p),
                axial_nodet.ctypes.data_as(dbl_p),
                radial_c.ctypes.data_as(dbl_p),
                image.ctypes.data_as(dbl_p),
                bg_img.ctypes.data_as(dbl_p),
                P.ctypes.data_as(dbl_p),
                R.ctypes.data_as(dbl_p),
                D.ctypes.data_as(dbl_p),
                g.ctypes.data_as(dbl_p),
                h.ctypes.data_as(dbl_p),
                a.ctypes.data_as(dbl_p),
                b.ctypes.data_as(dbl_p),
                float(delta),
                grad_P.ctypes.data_as(dbl_p),
                grad_R.ctypes.data_as(dbl_p),
                grad_D.ctypes.data_as(dbl_p),
                grad_g.ctypes.data_as(dbl_p),
                grad_h.ctypes.data_as(dbl_p),
                grad_a.ctypes.data_as(dbl_p),
                grad_b.ctypes.data_as(dbl_p),
                grad_bg_img.ctypes.data_as(dbl_p),
            )

            # Regularization on P: gentle spatial 2nd diff along segment + temporal 2nd diff + mild Charbonnier sparsity
            P3 = P.reshape(B, L, K)
            gP3 = grad_P.reshape(B, L, K)

            # Spatial 1st & 2nd diff along each branch (preserve focal/collateral smoothly)
            if w_sp > 0.0:
                ds1 = P3[:, 1:, :] - P3[:, :-1, :]
                loss += 0.5 * w_sp * float(np.sum(ds1 * ds1))
                gP3[:, 1:, :] += w_sp * ds1
                gP3[:, :-1, :] -= w_sp * ds1

            # Temporal 2nd difference
            if w_tp > 0.0:
                dt2 = P[:, 2:] - 2.0 * P[:, 1:-1] + P[:, :-2]
                loss += 0.5 * w_tp * float(np.sum(dt2 * dt2))
                grad_P[:, 2:] += w_tp * dt2
                grad_P[:, 1:-1] -= 2.0 * w_tp * dt2
                grad_P[:, :-2] += w_tp * dt2

            # Mild smooth L1 on P to clean quiet entries
            if w_l1 > 0.0:
                eps_l1 = 0.015
                s_l1 = np.sqrt(P * P + eps_l1 * eps_l1)
                loss += w_l1 * float(np.sum(s_l1 - eps_l1))
                grad_P[:] += w_l1 * (P / s_l1)

            # Mild Charbonnier TV on a, b across frames to allow crisp switches while denoised
            if ab_mode == "per_frame_two_bank" and w_ab_tv > 0.0:
                eps_tv = 0.025
                for arr, garr in ((a, grad_a), (b, grad_b)):
                    df = arr[1:] - arr[:-1]
                    s_tv = np.sqrt(df * df + eps_tv * eps_tv)
                    loss += w_ab_tv * float(np.sum(s_tv - eps_tv))
                    g_tv = w_ab_tv * (df / s_tv)
                    garr[1:] += g_tv
                    garr[:-1] -= g_tv

            grad = np.zeros(n_tot, dtype=np.float64)
            grad[o_P:o_R] = grad_P.ravel()
            grad[o_R:o_D] = grad_R
            grad[o_D:o_gh] = grad_D.ravel()
            if use_flex:
                grad[o_gh : o_gh + F] = grad_g
                grad[o_gh + F : o_ab] = grad_h
            if ab_mode == "const_single":
                grad[o_ab] = float(np.sum(grad_a))
                grad[o_ab + 1] = float(np.sum(grad_b))
            elif ab_mode == "const_two_bank":
                grad[o_ab : o_ab + 2] = np.sum(grad_a, axis=0)
                grad[o_ab + 2 : o_ab + 4] = np.sum(grad_b, axis=0)
            elif ab_mode == "per_frame_single_bank_unidir":
                grad[o_ab : o_ab + F] = np.sum(grad_a, axis=1)
                grad[o_ab + F : o_bg] = np.sum(grad_b, axis=1)
            elif ab_mode == "per_frame_two_bank":
                grad[o_ab : o_ab + 2 * F] = grad_a.ravel()
                grad[o_ab + 2 * F : o_bg] = grad_b.ravel()
            if use_bg:
                g_bgc = np.einsum("fhw,mhw->fm", grad_bg_img, bg_basis)
                loss += 0.5 * w_bg_reg * float(np.sum(bg_c * bg_c))
                g_bgc += w_bg_reg * bg_c
                grad[o_bg:n_tot] = g_bgc.ravel()

            return float(loss), grad
        return obj_and_grad

    # Initialization
    x0 = np.zeros(n_tot, dtype=np.float64)
    x0[o_P:o_R] = 0.12
    x0[o_R:o_D] = 1.0
    if n_ab > 0:
        x0[o_ab:o_bg] = 0.18

    # Stage 1: slightly wider Huber + gentle regularization to lock geometry (D, g, h, R, a, b)
    res1 = minimize(
        make_obj(delta=max(huber_delta * 1.8, 0.06), w_sp=0.06, w_tp=0.04, w_l1=0.001, w_ab_tv=0.04, w_bg_reg=0.05),
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter_stage1, "ftol": 1e-11, "gtol": 1e-6, "maxcor": 15},
    )
    # Stage 2: tight Huber to reject streaks + fine joint polish
    res2 = minimize(
        make_obj(delta=huber_delta, w_sp=0.012, w_tp=0.006, w_l1=0.0005, w_ab_tv=0.015, w_bg_reg=0.02),
        res1.x,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter_stage2, "ftol": 1e-12, "gtol": 1e-6, "maxcor": 20},
    )

    P, R, D, _, _, _, _, _ = unpack(res2.x)
    return (
        np.clip(P, 0.0, 0.8),
        np.clip(R, 0.6, 1.4),
        np.clip(D, -2.0, 2.0),
    )
