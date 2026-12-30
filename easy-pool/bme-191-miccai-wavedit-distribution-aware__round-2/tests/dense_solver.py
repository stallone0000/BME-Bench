"""Exact 312-evaluation float64 DOP853 dense reference solver."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from scipy.integrate._ivp import dop853_coefficients as dop8

from math_ops import ConditionalOperator, slice_avg

_A = dop8.A[:12, :12]
_C = dop8.C[:12]
_B = dop8.B[:12]


def solve_dense_reference(
    op: ConditionalOperator,
    mu: torch.Tensor,
    carry: torch.Tensor,
    service_fn: Callable[[float, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Solve coupled (X, H, L) with exactly 312 service evaluations (26 x 12-stage DOP853)."""
    tau_mid = math.log(1.004 / (1.004 - 0.9))
    tau_end = math.log(1.004 / 0.004)
    g1 = np.linspace(0.0, tau_mid, 11)  # 10 steps on [0, 0.9]
    g2 = np.concatenate([np.linspace(tau_mid, 4.4, 9), np.linspace(4.4, tau_end, 9)[1:]])  # 16 steps on [0.9, 1.0]

    u = op.u0.clone()
    H_s = torch.zeros_like(mu)
    L_s = carry.clone()
    eval_count = 0

    def rhs(tau: float, u_cur: torch.Tensor, H_cur: torch.Tensor, L_cur: torch.Tensor):
        nonlocal eval_count
        eval_count += 1
        t = min(max(1.004 * (1.0 - math.exp(-tau)), 0.0), 1.0)
        dt_dtau = 1.004 - t
        x = op.x_from_u(t, u_cur)
        v, logs = service_fn(t, x, 0.6 * H_cur + 0.4 * L_cur)
        du = dt_dtau * op.du_dt_from_v(t, u_cur, v)
        s = logs[:, :, None, None, None]
        ev = torch.exp(-s) * (v - mu) ** 2
        Fv = ev / (1.0 + ev)
        fac = dt_dtau / (1.006 - t)
        dH = 10.0 * fac * (Fv - H_cur)
        dL = 1.75 * fac * (slice_avg(H_cur) - L_cur)
        return du, dH, dL

    def run_grid(grid: np.ndarray, u_cur: torch.Tensor, H_cur: torch.Tensor, L_cur: torch.Tensor):
        for i in range(len(grid) - 1):
            tb = float(grid[i])
            h = float(grid[i + 1] - grid[i])
            ku: list[torch.Tensor] = []
            kH: list[torch.Tensor] = []
            kL: list[torch.Tensor] = []
            for idx in range(12):
                if idx == 0:
                    us, Hs, Ls = u_cur, H_cur, L_cur
                else:
                    us = u_cur.clone()
                    Hs = H_cur.clone()
                    Ls = L_cur.clone()
                    for j in range(idx):
                        aij = float(_A[idx, j])
                        if aij != 0.0:
                            us.add_(ku[j], alpha=h * aij)
                            Hs.add_(kH[j], alpha=h * aij)
                            Ls.add_(kL[j], alpha=h * aij)
                du, dH, dL = rhs(tb + float(_C[idx]) * h, us, Hs, Ls)
                ku.append(du)
                kH.append(dH)
                kL.append(dL)
            for j in range(12):
                bj = float(_B[j])
                if bj != 0.0:
                    u_cur = u_cur + (h * bj) * ku[j]
                    H_cur = H_cur + (h * bj) * kH[j]
                    L_cur = L_cur + (h * bj) * kL[j]
        return u_cur, H_cur, L_cur

    u, H_s, L_s = run_grid(g1, u, H_s, L_s)
    middle = op.x_from_u(0.9, u)
    u, H_s, L_s = run_grid(g2, u, H_s, L_s)
    final = op.x_from_u(1.0, u)
    memory = 0.6 * H_s + 0.4 * L_s
    return middle, final, memory, eval_count
