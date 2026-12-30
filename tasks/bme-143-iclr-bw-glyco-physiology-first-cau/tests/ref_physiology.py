"""Trusted reference plant dynamics for independent verification."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit


@njit(cache=False)
def physio_step_rk2(
    x: np.ndarray,
    u_rate: float,
    u_basal: float,
    dt: float,
    isf_eff: float,
    tau_i: float,
    tau_x: float,
    tau_int: float,
    tau_m: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
    n_sub: int = 5,
) -> np.ndarray:
    h = dt / n_sub
    du = u_rate - u_basal
    inv_ti = 1.0 / tau_i
    inv_tx = 1.0 / tau_x
    inv_tint = 1.0 / tau_int
    inv_tm = 1.0 / tau_m

    I1 = x[0]
    I2 = x[1]
    X = x[2]
    Gp = x[3]
    Gint = x[4]
    D1 = x[5]
    D2 = x[6]

    for _ in range(n_sub):
        gp_c = Gp if Gp > 25.0 else 25.0
        phi = (gp_c / (gp_c + 120.0)) * (255.0 / 135.0)
        if phi < 0.45:
            phi = 0.45
        elif phi > 1.40:
            phi = 1.40
        renal = k_renal * (Gp - g_renal) if Gp > g_renal else 0.0

        dI1_1 = du - I1 * inv_ti
        dI2_1 = (I1 - I2) * inv_ti
        dX_1 = (I2 * inv_ti - X) * inv_tx
        dGp_1 = -sg * (Gp - gb) - isf_eff * phi * X + D2 - renal
        dGint_1 = (Gp - Gint) * inv_tint
        dD1_1 = -D1 * inv_tm
        dD2_1 = (D1 - D2) * inv_tm

        mI1 = I1 + 0.5 * h * dI1_1
        mI2 = I2 + 0.5 * h * dI2_1
        mX = X + 0.5 * h * dX_1
        mGp = Gp + 0.5 * h * dGp_1
        if mGp < 15.0:
            mGp = 15.0
        mGint = Gint + 0.5 * h * dGint_1
        if mGint < 15.0:
            mGint = 15.0
        mD1 = D1 + 0.5 * h * dD1_1
        if mD1 < 0.0:
            mD1 = 0.0
        mD2 = D2 + 0.5 * h * dD2_1
        if mD2 < 0.0:
            mD2 = 0.0

        mgp_c = mGp if mGp > 25.0 else 25.0
        phi2 = (mgp_c / (mgp_c + 120.0)) * (255.0 / 135.0)
        if phi2 < 0.45:
            phi2 = 0.45
        elif phi2 > 1.40:
            phi2 = 1.40
        renal2 = k_renal * (mGp - g_renal) if mGp > g_renal else 0.0

        dI1_2 = du - mI1 * inv_ti
        dI2_2 = (mI1 - mI2) * inv_ti
        dX_2 = (mI2 * inv_ti - mX) * inv_tx
        dGp_2 = -sg * (mGp - gb) - isf_eff * phi2 * mX + mD2 - renal2
        dGint_2 = (mGp - mGint) * inv_tint
        dD1_2 = -mD1 * inv_tm
        dD2_2 = (mD1 - mD2) * inv_tm

        I1 += h * dI1_2
        I2 += h * dI2_2
        X += h * dX_2
        Gp += h * dGp_2
        Gint += h * dGint_2
        D1 += h * dD1_2
        D2 += h * dD2_2

        if Gp < 15.0:
            Gp = 15.0
        elif Gp > 600.0:
            Gp = 600.0
        if Gint < 15.0:
            Gint = 15.0
        elif Gint > 600.0:
            Gint = 600.0
        if D1 < 0.0:
            D1 = 0.0
        if D2 < 0.0:
            D2 = 0.0

    out = np.empty(7, dtype=np.float64)
    out[0] = I1
    out[1] = I2
    out[2] = X
    out[3] = Gp
    out[4] = Gint
    out[5] = D1
    out[6] = D2
    return out


@njit(cache=False)
def eval_branches_and_step(
    x_post: np.ndarray,
    u_m2: float,
    u_m1: float,
    u_basal_nom: float,
    u_basal_true: float,
    isf_eff: float,
    tau_i_true: float,
    tau_x: float,
    tau_int: float,
    tau_m_true: float,
    sg: float,
    gb: float,
    k_renal: float,
    g_renal: float,
):
    """Roll out 60-min basal branch (H), 120-min suspend branch (Q), and 1-step plant advance."""
    # First interval uses committed u_m2 for all three branches
    x1 = physio_step_rk2(
        x_post, u_m2, u_basal_true, 5.0, isf_eff,
        tau_i_true, tau_x, tau_int, tau_m_true, sg, gb, k_renal, g_renal, 5,
    )
    # Second interval uses committed u_m1 for both counterfactual branches
    x2 = physio_step_rk2(
        x1, u_m1, u_basal_true, 5.0, isf_eff,
        tau_i_true, tau_x, tau_int, tau_m_true, sg, gb, k_renal, g_renal, 5,
    )

    # Branch H: remaining 10 intervals at nominal u_basal (total 12 intervals = 60 min)
    xh = x2
    for _ in range(10):
        xh = physio_step_rk2(
            xh, u_basal_nom, u_basal_true, 5.0, isf_eff,
            tau_i_true, tau_x, tau_int, tau_m_true, sg, gb, k_renal, g_renal, 5,
        )
    H = xh[3]

    # Branch Q: remaining 22 intervals at 0.0 (total 24 intervals = 120 min)
    xq = x2
    for _ in range(22):
        xq = physio_step_rk2(
            xq, 0.0, u_basal_true, 5.0, isf_eff,
            tau_i_true, tau_x, tau_int, tau_m_true, sg, gb, k_renal, g_renal, 5,
        )
    Q = xq[3]

    return H, Q, x1


@dataclass
class RefPhysioParams:
    u_basal: float
    bw: float
    isf_0: float
    k_carb: float
    tau_i: float = 52.0
    tau_x: float = 24.0
    tau_int: float = 10.5
    tau_m: float = 34.0
    sg: float = 0.0014
    gb: float = 132.0
    k_renal: float = 0.0005
    g_renal: float = 200.0

    @classmethod
    def from_clinical(
        cls, tdi: float, cr: float, cf: float, bw: float, basal_rate: float
    ) -> "RefPhysioParams":
        bw_safe = max(bw, 15.0)
        cr_safe = max(cr, 3.0)
        isf_1800 = 1800.0 / max(tdi, 8.0)
        isf_pool = (345.0 / bw_safe) * cr_safe
        isf_pool_c = min(isf_pool, 2.35 * isf_1800)
        isf_0 = 0.28 * isf_1800 + 0.72 * isf_pool_c
        k_carb = 0.94 * (isf_0 / cr_safe)
        return cls(
            u_basal=basal_rate,
            bw=bw_safe,
            isf_0=isf_0,
            k_carb=k_carb,
        )
