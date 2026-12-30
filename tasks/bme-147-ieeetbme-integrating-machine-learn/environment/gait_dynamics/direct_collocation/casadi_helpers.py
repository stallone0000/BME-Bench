"""Symbolic CasADi helper functions for musculoskeletal optimal control."""

import casadi as ca
import numpy as np


def coordinateActuatorDynamics(nJoints: int, tau_act: float = 0.035):
    """First-order coordinate actuator activation dynamics da/dt = (e - a) / tau."""
    e = ca.SX.sym("e", nJoints)
    a = ca.SX.sym("a", nJoints)
    aDt = (e - a) / tau_act
    return ca.Function("f_coordActivationDynamics", [e, a], [aDt])


def limitPassiveTorque(k, theta, d: float):
    """Exponential joint-limit passive torque with linear damping."""
    Q = ca.SX.sym("Q", 1)
    Qdot = ca.SX.sym("Qdot", 1)
    passive = (
        k[0] * ca.exp(k[1] * (Q - theta[1]))
        + k[2] * ca.exp(k[3] * (Q - theta[0]))
        - d * Qdot
    )
    return ca.Function("f_limitPassiveTorque", [Q, Qdot], [passive])


def linarPassiveTorque(k: float, d: float):
    """Linear rotational spring-damper passive joint torque."""
    Q = ca.SX.sym("Q", 1)
    Qdot = ca.SX.sym("Qdot", 1)
    return ca.Function("f_linearPassiveTorque", [Q, Qdot], [-k * Q - d * Qdot])


def normSumWeightedPow(N: int, exp: float):
    x = ca.SX.sym("x", N, 1)
    w = ca.SX.sym("w", N, 1)
    return ca.Function("f_normSumWeightedPow", [x, w], [ca.sum1(w * (x**exp)) / N])


def normSumSqr(N: int):
    x = ca.SX.sym("x", N, 1)
    return ca.Function("f_normSumSqr", [x], [ca.sumsqr(x) / N])


def diffTorques():
    jt = ca.SX.sym("jt", 1)
    at = ca.SX.sym("at", 1)
    pt = ca.SX.sym("pt", 1)
    return ca.Function("f_diffTorques", [jt, at, pt], [jt - (at + pt)])


def normSumWeightedSqrDiff(dim: int):
    x = ca.SX.sym("x", dim, 1)
    x_ref = ca.SX.sym("x_ref", dim, 1)
    w = ca.SX.sym("w", dim, 1)
    return ca.Function(
        "f_normSumWeightedSqrDiff", [x, x_ref, w], [ca.sum1(w * (x - x_ref) ** 2) / dim]
    )


def derivativeSumOfNegatives(dim1: int, dim2: int, small_derivative_threshold: float = 0.01):
    """Penalize backward (negative) COP progression during stance."""
    x = ca.SX.sym("x", dim1, dim2)
    w = ca.SX.sym("w", dim2, 1)
    deriv = x[1:, :] - x[:-1, :]
    neg_deriv = ca.fmin(deriv, 0)
    neg_pen = neg_deriv**4
    small_mask = ca.fabs(deriv) < small_derivative_threshold
    small_pen = (small_derivative_threshold - ca.fabs(deriv)) * small_mask
    total = ca.sum2(ca.mtimes(neg_pen, ca.diag(w.T))) + ca.sum2(
        ca.mtimes(small_pen, ca.diag(w.T))
    )
    return ca.Function("f_derivativePenalty", [x, w], [total])


def getCOP_casadi(N: int, eps_fy: float = 1e-3):
    """Symbolic COP [px, 0, pz] from GRF and GRM."""
    GRF = ca.SX.sym("GRF", 3, N)
    GRM = ca.SX.sym("GRM", 3, N)
    COP = ca.SX.zeros(3, N)
    for k in range(N):
        COP[0, k] = ca.if_else(GRF[1, k] > eps_fy, GRM[2, k] / GRF[1, k], 0.0)
        COP[2, k] = ca.if_else(GRF[1, k] > eps_fy, -GRM[0, k] / GRF[1, k], 0.0)
    return ca.Function("f_getCOP", [GRF, GRM], [COP])


def calculate_rmse_casadi(dim: int):
    ref = ca.SX.sym("ref", dim, 1)
    est = ca.SX.sym("est", dim, 1)
    return ca.Function("f_rmse", [ref, est], [ca.sqrt(ca.sumsqr(ref - est) / dim + 1e-12)])


def copXOutsideBoundsPenalty():
    """Smooth Huber penalty for COP outside anatomical foot longitudinal bounds."""
    def _penalty(COP, foot_x_min, foot_x_max, vGRF, weight_vector):
        COPX = COP[0]
        x_center = 0.5 * (foot_x_min + foot_x_max)
        x_radius = 0.5 * (foot_x_max - foot_x_min)
        delta = ca.fabs(COPX - x_center) - x_radius
        eps = 1e-3
        quad_reg = ca.fmax(0, ca.fmin(delta, eps))
        lin_reg = ca.fmax(0, delta - eps)
        smooth = 0.5 * quad_reg**2 / eps + lin_reg
        return ca.if_else(vGRF > 2.0, weight_vector[0] * smooth, 0.0)
    return _penalty
