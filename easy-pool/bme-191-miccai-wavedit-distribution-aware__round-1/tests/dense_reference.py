"""Dense 384-evaluation float64 coupled ETD-RK4 reference solver."""
from __future__ import annotations

import math
import numpy as np
import torch

from hidden_physics import compute_F, haar_idwt_3d, q_transform


def _t_to_q(t: float) -> float:
    return -math.log((1.006 - t) / 1.006)


def solve_dense_reference(
    field,
    z0: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_steps_1: int = 32,
    n_steps_2: int = 64,
    eps: float = 0.004,
):
    """Integrate the coupled IVP with exactly 4*(n_steps_1 + n_steps_2) = 384 field evaluations.
    Returns (M_ref, I_ref, R_ref) where:
      M_ref: native Haar coefficients X(0.9)
      I_ref: reconstructed image W^-1(X(1))
      R_ref: terminal memory H(1)
    """
    Z = q_transform(z0)
    b = q_transform(mu)
    B = field.observed
    acq = field.acquired

    def t_to_s(t: float) -> float:
        return -math.log((eps + 1.0 - t) / (eps + 1.0))

    def s_to_t(s: float) -> float:
        return 1.0 + eps - (1.0 + eps) * math.exp(-s)

    def eval_rhs(t: float, u_val: torch.Tensor, H_val: torch.Tensor):
        r = torch.sqrt((1.0 - t) ** 2 + (t * sigma) ** 2)
        a = torch.where(acq, (1.0 - t) * Z + t * B, t * b + r * u_val)
        v, logs = field(t, q_transform(a), H_val)
        qv = q_transform(v)
        r2 = r * r
        du_dt = (qv - b) / r - u_val * (t * sigma * sigma - (1.0 - t)) / r2
        dt_ds = eps + 1.0 - t
        du_ds = torch.where(acq, torch.zeros_like(du_dt), dt_ds * du_dt)
        F_val = compute_F(v, mu, logs)
        return du_ds, F_val

    def integrate_segment(s0: float, s1: float, n_steps: int, u_cur: torch.Tensor, H_cur: torch.Tensor):
        hs = (s1 - s0) / n_steps
        s = s0
        for _ in range(n_steps):
            sa = s
            sm = s + 0.5 * hs
            sb = s + hs
            ta = min(1.0, max(0.0, s_to_t(sa)))
            tm = min(1.0, max(0.0, s_to_t(sm)))
            tb = min(1.0, max(0.0, s_to_t(sb)))
            qa, qm, qb = _t_to_q(ta), _t_to_q(tm), _t_to_q(tb)
            hq = qb - qa
            E = math.exp(-8.0 * hq)
            E_am = math.exp(-8.0 * (qm - qa))
            E_mb = math.exp(-8.0 * (qb - qm))
            w_am = 1.0 - E_am
            w_mb = 1.0 - E_mb

            xm = (qb - qm) / hq
            a_val = 8.0 * hq
            e_neg = math.exp(-a_val)
            M0 = 1.0 - e_neg
            M1 = -e_neg + (1.0 / a_val) * M0
            M2 = -e_neg + (2.0 / a_val) * M1
            V = np.array([[1.0, 1.0, 1.0], [1.0, xm, xm * xm], [1.0, 0.0, 0.0]], dtype=np.float64)
            wa, wm, wb = np.linalg.solve(V.T, np.array([M0, M1, M2], dtype=np.float64)).tolist()

            k1, F1 = eval_rhs(ta, u_cur, H_cur)
            u2 = u_cur + 0.5 * hs * k1
            H2 = E_am * H_cur + w_am * F1

            k2, F2 = eval_rhs(tm, u2, H2)
            u3 = u_cur + 0.5 * hs * k2
            H3 = E_am * H_cur + w_am * F2

            k3, F3 = eval_rhs(tm, u3, H3)
            u4 = u_cur + hs * k3
            H4 = E_mb * H2 + w_mb * (2.0 * F3 - F1)

            k4, F4 = eval_rhs(tb, u4, H4)

            u_cur = u_cur + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            H_cur = E * H_cur + wa * F1 + 0.5 * wm * (F2 + F3) + wb * F4
            s = sb
        return u_cur, H_cur

    sm_s = t_to_s(0.9)
    se_s = t_to_s(1.0)
    u_mid, H_mid = integrate_segment(0.0, sm_s, n_steps_1, Z.clone(), torch.zeros_like(z0))
    u_end, H_end = integrate_segment(sm_s, se_s, n_steps_2, u_mid, H_mid)

    r_mid = torch.sqrt(0.01 + 0.81 * (sigma ** 2))
    M_ref = q_transform(torch.where(acq, 0.1 * Z + 0.9 * B, 0.9 * b + r_mid * u_mid))
    X_end = q_transform(torch.where(acq, B, b + sigma * u_end))
    I_ref = haar_idwt_3d(X_end)
    return M_ref.contiguous(), I_ref.contiguous(), H_end.contiguous()
