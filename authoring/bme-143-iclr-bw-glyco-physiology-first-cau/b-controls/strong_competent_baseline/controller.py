"""Simulated infusion controller."""
from dataclasses import dataclass
from observer import Observer
from physiology import PhysioParams, kinetics, physio_step_rk2


@dataclass(frozen=True)
class ControllerInput:
    cgm: float
    sample_time: float
    announced_carbs_g: float
    step_idx: int


class Controller:
    def __init__(self, bw, tdi, cr, basal_rate, tau_i, tau_int, tau_m):
        self.phys = PhysioParams.from_clinical(
            tdi=tdi, cr=cr, cf=1800/tdi, bw=bw, basal_rate=basal_rate)
        self.phys.tau_i = tau_i
        self.phys.tau_int = tau_int
        self.phys.tau_m = tau_m
        self.observer = Observer(self.phys)
        self._prev_u_rate = self.phys.u_basal

    def act(self, inp):
        dt = inp.sample_time
        estimates = self.observer.step(
            cgm=inp.cgm, prev_u_rate=self._prev_u_rate,
            dt=dt, announced_carbs_g=inp.announced_carbs_g,
            step_idx=inp.step_idx)
        plasma, basal60, suspend120 = estimates
        rate = float(self.infuse(inp, (plasma, basal60, suspend120)))
        self._prev_u_rate = rate
        return float(plasma), float(basal60), float(suspend120), rate

    # BEGIN implementation
    def infuse(self, inp, estimates):
        # Clean Numba-accelerated receding-horizon MPC with Magni risk, slew penalty, and dual-SI safety
        g, h, q = estimates
        p = self.phys
        f = p.isf_0
        kin = kinetics(p)
        u_max = 48.0 / (5.0 * f)
        return float(
            _mpc_choose(
                self.observer.x,
                self._prev_u_rate,
                p.u_basal,
                f,
                self.observer.si_hat,
                q,
                u_max,
                kin[0],
                kin[1],
                kin[2],
                kin[3],
                kin[4],
                kin[5],
                kin[6],
                kin[7],
            )
        )


import math
import numpy as np
from numba import njit


@njit(cache=False)
def _mpc_choose(x0, prev_u, u_basal, f, si_hat, q, u_max,
                tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal):
    isf_eff = f * si_hat
    isf_hi = f * min(1.30, si_hat + 0.18)
    max_du = 2.4 / (5.0 * f)
    lo = prev_u - max_du
    if lo < 0.0:
        lo = 0.0
    hi = prev_u + max_du
    if hi > u_max:
        hi = u_max

    best_u = prev_u
    best_cost = 1e18
    n_grid = 13

    for idx in range(n_grid):
        if idx == 0:
            u_c = lo
        elif idx == n_grid - 1:
            u_c = hi
        elif idx == 1:
            u_c = u_basal if (lo <= u_basal <= hi) else lo
        else:
            u_c = lo + (hi - lo) * (idx / (n_grid - 1))

        du_eq = (u_c - prev_u) * 5.0 * f
        cost = 0.55 * du_eq * du_eq

        x = x0.copy()
        xs = x0.copy()
        for t in range(36):
            u_t = u_c if t < 3 else u_basal
            x = physio_step_rk2(x, u_t, u_basal, 5.0, isf_eff,
                                tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 5)
            bg = x[3]
            if bg < 1.0:
                bg = 1.0
            rf = 3.5506 * (math.log(bg) ** 0.8353 - 3.7932)
            cost += (10.0 * rf * rf) / 36.0
            if bg < 104.0:
                cost += 0.40 * (104.0 - bg) ** 2
            if bg > 265.0:
                cost += 0.08 * (bg - 265.0) ** 2

            if t < 30:
                u_s = u_c if t < 2 else 0.0
                xs = physio_step_rk2(xs, u_s, u_basal, 5.0, isf_hi,
                                     tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 5)
                bgs = xs[3]
                if bgs < 95.0:
                    cost += 4.0 * (95.0 - bgs) ** 2

        if q < 104.0 and u_c > 0.1 * u_basal:
            cost += 3.0 * (104.0 - q) ** 2 * (u_c / (u_basal + 1e-6))

        if cost < best_cost:
            best_cost = cost
            best_u = u_c

    if best_u < 0.0:
        best_u = 0.0
    elif best_u > u_max:
        best_u = u_max
    return best_u
