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
        g, h, q = estimates
        p = self.phys
        F = p.isf_0
        u_max = 48.0 / (5.0 * F)
        u_prev = self._prev_u_rate
        obs = self.observer
        x0 = obs.x
        isf_est = float(max(0.55, min(1.65, obs.si_hat))) * F
        u_m2 = getattr(obs, "_u_m2", u_prev)
        u_m1 = getattr(obs, "_u_m1", u_prev)

        best_u = _solve_classical_mpc(
            x0, u_m2, u_m1, u_prev, p.u_basal, F, isf_est, u_max,
            p.tau_i, p.tau_x, p.tau_int, p.tau_m, p.sg, p.gb, p.k_renal, p.g_renal,
        )
        # Conservative lower-tail suspend shield
        if q < 86.0:
            cap = max(0.0, u_prev - 1.8 / (5.0 * F))
            best_u = min(best_u, cap)
        if q < 76.0 or g < 85.0:
            best_u = 0.0 if (u_prev <= 2.2 / (5.0 * F)) else max(0.0, u_prev - 2.2 / (5.0 * F))
        return float(max(0.0, min(u_max, best_u)))


import math
import numpy as np
from numba import njit


@njit(cache=False)
def _solve_classical_mpc(
    x0, u_m2, u_m1, u_prev, u_basal, F, isf_est, u_max,
    tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal,
):
    # Roll out committed 2-step pipeline
    x1 = physio_step_rk2(x0, u_m2, u_basal, 5.0, isf_est, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 5)
    x2 = physio_step_rk2(x1, u_m1, u_basal, 5.0, isf_est, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 5)

    # Full 240-min (48-step) IOB-aware receding-horizon search with slew regularization
    max_step = 2.6 / (5.0 * F)
    lo = u_prev - max_step
    if lo < 0.0:
        lo = 0.0
    hi = u_prev + max_step
    if hi > u_max:
        hi = u_max

    best_u = u_basal
    best_cost = 1e18
    n_grid = 17
    for gi in range(n_grid):
        frac = gi / (n_grid - 1.0)
        u_cand = lo + frac * (hi - lo)
        xc = x2
        slew_eq = 5.0 * F * (u_cand - u_prev)
        cost = 4.5 * slew_eq * slew_eq
        u_run = u_cand
        min_bg = 600.0
        for j in range(48):
            if j >= 2:
                u_run = 0.70 * u_run + 0.30 * u_basal
            xc = physio_step_rk2(xc, u_run, u_basal, 5.0, isf_est, tau_i, tau_x, tau_int, tau_m, sg, gb, k_renal, g_renal, 5)
            bg = xc[3]
            if bg < min_bg:
                min_bg = bg
            lb = math.log(bg if bg > 20.0 else 20.0)
            risk = 10.0 * (3.5506 * (lb ** 0.8353 - 3.7932)) ** 2
            hgi_in = 1.509 * (lb ** 1.084 - 5.381)
            if hgi_in < 0.0:
                hgi_in = 0.0
            hgi = 10.0 * hgi_in * hgi_in
            cost += 1.3 * risk + 0.75 * hgi
            if bg < 96.0:
                d = 96.0 - bg
                cost += 25.0 * d * d
            if bg < 82.0:
                d = 82.0 - bg
                cost += 400.0 * d * d
            if bg > 280.0:
                d = bg - 280.0
                cost += 3.0 * d * d
        if min_bg < 86.0 and u_cand > u_basal:
            cost += 5000.0 * (86.0 - min_bg)
        if cost < best_cost:
            best_cost = cost
            best_u = u_cand
    return best_u
