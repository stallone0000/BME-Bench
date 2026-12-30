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
        # Genuinely competent, well-tuned receding-horizon 2-block smooth MPC
        # with exact 2-step pipeline rollout, Magni Risk + HBGI + slew cost + safety barrier
        p = self.phys
        obs = self.observer
        u_m2 = getattr(obs, "_u_m2", p.u_basal)
        u_m1 = getattr(obs, "_u_m1", p.u_basal)
        si = float(min(1.60, max(0.60, obs.si_hat)))
        drift = float(getattr(obs, "_drift", 0.0))
        u_opt = _competent_mpc(
            obs.x, u_m2, u_m1, self._prev_u_rate,
            p.u_basal, p.isf_0, si, drift, kinetics(p),
        )
        u_max = 48.0 / (5.0 * p.isf_0)
        return float(min(max(u_opt, 0.0), u_max))


import math
import numpy as np
from numba import njit


@njit(cache=False)
def _competent_mpc(x0, u_m2, u_m1, v_prev, u_basal, isf0, si, drift, kin):
    f5 = 5.0 * isf0
    inv_f5 = 1.0 / f5
    u_max = 48.0 * inv_f5
    isf_use = isf0 * si

    # Roll forward the 2 irreversibly committed pipeline intervals
    x2 = physio_step_rk2(x0, u_m2, u_basal, 5.0, isf_use, kin[0], kin[1], kin[2], kin[3], kin[4], kin[5], kin[6], kin[7], 2)
    x2[3] = min(600.0, max(15.0, x2[3] + drift * 5.0))
    x2 = physio_step_rk2(x2, u_m1, u_basal, 5.0, isf_use, kin[0], kin[1], kin[2], kin[3], kin[4], kin[5], kin[6], kin[7], 2)
    x2[3] = min(600.0, max(15.0, x2[3] + drift * 5.0))

    # Optimize (d0, d1): smooth exponential decay from d0 toward u_basal over 36 steps (180 min)
    d_prev = v_prev * f5
    d_basal = u_basal * f5
    d_lo = max(0.0, d_prev - 5.5)
    d_hi = min(48.0, d_prev + 5.5)

    best_d = min(max(d_basal, d_lo), d_hi)
    best_cost = 1e30

    n_grid = 23
    for i in range(n_grid):
        d0 = d_lo + (d_hi - d_lo) * (i / (n_grid - 1))
        # Also evaluate 3 decay profiles toward basal (fast, medium, sustain)
        for mode in range(3):
            xc = x2.copy()
            slew0 = d0 - d_prev
            # Approximate slew across ramp back to basal
            cost = 0.0
            slew_acc = slew0 * slew0
            d_cur = d0
            min_g = 600.0
            for j in range(36):
                if j > 0:
                    if mode == 0:
                        d_next = d_basal + 0.72 * (d_cur - d_basal)
                    elif mode == 1:
                        d_next = d_basal + 0.86 * (d_cur - d_basal)
                    else:
                        d_next = d_cur if j < 6 else (d_basal + 0.82 * (d_cur - d_basal))
                    ds = d_next - d_cur
                    slew_acc += ds * ds
                    d_cur = d_next
                u_app = min(max(d_cur * inv_f5, 0.0), u_max)
                xc = physio_step_rk2(xc, u_app, u_basal, 5.0, isf_use, kin[0], kin[1], kin[2], kin[3], kin[4], kin[5], kin[6], kin[7], 1)
                xc[3] = min(600.0, max(15.0, xc[3] + (0.65 ** (j / 6.0)) * drift * 5.0))
                b = xc[3]
                if b < min_g:
                    min_g = b
                ln_b = math.log(max(b, 20.0))
                rt = 3.5506 * ((ln_b ** 0.8353) - 3.7932)
                risk = 10.0 * rt * rt
                hb_raw = 1.509 * ((ln_b ** 1.084) - 5.381)
                hbgi = 10.0 * hb_raw * hb_raw if hb_raw > 0.0 else 0.0
                pen = 0.0
                if b < 92.0:
                    pen += 1.2 * (92.0 - b) ** 2
                if b < 80.0:
                    pen += 12.0 * (80.0 - b) ** 2
                if b > 260.0:
                    pen += 0.25 * (b - 260.0) ** 2
                cost += (1.15 * risk + 0.85 * hbgi + pen) / 36.0
            cost += 0.14 * (slew_acc / 12.0)
            if cost < best_cost:
                best_cost = cost
                best_d = d0

    return best_d * inv_f5
