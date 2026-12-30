"""Causal observer for a virtual patient."""
import numpy as np
from physiology import physio_step_rk2, kinetics


class Observer:
    def __init__(self, p):
        self.p = p
        self.reset()

    def reset(self, init_cgm=125.0):
        self.x = np.array([0.0, 0.0, 0.0, init_cgm, init_cgm, 0.0, 0.0], dtype=np.float64)
        self.si_hat = 1.0
        self.si_var = 0.060
        self.P = np.zeros((7, 7))

    def inject_announced_meal(self, carbs_g: float) -> None:
        if carbs_g <= 0.0:
            return
        d_imp = (carbs_g * self.p.k_carb) / self.p.tau_m
        self.x[5] += d_imp
        self.P[5, 5] += (0.22 * d_imp) ** 2

    # BEGIN implementation
    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        if step_idx:
            self.x = physio_step_rk2(self.x, prev_u_rate, self.p.u_basal, dt,
                                     self.p.isf_0, *kinetics(self.p))
        if np.isfinite(cgm):
            self.x[3:5] = cgm
        self.inject_announced_meal(announced_carbs_g)
        g = self.x[3]
        return g, g, g
