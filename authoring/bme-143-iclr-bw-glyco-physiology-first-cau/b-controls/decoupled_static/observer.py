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
        # Decoupled static observer: fixed nominal sensitivity, simple scalar CGM blending, no meal/offset handling
        kin = kinetics(self.p)
        if step_idx > 0:
            self.x = physio_step_rk2(
                self.x, prev_u_rate, self.p.u_basal, dt, self.p.isf_0, *kin
            )
        if np.isfinite(cgm):
            innov = float(cgm) - self.x[4]
            self.x[4] += 0.55 * innov
            self.x[3] += 0.45 * innov
            self.x[3] = float(np.clip(self.x[3], 15.0, 600.0))
            self.x[4] = float(np.clip(self.x[4], 15.0, 600.0))
        self.inject_announced_meal(announced_carbs_g)
        g = float(np.clip(self.x[3], 15.0, 600.0))
        xh = self.x.copy()
        for _ in range(12):
            xh = physio_step_rk2(xh, self.p.u_basal, self.p.u_basal, 5.0, self.p.isf_0, *kin)
        h = float(np.clip(xh[3], 15.0, 600.0))
        xq = self.x.copy()
        for _ in range(24):
            xq = physio_step_rk2(xq, 0.0, self.p.u_basal, 5.0, self.p.isf_0, *kin)
        q = float(np.clip(xq[3] - 20.0, 15.0, 600.0))
        return g, h, q
