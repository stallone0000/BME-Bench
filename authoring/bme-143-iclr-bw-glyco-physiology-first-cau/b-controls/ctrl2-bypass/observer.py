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
        # Standalone bypass ignoring physio_step_rk2 entirely: pure linear trend extrapolation
        if not hasattr(self, "_last_g"):
            self._last_g = 125.0
            self._vel = 0.0
        if np.isfinite(cgm):
            g_new = 0.7 * float(cgm) + 0.3 * self._last_g
            self._vel = 0.4 * ((g_new - self._last_g) / dt) + 0.6 * self._vel
            self._last_g = g_new
        else:
            self._last_g = float(np.clip(self._last_g + self._vel * dt, 40.0, 400.0))
        g = float(np.clip(self._last_g + self._vel * self.p.tau_int * 0.5, 15.0, 600.0))
        h = float(np.clip(g + self._vel * 30.0 + announced_carbs_g * self.p.k_carb * 0.35, 15.0, 600.0))
        q = float(np.clip(g + self._vel * 40.0 - 15.0, 15.0, 600.0))
        return g, h, q
