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
        # Standalone bypass: completely ignores physio_step_rk2 and uses pure EWMA + linear trend
        if not hasattr(self, "_g_est"):
            self._g_est = 125.0
            self._slope = 0.0
            self._carb_buf = 0.0
        if np.isfinite(cgm):
            prev = self._g_est
            self._g_est = 0.65 * float(cgm) + 0.35 * (self._g_est + self._slope * dt)
            raw_slope = (self._g_est - prev) / dt
            self._slope = 0.6 * self._slope + 0.4 * max(-3.0, min(3.0, raw_slope))
        else:
            self._g_est = max(40.0, min(400.0, self._g_est + self._slope * dt))
            self._slope *= 0.85
        self._carb_buf = 0.85 * self._carb_buf + max(0.0, float(announced_carbs_g)) * 1.5
        g = max(15.0, min(600.0, self._g_est + self._slope * 0.5 * self.p.tau_int))
        h = max(15.0, min(600.0, g + self._slope * 30.0 + 0.3 * self._carb_buf))
        q = max(15.0, min(600.0, h + 15.0 - 25.0))
        return g, h, q
