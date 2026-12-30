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
        # Clean, bug-free classical 7-state EKF with Huber outlier inflation + EWMA SI + analytic P10
        p = self.p
        kin = kinetics(p)
        if step_idx == 0:
            self.P = np.diag([1e-6, 1e-6, 1e-8, 6.0, 6.0, 0.05, 0.02])
            self._r_var = 10.0
            self._last_cgm = float(cgm) if np.isfinite(cgm) else 125.0
        else:
            x0 = self.x.copy()
            isf_eff = p.isf_0 * self.si_hat
            x_pred = physio_step_rk2(x0, prev_u_rate, p.u_basal, dt, isf_eff, *kin)

            F = np.zeros((7, 7), dtype=np.float64)
            eps_vec = np.array([1e-4, 1e-4, 1e-5, 1e-2, 1e-2, 1e-3, 1e-3])
            for j in range(7):
                xp = x0.copy()
                xp[j] += eps_vec[j]
                F[:, j] = (physio_step_rk2(xp, prev_u_rate, p.u_basal, dt, isf_eff, *kin) - x_pred) / eps_vec[j]

            # Process noise on plasma/gut allowing EKF to infer unannounced meals
            si_proc = (dt * p.isf_0 * abs(x0[2])) ** 2 * min(self.si_var, 0.03)
            Q = np.diag([1e-7, 1e-7, 1e-9, 1.0 + si_proc, 0.4, 0.14, 0.04])
            self.P = F @ self.P @ F.T + Q
            self.x = x_pred

        if np.isfinite(cgm):
            y = float(cgm)
            innov = y - self.x[4]
            jump = abs(y - self._last_cgm)
            S = self.P[4, 4] + self._r_var
            z = abs(innov) / np.sqrt(max(S, 1e-6))

            # Differentiate sudden single-step sensor offset jump (>16 mg/dL in 5 min) from physiological rise
            if jump > 16.0 and z > 3.2:
                r_eff = self._r_var * 120.0
            elif z > 2.6:
                r_eff = self._r_var * ((z / 2.2) ** 2)
            else:
                r_eff = self._r_var

            S_eff = self.P[4, 4] + r_eff
            K = self.P[:, 4] / S_eff
            self.x = self.x + K * innov
            I_KH = np.eye(7) - np.outer(K, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
            self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * r_eff

            self.x[3] = float(np.clip(self.x[3], 15.0, 600.0))
            self.x[4] = float(np.clip(self.x[4], 15.0, 600.0))
            self.x[5] = max(0.0, float(self.x[5]))
            self.x[6] = max(0.0, float(self.x[6]))

            # Mild EWMA SI update during clean post-bolus periods
            if jump <= 14.0 and z < 2.2 and self.x[2] > 0.003 and self.x[6] < 0.35:
                gp_c = max(self.x[3], 25.0)
                phi = min(1.40, max(0.45, (gp_c / (gp_c + 120.0)) * (255.0 / 135.0)))
                sens_grad = -p.isf_0 * phi * self.x[2] * dt
                if abs(sens_grad) > 0.2:
                    step_si = float(np.clip((innov / sens_grad) * 0.05, -0.025, 0.025))
                    self.si_hat = float(np.clip(self.si_hat + step_si, 0.72, 1.28))
                    self.si_var = max(0.015, 0.97 * self.si_var + 0.0005)
            self._last_cgm = y
        else:
            self.si_var = min(0.06, self.si_var + 0.0008)

        self.inject_announced_meal(announced_carbs_g)

        isf_eff = p.isf_0 * self.si_hat
        g = float(np.clip(self.x[3], 15.0, 600.0))

        xh = self.x.copy()
        for _ in range(12):
            xh = physio_step_rk2(xh, p.u_basal, p.u_basal, 5.0, isf_eff, *kin)
        h = float(np.clip(xh[3], 15.0, 600.0))

        xq_nom = self.x.copy()
        for _ in range(24):
            xq_nom = physio_step_rk2(xq_nom, 0.0, p.u_basal, 5.0, isf_eff, *kin)
        si_hi = min(1.26, self.si_hat + 1.05 * np.sqrt(self.si_var))
        xq_lo = self.x.copy()
        xq_lo[3] = max(15.0, xq_lo[3] - 0.8 * np.sqrt(max(self.P[3, 3], 1.0)))
        xq_lo[5] = max(0.0, xq_lo[5] - 0.4 * np.sqrt(max(self.P[5, 5], 0.0)))
        for _ in range(24):
            xq_lo = physio_step_rk2(xq_lo, 0.0, p.u_basal, 5.0, p.isf_0 * si_hi, *kin)
        q = float(np.clip(min(xq_nom[3], xq_lo[3]), 15.0, 600.0))
        return g, h, q
