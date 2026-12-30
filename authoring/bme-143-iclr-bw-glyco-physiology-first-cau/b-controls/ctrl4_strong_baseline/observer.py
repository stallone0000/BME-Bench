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
    def _ensure_init(self):
        if hasattr(self, "_ekf_init"):
            return
        self._ekf_init = True
        # Proper 2-interval FIFO pipeline queue: [u_{k-3}, u_{k-2}, u_{k-1}]
        self._u_m2 = float(self.p.u_basal)
        self._u_m1 = float(self.p.u_basal)
        # Augmented EKF state: [I1, I2, X, Gp, Gint, D1, D2, e_ar1]
        # (classical EKF with AR(1) sensor noise & slow EWMA sensitivity,
        #  glitch gating via Mahalanobis distance, but no sustained-offset fault
        #  detector, no tau_i/tau_m estimation, no rapid regime-jump model,
        #  and no biphasic/delayed meal deconvolution).
        self.P = np.diag([1e-6, 1e-6, 1e-8, 9.0, 9.0, 0.02, 0.02])
        self._e_ar = 0.0
        self._ar_phi = 0.60
        self._ar_var = 12.0
        self._drift = 0.0  # slow EWMA residual drift in mg/dL/min
        self._last_innov = 0.0

    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        self._ensure_init()
        p = self.p

        if step_idx > 0:
            # At step k, prev_u_rate is u_{k-1}.
            # The rate actually delivered during [5(k-1), 5k) was u_{(k-1)-2} = self._u_m2!
            u_delivered = self._u_m2
            # Update pipeline to hold (u_{k-2}, u_{k-1}) for step k
            self._u_m2 = self._u_m1
            self._u_m1 = float(prev_u_rate)

            isf_use = float(np.clip(self.si_hat, 0.60, 1.60) * p.isf_0)
            kin = kinetics(p)
            x0 = self.x.copy()
            x_pred = physio_step_rk2(x0, u_delivered, p.u_basal, dt, isf_use, *kin)
            # Apply slow residual drift estimate to Gp
            x_pred[3] = float(np.clip(x_pred[3] + self._drift * dt, 15.0, 600.0))

            # Numerical Jacobian F (7x7) for EKF covariance propagation
            F = np.empty((7, 7), dtype=np.float64)
            eps_vec = np.array([1e-4, 1e-4, 1e-5, 1e-2, 1e-2, 1e-3, 1e-3], dtype=np.float64)
            for j in range(7):
                xp = x0.copy()
                xp[j] += eps_vec[j]
                fp = physio_step_rk2(xp, u_delivered, p.u_basal, dt, isf_use, *kin)
                fp[3] = float(np.clip(fp[3] + self._drift * dt, 15.0, 600.0))
                F[:, j] = (fp - x_pred) / eps_vec[j]

            Q = np.diag([
                (0.05 * p.u_basal * dt) ** 2 + 1e-9,
                (0.05 * p.u_basal * dt) ** 2 + 1e-9,
                1e-9,
                2.25,   # Gp process noise (unmodeled drift/sensitivity)
                0.25,   # Gint
                0.08,   # D1 (unannounced snacks/meals)
                0.04,   # D2
            ])
            self.x = x_pred
            self.P = F @ self.P @ F.T + Q
            self._e_ar *= self._ar_phi

        # Measurement update with Huber/glitch gating
        if np.isfinite(cgm):
            y = float(cgm)
            y_pred = float(self.x[4]) + self._e_ar
            innov = y - y_pred
            S = float(self.P[4, 4]) + 11.0
            sd = float(np.sqrt(max(S, 1.0)))

            # Glitch rejection: heavily downweight huge single-step spikes (> 4.5 sd)
            if abs(innov) > 4.5 * sd and abs(innov) > 22.0:
                R_eff = 2500.0
            elif abs(innov) > 2.8 * sd:
                R_eff = 11.0 * (abs(innov) / (2.8 * sd)) ** 2
            else:
                R_eff = 11.0

            S_eff = float(self.P[4, 4]) + R_eff
            K = self.P[:, 4] / S_eff
            self.x = self.x + K * innov
            self.x[3] = float(np.clip(self.x[3], 15.0, 600.0))
            self.x[4] = float(np.clip(self.x[4], 15.0, 600.0))
            self.x[5] = max(0.0, float(self.x[5]))
            self.x[6] = max(0.0, float(self.x[6]))
            # Joseph-like covariance update
            I_KH = np.eye(7)
            I_KH[:, 4] -= K
            self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R_eff

            # Update AR(1) residual & slow EWMA sensitivity/drift
            if R_eff < 500.0:
                self._e_ar = float(np.clip(0.35 * self._e_ar + 0.25 * innov, -15.0, 15.0))
                # Slow EWMA drift adaptation
                self._drift = float(np.clip(0.92 * self._drift + 0.015 * (innov / dt), -0.45, 0.45))
                # Slow sensitivity adaptation when insulin action X is appreciable
                if abs(self.x[2]) > 0.002:
                    d_si = -0.008 * innov * np.sign(self.x[2]) / max(sd, 4.0)
                    self.si_hat = float(np.clip(self.si_hat + d_si, 0.62, 1.55))

        # Inject announced meal at current boundary k
        self.inject_announced_meal(announced_carbs_g)

        g = float(np.clip(self.x[3], 15.0, 600.0))

        # Counterfactual rollouts using pipeline (u_{k-2}, u_{k-1}) then branch command
        isf_use = float(np.clip(self.si_hat, 0.60, 1.60) * p.isf_0)
        kin = kinetics(p)
        x2 = physio_step_rk2(self.x, self._u_m2, p.u_basal, dt, isf_use, *kin)
        x2[3] = float(np.clip(x2[3] + self._drift * dt, 15.0, 600.0))
        x2 = physio_step_rk2(x2, self._u_m1, p.u_basal, dt, isf_use, *kin)
        x2[3] = float(np.clip(x2[3] + self._drift * dt, 15.0, 600.0))

        xh = x2
        for _ in range(10):
            xh = physio_step_rk2(xh, p.u_basal, p.u_basal, dt, isf_use, *kin)
            xh[3] = float(np.clip(xh[3] + 0.7 * self._drift * dt, 15.0, 600.0))
        h = float(np.clip(xh[3], 15.0, 600.0))

        xq = x2
        for _ in range(22):
            xq = physio_step_rk2(xq, 0.0, p.u_basal, dt, isf_use, *kin)
            xq[3] = float(np.clip(xq[3] + 0.5 * self._drift * dt, 15.0, 600.0))
        # Classical constant-plus-state-var 10th-percentile margin
        sigma_q = float(np.sqrt(max(self.P[3, 3], 4.0) + 260.0 + 350.0 * self.x[5] * dt))
        q = float(np.clip(xq[3] - 1.2816 * sigma_q, 15.0, 600.0))
        return g, h, q
