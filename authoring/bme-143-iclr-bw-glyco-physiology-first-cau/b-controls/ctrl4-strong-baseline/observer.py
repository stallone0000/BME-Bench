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
        if hasattr(self, "_ekf_ready"):
            return
        self._ekf_ready = True
        # 8-state EKF: [I1, I2, X, Gp, Gint, D1, D2, si]
        self._z = np.array([0.0, 0.0, 0.0, 125.0, 125.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._Pe = np.diag([1e-5, 1e-5, 1e-6, 9.0, 9.0, 0.04, 0.04, 0.06]).astype(np.float64)
        self._u_m2 = float(self.p.u_basal)
        self._u_m1 = float(self.p.u_basal)
        self._kin = kinetics(self.p)
        self._Q_proc = np.diag([1e-7, 1e-7, 1e-8, 0.65, 0.30, 0.08, 0.02, 0.0012]).astype(np.float64)
        self._R_meas = 14.0

    def _f8(self, z, u_deliv, dt):
        si = float(np.clip(z[7], 0.55, 1.65))
        xn = physio_step_rk2(z[:7], u_deliv, self.p.u_basal, dt, si * self.p.isf_0, *self._kin)
        out = np.empty(8, dtype=np.float64)
        out[:7] = xn
        out[7] = si
        return out

    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        self._ensure_init()
        if step_idx > 0:
            # Deliver u_{k-2} across the previous interval [5(k-1), 5k)
            u_deliv = self._u_m2
            z0 = self._z.copy()
            z_pred = self._f8(z0, u_deliv, dt)

            # Numerical Jacobian (central/forward)
            F = np.zeros((8, 8), dtype=np.float64)
            eps_vec = np.array([1e-4, 1e-4, 1e-5, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3], dtype=np.float64)
            for j in range(8):
                zp = z0.copy()
                zp[j] += eps_vec[j]
                fp = self._f8(zp, u_deliv, dt)
                F[:, j] = (fp - z_pred) / eps_vec[j]

            P_pred = F @ self._Pe @ F.T + self._Q_proc
            self._z = z_pred
            self._Pe = 0.5 * (P_pred + P_pred.T)

            # Shift FIFO pipeline: now (u_{k-2}, u_{k-1}) = (old u_m1, prev_u_rate)
            self._u_m2 = self._u_m1
            self._u_m1 = float(prev_u_rate)

        # Measurement update on Gint = z[4] with Huber-like outlier gating
        if np.isfinite(cgm):
            y = float(cgm)
            innov = y - self._z[4]
            S = float(self._Pe[4, 4]) + self._R_meas
            std_s = float(np.sqrt(max(S, 1e-6)))
            z_score = abs(innov) / std_s
            if z_score < 6.0:
                # Inflate R smoothly for moderate outliers (>2.5 sigma)
                r_eff = self._R_meas if z_score <= 2.5 else self._R_meas * (z_score / 2.5) ** 2
                S_eff = float(self._Pe[4, 4]) + r_eff
                K = self._Pe[:, 4] / S_eff
                self._z = self._z + K * innov
                self._z[3] = float(np.clip(self._z[3], 15.0, 600.0))
                self._z[4] = float(np.clip(self._z[4], 15.0, 600.0))
                self._z[5] = max(0.0, float(self._z[5]))
                self._z[6] = max(0.0, float(self._z[6]))
                self._z[7] = float(np.clip(self._z[7], 0.55, 1.65))
                I_KH = np.eye(8) - np.outer(K, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
                self._Pe = I_KH @ self._Pe @ I_KH.T + r_eff * np.outer(K, K)
                self._Pe = 0.5 * (self._Pe + self._Pe.T)

        # Inject announced meal into D1 (post-CGM boundary)
        if announced_carbs_g > 0.0:
            d_imp = (float(announced_carbs_g) * self.p.k_carb) / self.p.tau_m
            self._z[5] += d_imp
            self._Pe[5, 5] += (0.28 * d_imp) ** 2

        # Sync public state attributes
        self.x = self._z[:7].copy()
        self.si_hat = float(self._z[7])
        self.si_var = float(self._Pe[7, 7])
        self.P = self._Pe[:7, :7].copy()

        g = float(np.clip(self._z[3], 15.0, 600.0))

        # 60-min basal continuation branch (respecting 2-step committed pipeline)
        isf_cur = self.si_hat * self.p.isf_0
        xh = self._z[:7].copy()
        for j in range(12):
            uj = self._u_m2 if j == 0 else (self._u_m1 if j == 1 else self.p.u_basal)
            xh = physio_step_rk2(xh, uj, self.p.u_basal, dt, isf_cur, *self._kin)
        h = float(np.clip(xh[3], 15.0, 600.0))

        # 120-min suspend branch mean + 3-point sigma-point lower 10th percentile
        xq = self._z[:7].copy()
        for j in range(24):
            uj = self._u_m2 if j == 0 else (self._u_m1 if j == 1 else 0.0)
            xq = physio_step_rk2(xq, uj, self.p.u_basal, dt, isf_cur, *self._kin)
        q_mean = float(xq[3])

        # Approximate predictive std from Gp, D1, si uncertainty + horizon drift floor
        s_gp = float(np.sqrt(max(self._Pe[3, 3], 1.0)))
        s_d1 = float(np.sqrt(max(self._Pe[5, 5], 0.0)))
        s_si = float(np.sqrt(max(self._Pe[7, 7], 0.002)))

        # Sensitivity of Q to si_hat
        xq_hi = self._z[:7].copy()
        isf_hi = float(np.clip(self.si_hat + s_si, 0.55, 1.65)) * self.p.isf_0
        for j in range(24):
            uj = self._u_m2 if j == 0 else (self._u_m1 if j == 1 else 0.0)
            xq_hi = physio_step_rk2(xq_hi, uj, self.p.u_basal, dt, isf_hi, *self._kin)
        dq_si = abs(float(xq_hi[3]) - q_mean)

        sigma_q = float(np.sqrt(s_gp * s_gp + (28.0 * s_d1) ** 2 + dq_si * dq_si + 14.0 ** 2))
        q = float(np.clip(q_mean - 1.2816 * sigma_q, 15.0, 600.0))
        return g, h, q
