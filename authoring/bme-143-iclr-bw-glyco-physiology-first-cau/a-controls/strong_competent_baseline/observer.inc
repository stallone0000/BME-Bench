    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        p = self.p
        kin = kinetics(p)
        b_nom = p.u_basal
        if step_idx == 0:
            self._q0 = b_nom
            self._q1 = b_nom
            # 11-state coupled EKF: [I1, I2, X, Gp, Gint, D1, D2, si, b_mult, ti_mult, tm_mult]
            self.st = np.array([0., 0., 0., 125., 125., 0., 0., 1., 1., 1., 1.], dtype=np.float64)
            self.cov = np.diag([0., 0., 0., 1., 1., 0.02, 0.002, 0.025, 0.028, 0.025, 0.025])
            self.offset = 0.0
            self.off_age = 0
            self.evid = 0.0
            self.R = 11.0
            self.prev_cgm = cgm
            self.prev_raw = 0.0
        else:
            u_app = self._q0
            self._q0, self._q1 = self._q1, prev_u_rate
            self.st, self.cov = _ekf_predict(self.st, self.cov, u_app, b_nom, p.isf_0, kin)
            if np.isfinite(cgm):
                raw = cgm - self.st[4]
                # Heuristic sensor offset + single-tick glitch gating
                is_glitch = False
                if self.offset != 0.0:
                    self.off_age += 1
                    # Detect snap-off or gradual recovery
                    if abs(raw) < 0.35 * abs(self.offset) or self.off_age >= 15:
                        self.offset = 0.0
                    elif np.isfinite(self.prev_cgm) and (cgm - self.prev_cgm) * np.sign(self.offset) < -16.0:
                        self.offset = 0.0
                    elif raw * self.offset > 0.0 and abs(raw) < 0.72 * abs(self.offset):
                        self.offset = 0.60 * self.offset + 0.40 * raw
                else:
                    jump = abs(cgm - self.prev_cgm) if np.isfinite(self.prev_cgm) else abs(raw)
                    if abs(raw) > 20.0 and jump > 19.0:
                        # Treat as offset if large sustained step; else treat moderate jump cautiously
                        if abs(raw) > 26.0:
                            self.offset = raw
                            self.off_age = 0
                        else:
                            is_glitch = True
                v = raw - self.offset
                if not is_glitch:
                    self.evid = 0.55 * self.evid + 0.45 * v
                    if self.st[6] < 0.18 and self.offset == 0.0:
                        self.R += 0.03 * (min(36.0, v * v) - self.R)
                        self.R = max(5.0, min(26.0, self.R))
                    R_eff = self.R + (20.0 if self.offset != 0.0 else 0.0)
                    # Innovation-triggered unannounced meal covariance inflation
                    if self.offset == 0.0 and v > 1.55 * math.sqrt(R_eff) and self.evid > 3.8:
                        a = min(1.0, (self.evid - 3.2) / 6.5)
                        tm = min(66.0, max(18.0, p.tau_m * self.st[10]))
                        w = np.array([0., 0., 0., 5.0, 2.0, 72.0 / tm, 28.0 / tm, 0., 0., 0., 0.])
                        self.cov += a * np.outer(w, w)
                    # Innovation-triggered SI shift inflation during active insulin
                    if self.offset == 0.0 and abs(v) > 2.2 * math.sqrt(R_eff) and abs(self.st[2]) * p.isf_0 > 0.22:
                        self.cov[7, 7] += 0.035
                    ph = self.cov[:, 4].copy()
                    S = ph[4] + R_eff
                    innov = max(-3.5 * math.sqrt(S), min(4.0 * math.sqrt(S), v))
                    self.st += ph * (innov / S)
                    self.cov -= np.outer(ph, ph) / S
                    self.st[3] = min(600.0, max(15.0, self.st[3]))
                    self.st[4] = min(600.0, max(15.0, self.st[4]))
                    self.st[5] = max(0.0, self.st[5])
                    self.st[6] = max(0.0, self.st[6])
                    self.st[7] = min(1.65, max(0.55, self.st[7]))
                    self.st[8] = min(1.42, max(0.65, self.st[8]))
                    self.st[9] = min(1.45, max(0.65, self.st[9]))
                    self.st[10] = min(1.42, max(0.68, self.st[10]))
        self.prev_cgm = cgm
        # Delayed-announcement guard: discount injection if gut is already active
        if announced_carbs_g > 0.0:
            tm = min(66.0, max(18.0, p.tau_m * self.st[10]))
            cur_gut = (self.st[5] + self.st[6]) * tm
            d_imp = 0.90 * announced_carbs_g * p.k_carb / tm
            if cur_gut < 35.0:
                self.st[5] += d_imp
                self.cov[5, 5] += (0.35 * d_imp) ** 2
            else:
                self.st[5] += 0.25 * d_imp
                self.cov[5, 5] += (0.40 * d_imp) ** 2

        self.x = self.st[:7].copy()
        self.P = self.cov[:7, :7].copy()
        self.si_hat = float(self.st[7])
        self.si_var = float(self.cov[7, 7])
        self.pipe = (self._q0, self._q1)
        h, q, sig = _ekf_endpoints(self.st, self.cov, self._q0, self._q1, b_nom, p.isf_0, kin)
        self.sd = float(sig)
        return (
            float(np.clip(self.st[3], 15.0, 600.0)),
            float(np.clip(h, 15.0, 600.0)),
            float(np.clip(q - 1.2816 * sig, 15.0, 600.0)),
        )


import math
from numba import njit


@njit
def _ekf_step(z, u_app, b_nom, f, kin):
    ti = min(84.0, max(30.0, kin[0] * z[9]))
    tm = min(66.0, max(18.0, kin[3] * z[10]))
    return physio_step_rk2(
        z[:7], u_app, b_nom * z[8], 5.0, f * z[7],
        ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1,
    )


@njit
def _ekf_predict(z, P, u_app, b_nom, f, kin):
    x = z.copy()
    x[:7] = _ekf_step(z, u_app, b_nom, f, kin)
    x[7] = 1.0 + 0.996 * (z[7] - 1.0)
    x[8] = 1.0 + 0.998 * (z[8] - 1.0)
    A = np.eye(11)
    for i in range(11):
        v = z.copy()
        ep = 1e-4
        v[i] += ep
        A[:7, i] = (_ekf_step(v, u_app, b_nom, f, kin) - x[:7]) / ep
    A[7, 7] = 0.996
    A[8, 8] = 0.998
    V = A @ P @ A.T
    V[3, 3] += 0.45
    V[4, 4] += 0.30
    V[5, 5] += (0.12 * 34.0 / kin[3]) ** 2
    V[6, 6] += 0.018 ** 2
    V[7, 7] += 0.00035
    V[8, 8] += 0.00010
    V[9, 9] += 0.00001
    V[10, 10] += 0.00001
    return x, V


@njit
def _ekf_roll(z, q0, q1, u_br, b_nom, f, kin, steps):
    x = z[:7].copy()
    ti = min(84.0, max(30.0, kin[0] * z[9]))
    tm = min(66.0, max(18.0, kin[3] * z[10]))
    bt = b_nom * z[8]
    s = f * z[7]
    for k in range(steps):
        u_app = q0 if k == 0 else (q1 if k == 1 else u_br)
        x = physio_step_rk2(
            x, u_app, bt, 5.0, s,
            ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1,
        )
    return x[3]


@njit
def _ekf_endpoints(z, P, q0, q1, b_nom, f, kin):
    h = _ekf_roll(z, q0, q1, b_nom, b_nom, f, kin, 12)
    q = _ekf_roll(z, q0, q1, 0.0, b_nom, f, kin, 24)
    grad = np.zeros(11)
    for i in range(11):
        v = z.copy()
        v[i] += 1e-3
        grad[i] = (_ekf_roll(v, q0, q1, 0.0, b_nom, f, kin, 24) - q) * 1000.0
    var = 0.0
    for a in range(11):
        for b in range(11):
            var += grad[a] * P[a, b] * grad[b]
    return h, q, math.sqrt(max(1.0, var) + 6.0)
