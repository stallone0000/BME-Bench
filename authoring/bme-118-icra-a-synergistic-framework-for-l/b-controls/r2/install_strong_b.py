"""Control 4: Role B's independent strong-competent-baseline (full calibration + iterated EKF observer +
full guide/backlash/sleeve/thermal plant model + 1-step smooth Jacobian QP with reactive sphere repulsion)."""
from pathlib import Path

root = Path("/workspace/wbc")
cos_src = root / "cosserat.py"
cos_src.write_text(
    cos_src.read_text().split("    def observe(")[0]
    + """    def _min_seg_dist(self, P, center):
        a, b = P[:-1], P[1:]
        ab = b - a
        denom = np.sum(ab * ab, axis=1)
        t = np.clip(np.sum((center - a) * ab, axis=1) / np.maximum(denom, 1e-30), 0.0, 1.0)
        return float(np.min(np.linalg.norm(a + t[:, None] * ab - center[None, :], axis=1)))

    def _apply_routing(self, e, z, m, r, T, D):
        x = e - m
        u = self._gain * (0.45 * e + 0.55 * z)
        q = u.copy()
        E0, E1 = e[1:3], e[4:6]
        q[1:3] = u[1:3] - 0.145 * x[1:3]
        q[4:6] = u[4:6] - 0.145 * x[4:6] - 0.21 * np.array([-E0[1], E0[0]]) - x[0] * np.array([0.027, -0.020])
        q[7:9] = u[7:9] - 0.145 * x[7:9] + 0.24 * np.array([-E1[1], E1[0]]) - 0.11 * E0 - x[3] * np.array([-0.025, 0.028])
        for j in (0, 1):
            rp = np.array([r[j, 2], r[j, 0], r[j, 1]])
            q[3 * j : 3 * j + 3] -= np.array([0.12, 0.035, 0.035]) * np.clip(rp, -3.0, 3.0)
            q[3 * j] -= 0.62 * T[j] + 0.006 * min(D[j], 80.0)
        return q

    def observe(self, frame):
        from scipy.optimize import least_squares
        cidx = np.array([1, 2, 4, 5, 7, 8])
        if frame.k == 0:
            self._weight = float(frame.weight)
            self._fast = CosseratRobot.real(steps=10, pps=10, tip_load=(0.0, 0.0, -self._weight))
            target = frame.bench_xyz.reshape(-1)
            def resid(th):
                b = np.zeros(9); g = np.ones(9)
                b[cidx] = th[:6]; g[cidx] = th[6:]
                z0 = np.clip(0.0, frame.bench_q - b[None, :], frame.bench_q + b[None, :])
                u0 = g[None, :] * (0.45 * frame.bench_q + 0.55 * z0)
                P0 = self._fast.shape(u0 * 0.001, warm=False) * 1000.0
                return (P0[:, [10, 20, 30], :].reshape(-1) - target) / 0.105
            res = least_squares(
                resid,
                np.concatenate([np.full(6, 0.16), np.ones(6)]),
                bounds=(np.concatenate([np.full(6, 0.06), np.full(6, 0.91)]),
                        np.concatenate([np.full(6, 0.27), np.full(6, 1.09)])),
                max_nfev=25,
            )
            self._b = np.zeros(9); self._gain = np.ones(9)
            self._b[cidx] = res.x[:6]; self._gain[cidx] = res.x[6:]
            self._z = np.zeros(9); self._m = np.zeros(9)
            self._r = np.zeros((2, 3)); self._a = np.zeros((2, 3))
            self._H = np.zeros(2); self._T = np.zeros(2); self._D = np.zeros(2)
            self._F = np.zeros(2); self._PF = np.eye(2) * 0.01
            self._prev_sleeves = None; self._prev_zones = None
            q_eff = np.zeros(9)
        else:
            e = frame.encoder
            self._z = np.clip(self._z, e - self._b, e + self._b)
            self._m = 0.86 * self._m + 0.14 * e
            q_eff = self._apply_routing(e, self._z, self._m, self._r, self._T, self._D)

        self.set_loads((float(self._F[0]), float(self._F[1]), -self._weight), (0.0, 0.0, -1.0))
        P0 = self.shape(q_eff * 0.001, warm=False)[0] * 1000.0
        eps = 0.01
        self.set_loads((float(self._F[0] + eps), float(self._F[1]), -self._weight), (0.0, 0.0, -1.0))
        Px = self.shape(q_eff * 0.001, warm=False)[0] * 1000.0
        self.set_loads((float(self._F[0]), float(self._F[1] + eps), -self._weight), (0.0, 0.0, -1.0))
        Py = self.shape(q_eff * 0.001, warm=False)[0] * 1000.0
        ys, Hs, Rs = [], [], []
        for idx, (nd, sd) in enumerate(zip((10, 20, 30), (0.17, 0.20, 0.33))):
            mk = frame.markers[idx]
            if np.all(np.isfinite(mk)):
                ys.append(mk - P0[nd])
                Hs.append(np.column_stack([(Px[nd] - P0[nd]) / eps, (Py[nd] - P0[nd]) / eps]))
                Rs.append(np.full(3, sd * sd))
        y = np.concatenate(ys); Hm = np.vstack(Hs); Rm = np.diag(np.concatenate(Rs))
        Pp = self._PF + np.eye(2) * (1.6e-5 if frame.k > 0 else 0.01)
        K = Pp @ Hm.T @ np.linalg.inv(Hm @ Pp @ Hm.T + Rm)
        self._F = np.clip(self._F + K @ y, -0.20, 0.20)
        self._PF = (np.eye(2) - K @ Hm) @ Pp
        self.set_loads((float(self._F[0]), float(self._F[1]), -self._weight), (0.0, 0.0, -1.0))
        P_est = self.shape(q_eff * 0.001, warm=False)[0] * 1000.0
        if frame.k > 0 and self._prev_sleeves is not None:
            r_new = np.zeros((2, 3)); H_new = np.zeros(2)
            for j, nj in enumerate((10, 20)):
                r_new[j] = P_est[nj] - self._prev_sleeves[j] - self._a[j]
                self._a[j] = self._a[j] + 0.16 * r_new[j]
                Lj = float(np.dot(r_new[j], r_new[j]))
                Gj = self._min_seg_dist(P_est, self._prev_zones[j, :3]) - self._prev_zones[j, 3]
                H_new[j] = 0.71 * self._H[j] + 0.29 * (np.exp((8.0 - max(0.0, Gj)) / 3.0) + 0.105 * Lj)
            T_new = np.array([0.80 * self._T[0] + 0.02 * self._T[1] + 0.18 * H_new[0],
                              0.80 * self._T[1] + 0.02 * self._T[0] + 0.18 * H_new[1]])
            self._D = self._D + (np.maximum(0.0, T_new - 0.55) / 0.45) ** 2
            self._r, self._H, self._T = r_new, H_new, T_new
        self._prev_sleeves = frame.sleeves.copy()
        self._prev_zones = frame.zones[0].copy()
        return P_est - frame.prior
"""
)

ctrl_src = root / "control_node.py"
ctrl_src.write_text(
    ctrl_src.read_text().split("    def advance(")[0]
    + """    def advance(self, frame, body, drive):
        from .runtime import RATE
        rob = self.robot
        if frame.k == 0:
            self._l = np.zeros(9)
            self._hg, self._ha, self._hs = [], [], []
            self._d1 = np.zeros(9); self._d2 = np.zeros(9)
            self._qdes = np.zeros(9)
        self._hg.append(frame.goals[0].copy())
        self._ha.append(frame.axis.copy())
        self._hs.append(frame.sleeves.copy())

        def ext1(h):
            return h[-1] if len(h) < 2 else (h[-1] + (h[-1] - h[-2]))

        l1 = 0.52 * self._l + 0.48 * frame.command
        e1 = frame.encoder + frame.response * (l1 - frame.encoder)
        z1 = np.clip(rob._z, e1 - rob._b, e1 + rob._b)
        m1 = 0.86 * rob._m + 0.14 * e1
        g_t = ext1(self._hg)
        ax_t = ext1(self._ha); ax_t = ax_t / max(np.linalg.norm(ax_t), 1e-9)
        slv_t = ext1(self._hs)

        rob._fast.set_loads((float(rob._F[0]), float(rob._F[1]), -rob._weight), (0.0, 0.0, -1.0))
        q = self._qdes.copy()
        eps = 2e-3
        for _ in range(2):
            qs = np.tile(q, (10, 1))
            for i in range(9):
                qs[i + 1, i] += eps
            Ps = rob._fast.shape(qs * 0.001, warm=False) * 1000.0
            P0 = Ps[0]
            ch0 = P0[30] - P0[25]; V0 = ch0 / np.linalg.norm(ch0)
            J_tip = np.column_stack([(Ps[i + 1, 30] - P0[30]) / eps for i in range(9)])
            J_aim = np.column_stack([30.0 * ((Ps[i + 1, 30] - Ps[i + 1, 25]) / np.linalg.norm(Ps[i + 1, 30] - Ps[i + 1, 25]) - V0) / eps for i in range(9)])
            J_s0 = np.column_stack([(Ps[i + 1, 10] - P0[10]) / eps for i in range(9)])
            J_s1 = np.column_stack([(Ps[i + 1, 20] - P0[20]) / eps for i in range(9)])
            Al = [4.0 * J_tip, 2.0 * J_aim, 0.9 * J_s0, 0.9 * J_s1]
            bl = [4.0 * (g_t - P0[30]), 2.0 * 30.0 * (ax_t - V0), 0.9 * (slv_t[0] + rob._a[0] - P0[10]), 0.9 * (slv_t[1] + rob._a[1] - P0[20])]
            for j in (0, 1):
                cs = frame.zones[0, j, :3]; rad = frame.zones[0, j, 3]
                G0 = rob._min_seg_dist(P0, cs) - rad
                if G0 < 9.4:
                    row = np.array([(rob._min_seg_dist(Ps[i + 1], cs) - rad - G0) / eps for i in range(9)])
                    Al.append(1.8 * row[None, :]); bl.append(np.array([1.8 * (9.4 - G0)]))
            A = np.vstack(Al); rhs = np.concatenate(bl)
            q = np.clip(q + np.linalg.solve(A.T @ A + 0.08 * np.eye(9), A.T @ rhs), -0.76 * LIMIT, 0.76 * LIMIT)
        self._qdes = q
        # Invert q -> e_des (approximate fixed point)
        e_des = e1.copy()
        for _ in range(8):
            zt = np.clip(z1, e_des - rob._b, e_des + rob._b)
            mt = 0.86 * m1 + 0.14 * e_des
            qc = rob._apply_routing(e_des, zt, mt, rob._r, rob._T, rob._D)
            e_des = e_des + 0.7 * (q - qc)
        # Smooth EWMA/PD command step (myopic, without multi-step jerk MPC)
        d_raw = 0.55 * (e_des - frame.command)
        d_sm = 0.55 * d_raw + 0.45 * (2.0 * self._d1 - self._d2)
        d = np.clip(d_sm, -0.74 * RATE, 0.74 * RATE)
        c_new = np.clip(frame.command + d, -0.85 * LIMIT, 0.85 * LIMIT)
        trim = np.clip(c_new - frame.command - drive, -1.0 * RATE, 1.0 * RATE)
        d_act = drive + trim
        self._d2, self._d1 = self._d1, d_act
        self._l = l1
        return trim
"""
)
