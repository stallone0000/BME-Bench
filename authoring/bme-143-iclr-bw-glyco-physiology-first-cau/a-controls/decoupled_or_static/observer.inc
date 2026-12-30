    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        p = self.p
        kin = kinetics(p)
        b_nom = p.u_basal
        if step_idx == 0:
            self._q0 = b_nom
            self._q1 = b_nom
        else:
            u_app = self._q0
            self._q0, self._q1 = self._q1, prev_u_rate
            self.x = physio_step_rk2(self.x, u_app, b_nom, dt, p.isf_0, *kin)
        if np.isfinite(cgm):
            err = cgm - self.x[4]
            if abs(err) < 22.0:
                self.x[4] += 0.55 * err
                self.x[3] += 0.45 * err
                if err > 4.0:
                    self.x[5] += 0.04 * err / p.tau_m
                    self.x[6] += 0.03 * err / p.tau_m
        if announced_carbs_g > 0.0:
            self.inject_announced_meal(announced_carbs_g)
        self.pipe = (self._q0, self._q1)
        x_h = self.x.copy()
        x_q = self.x.copy()
        for k in range(12):
            u_app = self._q0 if k == 0 else (self._q1 if k == 1 else b_nom)
            x_h = physio_step_rk2(x_h, u_app, b_nom, 5.0, p.isf_0, *kin)
        for k in range(24):
            u_app = self._q0 if k == 0 else (self._q1 if k == 1 else 0.0)
            x_q = physio_step_rk2(x_q, u_app, b_nom, 5.0, p.isf_0, *kin)
        return (
            float(np.clip(self.x[3], 15.0, 600.0)),
            float(np.clip(x_h[3], 15.0, 600.0)),
            float(np.clip(x_q[3] - 25.0, 15.0, 600.0)),
        )
