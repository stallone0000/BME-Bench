import numpy as np
from Simulations.lookup_tables import Lookups


class Environment:
    def __init__(self):
        self.looks = Lookups()
        self.lookup_ID, self.lookup_sigma = self.looks.id_wed, self.looks.sigma
        self.HU_to_RSP = self.looks.hu_to_rsp
        self.knots = np.arange(len(self.lookup_ID))

    interpolate = staticmethod(np.interp)

    def generate_beam(self, x_0, y_0, z_0, intensity):
        # in wed coordinate_system
        id_interp = self.interpolate(self.mesh_z_mm_wed + z_0,
                                     self.knots,
                                     self.lookup_ID)

        sigma_interp = self.interpolate(self.mesh_z_mm_wed + z_0,
                                        self.knots,
                                        self.lookup_sigma)

        inter_x = (x_0 - self.mesh_x_mm_wed) ** 2
        inter_y = (y_0 - self.mesh_y_mm_wed) ** 2
        unter = 2 * sigma_interp ** 2

        expert_x = -inter_x / unter
        expert_y = - inter_y / unter

        exp_x = np.exp(expert_x)
        exp_y = np.exp(expert_y)

        # In this description the formula for the dose positioned at a position(x; y; z)
        # by a pencil beam along the z-axis and  at (x0; y0; z0) is given by:
        beam = intensity * id_interp / (2 * np.pi * sigma_interp ** 2) * exp_x * exp_y

        return beam

    def breath_shift(self, case, points):
        """Return scenario dose columns in the reference anatomy."""
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)

        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        s_cnt = traces.shape[0]
        v_cnt = vox.shape[0]
        gr = g * r
        k_cnt = len(points)

        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        ix = (vox[:, 0] + 40) // 2
        iy = (vox[:, 1] + 30) // 2
        iz = vox[:, 2]
        vx = vox[:, 0].astype(np.float64)
        vy = vox[:, 1].astype(np.float64)
        is_mob = iz >= 35
        mob_idx = np.where(is_mob)[0]
        fix_idx = np.where(~is_mob)[0]

        vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)
        rsp_cum = np.cumsum(rsp, axis=2)
        fixed_depth = rsp_cum[ix, iy, iz]
        mob_tail = rsp_cum[ix, iy, iz] - rsp_cum[ix, iy, 34]

        beams = np.zeros((s_cnt, k_cnt, v_cnt), dtype=np.float64)
        fracs = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)

        for i in range(n):
            k0 = i * gr
            pts_i = points[k0:k0 + gr]
            x0 = float(pts_i[0].x)
            y0 = float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i], dtype=np.float64)
            t0 = np.array([float(p.t) for p in pts_i], dtype=np.float64)
            d_i = float(dwell[i])
            t_samp = np.stack([t0, t0 + 0.5 * d_i, t0 + d_i], axis=-1)

            if len(fix_idx) > 0:
                self.mesh_x_mm_wed = vx[fix_idx][None, :]
                self.mesh_y_mm_wed = vy[fix_idx][None, :]
                self.mesh_z_mm_wed = fixed_depth[fix_idx][None, :]
                dose_f = self.generate_beam(x0, y0, z0[:, None], 2000.0) * vol_factor[fix_idx][None, :]
                beams[:, k0:k0 + gr, fix_idx] = dose_f[None, :, :]

            if len(mob_idx) > 0:
                m_iy = iy[mob_idx]
                m_vx = vx[mob_idx]
                m_vy = vy[mob_idx]
                m_tail = mob_tail[mob_idx]
                dx_all = np.empty((s_cnt, gr, 3), dtype=np.float64)
                for s in range(s_cnt):
                    dx_all[s] = np.interp(t_samp, clock, traces[s, i])
                acc = np.zeros((s_cnt, gr, len(mob_idx)), dtype=np.float64)
                for q, frac in enumerate(fracs):
                    X_q = m_vx[None, None, :] + dx_all[:, :, q][:, :, None]
                    u_pos = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                    lo = np.minimum(np.floor(u_pos).astype(np.int64), 39)
                    alpha = u_pos - lo
                    fixed_wed = (1.0 - alpha) * fixed_cum_xy[lo, m_iy[None, None, :]] + alpha * fixed_cum_xy[lo + 1, m_iy[None, None, :]]
                    self.mesh_x_mm_wed = X_q
                    self.mesh_y_mm_wed = np.broadcast_to(m_vy[None, None, :], X_q.shape)
                    self.mesh_z_mm_wed = fixed_wed + m_tail[None, None, :]
                    acc += frac * self.generate_beam(x0, y0, z0[None, :, None], 2000.0)
                beams[:, k0:k0 + gr, mob_idx] = acc * vol_factor[mob_idx][None, None, :]
        return beams
