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
        from pathlib import Path
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        s_cnt, v_cnt, gr = traces.shape[0], vox.shape[0], g * r
        raw = np.loadtxt(Path(__file__).with_name("beam.dat"))
        lid, lsig = raw[:, 0], raw[:, 1]
        knots = np.arange(len(lid), dtype=np.float64)
        hu_rsp = np.array([[-2.80,0.0026],[794.05,0.7933],[800.42,0.8],[899.03,0.94855],[1024.72,1.02548],[1075.93,1.07548],[1136.03,1.08798],[1150.42,1.09519],[1254.2,1.1432],[1428.17,1.2313],[1823.79,1.421],[2410.21,1.7041]])
        rsp = np.interp(hu + 1000.0, hu_rsp[:, 0], hu_rsp[:, 1])
        ix, iy, iz = (vox[:, 0] + 40) // 2, (vox[:, 1] + 30) // 2, vox[:, 2]
        vx, vy = vox[:, 0].astype(np.float64), vox[:, 1].astype(np.float64)
        vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)
        rsp_cum = np.cumsum(rsp, axis=2)
        beams = np.zeros((s_cnt, len(points), v_cnt), dtype=np.float64)
        mob_idx = np.where(iz >= 35)[0]
        fix_idx = np.where(iz < 35)[0]
        for i in range(n):
            k0 = i * gr
            pts_i = points[k0:k0 + gr]
            x0, y0 = float(pts_i[0].x), float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i])
            t0 = np.array([float(p.t) for p in pts_i])
            t_samp = np.stack([t0, t0 + 0.5 * dwell[i], t0 + dwell[i]], axis=-1)
            if len(fix_idx):
                wed = rsp_cum[ix[fix_idx], iy[fix_idx], iz[fix_idx]][None, :] + z0[:, None]
                idi, sigi = np.interp(wed, knots, lid), np.interp(wed, knots, lsig)
                df = 2000.0 * idi / (2*np.pi*sigi**2) * np.exp(-((x0-vx[fix_idx])[None,:]**2 + (y0-vy[fix_idx])[None,:]**2)/(2*sigi**2)) * vol_factor[fix_idx][None,:]
                beams[:, k0:k0+gr, fix_idx] = df[None, :, :]
            if len(mob_idx):
                m_iy, m_vx, m_vy = iy[mob_idx], vx[mob_idx], vy[mob_idx]
                m_tail = rsp_cum[ix[mob_idx], m_iy, iz[mob_idx]] - rsp_cum[ix[mob_idx], m_iy, 34]
                dx_all = np.array([np.interp(t_samp, clock, traces[s, i]) for s in range(s_cnt)])
                acc = np.zeros((s_cnt, gr, len(mob_idx)))
                for q, frac in enumerate((1/6, 4/6, 1/6)):
                    X_q = m_vx[None, None, :] + dx_all[:, :, q][:, :, None]
                    u = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                    lo = np.minimum(np.floor(u).astype(np.int64), 39)
                    a = u - lo
                    fw = (1-a)*fixed_cum_xy[lo, m_iy[None,None,:]] + a*fixed_cum_xy[lo+1, m_iy[None,None,:]]
                    wed = fw + m_tail[None,None,:] + z0[None,:,None]
                    idi, sigi = np.interp(wed, knots, lid), np.interp(wed, knots, lsig)
                    acc += frac * 2000.0 * idi / (2*np.pi*sigi**2) * np.exp(-((x0-X_q)**2 + (y0-m_vy[None,None,:])**2)/(2*sigi**2))
                beams[:, k0:k0+gr, mob_idx] = acc * vol_factor[mob_idx][None, None, :]
        return beams
