"""Voxel interface to the tissue-weighted residual, in mm and scan time."""
import numpy as np


class PDE:
    def __init__(self, dataset):
        self.dataset = dataset
        self.param = dict(rRHO=1., rD=1., M=1.)
        self.dim = 4

    def ic(self, x):
        L = self.dataset.L
        r2 = np.sum(np.square((x[:, 1:self.dim]-self.ix)*L), 1, keepdims=True)
        return 0.1*np.exp(-0.1*r2)*self.param['M']

    def pde3d(self, u, u_t, phi, P, DxPphi, DyPphi, DzPphi,
              u_x, u_y, u_z, u_xx, u_yy, u_zz):
        """Array backend. Spatial factors may include precontracted
        face terms for a discrete product rule."""
        proliferation = self.param['rRHO'] * self.dataset.RHO * phi * u * ( 1 - u/self.param['M'])

        diffusion = self.param['rD'] * self.dataset.DW * (P * phi * (u_xx + u_yy + u_zz) +
                                                            self.dataset.L* DxPphi * u_x +
                                                            self.dataset.L* DyPphi * u_y +
                                                            self.dataset.L* DzPphi * u_z )

        residual = phi * u_t - ( diffusion +  proliferation)
        return {'residual':residual, 'proliferation': proliferation, 'diffusion': diffusion, 'phiut':phi * u_t}

    # Extension point
    def _probe_scales(self):
        """Measure effective diffusion & proliferation scale factors through self.pde3d."""
        old_rD = self.param.get('rD', 1.0)
        old_rRHO = self.param.get('rRHO', 1.0)
        self.param['rD'] = 1.0
        self.param['rRHO'] = 1.0
        one = np.array([1.0], dtype=np.float64)
        half = np.array([0.5], dtype=np.float64)
        zero = np.array([0.0], dtype=np.float64)
        try:
            out = self.pde3d(half, zero, one, one, zero, zero, zero, zero, zero, zero, one, zero, zero)
            s_d = float(np.asarray(out['diffusion']).ravel()[0])
            s_r = float(np.asarray(out['proliferation']).ravel()[0]) / 0.25
        finally:
            self.param['rD'] = old_rD
            self.param['rRHO'] = old_rRHO
        return s_d, s_r

    def _build_face_weights(self):
        phi = np.asarray(self.dataset.phi, dtype=np.float64)
        P = np.asarray(self.dataset.P, dtype=np.float64)
        inv_dx2 = 1.0 / 6.25
        gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
        gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
        gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
        return phi, gx, gy, gz

    def _initial_field(self, c):
        self.ix = np.asarray(c, dtype=np.float64).reshape(1, 3)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64).reshape(-1, 3)
        x = np.empty((xyz.shape[0], 4), dtype=np.float64)
        x[:, 0] = 0.0
        x[:, 1:4] = xyz
        return np.asarray(self.ic(x), dtype=np.float64).reshape(self.dataset.phi.shape)

    def simulate(self, theta, steps=40, return_frames=False):
        th = np.asarray(theta, dtype=np.float64)
        D, R = float(th[0]), float(th[1])
        s_d, s_r = self._probe_scales()
        D_eff = D * s_d
        R_eff = R * s_r
        phi, gx, gy, gz = self._build_face_weights()
        inv_phi = D_eff / phi
        u = self._initial_field(th[2:5]).copy()
        frames = np.empty((3, *phi.shape), dtype=np.float64) if return_frames else None
        div = np.empty_like(u)
        n_steps = 48 if return_frames else steps
        for k in range(1, n_steps + 1):
            div.fill(0.0)
            fx = gx * (u[1:, :, :] - u[:-1, :, :])
            div[:-1, :, :] += fx
            div[1:, :, :] -= fx
            fy = gy * (u[:, 1:, :] - u[:, :-1, :])
            div[:, :-1, :] += fy
            div[:, 1:, :] -= fy
            fz = gz * (u[:, :, 1:] - u[:, :, :-1])
            div[:, :, :-1] += fz
            div[:, :, 1:] -= fz
            u = u + 0.025 * (inv_phi * div + R_eff * u * (1.0 - u))
            if return_frames:
                if k == 32:
                    frames[0] = u
                elif k == 40:
                    frames[1] = u
                elif k == 48:
                    frames[2] = u
        return frames if return_frames else u

    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        return self.simulate(th, steps=48, return_frames=True)
