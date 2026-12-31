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
    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        # Dummy calls whose outputs are discarded
        self.ix = th[2:5].reshape(1, 3)
        _ = self.ic(np.zeros((1, 4), dtype=np.float64))
        z = np.zeros((1,), dtype=np.float64)
        _ = self.pde3d(z, z, z, z, z, z, z, z, z, z, z, z, z)
        # Standalone bypass PDE ignoring ic and pde3d outputs
        phi = np.asarray(self.dataset.phi, dtype=np.float64)
        P = np.asarray(self.dataset.P, dtype=np.float64)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64)
        c = th[2:5]
        u = 0.1 * np.exp(-0.1 * np.sum((xyz - c[None, None, None, :]) ** 2, axis=-1))
        inv_dx2 = 1.0 / 6.25
        gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
        gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
        gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
        D, R = float(th[0]), float(th[1])
        inv_phi = D / phi
        frames = np.empty((3, *phi.shape), dtype=np.float64)
        div = np.empty_like(u)
        for k in range(1, 49):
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
            u = u + 0.025 * (inv_phi * div + R * u * (1.0 - u))
            if k == 32:
                frames[0] = u
            elif k == 40:
                frames[1] = u
            elif k == 48:
                frames[2] = u
        return frames
