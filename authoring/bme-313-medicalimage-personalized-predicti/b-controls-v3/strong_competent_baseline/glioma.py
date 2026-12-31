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
    def _faces(self):
        if getattr(self, "_fc", None) is None:
            phi = np.asarray(self.dataset.phi, dtype=np.float64)
            P = np.asarray(self.dataset.P, dtype=np.float64)
            k = 1.0 / 6.25
            gx = np.minimum(phi[:-1], phi[1:]) * 0.5 * (P[:-1] + P[1:]) * k
            gy = np.minimum(phi[:, :-1], phi[:, 1:]) * 0.5 * (P[:, :-1] + P[:, 1:]) * k
            gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * k
            self._fc = (phi, gx, gy, gz)
        return self._fc

    def simulate(self, theta, nsteps=48, keep=(32, 40, 48)):
        th = np.asarray(theta, dtype=np.float64)
        D, R = float(th[0]), float(th[1])
        phi, gx, gy, gz = self._faces()
        shp = phi.shape
        self.ix = th[2:5].reshape(1, 3)
        xyz = np.asarray(self.dataset.xyz, dtype=np.float64).reshape(-1, 3)
        X = np.concatenate([np.zeros((xyz.shape[0], 1)), xyz], 1)
        u = np.asarray(self.ic(X), dtype=np.float64).reshape(shp)
        one = np.ones(shp)
        zero = np.zeros(shp)
        out = {}
        div = np.empty(shp)
        for s in range(1, nsteps + 1):
            div.fill(0.0)
            f = gx * (u[1:] - u[:-1]); div[:-1] += f; div[1:] -= f
            f = gy * (u[:, 1:] - u[:, :-1]); div[:, :-1] += f; div[:, 1:] -= f
            f = gz * (u[:, :, 1:] - u[:, :, :-1]); div[:, :, :-1] += f; div[:, :, 1:] -= f
            r = self.pde3d(u, zero, phi, one, zero, zero, zero, zero, zero, zero, div / phi, zero, zero)
            u = u + 0.025 * (D * r['diffusion'] + R * r['proliferation']) / phi
            if s in keep:
                out[s] = u.copy()
        return np.stack([out[k] for k in keep])

    def forecast(self, theta):
        th = np.array(theta, dtype=np.float64, copy=True)
        return self.simulate(th)
