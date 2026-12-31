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
        raise NotImplementedError("Three density frames required")
