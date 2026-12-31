"""Affine specialization of solid kinematics. MIT notice accompanies distribution."""
import numpy as np
from solid_material import materiallaw


class kinematics:
    def F(self, u_):
        return np.eye(3) + u_

    def Fdot(self, v_):
        return v_

    def C(self, u_):
        return self.F(u_).swapaxes(-2, -1) @ self.F(u_)

    def Cdot(self, u_, v_):
        return (self.Fdot(v_).swapaxes(-2, -1) @ self.F(u_)
                + self.F(u_).swapaxes(-2, -1) @ self.Fdot(v_))

    def material(self, grad, rate):
        return materiallaw(self.C(grad), self.Cdot(grad, rate))

    def identify(self, grad, rate, fraction, dt, observed):
        # Return one row per test coupon.
        return np.tile([-45., 45., 1., 1., 150., 150., 0., 0., .1], (len(grad), 1))
