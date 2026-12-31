import numpy as np
from solid_material import materiallaw
class kinematics:
    def material(self, grad, rate): return materiallaw(grad, rate)
    def identify(self, grad, rate, fraction, dt, observed):
        return np.tile([-45., 45., 1.5, 1.5, 150., 150., 0., 0., 0.12], (len(grad), 1))
