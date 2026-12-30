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
        raise NotImplementedError
