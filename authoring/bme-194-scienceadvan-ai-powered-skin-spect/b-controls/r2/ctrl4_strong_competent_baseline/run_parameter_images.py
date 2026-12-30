# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT
import numpy as np


class ParameterImages:
    def __init__(self, paths):
        self.paths = paths

    def recover(self, path, mixed, gain):
        """Return stacked 2H x W x 5 endpoints in native coordinates."""
        import helper_strong
        return helper_strong.rec_params(path, mixed, gain)

    def compute(self, i):
        path = self.paths[i]
        cube, gain = path.read_cube()
        coeff = self.recover(path, cube, gain)
        params = {
            "StO2": coeff[..., 2] / (coeff[..., 2] + coeff[..., 3]),
            "THI": coeff[..., 2] + coeff[..., 3],
            "TWI": coeff[..., 4],
        }
        for data in params.values():
            assert np.all(data >= 0) and np.all(data <= 1)
        return gain, coeff
