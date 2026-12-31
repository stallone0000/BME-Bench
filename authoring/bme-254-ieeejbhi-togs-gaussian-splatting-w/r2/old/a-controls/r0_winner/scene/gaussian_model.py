#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
from utils.general_utils import build_scaling_rotation


class GaussianModel:
    """Fixed scaffold, in activated units."""
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(0, 2, 1)
            return actual_covariance
        self.covariance_activation = build_covariance_from_scaling_rotation

    def __init__(self, scan):
        self.setup_functions()
        self.scan = scan
        self._xyz = scan['xyz']
        self._scaling = scan['scale']
        self._rotation = scan['rotation']
        self._opacity = scan['base'][:, None]
        self._time_opacity = np.zeros((len(self._xyz), len(scan['knots'])))

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return self._opacity

    @property
    def get_time_opacity(self):
        return self._time_opacity

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self._scaling, scaling_modifier, self._rotation)

    def fit(self, state):
        """Return offset table, transverse multipliers and detector shifts."""
        from .dynamic_fit import reconstruct

        opacity, radius, shift = reconstruct(self.scan, state)
        self._time_opacity = opacity
        return opacity, radius, shift
