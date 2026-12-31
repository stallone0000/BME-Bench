#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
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
        """Decoupled naive solver: fixed R=1, D=0, simple L2 linear sampling for P."""
        uv = state["uv"]
        W_t = state["W_t"]
        H = state["H"]
        img = self.scan["image"]
        base = self.scan["base"]
        F, N, _ = uv.shape
        B = int(np.max(self.scan["branch"])) + 1
        K = W_t.shape[1]

        # Sample local pixel value at projected center with global median subtracted
        vals = np.zeros((F, N), dtype=np.float64)
        for f in range(F):
            med = float(np.median(img[f]))
            im = img[f] - med
            cols = np.clip(np.round(uv[f, :, 0]).astype(np.int64), 0, H - 1)
            rows = np.clip(np.round(uv[f, :, 1]).astype(np.int64), 0, H - 1)
            vals[f] = np.maximum(im[rows, cols] - base, 0.0) * 0.45

        # Ridge solve W_t @ P.T ~ vals
        A = W_t.T @ W_t + 0.05 * np.eye(K)
        P = np.linalg.solve(A, W_t.T @ vals).T
        P = np.clip(P, 0.0, 0.8).astype(np.float64)
        R = np.ones((B,), dtype=np.float64)
        D = np.zeros((F, 2), dtype=np.float64)
        return P, R, D
