# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from .bridge import BFNBase

class ScoreModel(BFNBase):
    def reconstruct(self, case):
        H = case["xyz"].shape[0]
        N = case["obs"].shape[0]
        return dict(
            mass=np.full((H, N, N), 1.0 / (H * N), dtype=np.float64),
            bonds=np.zeros((N, N), dtype=np.float64),
            poses=np.zeros((8,), dtype=np.int64),
            labels=np.tile(np.arange(N, dtype=np.int64), (8, 1)),
        )
    def interdependency_modeling(self, case):
        raise NotImplementedError
    def sample(self, case, contacts, mass, bonds):
        raise NotImplementedError
