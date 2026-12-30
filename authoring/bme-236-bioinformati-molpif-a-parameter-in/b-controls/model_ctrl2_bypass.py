import numpy as np
class ScoreModel:
    def reconstruct(self, case):
        H, N = case["xyz"].shape[0], case["obs"].shape[0]
        return dict(
            mass=np.full((H, N, N), 1.0 / (H * N), dtype=np.float64),
            bonds=np.zeros((N, N), dtype=np.float64),
            poses=np.zeros(8, dtype=np.int64),
            labels=np.tile(np.arange(N, dtype=np.int64), (8, 1)),
        )
