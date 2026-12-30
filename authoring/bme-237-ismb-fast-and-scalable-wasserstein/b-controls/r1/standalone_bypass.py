"""Control 2: Standalone bypass that does not inherit Geometry / ignores LBNN."""
import numpy as np


class Transport:
    def __init__(self, data):
        self.source = data["x"]
        G, N, _ = self.source.shape
        self.score = np.zeros((G, N), dtype=np.float64)
        self.direction = np.zeros_like(self.source)
        self.prev = np.zeros((G, len(data["dose"]), N), dtype=np.float64)

    def fit_distance_function(self, data):
        G, N, _ = data["x"].shape
        D = len(data["dose"])
        # Naive shift from Detector 0 bin centers ignoring LBNN completely
        counts = data["counts"].astype(np.float64)
        probs = counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1.0)
        edges = data["edge"][:, 0, :]  # (G, 23)
        centers = np.concatenate(
            [edges[:, :1] - 0.25, 0.5 * (edges[:, :-1] + edges[:, 1:]), edges[:, -1:] + 0.25],
            axis=1,
        )
        mean_det0 = np.einsum("gwb,gb->gw", probs[:, :, 0, :], centers).mean(axis=1)
        val = np.clip(0.35 + 0.1 * mean_det0, 0.05, 2.5)
        dose_scale = np.linspace(0.2, 1.0, D)[None, :, None]
        out = np.broadcast_to(val[:, None, None] * dose_scale, (G, D, N)).copy()
        out = np.maximum(out, self.prev)
        self.prev = out
        return out
