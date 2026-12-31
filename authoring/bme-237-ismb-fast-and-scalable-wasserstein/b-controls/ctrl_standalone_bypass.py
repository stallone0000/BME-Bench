"""Control 2: Standalone bypass that overrides Geometry constructor and ignores LBNN."""
import numpy as np
from .geometry import Geometry


class Transport(Geometry):
    def __init__(self, data):
        # Bypass LBNN construction completely
        self.device = "cpu"
        self.phi = None
        self.source = data["x"].copy()
        self.score = np.mean(self.source, axis=-1)
        self.direction = np.ones_like(self.source) / np.sqrt(self.source.shape[-1])

    def transport(self, steps):
        return self.source[:, None] + steps[..., None] * self.direction[:, None]

    def fit_distance_function(self, data):
        g, n, _ = data["x"].shape
        return np.zeros((g, len(data["dose"]), n), dtype=np.float64)
