"""Control 2: standalone-bypass ignoring Geometry / LBNN."""
import numpy as np


class Transport:
    def __init__(self, data):
        self.data = data

    def fit_distance_function(self, data):
        g, n, _ = data["x"].shape
        dose = data["dose"]
        # Crude dose curve ignoring Geometry, LBNN, and Detector 1
        s = 1.0 / (1.0 + 1.0 / dose)
        return np.broadcast_to(s[None, :, None], (g, len(dose), n)).astype(np.float64).copy()
