"""Frame-pair encoding entry point."""
import numpy as np
from field import Motion, D


class Tracker(Motion):
    def _encode(self, source_images, target_images, case):
        # Replace this placeholder with the sequence encoder.
        return np.zeros((len(target_images), D), np.float64)
