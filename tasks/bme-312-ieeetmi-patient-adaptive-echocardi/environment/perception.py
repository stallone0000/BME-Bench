import numpy as np


class Perception:
    def __init__(self, calibration):
        self.calibration = calibration
        self.reference_lines = None  # Set by Scanner before each update.

    def posterior_sample(self, measurements, mask, previous, seed):
        raise NotImplementedError("Implement the temporal image posterior")
