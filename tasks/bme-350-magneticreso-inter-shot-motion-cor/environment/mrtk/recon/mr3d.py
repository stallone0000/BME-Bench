import numpy as np
from .mrop import SenseOP, MotionCompensatedSenseOP


class ASL:
    def __init__(self, maps, mask, condition, sigma):
        self.maps = maps
        self.mask = mask
        self.condition = condition
        self.sigma = sigma
        self.shape = maps.shape[1:]

    def reconstruct(self, adjoint):
        """Recover tag, control and per-shot scanner state. See CONTRACT.md."""
        raise NotImplementedError("missing ASL reconstruction")
