import numpy as np
class materiallaw:
    def __init__(self, C, Cdot): self.C, self.Cdot = C, Cdot
    def response(self, p, fraction, dt): return np.zeros(self.C.shape[:2] + (3,), dtype=np.float64)
