"""Control 4b: ultra-strong competent heuristic encoder (same 3 blood/uptake features)."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        logc = np.log(np.maximum(np.asarray(x, dtype=np.float64), 0.05))
        blood = logc[:, 6]
        out = [np.column_stack((logc[:, i], blood, blood ** 2)) for i in range(6)]
        return np.stack(out, axis=1)
