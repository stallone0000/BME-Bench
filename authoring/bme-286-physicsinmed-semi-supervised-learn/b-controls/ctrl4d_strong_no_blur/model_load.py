"""Control 4d encoder."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        logc = np.log(np.maximum(x, 0.03))
        blood = logc[:, 6]
        out = []
        for i in range(6):
            u = logc[:, i]
            out.append(np.column_stack((u, blood, blood ** 2)))
        return np.stack(out, axis=1)
