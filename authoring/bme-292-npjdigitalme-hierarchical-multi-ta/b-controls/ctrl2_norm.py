"""Wrong Control 2: Standalone bypass (breaks upstream interface + naive passthrough)."""
import numpy as np

class FoldStandardizer:
    scope = "bypass_custom"
    def restore(self, stride, walk):
        arr = np.nan_to_num(np.asarray(walk, dtype=np.float64), nan=0.0)
        out = np.clip(arr, -200.0, 200.0)
        for s in range(4):
            A = out[:, 9*s:9*s+3]
            L = out[:, 9*s+3:9*s+6]
            G = A - L
            n = np.linalg.norm(G, axis=-1, keepdims=True)
            G = np.where(n > 1e-8, G * (9.81 / np.maximum(n, 1e-8)), np.array([0.0, 0.0, 9.81]))
            out[:, 9*s:9*s+3] = L + G
        return out
