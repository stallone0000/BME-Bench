        import numpy as np
        N, count = x
        # Uniform grid bypass ignoring radar, quiet, kernel, and mechanical memory
        step = max(95.0, min(140.0, (N - 220.0) / max(1, count - 1)))
        r = 100.0 + step * np.arange(count, dtype=np.float64)
        r = np.clip(r, 0.0, float(N) - 1.0)
        out = np.zeros((count, 3), dtype=np.float64)
        out[:, 0] = r
        return out
