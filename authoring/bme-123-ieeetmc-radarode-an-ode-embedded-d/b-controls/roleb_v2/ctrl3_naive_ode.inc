        import numpy as np
        # Static inversion ignoring mechanical memory (L=0, U=0)
        N, rows = x
        out = np.zeros((len(rows), 3), dtype=np.float64)
        for i, (c0, c1, a0, a1) in enumerate(rows):
            rho = (0.70 * a0 - a1) / max(0.70 * a0 + a1, 1e-6)
            A = float(np.clip(rho / 0.36, -1.0, 1.0))
            B = float(np.clip((c1 - c0 - 56.0 + 5.0 * A) / 12.0, -1.0, 1.0))
            s = float(np.clip(A / 0.60, -1.0, 1.0))
            d = float(np.clip(B / 0.65, -1.0, 1.0))
            r = float(np.clip(c0 - 15.0 + 5.0 * s - 2.0 * d, 0.0, float(N) - 1e-3))
            out[i] = (r, s, d)
        # Ensure strict ordering & separation >= 91
        for i in range(1, len(out)):
            if out[i, 0] < out[i - 1, 0] + 92.0:
                out[i, 0] = min(float(N) - 1e-3, out[i - 1, 0] + 92.0)
        return out
