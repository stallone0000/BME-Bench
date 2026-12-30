        import numpy as np
        rows, N = x
        count = len(rows)
        # Memoryless static algebraic inversion (L = U = rho = 0)
        beats = np.empty((count, 3), dtype=np.float64)
        for k in range(count):
            c0, dc, a0, a1 = rows[k]
            A = float(np.clip((0.70 * a0 - a1) / (0.35 * max(0.70 * a0 + a1, 0.1)), -1.5, 1.5))
            B = float(np.clip((dc - 55.0 + 5.2 * A) / max(12.5 + 1.8 * A, 5.0), -1.5, 1.5))
            s = float(np.clip(A / 0.56, -1.0, 1.0))
            d = float(np.clip(B / 0.60, -1.0, 1.0))
            r = float(c0 - 16.0 + 5.2 * s - 2.4 * d)
            beats[k] = (r, s, d)
        last_lim = N - 125.0
        min_gap = 90.0001
        if last_lim >= min_gap * count:
            beats[0, 0] = np.clip(beats[0, 0], 90.0, 135.0)
            beats[-1, 0] = max(beats[-1, 0], N - 160.0)
            lo = 90.0
            for i in range(count):
                hi = last_lim - min_gap * (count - i - 1)
                beats[i, 0] = np.clip(beats[i, 0], lo, hi)
                lo = beats[i, 0] + min_gap
        else:
            beats[:, 0] = np.clip(beats[:, 0], 0.0, N - 1.0)
        return beats
