        import math
        import numpy as np
        rows, N = x
        count = len(rows)
        if not hasattr(self, '_L_post'):
            self._L_post = 0.0
            self._U_post = 0.0
            self._prev_r_gap = None
        L_post, U_post, prev_r_gap = self._L_post, self._U_post, self._prev_r_gap
        beats = np.empty((count, 3), dtype=np.float64)
        prev_r = None
        for k in range(count):
            c0, dc, a0, a1 = float(rows[k, 0]), float(rows[k, 1]), max(float(rows[k, 2]), 0.1), max(float(rows[k, 3]), 0.08)
            r = c0 - 16.0
            s, d = 0.0, 0.0
            for _ in range(5):
                if prev_r_gap is None and prev_r is None:
                    Lk, Uk, rh = 0.0, 0.0, 0.0
                else:
                    dr = max((prev_r_gap + r) if prev_r is None else (r - prev_r), 70.0)
                    Lk = math.exp(-dr / 580.0) * L_post
                    Uk = math.exp(-dr / 310.0) * U_post
                    rh = float(np.clip((160.0 - dr) / 55.0, -1.5, 1.5))
                A, B = 0.0, 0.0
                ratio = a0 / a1
                for _ in range(4):
                    num = 1.0 + 0.35 * A + 0.06 * A * A
                    den = 0.70 * (1.0 - 0.35 * A + 0.05 * B)
                    f1 = num / max(den, 0.1) - ratio
                    f2 = 55.0 + 12.5 * B - 5.2 * A + 1.8 * A * B - dc
                    j11 = ((0.35 + 0.12 * A) * den + num * (0.70 * 0.35)) / max(den * den, 1e-4)
                    j12 = -(num * (0.70 * 0.05)) / max(den * den, 1e-4)
                    j21, j22 = -5.2 + 1.8 * B, 12.5 + 1.8 * A
                    det = j11 * j22 - j12 * j21
                    A = float(np.clip(A - (j22 * f1 - j12 * f2) / det, -1.5, 1.5))
                    B = float(np.clip(B - (-j21 * f1 + j11 * f2) / det, -1.5, 1.5))
                s = float(np.clip((A - 0.28 * Lk - 0.11 * Uk - 0.06 * rh) / max(0.56 - 0.09 * Lk, 0.25), -1.0, 1.0))
                d = float(np.clip((B - 0.24 * Uk + 0.14 * Lk + 0.11 * rh) / max(0.60 + 0.08 * Uk, 0.25), -1.0, 1.0))
                r = c0 - 16.0 + 5.2 * s - 2.4 * d - 4.5 * Lk + 3.2 * Uk + 1.8 * rh - 1.2 * s * Lk
            beats[k] = (r, s, d)
            L_post = Lk + 0.44 * s + 0.09 * s * Uk - 0.12 * (Lk ** 3)
            U_post = Uk + 0.56 * d - 0.10 * s * Lk - 0.14 * (Uk ** 3)
            prev_r = r

        beats[:, 1:] = np.clip(beats[:, 1:], -1.0, 1.0)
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
        self._L_post, self._U_post = L_post, U_post
        self._prev_r_gap = float(N) - float(beats[-1, 0])
        return beats
