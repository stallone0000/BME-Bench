        import numpy as np
        # Stateful mechanical memory inversion (L, U carried across beats and epochs)
        if not hasattr(self, "_L"):
            self._L = 0.0
            self._U = 0.0
        N, rows = x
        out = np.zeros((len(rows), 3), dtype=np.float64)
        L = self._L
        U = self._U
        for i, (c0, c1, a0, a1) in enumerate(rows):
            rho = (0.70 * a0 - a1) / max(0.70 * a0 + a1, 1e-6)
            A = float(np.clip(rho / 0.36, -1.0, 1.0))
            B = float(np.clip((c1 - c0 - 56.0 + 5.0 * A) / 12.0, -1.0, 1.0))
            s = float(np.clip((A - 0.30 * L - 0.10 * U) / 0.60, -1.0, 1.0))
            d = float(np.clip((B - 0.23 * U + 0.12 * L) / 0.65, -1.0, 1.0))
            r = float(np.clip(c0 - 15.0 + 5.0 * s - 2.0 * d - 4.0 * L + 3.0 * U, 0.0, float(N) - 1e-3))
            out[i] = (r, s, d)
            L = 0.78 * L + 0.22 * s
            U = 0.61 * U + 0.39 * d
        self._L = L
        self._U = U
        for i in range(1, len(out)):
            if out[i, 0] < out[i - 1, 0] + 91.0:
                out[i, 0] = min(float(N) - 1e-3, out[i - 1, 0] + 91.0)
        return out
