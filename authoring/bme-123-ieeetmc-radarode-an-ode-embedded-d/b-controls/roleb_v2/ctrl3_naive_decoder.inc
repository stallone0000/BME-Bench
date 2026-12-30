        import numpy as np
        # Decoupled static/naive: OLS pilot calibration, no memory, no p, no reflection, no whitening
        if not hasattr(self, "_ep"):
            self._ep = 0
            self._G = np.ones((2, 5), dtype=np.float64)
            self._F = np.zeros((2, 5), dtype=np.float64)
        ep = self._ep
        self._ep += 1
        switched = ((0, 1, 2, 3, 4), (0, 2), (1, 3), (0, 4))[ep % 4]

        K = kernel
        K_prev = np.zeros_like(K); K_prev[..., 1:] = K[..., :-1]
        K_next = np.zeros_like(K); K_next[..., :-1] = K[..., 1:]
        dK = 0.5 * (K_prev - K_next)

        p1 = quiet[:, 1248:1313]
        p2 = quiet[:, 1448:1513]
        y0 = (p1 + p2) / 2.4
        y1 = (p1 - p2) / 2.4
        for j in switched:
            sl = slice(j * 10, (j + 1) * 10)
            for b, yb in ((0, y0[sl]), (1, y1[sl])):
                X = np.stack([K[b, 0, sl].ravel(), dK[b, 0, sl].ravel()], axis=1)
                coef, *_ = np.linalg.lstsq(X, yb.ravel(), rcond=None)
                g = float(np.clip(coef[0], 0.68, 1.32))
                f = float(np.clip(coef[1] / max(g, 1e-6), -0.72, 0.72))
                self._G[b, j] = g
                self._F[b, j] = f

        bank_of = np.arange(50) // 10
        H = self._G[:, bank_of][:, None, :, None] * (K + self._F[:, bank_of][:, None, :, None] * dK)

        # Unwhitened matched filter for vib 0 only, ignoring p, reflections, and memory
        N = radar.shape[1]
        h0 = H[0, 0]
        h1 = H[1, 0]
        n0 = float(np.sum(h0 * h0))
        n1 = float(np.sum(h1 * h1))
        score = np.zeros(N, dtype=np.float64)
        for t in range(32, N - 32):
            score[t] = float(np.sum(radar[:, t - 32 : t + 33] * h0)) / max(n0, 1e-9)

        # Greedy peak picking separated by >= 95 samples
        peaks = []
        tmp = score.copy()
        tmp[:70] = -1e9
        tmp[max(70, N - 110):] = -1e9
        for _ in range(int(count)):
            idx = int(np.argmax(tmp))
            peaks.append(idx)
            lo = max(0, idx - 95)
            hi = min(N, idx + 96)
            tmp[lo:hi] = -1e9
        peaks.sort()

        rows = []
        for c0 in peaks:
            a0 = max(0.2, float(score[c0]))
            s_lo = max(32, c0 + 36)
            s_hi = min(N - 33, c0 + 78)
            best_c1 = min(N - 33, c0 + 56)
            best_a1 = 0.7 * a0
            best_v = -1e9
            for t1 in range(s_lo, s_hi + 1):
                v = float(np.sum(radar[:, t1 - 32 : t1 + 33] * h1)) / max(n1, 1e-9)
                if v > best_v:
                    best_v = v
                    best_c1 = t1
                    best_a1 = max(0.15, v)
            rows.append((float(c0), float(best_c1), a0, best_a1))
        return (N, rows)
