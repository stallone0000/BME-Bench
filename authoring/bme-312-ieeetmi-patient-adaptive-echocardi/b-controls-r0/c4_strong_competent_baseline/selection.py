"""Control 4 (strong-competent-baseline):
Exact DP-optimal adaptive line selector minimizing predicted missed angular detail
plus entropy subject to max_dist <= 7.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


class Selector:
    def __init__(self, width, n_actions):
        self.w = int(width)
        self.k = int(n_actions)

    def sample(self, particles, entropy, current_lines, seed):
        mean_img = np.mean(particles, axis=0)
        D = np.gradient(mean_img, axis=1)
        w_grad = np.sum(D * D, axis=0)
        w_ent = np.sum(entropy.astype(np.float64), axis=0)
        g_sum = float(np.sum(w_grad))
        e_sum = float(np.sum(w_ent))
        w_g = w_grad / g_sum if g_sum > 1e-12 else np.ones(self.w) / self.w
        w_e = w_ent / e_sum if e_sum > 1e-12 else np.ones(self.w) / self.w
        w_tot = gaussian_filter(0.82 * w_g + 0.18 * w_e, sigma=1.0, mode="nearest")

        n = self.w
        k = self.k
        max_dist = 7
        pref = np.zeros(n + 1, dtype=np.float64)
        pref[1:] = np.cumsum(w_tot)

        def rsum(a, b):
            a = max(0, a)
            b = min(n - 1, b)
            return pref[b + 1] - pref[a] if a <= b else 0.0

        INF = 1e30
        dp = np.full((k, n), INF, dtype=np.float64)
        par = np.full((k, n), -1, dtype=np.int64)
        for i in range(min(n, max_dist + 1)):
            dp[0, i] = rsum(0, i - 3)
        for m in range(1, k):
            for j in range(m, n):
                lo = max(m - 1, j - 2 * max_dist - 1)
                for i in range(lo, j):
                    c = dp[m - 1, i] + rsum(i + 3, j - 3)
                    if c < dp[m, j]:
                        dp[m, j] = c
                        par[m, j] = i
        best_j = -1
        best_c = INF
        for j in range(max(0, n - 1 - max_dist), n):
            c = dp[k - 1, j] + rsum(j + 3, n - 1)
            if c < best_c:
                best_c = c
                best_j = j
        chosen = [0] * k
        cur = best_j
        for m in range(k - 1, -1, -1):
            chosen[m] = cur
            cur = par[m, cur]
        return np.array(chosen, dtype=np.int64)
