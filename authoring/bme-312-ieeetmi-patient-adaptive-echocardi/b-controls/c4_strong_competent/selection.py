import numpy as np


def _optimal_4_lines(w):
    n = w.shape[0]
    ps = np.empty(n + 1, dtype=np.float64)
    ps[0] = 0.0
    np.cumsum(w, out=ps[1:])

    idx = np.arange(n)
    dp = ps[np.minimum(n - 1, idx + 3) + 1] - ps[np.maximum(0, idx - 3)]
    parent = np.full((4, n), -1, dtype=np.int64)

    for k in range(1, 4):
        new_dp = np.full(n, -np.inf, dtype=np.float64)
        for s in range(k, n):
            p = np.arange(k - 1, s)
            lo = np.maximum(np.maximum(0, p + 4), s - 3)
            hi = min(n - 1, s + 3)
            gain = np.where(lo <= hi, ps[hi + 1] - ps[np.minimum(lo, n)], 0.0)
            vals = dp[k - 1 : s] + gain
            bi = int(np.argmax(vals))
            new_dp[s] = float(vals[bi])
            parent[k, s] = k - 1 + bi
        dp = new_dp

    s = int(np.argmax(dp))
    res = [s]
    for k in range(3, 0, -1):
        s = int(parent[k, s])
        res.append(s)
    res.reverse()
    return np.array(res, dtype=np.int64)


class Selector:
    """Strong classical selector:
    - Exact DP for H using current mean angular gradient + temporal change
    - Greedy refresh-minimizing F with gap <= 7 enforcement
    """

    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions
        self.prev_mean = None
        self.prev_batches = []

    def sample(self, particles, entropy, current_lines, seed):
        mean_img = np.mean(particles, axis=0)
        self.prev_batches.append(np.asarray(current_lines, dtype=np.int64).copy())
        if len(self.prev_batches) > 2:
            self.prev_batches = self.prev_batches[-2:]

        d = np.empty_like(mean_img)
        d[:, 1:-1] = 0.5 * (mean_img[:, 2:] - mean_img[:, :-2])
        d[:, 0] = mean_img[:, 1] - mean_img[:, 0]
        d[:, -1] = mean_img[:, -1] - mean_img[:, -2]
        if self.prev_mean is None:
            dt = np.zeros_like(mean_img)
        else:
            dt = mean_img - self.prev_mean
        self.prev_mean = mean_img.copy()

        w_col = np.sum(d * d + 0.35 * dt * dt, axis=0)
        w_col = w_col + 1e-4 * np.sum(entropy, axis=0)
        h_lines = _optimal_4_lines(w_col)

        selected = list(h_lines.tolist())
        selected_set = set(selected)
        cols = np.arange(self.width, dtype=np.int64)
        hist_union = np.unique(np.concatenate(self.prev_batches)) if self.prev_batches else np.array([], dtype=np.int64)

        while len(selected) < self.n_actions:
            rem = self.n_actions - len(selected)
            sel_arr = np.array(selected, dtype=np.int64)
            dists_now = np.abs(cols[:, None] - sel_arr[None, :]).min(axis=1)
            max_d = int(dists_now.max())

            if max_d > 7 and rem <= 4:
                worst_j = int(np.argmax(dists_now))
                cand_lo = max(0, worst_j - 3)
                cand_hi = min(self.width - 1, worst_j + 3)
                candidates = [c for c in range(cand_lo, cand_hi + 1) if c not in selected_set]
                if not candidates:
                    candidates = [c for c in range(self.width) if c not in selected_set]
            else:
                candidates = [c for c in range(self.width) if c not in selected_set]

            base_union = np.unique(np.concatenate([hist_union, sel_arr])) if hist_union.size else sel_arr
            base_d = np.abs(cols[:, None] - base_union[None, :]).min(axis=1)

            best_c = candidates[0]
            best_score = np.inf
            for c in candidates:
                new_d = np.minimum(base_d, np.abs(cols - c))
                new_now = np.minimum(dists_now, np.abs(cols - c))
                gap_pen = float(np.sum(np.maximum(0, new_now - 7) ** 2)) * 20.0
                score = float(np.mean(new_d * new_d)) + gap_pen
                if score < best_score:
                    best_score = score
                    best_c = c

            selected.append(best_c)
            selected_set.add(best_c)

        sel_arr = np.array(selected, dtype=np.int64)
        for _ in range(16):
            dists_now = np.abs(cols[:, None] - sel_arr[None, :]).min(axis=1)
            if int(dists_now.max()) <= 7:
                break
            worst_j = int(np.argmax(dists_now))
            best_idx = 4
            best_val = np.inf
            for idx in range(4, self.n_actions):
                if worst_j in sel_arr:
                    break
                trial = sel_arr.copy()
                trial[idx] = worst_j
                td = int(np.abs(cols[:, None] - trial[None, :]).min(axis=1).max())
                if td < best_val:
                    best_val = td
                    best_idx = idx
            if worst_j not in sel_arr:
                sel_arr[best_idx] = worst_j

        return sel_arr.astype(np.int64)
