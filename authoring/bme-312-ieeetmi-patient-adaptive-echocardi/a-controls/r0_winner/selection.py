import numpy as np
from scipy.ndimage import gaussian_filter1d


class Selector:
    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions
        self.age = np.zeros(width)

    def line_variance(self, particles):
        return np.var(particles, axis=0).sum(axis=0)

    def sample(self, particles, entropy, current_lines, seed):
        columns = np.arange(self.width)
        distance = np.abs(columns[:, None] - current_lines).min(axis=1)
        self.age += 1
        self.age[current_lines] = 0

        image = particles.mean(axis=0)
        guide = gaussian_filter1d(image, 0.68, axis=1, mode="nearest")
        derivative = np.gradient(guide, axis=1)
        detail = gaussian_filter1d(np.sum(derivative ** 2, axis=0), 0.95,
                                   mode="nearest")
        detail /= max(detail.mean(), 1e-12)

        uncertainty = gaussian_filter1d(np.maximum(entropy, 0).mean(axis=0),
                                        1.6, mode="nearest")
        uncertainty /= max(uncertainty.mean(), 1e-12)
        coverage = detail + 0.09 * uncertainty + 0.10
        reward = (0.52 * np.minimum(distance, 4) / 4
                  + 0.16 * np.minimum(self.age, 8) / 8
                  + 0.10 * uncertainty)

        # For two successive lines, only the columns between their radius-two
        # neighborhoods can contribute uncovered detail.
        prefix = np.r_[0.0, np.cumsum(coverage)]
        left, right = columns[:, None], columns[None, :]
        uncovered = np.maximum(
            0, prefix[np.maximum(right - 2, 0)] - prefix[np.minimum(left + 3, self.width)]
        )
        gap = right - left
        transitions = -uncovered - 0.059 * (gap - 8) ** 2
        transitions[(gap < 5) | (gap > 15)] = -np.inf

        score = reward - prefix[np.maximum(columns - 2, 0)]
        score[columns > 7] = -np.inf
        parents = np.empty((self.n_actions - 1, self.width), dtype=np.intp)
        for step in range(self.n_actions - 1):
            candidates = score[:, None] + transitions
            parents[step] = np.argmax(candidates, axis=0)
            score = reward + candidates[parents[step], columns]
        score -= prefix[-1] - prefix[np.minimum(columns + 3, self.width)]
        score[columns < self.width - 8] = -np.inf

        lines = np.empty(self.n_actions, dtype=np.intp)
        lines[-1] = np.argmax(score)
        for step in range(self.n_actions - 2, -1, -1):
            lines[step] = parents[step, lines[step + 1]]
        return lines
