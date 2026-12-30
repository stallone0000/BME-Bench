from pathlib import Path
path = Path('cluster.py')
source = path.read_text()
start = source.index('    def _exchange(')
end = source.index('    def reduce(self, k):', start)
source = source[:start] + '''    def _transfer_scores(self, ids, weights):
        """Score exchanges that transfer the removed mass to the new frame."""
        products = self.kernels[:, :, ids] @ weights
        moments = products[:, ids] @ weights
        diagonal = np.diagonal(self.kernels, axis1=1, axis2=2)
        mass = self.bias[:, ids] @ weights
        transfer = weights[None, :, None]
        new_mass = mass[:, None, None] + transfer * (
            self.bias[:, None, :] - self.bias[:, ids, None]
        )
        cross = self.kernels[:, ids]
        distance = diagonal[:, ids, None] + diagonal[:, None, :] - 2 * cross
        new_moments = (
            moments[:, None, None]
            + 2 * transfer * (products[:, None, :] - products[:, ids, None])
            + transfer ** 2 * distance
        )
        scores = np.full_like(new_moments, np.inf)
        np.divide(new_moments, new_mass ** 2, out=scores,
                  where=new_mass > mass[:, None, None] * 1e-12)
        scores = scores.sum(axis=0)
        scores[:, ids] = np.inf
        return scores

    def _exchange(self, value, ids, weights, iterations):
        for _ in range(iterations):
            score, step, adjustment = self._search(ids, weights, adding=False)
            order = np.argsort(score, axis=None)
            improved = False
            for rank, index in enumerate(order[:10]):
                if rank >= 3 and score.flat[index] > -1e-7:
                    break
                remove, frame = np.unravel_index(index, score.shape)
                mass = step[remove, frame]
                initial = weights * (1 - mass) - adjustment[frame] * mass
                initial[remove] = mass
                initial = np.maximum(initial, 1e-6)
                trial = ids.copy()
                trial[remove] = frame
                trial_value, fitted = self._fit(trial, initial / initial.sum())
                if trial_value < value - 1e-7:
                    value, ids, weights = trial_value, trial, fitted
                    improved = True
                    break
            if improved:
                continue

            # The projected refit can suggest negative masses. Check the
            # best feasible transfers before declaring a local optimum.
            scores = self._transfer_scores(ids, weights)
            for index in np.argsort(scores, axis=None)[:3]:
                remove, frame = np.unravel_index(index, scores.shape)
                trial = ids.copy()
                trial[remove] = frame
                trial_value, fitted = self._fit(trial, weights)
                if trial_value < value - 1e-7:
                    value, ids, weights = trial_value, trial, fitted
                    improved = True
                    break
            if not improved:
                break
        return value, ids, weights

''' + source[end:]
path.write_text(source)
