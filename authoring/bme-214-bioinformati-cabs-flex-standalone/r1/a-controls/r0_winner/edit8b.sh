python3 - <<'PY'
from pathlib import Path
path = Path('cluster.py')
prefix = path.read_bytes().split(b'    # EDIT BELOW\n', 1)[0] + b'    # EDIT BELOW\n'
path.write_bytes(prefix)
PY
cat >> cluster.py <<'PY'
    def reduce(self, k, base, bias):
        """Fit a common sparse population to the condition-specific profiles."""
        frames = self.trajectory.coordinates.reshape(len(base), -1, 3)
        return _PopulationFit(frames, self.selection, base, bias).reduce(k)


from scipy.linalg import eigh
from scipy.optimize import minimize


class _PopulationFit:
    # Scale by the pooled tolerances so the four discrepancies compete in
    # the same units. Each condition contributes equally.
    tolerances = np.array([0.0216, 0.0219, 0.0364, 0.0908])

    def __init__(self, frames, contacts, base, bias):
        self.frames = frames
        self.base = base
        self.bias = bias / bias.max(axis=1, keepdims=True)
        full = self.bias * base
        full /= full.sum(axis=1, keepdims=True)
        contact_gram = contacts @ contacts.T
        self.contact_kernel = []
        self.geometry = []
        kernels = []

        for weights, factors in zip(full, self.bias):
            mean = np.einsum('f,fij->ij', weights, frames)
            displacement = frames - mean
            flat = displacement.reshape(len(base), -1)
            variance = weights @ np.einsum('fi,fi->f', flat, flat)
            distances = np.linalg.norm(displacement, axis=2)
            excursion = weights @ distances
            direction = np.divide(
                displacement, distances[:, :, None],
                out=np.zeros_like(displacement), where=distances[:, :, None] > 0,
            )
            mean_direction = np.einsum('f,fij->ij', weights, direction)

            moments = displacement @ displacement.transpose(0, 2, 1)
            covariance = np.einsum('f,fij->ij', weights, moments)
            occupancies = weights @ contacts
            contact_variance = occupancies @ (1 - occupancies)
            scales = self.tolerances * np.array([
                np.sqrt(variance), np.sqrt(variance), variance,
                np.sqrt(contact_variance),
            ])

            # Linearize the recentering in the mean excursion. For covariance,
            # the correction from moving the center is quadratic in its shift.
            excursion_feature = (
                distances - excursion - np.einsum('fij,ij->fi', displacement, mean_direction)
            )
            features = np.concatenate([
                flat / scales[0], excursion_feature / scales[1],
                (moments - covariance).reshape(len(base), -1) / scales[2],
            ], axis=1)
            contact_mean = contact_gram @ weights
            contact_kernel = (
                contact_gram - contact_mean[:, None] - contact_mean[None, :]
                + weights @ contact_mean
            ) / scales[3] ** 2
            self.contact_kernel.append(contact_kernel)
            self.geometry.append((displacement, excursion, covariance, scales))
            kernels.append((features @ features.T + contact_kernel)
                           * factors[:, None] * factors[None, :])
        self.kernels = np.array(kernels)

    def _fit(self, ids, initial, exact=False):
        factors = self.bias[:, ids]
        if exact:
            kernels = [kernel[np.ix_(ids, ids)] for kernel in self.contact_kernel]
            geometry = [
                (displacement[ids], excursion, covariance, scales)
                for displacement, excursion, covariance, scales in self.geometry
            ]

            def objective(weights):
                mass = factors @ weights
                q = factors * (weights / mass[:, None])
                gradient = np.zeros_like(weights)
                value = 0.0
                for p, factor, total, kernel, data in zip(q, factors, mass, kernels, geometry):
                    displacement, excursion, covariance, scales = data
                    shift = np.einsum('f,fij->ij', p, displacement)
                    centered = displacement - shift
                    distance = np.linalg.norm(centered, axis=2)
                    excursion_error = (p @ distance - excursion) / scales[1] ** 2
                    cov_error = (
                        (centered * p[:, None, None]).transpose(1, 0, 2).reshape(len(shift), -1)
                        @ centered.transpose(1, 0, 2).reshape(len(shift), -1)
                        - covariance
                    ) / scales[2] ** 2
                    value += (
                        np.sum(shift ** 2) / scales[0] ** 2
                        + excursion_error @ (p @ distance - excursion)
                        + np.sum(cov_error * cov_error) * scales[2] ** 2
                        + p @ kernel @ p
                    )
                    direction = np.divide(
                        centered, distance[:, :, None], out=np.zeros_like(centered),
                        where=distance[:, :, None] > 0,
                    )
                    excursion_shift = np.einsum('f,fij,i->ij', p, direction, excursion_error)
                    derivative = (
                        np.einsum('fij,ij->f', centered, shift / scales[0] ** 2 - excursion_shift)
                        + distance @ excursion_error
                        + np.einsum('fij,fij->f', centered, cov_error @ centered)
                        + kernel @ p
                    )
                    gradient += (factor / total) * (derivative - p @ derivative)
                return value, 2 * gradient
        else:
            kernels = self.kernels[:, ids[:, None], ids]

            def objective(weights):
                mass = factors @ weights
                products = kernels @ weights
                squared = (products @ weights) / mass ** 2
                gradient = np.sum(
                    (products / mass[:, None] - squared[:, None] * factors)
                    / mass[:, None], axis=0,
                )
                return squared.sum(), 2 * gradient

        # The objective is invariant to scaling all populations. Optimize
        # positive masses in units of the average retained population.
        size = len(ids)

        def scaled_objective(masses):
            value, gradient = objective(masses / size)
            return value, gradient / size

        result = minimize(
            scaled_objective, initial * size, jac=True, method='L-BFGS-B',
            bounds=[(1e-9, None)] * size,
            options={'maxiter': 160 if exact else 90, 'ftol': 2e-11, 'gtol': 2e-7},
        )
        value, _ = scaled_objective(result.x)
        return value, result.x / result.x.sum()

    def _search(self, ids, weights, adding):
        """Rank insertions or exchanges using a local least-squares model."""
        factors = self.bias[:, ids]
        mass = factors @ weights
        products = self.kernels[:, :, ids] @ weights
        moments = np.einsum('si,i->s', products[:, ids], weights)
        scaled_bias = self.bias / mass[:, None]
        gradient = np.sum(
            (products - moments[:, None] * scaled_bias) / mass[:, None] ** 2, axis=0,
        )
        cross = np.sum(
            (self.kernels[:, :, ids]
             - products[:, :, None] * scaled_bias[:, None, ids]
             - scaled_bias[:, :, None] * products[:, None, ids]
             + moments[:, None, None] * scaled_bias[:, :, None] * scaled_bias[:, None, ids])
            / mass[:, None, None] ** 2, axis=0,
        )
        diagonal = np.sum(
            (np.diagonal(self.kernels, axis1=1, axis2=2)
             - 2 * products * scaled_bias + moments[:, None] * scaled_bias ** 2)
            / mass[:, None] ** 2, axis=0,
        )

        # Project away directions available by refitting the current
        # populations. The inverse acts only on zero-sum population changes.
        active = cross[ids]
        centered = active - active.mean(axis=0) - active.mean(axis=1)[:, None] + active.mean()
        eigenvalues, vectors = eigh(centered)
        keep = eigenvalues > max(eigenvalues[-1], 1) * 1e-9
        inverse = (vectors[:, keep] / eigenvalues[keep]) @ vectors[:, keep].T
        adjustment = (cross - cross.mean(axis=1, keepdims=True)) @ inverse
        curvature = np.maximum(diagonal - np.einsum('fi,fi->f', adjustment, cross),
                               1e-7 * np.maximum(diagonal, 1))
        if adding:
            step = np.clip(-gradient / curvature, 1e-5, 0.85)
            score = step * (2 * gradient + step * curvature)
            score[ids] = np.inf
            return score, step, adjustment

        # Penalize the refit needed to set the removed population to zero.
        proposed = adjustment.T + weights[:, None]
        penalty = 1 / np.maximum(inverse.diagonal(), 1e-14)
        slope = gradient - (penalty * weights)[:, None] * proposed
        quadratic = curvature + penalty[:, None] * proposed ** 2
        step = np.clip(-slope / quadratic, 1e-5, 0.95)
        score = step * (2 * slope + step * quadratic) + (penalty * weights ** 2)[:, None]
        score[:, ids] = np.inf
        return score, step, adjustment

    def _grow(self, ids, weights, k):
        while len(ids) < k:
            score, step, adjustment = self._search(ids, weights, adding=True)
            best = np.inf
            for frame in np.argsort(score)[:min(3, len(self.base) - len(ids))]:
                mass = step[frame]
                initial = np.r_[weights * (1 - mass) - adjustment[frame] * mass, mass]
                trial_ids = np.r_[ids, frame]
                initial = np.maximum(initial, 1e-6)
                value, fitted = self._fit(trial_ids, initial / initial.sum())
                if value < best:
                    best, next_ids, next_weights = value, trial_ids, fitted
            ids, weights = next_ids, next_weights
        return best, ids, weights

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
            if not improved:
                break
        return value, ids, weights

    def reduce(self, k):
        diagonal = np.diagonal(self.kernels, axis1=1, axis2=2)
        single = np.sum(diagonal / self.bias ** 2, axis=0)
        first = np.argsort(single)
        candidates = []
        for frame in first[:2]:
            value, ids, weights = self._grow(np.array([frame]), np.ones(1), k)
            candidates.append(self._exchange(value, ids, weights, min(2 * k, 44)))

        best = np.inf
        for _, ids, weights in candidates:
            value, fitted = self._fit(ids, weights, exact=True)
            if value < best:
                best, best_ids, best_weights = value, ids, fitted
        return best_ids, best_weights
PY
