import numpy as np
from trajectory import Trajectory

class Clustering:
    def __init__(self, trajectory, selection):
        """Cluster an aligned trajectory with a frame-by-contact selection matrix."""
        super().__init__()
        self.trajectory = trajectory
        self.selection = selection
        self.distance_matrix = None

    def representatives(self, k, base, bias):
        medoid_ndx, weights = self.reduce(k, base, bias)
        medoid_ndx = np.asarray(medoid_ndx)
        weights = np.asarray(weights, dtype=float)
        if medoid_ndx.shape != (k,) or medoid_ndx.dtype.kind not in 'iu':
            raise ValueError("expected k integer indices")
        if weights.shape != (k,):
            raise ValueError("expected k populations")
        model_length = len(self.trajectory.template)
        models = self.trajectory.coordinates.reshape(-1, model_length, 3)
        medoids = Trajectory(
            self.trajectory.template,
            np.array([models[medoid_ndx, :, :]]),
            [self.trajectory.headers[i] for i in medoid_ndx],
        )
        return medoids, weights

    # EDIT BELOW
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
        self.bias = bias / bias.max(axis=1, keepdims=True)
        full = self.bias * base
        full /= full.sum(axis=1, keepdims=True)
        self.contact_kernel = []
        self.geometry = []

        variable = np.any(contacts != contacts[0], axis=0)
        contacts = contacts[:, variable]
        noncontacts = 1 - contacts
        for weights in full:
            mean = np.einsum('f,fij->ij', weights, frames)
            displacement = frames - mean
            variance = weights @ np.einsum('fij,fij->f', displacement, displacement)
            excursion = weights @ np.linalg.norm(displacement, axis=2)
            moments = displacement @ displacement.transpose(0, 2, 1)
            covariance = np.einsum('f,fij->ij', weights, moments)
            occupancies = weights @ contacts
            contact_variance = occupancies @ (weights @ noncontacts)
            scales = self.tolerances * np.array([
                np.sqrt(variance), np.sqrt(variance), variance,
                np.sqrt(contact_variance),
            ])
            contact_features = (contacts - occupancies) / scales[3]
            self.contact_kernel.append(contact_features @ contact_features.T)
            self.geometry.append((displacement, excursion, covariance, scales))
        self.kernels = self._linearize(full)

    def _linearize(self, probabilities, ids=None):
        """Build the residual Gram matrices around the current state centers."""
        kernels = []
        for weights, factors, contacts, data in zip(
            probabilities, self.bias, self.contact_kernel, self.geometry
        ):
            displacement, excursion, covariance, scales = data
            if ids is None:
                centered = displacement
                retained = centered
            else:
                shift = np.einsum('f,fij->ij', weights, displacement[ids])
                centered = displacement - shift
                retained = centered[ids]
            distances = np.linalg.norm(centered, axis=2)
            retained_distances = distances if ids is None else distances[ids]
            direction = np.divide(
                retained, retained_distances[:, :, None],
                out=np.zeros_like(retained), where=retained_distances[:, :, None] > 0,
            )
            mean_direction = np.einsum('f,fij->ij', weights, direction)

            excursion_feature = (
                distances - excursion - np.einsum('fij,ij->fi', centered, mean_direction)
            )
            moments = centered @ centered.transpose(0, 2, 1) - covariance
            features = np.concatenate([
                displacement.reshape(len(displacement), -1) / scales[0],
                excursion_feature / scales[1],
                moments.reshape(len(displacement), -1) / scales[2],
            ], axis=1)
            kernels.append((features @ features.T + contacts)
                           * factors[:, None] * factors[None, :])
        return np.array(kernels)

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
                    scaled = centered * np.sqrt(p)[:, None, None]
                    by_residue = scaled.transpose(1, 0, 2).reshape(len(shift), -1)
                    cov_error = (by_residue @ by_residue.T - covariance) / scales[2] ** 2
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
            for frame in np.argsort(score)[:min(3, self.bias.shape[1] - len(ids))]:
                mass = step[frame]
                initial = np.r_[weights * (1 - mass) - adjustment[frame] * mass, mass]
                trial_ids = np.r_[ids, frame]
                initial = np.maximum(initial, 1e-6)
                value, fitted = self._fit(trial_ids, initial / initial.sum())
                if value < best:
                    best, next_ids, next_weights = value, trial_ids, fitted
            ids, weights = next_ids, next_weights
        return best, ids, weights

    def _transfer_scores(self, ids, weights):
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

    def reduce(self, k):
        diagonal = np.diagonal(self.kernels, axis1=1, axis2=2)
        single = np.sum(diagonal / self.bias ** 2, axis=0)
        first = np.argsort(single)
        # Use a different starting frame if several nearly minimize the
        # single-frame error.
        anchor = first[0]
        alternatives = first[1:8]
        norms = diagonal / self.bias ** 2
        cross = self.kernels[:, alternatives, anchor] / (
            self.bias[:, alternatives] * self.bias[:, anchor, None]
        )
        separation = np.sum(norms[:, alternatives] + norms[:, anchor, None] - 2 * cross, axis=0)
        second = alternatives[np.argmax(separation / np.maximum(single[alternatives], 1e-12))]
        candidates = []
        for frame in (anchor, second):
            value, ids, weights = self._grow(np.array([frame]), np.ones(1), k)
            candidates.append(self._exchange(value, ids, weights, min(2 * k, 44)))

        best = np.inf
        for _, ids, weights in candidates:
            value, fitted = self._fit(ids, weights, exact=True)
            if value < best:
                best, best_ids, best_weights = value, ids, fitted
        factors = self.bias[:, best_ids]
        mass = factors @ best_weights
        products = self.kernels[:, best_ids[:, None], best_ids] @ best_weights
        estimated = np.sum((products @ best_weights) / mass ** 2)
        if abs(estimated - best) > 0.005 * max(1, best):
            probabilities = factors * best_weights / mass[:, None]
            self.kernels = self._linearize(probabilities, best_ids)
            _, ids, weights = self._exchange(best, best_ids, best_weights, min(k, 18))
            value, fitted = self._fit(ids, weights, exact=True)
            if value < best:
                best_ids, best_weights = ids, fitted
        return best_ids, best_weights
