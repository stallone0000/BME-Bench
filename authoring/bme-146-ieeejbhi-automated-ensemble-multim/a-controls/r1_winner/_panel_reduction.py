"""Capped, fully corrective support search for the five review channels."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class _Moments:
    def __init__(self, probability, attribution, mass):
        risk = probability[:, [1, 2, 4]].sum(axis=1)
        order = np.argsort(risk, kind="stable")
        cuts = risk[order[np.searchsorted(np.cumsum(mass[order]), np.arange(1, 6) / 6)]]
        risk_deviation = risk - mass @ risk
        risk_scale = np.sqrt(mass @ (risk_deviation ** 2))
        exceedance = expit((risk[:, None] - cuts) / max(0.0001, 0.08 * risk_scale))

        base = np.column_stack((probability, exceedance, attribution))
        centered = base - mass @ base
        standardized = centered / np.maximum(1e-5, np.sqrt(mass @ (centered ** 2)))
        self.means = np.column_stack((standardized, risk_deviation / max(1e-5, risk_scale)))
        spatial, chart, evidence = np.arange(11, 17), np.arange(17, 25), np.arange(11, 25)
        self.left = np.r_[np.arange(25), np.repeat(spatial, 8), np.full(14, 25)]
        self.right = np.r_[np.arange(25), np.tile(chart, 6), evidence]
        products = self.means[:, self.left] * self.means[:, self.right]
        self.products = products - mass @ products
        channel = np.repeat(np.arange(4), [6, 5, 6, 8])
        self.channels = np.r_[channel, channel, np.full(62, 4)]
        tolerances = np.array([0.0685, 0.0665, 0.0715, 0.0735, 0.0795])
        self.scale = 1 / (tolerances * np.sqrt(np.bincount(self.channels)))[self.channels]
        self.importance = np.array([1., 1., 1., 1., 3.6])
        self.linear = np.column_stack((self.means[:, :25], self.products)) * self.scale

    def residual(self, mass, means, linear):
        average = mass @ means
        residual = mass @ linear
        residual[25:] -= average[self.left] * average[self.right] * self.scale[25:]
        return average, residual

    def derivative(self, average, means, linear):
        derivative = linear.copy()
        derivative[:, 25:] -= self.scale[25:] * (
            means[:, self.left] * average[self.right]
            + means[:, self.right] * average[self.left]
        )
        return derivative

    def penalty(self, residual):
        channel_error = np.bincount(self.channels, weights=residual ** 2, minlength=5)
        loss = 0.25 * channel_error + channel_error ** 2
        return 0.5 * (self.importance @ loss), channel_error

    def metric(self, error):
        slope = 0.25 + 2 * error
        return (self.importance * slope)[self.channels]

    def fit(self, support, initial, cap):
        means, linear = self.means[support], self.linear[support]

        def objective(weights):
            average, residual = self.residual(weights, means, linear)
            value, error = self.penalty(residual)
            derivative = self.derivative(average, means, linear)
            return value, derivative @ (residual * self.metric(error))

        fit = minimize(
            objective, initial, jac=True, method="SLSQP",
            bounds=[(0, cap)] * len(support),
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                          "jac": lambda w: np.ones_like(w)}],
            options={"ftol": 2e-9, "maxiter": 65},
        )
        weights = np.clip(fit.x, 0, cap)
        # Correct the optimizer's floating-point equality residual within the box.
        difference = 1 - weights.sum()
        room = cap - weights if difference > 0 else weights
        if abs(difference) > room.max() and room.sum():
            weights += difference * room / room.sum()
            difference = 1 - weights.sum()
            room = cap - weights if difference > 0 else weights
        weights[np.argmax(room)] += difference
        value, _ = objective(weights)
        return value, weights

    def initial_support(self, count, rng, jitter):
        features = self.linear * np.sqrt(self.importance[self.channels])
        target = np.zeros(features.shape[1])
        indices = np.empty(count, dtype=np.int64)
        all_norms = np.einsum("ij,ij->i", features, features)
        available = np.ones(len(features), dtype=bool)
        for j in range(count):
            scores = all_norms + 2 * (features @ target)
            if jitter:
                scores += rng.uniform(0, jitter, len(features)) * np.median(all_norms)
            scores[~available] = np.inf
            best = np.argmin(scores)
            available[best] = False
            indices[j] = best
            target += features[best]
        return indices

    def rounded_support(self, mass, count, cap, rng, preserved):
        """Round the dense population while preserving leading moment directions."""
        features = self.linear * np.sqrt(self.importance[self.channels])
        basis, _, _ = np.linalg.svd(features, full_matrices=False)
        constraints = np.column_stack((np.ones(len(mass)), basis[:, :preserved]))
        weights = np.minimum(mass, cap)
        weights += (1 - weights.sum()) * (cap - weights) / (len(weights) * cap - weights.sum())
        active = np.flatnonzero((weights > 1e-12) & (weights < cap - 1e-12))
        residual = weights @ features
        width = constraints.shape[1] + 1
        while len(active) >= width:
            indices = rng.choice(active, size=width, replace=False)
            frame, _ = np.linalg.qr(constraints[indices], mode="complete")
            direction = frame[:, -1]
            current = weights[indices]
            up = np.divide(cap - current, direction, out=np.full(width, np.inf), where=direction > 0)
            down = np.divide(current, -direction, out=np.full(width, np.inf), where=direction < 0)
            forward = min(up.min(), down.min())
            up = np.divide(cap - current, -direction, out=np.full(width, np.inf), where=direction < 0)
            down = np.divide(current, direction, out=np.full(width, np.inf), where=direction > 0)
            backward = min(up.min(), down.min())
            change = direction @ features[indices]
            difference = 2 * (residual @ change) + (forward - backward) * (change @ change)
            step = forward if difference < 0 else -backward
            weights[indices] = np.clip(current + step * direction, 0, cap)
            residual += step * change
            active = active[(weights[active] > 1e-12) & (weights[active] < cap - 1e-12)]

        support = np.flatnonzero(weights > 1e-12)
        if len(support) >= count:
            return support[np.argsort(-weights[support], kind="stable")[:count]]
        preference = features @ residual
        preference[support] = np.inf
        return np.r_[support, np.argsort(preference, kind="stable")[:count - len(support)]]

    def exchanges(self, support, weights, cap):
        """Rank swaps by their locally reoptimized moment residual."""
        average, residual = self.residual(weights, self.means[support], self.linear[support])
        _, error = self.penalty(residual)
        metric = np.sqrt(self.metric(error))
        jacobian = self.derivative(average, self.means, self.linear) * metric
        residual = residual * metric
        product_scale = self.scale[25:] * metric[25:]
        scores = np.empty((len(support), len(jacobian)))
        candidates = np.empty((*scores.shape, len(support)))
        for i in range(len(support)):
            survivors = np.delete(np.arange(len(support)), i)
            mass = weights[survivors]
            anchor = mass / mass.sum() if mass.sum() else np.full(len(mass), 1 / len(mass))
            center = anchor @ jacobian[support[survivors]]
            tangent = jacobian[support[survivors]] - center
            target = residual + weights[i] * (center - jacobian[support[i]])
            new = jacobian - center

            gram = tangent @ tangent.T
            # Regularize proposals when the linearized fit has weak directions.
            gram.flat[::len(mass) + 1] += 0.02 * np.mean(np.diag(gram)) + 1e-8
            frame = np.linalg.solve(gram, tangent)
            correction = new @ frame.T
            intercept = frame @ target
            correction -= correction.sum(axis=1, keepdims=True) * anchor
            intercept -= intercept.sum() * anchor
            projected_new = new - correction @ tangent
            projected_target = target - intercept @ tangent
            new_weight = np.clip(
                -(projected_new @ projected_target)
                / np.maximum(1e-12, np.einsum("ij,ij->i", projected_new, projected_new)),
                0, cap,
            )
            proposed = np.empty((len(jacobian), len(support)))
            proposed[:, i] = new_weight
            proposed[:, survivors] = (
                mass - intercept + (weights[i] - new_weight[:, None]) * anchor
                - new_weight[:, None] * correction
            )
            # Restore the box and simplex before scoring the linearized swap.
            np.clip(proposed, 0, cap, out=proposed)
            delta = 1 - proposed.sum(axis=1, keepdims=True)
            room = np.where(delta > 0, cap - proposed, proposed)
            proposed += delta * room / np.maximum(1e-15, room.sum(axis=1, keepdims=True))
            change = proposed[:, survivors] - mass
            trial = target + change @ tangent + proposed[:, i, None] * new
            mean_change = (
                change @ self.means[support[survivors]]
                + proposed[:, i, None] * self.means - weights[i] * self.means[support[i]]
            )
            trial[:, 25:] -= product_scale * mean_change[:, self.left] * mean_change[:, self.right]
            approximate = np.einsum("ij,ij->i", trial, trial)
            direct = residual + weights[i] * (jacobian - jacobian[support[i]])
            mean_change = weights[i] * (self.means - self.means[support[i]])
            direct[:, 25:] -= product_scale * mean_change[:, self.left] * mean_change[:, self.right]
            direct_score = np.einsum("ij,ij->i", direct, direct)
            use_direct = direct_score < approximate
            proposed[use_direct] = weights
            scores[i] = np.minimum(approximate, direct_score)
            candidates[i] = proposed
        scores[:, support] = np.inf
        order = np.argsort(scores, axis=None, kind="stable")
        best_per_row = np.argmin(scores, axis=1) + np.arange(len(support)) * len(jacobian)
        best_per_row = best_per_row[np.argsort(scores.ravel()[best_per_row], kind="stable")]
        leading = order[:min(10, (len(jacobian) - len(support)) * len(support))]
        diverse = best_per_row[~np.isin(best_per_row, leading)]
        for index in np.r_[leading, diverse]:
            leaving, entering = np.unravel_index(index, scores.shape)
            yield leaving, entering, candidates[leaving, entering]

    def expand_and_prune(self, support, weights, cap, rng, breadth):
        """Recombine several captures before returning to the review size."""
        count = len(support)
        for _ in range(3):
            added = min(breadth, len(self.means) - len(support))
            if not added:
                break
            average, residual = self.residual(weights, self.means[support], self.linear[support])
            _, error = self.penalty(residual)
            derivative = self.derivative(average, self.means, self.linear)
            gradient = derivative @ (residual * self.metric(error))
            gradient += 0.25 * gradient.std() * rng.standard_normal(len(gradient))
            gradient[support] = np.inf
            additions = np.argsort(gradient, kind="stable")[:added]
            support = np.r_[support, additions]
            _, weights = self.fit(support, np.r_[weights, np.zeros(added)], cap)

        while len(support) > count:
            means, linear = self.means[support], self.linear[support]
            average, residual = self.residual(weights, means, linear)
            value, error = self.penalty(residual)
            tangent = self.derivative(average, means, linear) * np.sqrt(self.metric(error))
            tangent -= weights @ tangent
            gram = tangent @ tangent.T
            gram.flat[::len(support) + 1] += 0.01 * np.mean(np.diag(gram)) + 1e-8
            inverse = np.linalg.solve(gram, np.eye(len(support)))
            normal = inverse.sum(axis=0)
            inverse -= np.outer(normal, normal) / normal.sum()
            changes = -inverse * (weights / np.diag(inverse))
            trial = np.clip(weights + changes.T, 0, cap)
            np.fill_diagonal(trial, 0)
            delta = 1 - trial.sum(axis=1, keepdims=True)
            room = np.where(delta > 0, cap - trial, trial)
            np.fill_diagonal(room, 0)
            trial += delta * room / np.maximum(1e-15, room.sum(axis=1, keepdims=True))
            change = trial - weights
            remainder = residual * np.sqrt(self.metric(error)) + change @ tangent
            rank = np.argsort(np.einsum("ij,ij->i", remainder, remainder), kind="stable")
            score = np.inf
            for leaving in rank[:3]:
                subset = np.arange(len(support)) != leaving
                sub_support = support[subset]
                candidate, sub_weights = self.fit(sub_support, trial[leaving, subset], cap)
                if candidate < score:
                    score, reduced, fitted = candidate, sub_support, sub_weights
                if score <= value + 1e-8:
                    break
            support, weights = reduced, fitted
        return score, support, weights

    def improve(self, support, weights, value, cap):
        alternatives = []
        for leaving, entering, initial in self.exchanges(support, weights, cap):
            trial = support.copy()
            trial[leaving] = entering
            score, trial_weights = self.fit(trial, initial, cap)
            if score < value - 2e-7:
                return score, trial, trial_weights
            alternatives.append((score, leaving, entering))

        # Two exchanges can help when neither change improves the fit on its own.
        alternatives.sort()
        pairs = []
        for i, (first_score, first_out, first_in) in enumerate(alternatives[:10]):
            for second_score, second_out, second_in in alternatives[i + 1:10]:
                if first_out != second_out and first_in != second_in:
                    pairs.append((first_score + second_score, first_out, first_in,
                                  second_out, second_in))
        for _, first_out, first_in, second_out, second_in in sorted(pairs)[:10]:
            trial = support.copy()
            trial[[first_out, second_out]] = [first_in, second_in]
            score, trial_weights = self.fit(trial, weights, cap)
            if score < value - 2e-7:
                return score, trial, trial_weights
        return value, support, weights


def reduce(probability, attribution, mass, k, max_weight):
    count = min(k, len(mass))
    if count < 1 or count * max_weight < 1 - 1e-12:
        raise ValueError("review size and weight cap cannot hold unit mass")
    mass = np.asarray(mass, dtype=np.float64)
    total = mass.sum()
    if abs(total - 1) > 1e-12:
        mass = mass / total
    if np.count_nonzero(mass) <= count and mass.max() <= max_weight:
        return mass

    moments = _Moments(probability, attribution, mass)
    rng = np.random.default_rng(15)
    best_value = np.inf
    best = np.zeros(len(mass))
    for start in range(12):
        if start in (2, 5, 8, 11) and count >= 12 and len(mass) * max_weight > 1:
            support = moments.rounded_support(mass, count, max_weight, rng, preserved=9 + start // 3)
            value, weights = moments.fit(support, np.full(count, 1 / count), max_weight)
        elif start < 3 or start % 3 == 2 or count == len(mass):
            support = moments.initial_support(count, rng, jitter=0.6 * start)
            value, weights = moments.fit(support, np.full(count, 1 / count), max_weight)
        else:
            support = best_support.copy()
            value, support, weights = moments.expand_and_prune(
                support, best[support], max_weight, rng, breadth=3 + start % 2
            )
        for _ in range(55):
            if value < 0.75 or count == len(mass) or count == 1:
                break
            score, trial, trial_weights = moments.improve(support, weights, value, max_weight)
            if score >= value:
                break
            value, support, weights = score, trial, trial_weights
        if value < best_value:
            best_value = value
            best_support = support.copy()
            best.fill(0)
            best[support] = weights
        _, residual = moments.residual(weights, moments.means[support], moments.linear[support])
        if np.max(moments.penalty(residual)[1]) < 0.82:
            review = np.zeros(len(mass))
            review[support] = weights
            return review
        if count == len(mass):
            break
    return best
