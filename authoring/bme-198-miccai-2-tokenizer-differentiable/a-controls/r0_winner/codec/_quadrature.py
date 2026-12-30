"""Fit a multiscale quadrature to the dense CT read and its first derivatives."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _posterior(logits, values):
    evidence = logsumexp(logits, axis=1)
    weights = np.exp(logits - evidence[:, None])
    mean = weights @ values
    centered = values[None] - mean[:, None]
    covariance = (centered * weights[..., None]).transpose(0, 2, 1) @ centered[..., :4]
    return evidence, weights, mean, centered, covariance


def _observables(evidence, mean, covariance):
    return np.column_stack((evidence, mean, covariance.reshape(len(mean), 32)))


def _distances(points, centers):
    return (
        np.sum(points**2, axis=1)[:, None]
        + np.sum(centers**2, axis=1)
        - 2 * points @ centers.T
    )


def _partition(points, importance, count, rng):
    """Weighted k-means on a subset of the scan, with dispersed seeds."""
    centers = [points[rng.choice(len(points), p=importance / importance.sum())]]
    nearest = _distances(points, np.array(centers))[:, 0].clip(0)
    for _ in range(1, count):
        probability = importance * nearest
        if probability.sum() <= 1e-15:
            centers.append(centers[-1])
        else:
            centers.append(points[rng.choice(len(points), p=probability / probability.sum())])
        nearest = np.minimum(nearest, _distances(points, np.array(centers[-1:]))[:, 0].clip(0))
    centers = np.array(centers)
    for _ in range(16):
        labels = _distances(points, centers).argmin(axis=1)
        assigned = np.eye(count)[labels] * importance[:, None]
        mass = assigned.sum(axis=0)
        updated = (assigned.T @ points) / np.maximum(mass[:, None], 1e-20)
        updated[mass == 0] = centers[mass == 0]
        if np.max(np.abs(updated - centers)) < 1e-7:
            break
        centers = updated
    return labels


def _initialize(points, importance, slots, rng):
    """Place consecutive slots in nearby branches of the same partition."""
    partitions = [np.arange(len(points))]
    block_masses = []
    for count in (slots // 4, 2, 2):
        branches = []
        for indices in partitions:
            labels = _partition(points[indices], importance[indices], count, rng)
            for label in range(count):
                subset = indices[labels == label]
                branches.append(subset if len(subset) else indices)
        partitions = branches
        block_masses.append(np.array([len(indices) for indices in partitions]))
    centers = np.array([points[indices].mean(axis=0) for indices in partitions])
    return centers, block_masses[::-1]


class _Fit:
    def __init__(self, values, questions, gates, slots):
        self.values = values
        self.questions = questions
        self.questions_padded = np.pad(questions, ((0, 0), (0, 4)))
        self.slots = slots
        self.widths = (slots, slots // 2, slots // 4)
        self.blocks = np.split(np.arange(sum(self.widths)), np.cumsum(self.widths)[:-1])
        evidence, weights, mean, _, covariance = _posterior(
            questions @ values[:, :4].T - np.log(len(values)), values
        )
        self.target = _observables(evidence, mean, covariance)
        self.importance = .4 / len(values) + .6 * weights.mean(axis=0)

        # Standardize the feasible directions, retaining exact window relations.
        _, singular, directions = np.linalg.svd(values - values.mean(axis=0), full_matrices=False)
        scales = singular / np.sqrt(len(values))
        active = scales > 1e-10
        self.standardized = ((values - values.mean(axis=0)) @ directions[active].T
                             / scales[active].clip(.002))
        self.rank = self.standardized.shape[1]
        self.mean_limits = np.array([.00585, .00730, .00494, .00645])
        self.worst_budgets = (np.array([.00685, .00803, .00580, .00728]) / self.mean_limits)**2

        # Normalize each error group by its RMS budget.
        widths = np.array([1, 3, 5, 32])
        self.group_starts = np.array([0, 1, 4, 9])
        self.group_ids = np.repeat(np.arange(4), widths)
        self.scale = 1 / np.repeat(self.mean_limits * np.sqrt(widths * len(questions)), widths)
        self.gate_columns = np.log(gates)[:, np.repeat(np.arange(3), self.widths)]

    def initial(self, rng, bandwidth, tissue_weight, panel_weight):
        metric = np.array([1, 1, 1, 1.8, .35, .45, .25, .55])
        metric[3:] *= tissue_weight
        points = self.values * metric
        if panel_weight:
            # Give the partition extra resolution along heavily queried directions.
            panel_covariance = self.questions.T @ self.questions / len(self.questions)
            eig, axes = np.linalg.eigh(panel_covariance)
            stretch = np.sqrt(1 + panel_weight * eig / max(eig[-1], 1.))
            points[:, :4] = ((points[:, :4] @ axes) * stretch) @ axes.T
        centers, masses = _initialize(points, self.importance, self.slots, rng)
        base = -_distances(points, centers).T / bandwidth
        # A branch with just one patch can seed identical sibling slots.
        # Give those siblings distinct initial tilts so they can later split.
        _, inverse, counts = np.unique(centers, axis=0, return_inverse=True, return_counts=True)
        duplicates = counts[inverse] > 1
        if duplicates.any():
            jitter = rng.normal(0., .035, size=(duplicates.sum(), self.rank))
            base[duplicates] += jitter @ self.standardized.T
        mass_logits = np.concatenate([np.log(mass / mass.max()) for mass in masses])
        return base, mass_logits

    @staticmethod
    def selections(field):
        weights = np.exp((field - field.max(axis=1, keepdims=True)).clip(-115))
        return weights / weights.sum(axis=1, keepdims=True)

    def residual(self, fine, masses):
        packed = np.concatenate(
            [fine.reshape(width, -1, 8).mean(axis=1) for width in self.widths]
        )
        log_mass = np.concatenate([masses[b] - logsumexp(masses[b]) for b in self.blocks])
        log_prior = self.gate_columns + log_mass
        evidence, weights, mean, centered, covariance = _posterior(
            self.questions @ packed[:, :4].T + log_prior, packed
        )
        residual = (_observables(evidence, mean, covariance) - self.target) * self.scale
        return residual, weights, centered, covariance, np.exp(log_mass)

    def budgets(self, residual):
        return np.add.reduceat(np.square(residual).sum(axis=0), self.group_starts)

    def quality(self, budgets):
        excess = max(0., np.sqrt(np.max(budgets / self.worst_budgets)) - 1)
        return np.sqrt(budgets.max()) + 2 * excess

    def objective(self, fine, masses, power):
        residual, weights, centered, covariance, mass = self.residual(fine, masses)
        budgets = self.budgets(residual)
        regularized = budgets + .01
        loss = np.sum(regularized**power)
        group_factor = power * regularized**(power - 1)
        if power > 1:
            penalty = 20. if power >= 2 else 2.
            excess = (budgets / self.worst_budgets - .95).clip(0)
            loss += penalty * (excess @ excess)
            group_factor += 2 * penalty * excess / self.worst_budgets
        grad = residual * (2 * self.scale * group_factor[self.group_ids])

        # Differentiate the likelihood and posterior covariance, then sum
        # contributions from the two parents of each slot.
        grad_mean = grad[:, 1:9]
        grad_cov = grad[:, 9:].reshape(-1, 8, 4)
        from_values = centered @ grad_cov
        grad_logit = weights * (
            grad[:, :1]
            + (centered @ grad_mean[..., None])[..., 0]
            + (from_values * centered[..., :4]).sum(axis=2)
            - (grad_cov * covariance).sum(axis=(1, 2))[:, None]
        )
        desc = grad_mean[:, None] + centered[..., :4] @ grad_cov.transpose(0, 2, 1)
        desc[..., :4] += from_values
        packed_grad = (
            desc * weights[..., None] + grad_logit[..., None] * self.questions_padded[:, None]
        ).sum(axis=0)
        node_grad = sum(
            np.repeat(packed_grad[b], stride, axis=0) / stride
            for stride, b in zip((1, 2, 4), self.blocks)
        )
        mass_grad = grad_logit.sum(axis=0)
        for block in self.blocks:
            mass_grad[block] -= mass_grad[block].sum() * mass[block]
        return loss, self.quality(budgets), node_grad, mass_grad

    def fit_tilts(self, base, initial_mass, steps, power=1.):
        """Move the slot means by changing finite patch selection logits."""
        best = (np.inf, base, initial_mass)
        mass_count = len(initial_mass)

        def objective(parameters):
            nonlocal best
            masses = parameters[-mass_count:]
            tilt = parameters[:-mass_count].reshape(self.slots, self.rank)
            field = base + tilt @ self.standardized.T
            selection = self.selections(field)
            fine = selection @ self.values
            loss, score, node_grad, mass_grad = self.objective(fine, masses, power)
            if score < best[0]:
                best = (score, field, masses.copy())
            patch_grad = node_grad @ self.values.T - (node_grad * fine).sum(axis=1, keepdims=True)
            tilt_grad = (selection * patch_grad) @ self.standardized
            return loss, np.r_[tilt_grad.ravel(), mass_grad]

        def stop_when_accurate(_):
            if best[0] < .67:
                raise StopIteration

        start = np.r_[np.zeros(self.slots * self.rank), initial_mass]
        bounds = [(None, None)] * (self.slots * self.rank) + [(-19.9, 19.9)] * mass_count
        minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                 callback=stop_when_accurate,
                 options={"maxiter": steps, "maxfun": steps * 3 // 2 + 100,
                          "ftol": 1e-12, "maxcor": 24})
        return best

    def reassign(self, field, masses):
        """Try a different pooling neighborhood while preserving the fine read."""
        fine = self.selections(field) @ self.values
        best = (np.inf, None)
        for first in range(self.slots):
            for second in range(first + 1, self.slots):
                if first // 2 == second // 2:
                    continue
                order = np.arange(self.slots)
                order[[first, second]] = order[[second, first]]
                swapped_mass = masses.copy()
                swapped_mass[:self.slots] = masses[order]
                residual = self.residual(fine[order], swapped_mass)[0]
                score = np.linalg.norm(residual)
                if score < best[0]:
                    best = (score, order)
        order = best[1]
        swapped_mass = masses.copy()
        swapped_mass[:self.slots] = masses[order]
        return field[order], swapped_mass

    def sparse_refine(self, field, masses, rng, rounds):
        """Improve the slot mixtures by adding exposed patches to their support."""
        anchor = self.selections(field)

        # Seed a shared dictionary using directions from both physical and
        # window space. Each slot also retains its own initial mixture.
        directions = np.column_stack(
            (np.eye(self.rank), -np.eye(self.rank), rng.standard_normal((self.rank, 56)))
        )
        extreme = np.unique((self.standardized @ directions).argmax(axis=0))
        indices = np.broadcast_to(extreme, (self.slots, len(extreme))).copy()
        coeff = np.zeros((self.slots, len(extreme) + 1))
        coeff[:, 0] = 1
        anchor_node = anchor @ self.values
        best_score = self.quality(self.budgets(self.residual(anchor_node, masses)[0]))
        best_field, best_masses = field, masses
        mass_coeff = np.concatenate([np.exp(masses[b] - logsumexp(masses[b])) for b in self.blocks])
        mass_count = len(masses)
        penalty = 5.

        for _ in range(rounds):
            support = np.concatenate((anchor_node[:, None], self.values[indices]), axis=1)

            def objective(parameters, record=True):
                nonlocal best_score, best_field, best_masses
                coeff = parameters[:-mass_count].reshape(self.slots, -1).copy()
                coeff[:, 0] += 1e-12
                row_sum = coeff.sum(axis=1, keepdims=True)
                fractions = coeff / row_sum
                nodes = (fractions[:, None] @ support)[:, 0]
                raw_mass = parameters[-mass_count:] + 1e-15
                mass = np.log(raw_mass)
                loss, score, node_grad, mass_grad = self.objective(nodes, mass, 1.65)
                if not record:
                    return node_grad
                if score < best_score:
                    best_score = score
                    selection = anchor * fractions[:, :1]
                    np.add.at(selection, (np.arange(self.slots)[:, None], indices), fractions[:, 1:])
                    best_field = np.log(selection.clip(1e-51))
                    best_masses = mass
                    for block in self.blocks:
                        best_masses[block] -= (mass[block].min() + mass[block].max()) / 2
                grad_coeff = ((support @ node_grad[..., None])[..., 0]
                              - (nodes * node_grad).sum(axis=1, keepdims=True)) / row_sum
                grad_coeff += 2 * penalty * (row_sum - 1)
                loss += penalty * np.sum((row_sum - 1)**2)
                mass_grad /= raw_mass
                for block in self.blocks:
                    mass_error = raw_mass[block].sum() - 1
                    loss += penalty * mass_error**2
                    mass_grad[block] += 2 * penalty * mass_error
                return loss, np.r_[grad_coeff.ravel(), mass_grad]

            params = np.r_[coeff.ravel(), mass_coeff]
            bounds = [(0., 1.)] * params.size
            result = minimize(objective, params, jac=True, bounds=bounds, method="L-BFGS-B",
                              options={"maxiter": 220, "maxfun": 400,
                                       "ftol": 2e-10, "maxcor": 20})
            if best_score <= .65:
                break
            next_direction = objective(result.x, record=False)
            future = next_direction @ self.values.T
            future[np.arange(self.slots)[:, None], indices] = np.inf
            add = np.argpartition(future, 2, axis=1)[:, :2]
            indices = np.concatenate((indices, add), axis=1)
            coeff = result.x[:-mass_count].reshape(self.slots, -1)
            coeff = np.pad(coeff, ((0, 0), (0, 2)))
            mass_coeff = result.x[-mass_count:]
        return best_score, best_field, best_masses


def fit(values, questions, gates, slots):
    problem = _Fit(values, questions, gates, slots)
    rng = np.random.default_rng(809)
    candidates = []
    # Broader starts can make it easier to move a slot to a distant patch.
    # Narrower starts retain contrast around small structures.
    recipes = ((.19, 1., 0.), (.32, .8, .7), (.13, 1.35, .4), (.43, 1., 0.),
               (.54, 1.55, .8), (.25, .62, 1.15))
    for bandwidth, tissue, panel in recipes:
        start = problem.initial(rng, bandwidth, tissue, panel)
        candidate = problem.fit_tilts(*start, 1100)
        candidates.append(candidate)
        if candidate[0] <= .80:
            break

    candidates.sort(key=lambda candidate: candidate[0])
    best = candidates[0]
    if best[0] > .67:
        candidate = problem.fit_tilts(best[1], best[2], 3000, power=1.45)
        if candidate[0] < best[0]:
            best = candidate

    if best[0] > .95 and len(candidates) > 1:
        _, field, masses = candidates[1]
        candidate = problem.fit_tilts(field, masses, 2200, power=1.45)
        if candidate[0] < best[0]:
            best = candidate

    if best[0] > .88:
        reassigned = problem.reassign(best[1], best[2])
        candidate = problem.fit_tilts(*reassigned, 1000, power=1.65)
        if candidate[0] < best[0]:
            best = candidate

    if best[0] > .85:
        candidate = problem.sparse_refine(best[1], best[2], rng, rounds=8)
        if candidate[0] < best[0]:
            best = candidate

    if 1.04 < best[0] < 1.75:
        candidate = problem.fit_tilts(best[1], best[2], 1300, power=2.)
        if candidate[0] < best[0]:
            best = candidate

    _, field, masses = best
    return (field - field.max(axis=1, keepdims=True)).clip(-119.9) + 59.95, masses
