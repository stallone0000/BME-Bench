"""Scanner-coordinate readout for successively observed proximity captures."""

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from models.sampling import NoiseModel
from models.self_attention import SelfAttention, embed_distances


class Capture:
    """Poisson likelihood for one symmetric query-to-query observation."""

    def __init__(self, assay):
        self.count = assay["count"].astype(np.float64)
        efficiency = assay["efficiency"]
        self.rate = float(assay["rate"]) * np.outer(efficiency, efficiency)
        self.ambient = float(assay["ambient"])
        self.inverse_radius_sq = 1 / float(assay["radius"]) ** 2
        self.upper = np.triu_indices(len(efficiency), k=1)

    def signal(self, positions):
        distance = cdist(positions, positions, "sqeuclidean")
        return self.rate * np.exp(-0.5 * self.inverse_radius_sq * distance)

    def likelihood(self, positions, curvature=False):
        signal = self.signal(positions)
        mean = self.ambient + signal
        loss = mean - self.count * np.log(mean)
        weight = self.inverse_radius_sq * signal * (self.count / mean - 1)
        np.fill_diagonal(weight, 0)
        gradient = weight.sum(axis=1)[:, None] * positions - weight @ positions
        value = loss[self.upper].sum()
        if not curvature:
            return value, gradient
        difference = positions[:, None] - positions
        information = (self.inverse_radius_sq * signal) ** 2 / mean
        if curvature == "full":
            dx, dy = difference.transpose(2, 0, 1)
            blocks = []
            for product in (dx * dx, dx * dy, dy * dy):
                block = -(information * product)
                np.fill_diagonal(block, -block.sum(axis=1))
                blocks.append(block)
            xx, xy, yy = blocks
            return value, gradient, np.block([[xx, xy], [xy, yy]])
        return value, gradient, np.einsum("ij,ijk,ijk->ik", information,
                                          difference, difference)

    def mismatch(self, positions):
        """Measure substantial count deviations for each query."""
        mean = self.ambient + self.signal(positions)
        excess = np.abs(self.count - mean) > 3.5 * np.sqrt(mean)
        np.fill_diagonal(excess, False)
        return np.sum(np.where(excess, self.count * np.log(
            np.maximum(self.count, 1) / mean) - self.count + mean, 0), axis=1)

    def layout(self):
        """Embed a capture's inferred distances, then fit its count likelihood."""
        signal = np.maximum(self.count - self.ambient + 0.35, 0.1)
        distance = np.sqrt(2 / self.inverse_radius_sq * np.maximum(
            np.log(self.rate / signal), 0.075))
        for minimum, deviations in ((4, 4), (2, 3)):
            threshold = max(minimum, self.ambient + deviations * np.sqrt(self.ambient))
            edges = np.where(self.count >= threshold, distance, np.inf)
            np.fill_diagonal(edges, 0)
            positions = embed_distances(edges)
            if positions is not None:
                break
        else:
            return None
        baseline = self.likelihood(positions)[0]

        def evaluate(flat):
            value, gradient = self.likelihood(flat.reshape(-1, 2))
            return value - baseline, gradient.ravel()

        fit = minimize(evaluate, positions.ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": 110, "ftol": 1e-9})
        return fit.x.reshape(-1, 2)

    def relocation_cost(self, positions, grid, candidates):
        """Capture scores with one moving query and fixed counterparts."""
        kernel = np.exp(-0.5 * self.inverse_radius_sq *
                        cdist(grid, positions, "sqeuclidean"))
        current_kernel = np.exp(-0.5 * self.inverse_radius_sq *
                                cdist(positions[candidates], positions, "sqeuclidean"))
        costs = np.empty((len(grid), len(candidates)))
        current = np.empty(len(candidates))
        for i, query in enumerate(candidates):
            mean = self.ambient + self.rate[query] * kernel
            difference = mean - self.count[query] * np.log(mean)
            difference[:, query] = 0
            costs[:, i] = difference.sum(axis=1)
            actual = self.ambient + self.rate[query] * current_kernel[i]
            loss = actual - self.count[query] * np.log(actual)
            loss[query] = 0
            current[i] = loss.sum()
        return costs, current


class Model(nn.Module):
    def __init__(self, section):
        super().__init__()
        self.self_attn = SelfAttention(section)
        self.origin = section["anchor"].mean(axis=0)
        self.positions = None
        self.captures = []
        schedule = NoiseModel(8)
        last = torch.tensor([[1]])
        zero = torch.tensor([[0]])
        self.state_weight = float(schedule.get_alpha_pos_ts(zero, last)
                                  * schedule.get_sigma_pos_sq_ratio(zero, last))
        self.clean_weight = float(schedule.get_positions_prefactor(zero, last))

    def objective(self, positions, curvature=False):
        result = self.self_attn.likelihood(positions, curvature)
        value, gradient = result[:2]
        if curvature:
            information = result[2]
        for capture in self.captures:
            result = capture.likelihood(positions, curvature)
            value += result[0] / self.self_attn.n_gene
            gradient += result[1] / self.self_attn.n_gene
            if curvature:
                information += result[2] / self.self_attn.n_gene
        if curvature:
            return value, gradient, information
        return value, gradient

    def fit(self, positions, iterations):
        baseline, _, information = self.objective(positions, curvature=True)
        typical = np.median(information)
        scale = 1 / np.sqrt(np.clip(information, typical / 30, typical * 30) + 1e-9)
        # Subtract the initial value to set a stopping tolerance independent
        # of capture count and of the constant terms in the likelihood.

        def evaluate(flat):
            xy = flat.reshape(positions.shape) * scale
            value, gradient = self.objective(xy)
            return value - baseline, (gradient * scale).ravel()

        bounds = np.column_stack((-1 / scale.ravel(), 1 / scale.ravel()))
        result = minimize(evaluate, (positions / scale).ravel(), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": iterations, "ftol": 2e-8,
                                   "gtol": 6e-5, "maxcor": 14})
        return np.clip(result.x.reshape(positions.shape) * scale, -1, 1)

    def refine(self, positions, iterations):
        """Use coupled Fisher information to refine collective displacements."""
        damping = 0.001
        for _ in range(iterations):
            value, gradient, information = self.objective(positions, curvature="full")
            active = (((positions <= -1) & (gradient > 0)) |
                      ((positions >= 1) & (gradient < 0)))
            free = np.flatnonzero(~active.T.ravel())
            if not len(free):
                break
            system = information[np.ix_(free, free)]
            diagonal = system.diagonal().copy()
            system.flat[::len(free) + 1] += damping * diagonal + 1e-8
            direction = np.zeros(positions.size)
            direction[free] = solve(system, -gradient.T.ravel()[free], assume_a="pos",
                                    check_finite=False)
            direction = direction.reshape(2, -1).T
            largest = np.max(np.abs(direction))
            if largest < 2e-5:
                break
            step = min(1., 0.13 / largest)
            while step >= 0.03125:
                candidate = np.clip(positions + step * direction, -1, 1)
                change = self.objective(candidate)[0] - value
                if change < 0:
                    positions = candidate
                    break
                step *= 0.5
            else:
                damping *= 8
                if damping > 0.1:
                    break
                continue
            if change > -1e-9:
                break
        return positions

    def fit_molecular(self, initial):
        positions = self.refine(self.fit(initial, 85), 25)
        score = self.objective(positions)[0]
        if np.mean(self.spread > 0.065) > 0.01:
            for neighbors, use_pairs in ((5, True), (9, False)):
                candidate = self.self_attn.molecular_layout(
                    positions, self.spread, neighbors, refine_pairs=use_pairs)
                if candidate is not None:
                    candidate = self.refine(self.fit(candidate, 85), 28)
                    value = self.objective(candidate)[0]
                    if value < score:
                        positions, score = candidate, value

        return self.relocate(positions, 3)

    def relocate(self, positions, rounds):
        for _ in range(rounds):
            candidates = np.arange(len(positions))
            if self.captures:
                mismatch = np.maximum.reduce(
                    [capture.mismatch(positions) for capture in self.captures])
                candidates = np.argsort(-mismatch, kind="stable")[:16]
                candidates = candidates[mismatch[candidates] > 55]
                if not len(candidates):
                    break

            costs, current = self.self_attn.relocation_grid(positions, candidates)
            n_gene = self.self_attn.n_gene
            costs *= n_gene
            current *= n_gene
            grid = self.self_attn.grid
            for capture in self.captures:
                extra, current_extra = capture.relocation_cost(positions, grid, candidates)
                costs += extra
                current += current_extra

            modes = grid[np.argmin(costs, axis=0)]
            gain = current - costs.min(axis=0)
            dist = np.linalg.norm(modes - positions[candidates], axis=1)
            proposals = np.flatnonzero((gain > 1.5) & (dist > 0.04))
            if not len(proposals):
                break
            order = proposals[np.argsort(-gain[proposals], kind="stable")]
            score = self.objective(positions)[0]
            # Evaluate simultaneous changes, then a smaller move if they conflict.
            for group in (order, order[:1]):
                candidate = positions.copy()
                candidate[candidates[group]] = modes[group]
                if self.objective(candidate)[0] < score:
                    positions = self.refine(self.fit(candidate, 65), 18)
                    break
            else:
                break
        return positions

    def align_capture(self, layout, target):
        """Put capture geometry in the scanner frame using molecular matches."""
        weights = 1 / (1 + (self.spread / 0.09) ** 2)
        for _ in range(7):
            origin = np.average(layout, axis=0, weights=weights)
            destination = np.average(target, axis=0, weights=weights)
            covariance = (layout - origin).T @ (weights[:, None] * (target - destination))
            left, _, right = np.linalg.svd(covariance)
            aligned = (layout - origin) @ (left @ right) + destination
            error = np.linalg.norm(aligned - target, axis=1)
            width = max(0.04, 1.5 * np.median(error))
            weights = 1 / ((1 + (self.spread / 0.09) ** 2) * (1 + (error / width) ** 2))
        return np.clip(aligned, -1, 1)

    def incorporate(self, is_broad):
        if is_broad:
            broad = self.captures[0]
            uncertain = np.mean(self.spread > 0.065) > 0.12
            if uncertain or np.max(broad.mismatch(self.positions)) > 65:
                layout = broad.layout()
                if layout is not None:
                    candidate = self.align_capture(layout, self.positions)
                    if self.objective(candidate)[0] < self.objective(self.positions)[0]:
                        self.positions = candidate
        self.positions = self.refine(self.fit(self.positions, 65), 15)
        self.positions = self.relocate(self.positions, 2)

    def forward(self, frame):
        new_captures = frame.captures[len(self.captures):]
        if self.positions is None or new_captures:
            with threadpool_limits(limits=1, user_api="blas"):
                if self.positions is None:
                    features = frame.node_features[0].detach().numpy()
                    initial, self.spread = self.self_attn.encode(features)
                    self.positions = self.fit_molecular(initial)
                if new_captures:
                    self.captures.extend(Capture(assay) for assay in new_captures)
                    self.incorporate(len(self.captures) == 1)

        if frame.t == 1:
            state = frame.positions[0, self.self_attn.n_anchor:].detach().numpy()
            # Leave room for rounding in the sampler's subtraction and addition.
            limit = 1 - 8 * np.finfo(np.float64).eps
            relative = np.clip(self.positions, -limit, limit) - self.origin
            clean = relative - self.state_weight * (state - self.origin)
            return np.clip(self.origin + clean / self.clean_weight, -1, 1)
        return self.positions.copy()
