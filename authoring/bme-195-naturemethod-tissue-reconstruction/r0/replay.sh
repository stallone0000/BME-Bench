set -eu
mkdir models
cat > models/self_attention.py <<'PY'
"""Section-specific Gaussian spatial encoder."""

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.spatial.distance import cdist
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, section):
        super().__init__()
        self.anchor = section["anchor"]
        self.warp = section["warp"]
        self.amplitude = np.square(section["amp"])
        self.decay = 0.5 / np.square(section["scales"])
        self.noise = np.square(section["noise"])
        kind = section["kind"]
        lane = section["lane"]
        self.offset = (self.amplitude[2] * (kind[:, None] == kind)
                       + self.amplitude[3] * (lane[:, None] == lane))
        self.variance = self.amplitude.sum() + self.noise
        self.n_anchor = len(self.anchor)
        self.query = np.arange(self.n_anchor, len(kind))
        axis = np.linspace(-1, 1, 69)
        self.grid = np.column_stack([axis.repeat(len(axis)), np.tile(axis, len(axis))])
        self.warped_grid = self.grid @ self.warp

    def kernel(self, distance):
        return (self.amplitude[0] * np.exp(-self.decay[0] * distance)
                + self.amplitude[1] * np.exp(-self.decay[1] * distance))

    def conditional_grid(self, reference, positions, target, extra_noise=None):
        """Negative log predictive density per gene at each grid location."""
        warped = positions @ self.warp
        covariance = self.kernel(cdist(warped, warped, "sqeuclidean"))
        covariance += self.offset[np.ix_(reference, reference)]
        covariance.flat[::len(reference) + 1] += self.noise[reference]
        if extra_noise is not None:
            covariance.flat[::len(reference) + 1] += extra_noise
        factor = cholesky(covariance, lower=True, check_finite=False)

        spatial = self.kernel(cdist(self.warped_grid, warped, "sqeuclidean"))
        offsets = self.offset[np.ix_(reference, target)]
        spatial = solve_triangular(factor, spatial.T, lower=True, check_finite=False).T
        offsets = solve_triangular(factor, offsets, lower=True, check_finite=False).T
        white = solve_triangular(factor, self.features[reference],
                                 lower=True, check_finite=False)
        mean = spatial @ white
        residual = self.features[target] - offsets @ white
        error = (np.einsum("ij,ij->i", mean, mean)[:, None]
                 + np.einsum("ij,ij->i", residual, residual)
                 - 2 * (mean @ residual.T))
        variance = (self.variance[target]
                    - np.einsum("ij,ij->i", spatial, spatial)[:, None]
                    - np.einsum("ij,ij->i", offsets, offsets)
                    - 2 * (spatial @ offsets.T))
        np.maximum(variance, self.noise[target], out=variance)
        return 0.5 * (np.log(variance) + error / (self.n_gene * variance))

    def grid_modes(self, costs):
        """Locate modes and estimate their concentration on the scanner grid."""
        mode = self.grid[np.argmin(costs, axis=0)]
        weights = np.exp((costs.min(axis=0) - costs) * (self.n_gene / 1.5))
        weights /= weights.sum(axis=0)
        distance = cdist(self.grid, mode, "sqeuclidean")
        spread = np.sqrt(np.einsum("ij,ij->j", distance, weights))
        return mode, spread

    def encode(self, features):
        self.features = np.ascontiguousarray(features, dtype=np.float64)
        self.n_gene = self.features.shape[1]
        anchors = np.arange(self.n_anchor)
        self.anchor_cost = self.conditional_grid(anchors, self.anchor, self.query)
        positions, spread = self.grid_modes(self.anchor_cost)

        # Confident query matches extend the reach of the landmark predictor.
        # They are only references for initialization and are movable in the fit.
        for _ in range(3):
            trusted = np.flatnonzero(spread < 0.065)
            uncertain = np.flatnonzero(spread >= 0.065)
            if not len(uncertain) or len(trusted) < 4:
                break
            if len(trusted) > 96:
                trusted = trusted[np.argsort(spread[trusted], kind="stable")[:96]]
            reference = np.r_[anchors, self.query[trusted]]
            locations = np.vstack((self.anchor, positions[trusted]))
            # Allow a grid match to carry location uncertainty into its prediction.
            gradient_variance = 2 * (self.amplitude[:2] @ self.decay)
            uncertainty = gradient_variance * (
                0.013 ** 2 + np.minimum(spread[trusted], 0.045) ** 2 / 2)
            costs = self.conditional_grid(
                reference, locations, self.query[uncertain],
                np.r_[np.zeros(self.n_anchor), uncertainty])
            candidates, width = self.grid_modes(costs)
            better = width < spread[uncertain]
            positions[uncertain[better]] = candidates[better]
            spread[uncertain[better]] = width[better]
            if not np.any(width[better] < 0.065):
                break
        return positions, spread

    def likelihood(self, query_positions, curvature=False):
        """Full Gaussian likelihood and query-coordinate derivatives per gene."""
        positions = np.vstack((self.anchor, query_positions)) @ self.warp
        distance = cdist(positions, positions, "sqeuclidean")
        smooth = self.amplitude[0] * np.exp(-self.decay[0] * distance)
        detail = self.amplitude[1] * np.exp(-self.decay[1] * distance)
        covariance = smooth + detail + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
        factor = cholesky(covariance, lower=True, check_finite=False)
        alpha = cho_solve((factor, True), self.features, check_finite=False)
        value = (np.log(factor.diagonal()).sum()
                 + 0.5 * np.einsum("ij,ij->", self.features, alpha) / self.n_gene)

        inverse, _ = dpotri(factor, lower=True)
        inverse = np.tril(inverse) + np.tril(inverse, -1).T
        sensitivity = inverse[self.n_anchor:] - (
            alpha[self.n_anchor:] @ alpha.T) / self.n_gene
        slope = (-2 * self.decay[0]) * smooth[self.n_anchor:]
        slope -= (2 * self.decay[1]) * detail[self.n_anchor:]
        weights = sensitivity * slope
        gradient = (weights.sum(axis=1)[:, None] * positions[self.n_anchor:]
                    - weights @ positions) @ self.warp.T
        if not curvature:
            return value, gradient

        # The diagonal Fisher information provides a scale for each coordinate.
        delta = (positions[self.n_anchor:, None] - positions) @ self.warp.T
        diagonal = np.diag(inverse)[self.n_anchor:]
        information = np.empty_like(query_positions)
        for axis in range(2):
            derivative = slope * delta[:, :, axis]
            information[:, axis] = (
                diagonal * np.einsum("ij,ij->i", derivative @ inverse, derivative)
                + np.einsum("ij,ij->i", derivative, inverse[self.n_anchor:]) ** 2)
        return value, gradient, information
PY
cat > models/model.py <<'PY'
"""Scanner-coordinate readout for successively observed proximity captures."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from models.sampling import NoiseModel
from models.self_attention import SelfAttention


class Capture:
    """Poisson likelihood for one symmetric query-to-query observation."""

    def __init__(self, assay):
        self.count = assay["count"].astype(np.float64)
        efficiency = assay["efficiency"]
        self.rate = float(assay["rate"]) * np.outer(efficiency, efficiency)
        self.ambient = float(assay["ambient"])
        self.inverse_radius_sq = 1 / float(assay["radius"]) ** 2
        self.upper = np.triu_indices(len(efficiency), k=1)

    def likelihood(self, positions, curvature=False):
        distance = cdist(positions, positions, "sqeuclidean")
        signal = self.rate * np.exp(-0.5 * self.inverse_radius_sq * distance)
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
        return value, gradient, np.einsum("ij,ijk,ijk->ik", information,
                                          difference, difference)

    def grid_cost(self, grid, positions, query, reliability):
        """Conditional capture cost for relocating one query across the grid."""
        distance = cdist(grid, positions, "sqeuclidean")
        mean = (self.ambient + self.rate[query] *
                np.exp(-0.5 * self.inverse_radius_sq * distance))
        weight = reliability.copy()
        weight[query] = 0
        return mean @ weight - np.log(mean) @ (self.count[query] * weight)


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
        _, _, information = self.objective(positions, curvature=True)
        typical = np.median(information)
        scale = 1 / np.sqrt(np.clip(information, typical / 30, typical * 30) + 1e-9)
        # Subtract the initial value to set a stopping tolerance independent
        # of capture count and of the constant terms in the likelihood.
        baseline = self.objective(positions)[0]

        def evaluate(flat):
            xy = flat.reshape(positions.shape) * scale
            value, gradient = self.objective(xy)
            return value - baseline, (gradient * scale).ravel()

        bounds = np.column_stack((-1 / scale.ravel(), 1 / scale.ravel()))
        result = minimize(evaluate, (positions / scale).ravel(), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": iterations, "ftol": 2e-10,
                                   "gtol": 2e-5, "maxcor": 14})
        return np.clip(result.x.reshape(positions.shape) * scale, -1, 1)

    def forward(self, frame):
        with threadpool_limits(limits=2, user_api="blas"):
            if self.positions is None:
                features = frame.node_features[0].detach().numpy()
                initial, self.spread = self.self_attn.encode(features)
                self.positions = self.fit(initial, 95)
            if len(frame.captures) > len(self.captures):
                self.captures.extend(Capture(assay)
                                     for assay in frame.captures[len(self.captures):])
                self.positions = self.fit(self.positions, 110)

        if frame.t == 1:
            state = frame.positions[0, self.self_attn.n_anchor:].detach().numpy()
            relative = self.positions - self.origin
            clean = (relative - self.state_weight * (state - self.origin))
            return np.clip(self.origin + clean / self.clean_weight, -1, 1)
        return self.positions.copy()
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/model.py')
s=p.read_text().replace('from scipy.optimize import minimize','from scipy.linalg import eigh\nfrom scipy.optimize import minimize\nfrom scipy.sparse.csgraph import shortest_path')
i=s.index('    def grid_cost(')
j=s.index('\n\nclass Model',i)
s=s[:i]+'''    def mismatch(self, positions):
        """Measure excess positive count deviations for each query."""
        distance = cdist(positions, positions, "sqeuclidean")
        mean = self.ambient + self.rate * np.exp(
            -0.5 * self.inverse_radius_sq * distance)
        excess = self.count > mean + 3.5 * np.sqrt(mean)
        return np.sum(np.where(excess, self.count * np.log(
            np.maximum(self.count, 1) / mean) - self.count + mean, 0), axis=1)

    def layout(self):
        """Embed a capture's inferred distances, then fit its count likelihood."""
        signal = np.maximum(self.count - self.ambient + 0.35, 0.1)
        distance = np.sqrt(2 / self.inverse_radius_sq * np.maximum(
            np.log(self.rate / signal), 0.075))
        threshold = max(4.0, self.ambient + 4 * np.sqrt(self.ambient))
        edges = np.where(self.count >= threshold, distance, np.inf)
        np.fill_diagonal(edges, 0)
        paths = shortest_path(edges, directed=False)
        if not np.all(np.isfinite(paths)):
            return None

        squared = np.square(paths)
        center = squared.mean(axis=1)
        gram = -0.5 * (squared - center[:, None] - center + center.mean())
        values, vectors = eigh(gram, subset_by_index=[len(gram) - 2, len(gram) - 1],
                               check_finite=False)
        positions = vectors * np.sqrt(np.maximum(values, 0))
        baseline = self.likelihood(positions)[0]

        def evaluate(flat):
            value, gradient = self.likelihood(flat.reshape(-1, 2))
            return value - baseline, gradient.ravel()

        fit = minimize(evaluate, positions.ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": 110, "ftol": 1e-9})
        return fit.x.reshape(-1, 2)
'''+s[j:]
s=s.replace('_, _, information = self.objective(positions, curvature=True)','baseline, _, information = self.objective(positions, curvature=True)').replace('        baseline = self.objective(positions)[0]\n','').replace('"ftol": 2e-10','"ftol": 2e-8').replace('"gtol": 2e-5','"gtol": 6e-5')
i=s.index('    def forward(self, frame):')
s=s[:i]+'''    def align_capture(self, layout, target):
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
            if np.max(broad.mismatch(self.positions)) > 65:
                layout = broad.layout()
                if layout is not None:
                    candidate = self.align_capture(layout, self.positions)
                    if self.objective(candidate)[0] < self.objective(self.positions)[0]:
                        self.positions = candidate
        self.positions = self.fit(self.positions, 85 if is_broad else 75)

'''+s[i:]
s=s.replace('limits=2','limits=1').replace('self.fit(initial, 95)','self.fit(initial, 75)').replace('self.positions = self.fit(self.positions, 110)','self.incorporate(len(self.captures) == 1)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/self_attention.py')
s=p.read_text().replace('from scipy.linalg import cholesky, cho_solve, solve_triangular','from scipy.linalg import cholesky, cho_solve, eigh, solve_triangular').replace('from scipy.spatial.distance import cdist','from scipy.sparse.csgraph import shortest_path\nfrom scipy.spatial.distance import cdist')
i=s.index('    def likelihood(')
s=s[:i]+'''    def molecular_layout(self, query_positions, spread, neighbors):
        """Estimate a layout from short molecular distances throughout the section."""
        positions = np.vstack((self.anchor, query_positions))
        warped = positions @ self.warp
        covariance = self.kernel(cdist(warped, warped, "sqeuclidean")) + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
        factor = cholesky(covariance, lower=True, check_finite=False)
        alpha = cho_solve((factor, True), self.features, check_finite=False)
        residual = self.features - self.offset @ alpha

        # Invert the spatial semivariogram after accounting for residual noise.
        variance = 0.5 * (cdist(residual, residual, "sqeuclidean") / self.n_gene
                          - self.noise - self.noise[:, None])
        radii = np.linspace(0, 4 / np.sqrt(self.decay.min()), 1025)
        variogram = self.amplitude[:2].sum() - self.kernel(radii ** 2)
        distances = np.interp(variance, variogram, radii)
        np.maximum(distances, 0.012, out=distances)
        # Trust the nearest connections, using the union of both directions.
        np.fill_diagonal(variance, np.inf)
        threshold = np.partition(variance, neighbors - 1, axis=1)[:, neighbors - 1]
        edges = (variance <= threshold[:, None]) | (variance <= threshold)
        np.fill_diagonal(distances, 0)
        paths = shortest_path(np.where(edges, distances, np.inf), directed=False)
        if not np.all(np.isfinite(paths)):
            return None
        squared = paths ** 2
        center = squared.mean(axis=0)
        gram = -0.5 * (squared - center[:, None] - center + center.mean())
        values, vectors = eigh(gram, subset_by_index=[len(gram) - 2, len(gram) - 1],
                               check_finite=False)
        layout = vectors * np.sqrt(np.maximum(values, 0))

        # The graph's distances are approximate, so calibrate the embedding
        # to the mapped nuclei and use confident matches as weak references.
        weights = np.r_[np.ones(self.n_anchor),
                        0.25 / (1 + (spread / 0.045) ** 4)]
        source = np.average(layout, axis=0, weights=weights)
        destination = np.average(warped, axis=0, weights=weights)
        centered = layout - source
        normal = centered.T @ (weights[:, None] * centered)
        cross = centered.T @ (weights[:, None] * (warped - destination))
        affine = np.linalg.solve(normal, cross)
        left, singular, right = np.linalg.svd(affine)
        affine = (left * np.clip(singular, 0.65, 1.65)) @ right
        projected = centered[self.n_anchor:] @ affine + destination
        return np.clip(np.linalg.solve(self.warp.T, projected.T).T, -1, 1)

    def relocation_grid(self, query_positions):
        """Compare a query's full conditional likelihood across the scanner."""
        positions = np.vstack((self.anchor, query_positions))
        warped = positions @ self.warp
        covariance = self.kernel(cdist(warped, warped, "sqeuclidean")) + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
        factor = cholesky(covariance, lower=True, check_finite=False)
        alpha = cho_solve((factor, True), self.features, check_finite=False)

        spatial = self.kernel(cdist(self.warped_grid, warped, "sqeuclidean"))
        offsets = self.offset[:, self.query]
        white_spatial = solve_triangular(factor, spatial.T, lower=True, check_finite=False).T
        white_offsets = solve_triangular(factor, offsets, lower=True, check_finite=False).T
        inverse, _ = dpotri(factor, lower=True)
        inverse = np.tril(inverse) + np.tril(inverse, -1).T
        precision = inverse.diagonal()[self.query]
        leverage = (spatial @ inverse[:, self.query]
                    + np.einsum("ij,ij->j", offsets, inverse[:, self.query]))
        leverage /= precision

        mean = spatial @ alpha
        residual = self.features[self.query] - offsets.T @ alpha
        adjustment = alpha[self.query]
        norm = np.einsum("ij,ij->i", adjustment, adjustment)
        error = (np.einsum("ij,ij->i", mean, mean)[:, None]
                 + np.einsum("ij,ij->i", residual, residual) - 2 * (mean @ residual.T)
                 + 2 * leverage * (np.einsum("ij,ij->i", residual, adjustment)
                                   - mean @ adjustment.T) + leverage ** 2 * norm)
        variance = (self.variance[self.query]
                    - np.einsum("ij,ij->i", white_spatial, white_spatial)[:, None]
                    - np.einsum("ij,ij->i", white_offsets, white_offsets)
                    - 2 * (white_spatial @ white_offsets.T) + leverage ** 2 * precision)
        np.maximum(variance, self.noise[self.query], out=variance)
        current = 0.5 * (-np.log(precision) + norm / (self.n_gene * precision))
        return 0.5 * (np.log(variance) + error / (self.n_gene * variance)), current

'''+s[i:]
p.write_text(s)
p=Path('models/model.py')
s=p.read_text()
i=s.index('    def align_capture(')
s=s[:i]+'''    def fit_molecular(self, initial):
        positions = self.fit(initial, 120)
        score = self.objective(positions)[0]
        if np.mean(self.spread > 0.065) > 0.01:
            for neighbors in (8, 14):
                candidate = self.self_attn.molecular_layout(positions, self.spread, neighbors)
                if candidate is not None:
                    candidate = self.fit(candidate, 140)
                    value = self.objective(candidate)[0]
                    if value < score:
                        positions, score = candidate, value

        for _ in range(3):
            costs, current = self.self_attn.relocation_grid(positions)
            modes = self.self_attn.grid[np.argmin(costs, axis=0)]
            gain = (current - costs.min(axis=0)) * self.self_attn.n_gene
            dist = np.linalg.norm(modes - positions, axis=1)
            proposals = np.flatnonzero((gain > 1.5) & (dist > 0.04))
            if not len(proposals):
                break
            order = proposals[np.argsort(-gain[proposals], kind="stable")]
            # Evaluate simultaneous changes, then a smaller move if they conflict.
            for group in (order, order[:1]):
                candidate = positions.copy()
                candidate[group] = modes[group]
                if self.objective(candidate)[0] < score:
                    positions = self.fit(candidate, 105)
                    score = self.objective(positions)[0]
                    break
            else:
                break
        return positions

'''+s[i:]
s=s.replace('self.positions = self.fit(initial, 75)','self.positions = self.fit_molecular(initial)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/self_attention.py')
s=p.read_text()
i=s.index('        diagonal = np.diag(inverse)')
s=s[:i]+'''        derivative = slope[:, :, None] * delta
        projected_x = derivative[:, :, 0] @ inverse
        projected_y = derivative[:, :, 1] @ inverse
        if curvature == "full":
            query_inverse = inverse[self.n_anchor:, self.n_anchor:]
            query_x = projected_x[:, self.n_anchor:]
            query_y = projected_y[:, self.n_anchor:]
            xx = query_inverse * (projected_x @ derivative[:, :, 0].T) + query_x * query_x.T
            yy = query_inverse * (projected_y @ derivative[:, :, 1].T) + query_y * query_y.T
            xy = query_inverse * (projected_x @ derivative[:, :, 1].T) + query_x * query_y.T
            return value, gradient, np.block([[xx, xy], [xy.T, yy]])

        diagonal = np.diag(inverse)[self.n_anchor:]
        information = np.empty_like(query_positions)
        for axis, projected in enumerate((projected_x, projected_y)):
            component = derivative[:, :, axis]
            information[:, axis] = (
                diagonal * np.einsum("ij,ij->i", projected, component)
                + np.einsum("ij,ij->i", component, inverse[self.n_anchor:]) ** 2)
        return value, gradient, information
'''
p.write_text(s)
p=Path('models/model.py')
s=p.read_text().replace('from scipy.linalg import eigh','from scipy.linalg import eigh, solve')
s=s.replace('        return value, gradient, np.einsum("ij,ijk,ijk->ik", information,','''        if curvature == "full":
            dx, dy = difference.transpose(2, 0, 1)
            blocks = []
            for product in (dx * dx, dx * dy, dy * dy):
                block = -(information * product)
                np.fill_diagonal(block, -block.sum(axis=1))
                blocks.append(block)
            xx, xy, yy = blocks
            return value, gradient, np.block([[xx, xy], [xy, yy]])
        return value, gradient, np.einsum("ij,ijk,ijk->ik", information,''')
i=s.index('    def fit_molecular(')
s=s[:i]+'''    def refine(self, positions, iterations):
        """Use coupled Fisher information to refine collective displacements."""
        damping = 0.001
        for _ in range(iterations):
            value, gradient, information = self.objective(positions, curvature="full")
            active = (((positions <= -1) & (gradient > 0)) |
                      ((positions >= 1) & (gradient < 0)))
            free = np.flatnonzero(~active.T.ravel())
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

'''+s[i:]
s=s.replace('positions = self.fit(initial, 120)','positions = self.refine(self.fit(initial, 85), 25)')
s=s.replace('candidate = self.fit(candidate, 140)','candidate = self.refine(self.fit(candidate, 85), 28)')
s=s.replace('positions = self.fit(candidate, 105)','positions = self.refine(self.fit(candidate, 65), 24)')
s=s.replace('self.positions = self.fit(self.positions, 85 if is_broad else 75)','self.positions = self.refine(self.fit(self.positions, 65), 15)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/self_attention.py')
s=p.read_text().replace('from scipy.linalg.lapack import dpotri','from scipy.linalg.lapack import dpotri\nfrom scipy.optimize import minimize')
s=s.replace('    def molecular_layout(self, query_positions, spread, neighbors):','    def molecular_layout(self, query_positions, spread, neighbors, refine_pairs=False):')
s=s.replace('''        variance = 0.5 * (cdist(residual, residual, "sqeuclidean") / self.n_gene
                          - self.noise - self.noise[:, None])''','''        squared_difference = cdist(residual, residual, "sqeuclidean") / self.n_gene
        if refine_pairs:
            # Add back the conditional variance of the estimated label effects.
            white = solve_triangular(factor, self.offset, lower=True, check_finite=False)
            uncertainty = self.offset - white.T @ white
            diagonal = uncertainty.diagonal()
            squared_difference += diagonal[:, None] + diagonal - 2 * uncertainty
        noise = self.noise[:, None] + self.noise
        variance = 0.5 * (squared_difference - noise)''')
s=s.replace('''        projected = centered[self.n_anchor:] @ affine + destination
        return np.clip(np.linalg.solve(self.warp.T, projected.T).T, -1, 1)

    def relocation_grid''','''        projected = centered[self.n_anchor:] @ affine + destination
        initial = np.clip(np.linalg.solve(self.warp.T, projected.T).T, -1, 1)
        if refine_pairs:
            return self.fit_pair_distances(initial, squared_difference, noise)
        return initial

    def fit_pair_distances(self, initial, squared_difference, noise):
        """Refine approximate molecular distances before using the full covariance."""
        n = len(self.features)
        pairs = np.triu_indices(n, k=1)

        def evaluate(flat):
            query = flat.reshape(-1, 2)
            positions = np.vstack((self.anchor, query)) @ self.warp
            distance = cdist(positions, positions, "sqeuclidean")
            smooth = self.amplitude[0] * np.exp(-self.decay[0] * distance)
            detail = self.amplitude[1] * np.exp(-self.decay[1] * distance)
            variance = noise + 2 * (self.amplitude[:2].sum() - smooth - detail)
            ratio = squared_difference / variance
            value = 0.5 * (np.log(variance[pairs]) + ratio[pairs]).sum()
            weight = (2 * (1 - ratio) / variance
                      * (self.decay[0] * smooth + self.decay[1] * detail))
            weight = weight[self.n_anchor:]
            gradient = (weight.sum(axis=1)[:, None] * positions[self.n_anchor:]
                        - weight @ positions) @ self.warp.T
            return value, gradient.ravel()

        fitted = minimize(evaluate, initial.ravel(), jac=True, method="L-BFGS-B",
                          bounds=[(-1, 1)] * initial.size,
                          options={"maxiter": 95, "ftol": 1e-9})
        return fitted.x.reshape(-1, 2)

    def relocation_grid''')
p.write_text(s)
p=Path('models/model.py')
s=p.read_text().replace('for neighbors in (8, 14):\n                candidate = self.self_attn.molecular_layout(positions, self.spread, neighbors)','for neighbors, use_pairs in ((8, True), (14, False)):\n                candidate = self.self_attn.molecular_layout(\n                    positions, self.spread, neighbors, refine_pairs=use_pairs)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/self_attention.py')
s=p.read_text()
i=s.index('\n\nclass SelfAttention')
s=s[:i]+'''

def embed_distances(edges):
    """Classical scaling of shortest-path distances in a connected graph."""
    paths = shortest_path(edges, directed=False)
    if not np.all(np.isfinite(paths)):
        return None
    squared = np.square(paths)
    center = squared.mean(axis=0)
    gram = -0.5 * (squared - center[:, None] - center + center.mean())
    n = len(gram)
    values, vectors = eigh(gram, subset_by_index=[n - 2, n - 1], check_finite=False)
    return vectors * np.sqrt(np.maximum(values, 0))


def precision_matrix(factor):
    inverse, _ = dpotri(factor, lower=True)
    return np.tril(inverse) + np.tril(inverse, -1).T
'''+s[i:]
a=s.index('        paths = shortest_path(',s.index('    def molecular_layout'))
b=s.index('        # The graph', a)
s=s[:a]+'''        layout = embed_distances(np.where(edges, distances, np.inf))
        if layout is None:
            return None

'''+s[b:]
s=s.replace('np.linalg.solve(normal, cross)','np.linalg.lstsq(normal, cross, rcond=None)[0]')
s=s.replace('        inverse, _ = dpotri(factor, lower=True)\n        inverse = np.tril(inverse) + np.tril(inverse, -1).T','        inverse = precision_matrix(factor)')
s=s.replace('self.anchor_cost = self.conditional_grid(anchors, self.anchor, self.query)\n        positions, spread = self.grid_modes(self.anchor_cost)','costs = self.conditional_grid(anchors, self.anchor, self.query)\n        positions, spread = self.grid_modes(costs)')
# Keep the number of matrix products proportional to the number of suspect queries.
s=s.replace('def relocation_grid(self, query_positions):','def relocation_grid(self, query_positions, candidates=None):')
a=s.index('        positions = ',s.index('    def relocation_grid'))
b=s.index('    def likelihood',a)
part=s[a:b]
part='        target = self.query if candidates is None else self.query[candidates]\n'+part.replace('self.query','target')
part=part.replace('        leverage /= precision','''        # Removing one row from the conditioning set is a rank-one correction.
        # This evaluates all proposed locations without refactorizing per row.
        leverage /= precision''')
s=s[:a]+part+s[b:]
p.write_text(s)
p=Path('models/model.py')
s=p.read_text().replace('from scipy.linalg import eigh, solve','from scipy.linalg import solve').replace('from scipy.sparse.csgraph import shortest_path\n','').replace('from models.self_attention import SelfAttention','from models.self_attention import SelfAttention, embed_distances')
s=s.replace('excess = self.count > mean + 3.5 * np.sqrt(mean)','excess = np.abs(self.count - mean) > 3.5 * np.sqrt(mean)').replace('"""Measure excess positive count deviations for each query."""','"""Measure substantial count deviations for each query."""')
a=s.index('        threshold = max(4.0')
b=s.index('        baseline = ', a)
s=s[:a]+'''        for minimum, deviations in ((4, 4), (2, 3)):
            threshold = max(minimum, self.ambient + deviations * np.sqrt(self.ambient))
            edges = np.where(self.count >= threshold, distance, np.inf)
            np.fill_diagonal(edges, 0)
            positions = embed_distances(edges)
            if positions is not None:
                break
        else:
            return None
'''+s[b:]
i=s.index('\n\nclass Model')
s=s[:i]+'''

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
'''+s[i:]
s=s.replace('''        for _ in range(3):
            costs, current = self.self_attn.relocation_grid(positions)
            modes = self.self_attn.grid[np.argmin(costs, axis=0)]
            gain = (current - costs.min(axis=0)) * self.self_attn.n_gene
            dist = np.linalg.norm(modes - positions, axis=1)
            proposals = np.flatnonzero((gain > 1.5) & (dist > 0.04))
            if not len(proposals):
                break
            order = proposals[np.argsort(-gain[proposals], kind="stable")]
            # Evaluate simultaneous changes, then a smaller move if they conflict.
            for group in (order, order[:1]):
                candidate = positions.copy()
                candidate[group] = modes[group]
                if self.objective(candidate)[0] < score:
                    positions = self.refine(self.fit(candidate, 65), 24)
                    score = self.objective(positions)[0]
                    break
            else:
                break
        return positions
''','''        return self.relocate(positions, 3)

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
''')
s=s.replace('self.positions = self.refine(self.fit(self.positions, 65), 15)','''self.positions = self.refine(self.fit(self.positions, 65), 15)
        self.positions = self.relocate(self.positions, 2)''')
s=s.replace('''            relative = self.positions - self.origin
            clean = (relative - self.state_weight * (state - self.origin))''','''            # Leave room for rounding in the sampler's subtraction and addition.
            limit = 1 - 8 * np.finfo(np.float64).eps
            relative = np.clip(self.positions, -limit, limit) - self.origin
            clean = relative - self.state_weight * (state - self.origin)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/self_attention.py')
s=p.read_text().replace('def likelihood(self, query_positions, curvature=False):','def likelihood(self, query_positions, curvature=False, detail_fraction=1.):')
s=s.replace('        covariance = smooth + detail + self.offset\n        covariance.flat[::len(positions) + 1] += self.noise','''        diagonal_noise = self.noise
        if detail_fraction < 1:
            short = smooth if self.decay[0] > self.decay[1] else detail
            diagonal_noise = self.noise + (1 - detail_fraction) * short[0, 0]
            short *= detail_fraction
        covariance = smooth + detail + self.offset
        covariance.flat[::len(positions) + 1] += diagonal_noise''')
p.write_text(s)
p=Path('models/model.py')
s=p.read_text().replace('def fit(self, positions, iterations):\n        baseline, _, information = self.objective(positions, curvature=True)','''def fit(self, positions, iterations, detail_fraction=1.):
        def objective(xy, curvature=False):
            if detail_fraction == 1:
                return self.objective(xy, curvature)
            return self.self_attn.likelihood(xy, curvature, detail_fraction)

        baseline, _, information = objective(positions, curvature=True)''')
s=s.replace('            value, gradient = self.objective(xy)\n            return value - baseline, (gradient * scale).ravel()','            value, gradient = objective(xy)\n            return value - baseline, (gradient * scale).ravel()')
s=s.replace('for neighbors, use_pairs in ((8, True), (14, False)):', 'for neighbors, use_pairs in ((8, True), (14, False)):')
s=s.replace('''                if candidate is not None:
                    candidate = self.refine(self.fit(candidate, 85), 28)''','''                if candidate is not None:
                    if not use_pairs:
                        candidate = self.fit(candidate, 70, detail_fraction=0.28)
                    candidate = self.refine(self.fit(candidate, 85), 28)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/model.py')
s=p.read_text()
s=s.replace('''    def likelihood(self, positions, curvature=False):
        distance = cdist(positions, positions, "sqeuclidean")
        signal = self.rate * np.exp(-0.5 * self.inverse_radius_sq * distance)
''','''    def signal(self, positions):
        distance = cdist(positions, positions, "sqeuclidean")
        return self.rate * np.exp(-0.5 * self.inverse_radius_sq * distance)

    def likelihood(self, positions, curvature=False):
        signal = self.signal(positions)
''')
s=s.replace('''        distance = cdist(positions, positions, "sqeuclidean")
        mean = self.ambient + self.rate * np.exp(
            -0.5 * self.inverse_radius_sq * distance)
        excess = np.abs(self.count - mean) > 3.5 * np.sqrt(mean)
''','''        mean = self.ambient + self.signal(positions)
        excess = np.abs(self.count - mean) > 3.5 * np.sqrt(mean)
        np.fill_diagonal(excess, False)
''')
s=s.replace('\n\n\n    def relocation_cost','\n\n    def relocation_cost')
s=s.replace('''            free = np.flatnonzero(~active.T.ravel())
            system''','''            free = np.flatnonzero(~active.T.ravel())
            if not len(free):
                break
            system''')
s=s.replace('''    def forward(self, frame):
        with threadpool_limits(limits=1, user_api="blas"):
            if self.positions is None:
                features = frame.node_features[0].detach().numpy()
                initial, self.spread = self.self_attn.encode(features)
                self.positions = self.fit_molecular(initial)
            if len(frame.captures) > len(self.captures):
                self.captures.extend(Capture(assay)
                                     for assay in frame.captures[len(self.captures):])
                self.incorporate(len(self.captures) == 1)

''','''    def forward(self, frame):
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

''')
p.write_text(s)
PY
find . -maxdepth 3 -type f | sort
wc -l models/self_attention.py models/model.py
python3 - <<'PY'
from pathlib import Path
p = Path('models/self_attention.py')
s = p.read_text().replace('def likelihood(self, query_positions, curvature=False, detail_fraction=1.):','def likelihood(self, query_positions, curvature=False):')
a=s.index('        diagonal_noise = self.noise')
b=s.index('        factor = cholesky',a)
s=s[:a]+'''        covariance = smooth + detail + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
'''+s[b:]
p.write_text(s)
p = Path('models/model.py')
s = p.read_text()
a=s.index('    def fit(self,')
b=s.index('        typical =',a)
s=s[:a]+'''    def fit(self, positions, iterations):
        baseline, _, information = self.objective(positions, curvature=True)
'''+s[b:]
s=s.replace('            value, gradient = objective(xy)','            value, gradient = self.objective(xy)')
s=s.replace('for neighbors, use_pairs in ((8, True), (14, False)):','for neighbors, use_pairs in ((5, True), (9, False)):')
s=s.replace('''                    if not use_pairs:
                        candidate = self.fit(candidate, 70, detail_fraction=0.28)
''','')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/model.py')
s=p.read_text().replace('''            if np.max(broad.mismatch(self.positions)) > 65:
                layout''','''            uncertain = np.mean(self.spread > 0.065) > 0.12
            if uncertain or np.max(broad.mismatch(self.positions)) > 65:
                layout''')
p.write_text(s)
PY
