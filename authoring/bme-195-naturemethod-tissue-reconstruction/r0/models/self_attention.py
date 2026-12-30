"""Section-specific Gaussian spatial encoder."""

import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh, solve_triangular
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from torch import nn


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
        costs = self.conditional_grid(anchors, self.anchor, self.query)
        positions, spread = self.grid_modes(costs)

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

    def molecular_layout(self, query_positions, spread, neighbors, refine_pairs=False):
        """Estimate a layout from short molecular distances throughout the section."""
        positions = np.vstack((self.anchor, query_positions))
        warped = positions @ self.warp
        covariance = self.kernel(cdist(warped, warped, "sqeuclidean")) + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
        factor = cholesky(covariance, lower=True, check_finite=False)
        alpha = cho_solve((factor, True), self.features, check_finite=False)
        residual = self.features - self.offset @ alpha

        # Invert the spatial semivariogram after accounting for residual noise.
        squared_difference = cdist(residual, residual, "sqeuclidean") / self.n_gene
        if refine_pairs:
            # Add back the conditional variance of the estimated label effects.
            white = solve_triangular(factor, self.offset, lower=True, check_finite=False)
            uncertainty = self.offset - white.T @ white
            diagonal = uncertainty.diagonal()
            squared_difference += diagonal[:, None] + diagonal - 2 * uncertainty
        noise = self.noise[:, None] + self.noise
        variance = 0.5 * (squared_difference - noise)
        radii = np.linspace(0, 4 / np.sqrt(self.decay.min()), 1025)
        variogram = self.amplitude[:2].sum() - self.kernel(radii ** 2)
        distances = np.interp(variance, variogram, radii)
        np.maximum(distances, 0.012, out=distances)
        # Trust the nearest connections, using the union of both directions.
        np.fill_diagonal(variance, np.inf)
        threshold = np.partition(variance, neighbors - 1, axis=1)[:, neighbors - 1]
        edges = (variance <= threshold[:, None]) | (variance <= threshold)
        np.fill_diagonal(distances, 0)
        layout = embed_distances(np.where(edges, distances, np.inf))
        if layout is None:
            return None

        # The graph's distances are approximate, so calibrate the embedding
        # to the mapped nuclei and use confident matches as weak references.
        weights = np.r_[np.ones(self.n_anchor),
                        0.25 / (1 + (spread / 0.045) ** 4)]
        source = np.average(layout, axis=0, weights=weights)
        destination = np.average(warped, axis=0, weights=weights)
        centered = layout - source
        normal = centered.T @ (weights[:, None] * centered)
        cross = centered.T @ (weights[:, None] * (warped - destination))
        affine = np.linalg.lstsq(normal, cross, rcond=None)[0]
        left, singular, right = np.linalg.svd(affine)
        affine = (left * np.clip(singular, 0.65, 1.65)) @ right
        projected = centered[self.n_anchor:] @ affine + destination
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

    def relocation_grid(self, query_positions, candidates=None):
        """Compare a query's full conditional likelihood across the scanner."""
        target = self.query if candidates is None else self.query[candidates]
        positions = np.vstack((self.anchor, query_positions))
        warped = positions @ self.warp
        covariance = self.kernel(cdist(warped, warped, "sqeuclidean")) + self.offset
        covariance.flat[::len(positions) + 1] += self.noise
        factor = cholesky(covariance, lower=True, check_finite=False)
        alpha = cho_solve((factor, True), self.features, check_finite=False)

        spatial = self.kernel(cdist(self.warped_grid, warped, "sqeuclidean"))
        offsets = self.offset[:, target]
        white_spatial = solve_triangular(factor, spatial.T, lower=True, check_finite=False).T
        white_offsets = solve_triangular(factor, offsets, lower=True, check_finite=False).T
        inverse = precision_matrix(factor)
        precision = inverse.diagonal()[target]
        leverage = (spatial @ inverse[:, target]
                    + np.einsum("ij,ij->j", offsets, inverse[:, target]))
        # Removing one row from the conditioning set is a rank-one correction.
        # This evaluates all proposed locations without refactorizing per row.
        leverage /= precision

        mean = spatial @ alpha
        residual = self.features[target] - offsets.T @ alpha
        adjustment = alpha[target]
        norm = np.einsum("ij,ij->i", adjustment, adjustment)
        error = (np.einsum("ij,ij->i", mean, mean)[:, None]
                 + np.einsum("ij,ij->i", residual, residual) - 2 * (mean @ residual.T)
                 + 2 * leverage * (np.einsum("ij,ij->i", residual, adjustment)
                                   - mean @ adjustment.T) + leverage ** 2 * norm)
        variance = (self.variance[target]
                    - np.einsum("ij,ij->i", white_spatial, white_spatial)[:, None]
                    - np.einsum("ij,ij->i", white_offsets, white_offsets)
                    - 2 * (white_spatial @ white_offsets.T) + leverage ** 2 * precision)
        np.maximum(variance, self.noise[target], out=variance)
        current = 0.5 * (-np.log(precision) + norm / (self.n_gene * precision))
        return 0.5 * (np.log(variance) + error / (self.n_gene * variance)), current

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

        inverse = precision_matrix(factor)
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
        derivative = slope[:, :, None] * delta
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
