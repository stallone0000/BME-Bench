"""Encode the molecular panel as an anchored Gaussian spatial likelihood."""

import numpy as np
from scipy.linalg import cho_solve
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize
from torch import nn


def squared_distances(left, right):
    delta = left[:, None, :] - right[None, :, :]
    return np.einsum("ijk,ijk->ij", delta, delta)


class SelfAttention(nn.Module):
    def __init__(self, section):
        super().__init__()
        self.anchor = section["anchor"]
        self.m = len(self.anchor)
        self.warp = section["warp"]
        self.metric = self.warp @ self.warp.T
        amp = section["amp"] ** 2
        self.spatial_amp = amp[:2]
        self.inverse_lengths = 1 / section["scales"] ** 2

        # Demixing preserves a position-independent Gaussian read covariance.
        unmixed = np.linalg.solve(section["mix"], section["x"])
        read = np.linalg.solve(section["mix"], np.diag(section["read"]))
        kind, lane = section["kind"], section["lane"]
        self.fixed = (
            amp[2] * (kind[:, None] == kind)
            + amp[3] * (lane[:, None] == lane)
            + np.diag(section["noise"] ** 2)
            + read @ read.T
        )
        self.panel = unmixed
        self.second_moment = unmixed @ unmixed.T / unmixed.shape[1]
        self.genes = unmixed.shape[1]

    def spatial(self, distances):
        first = self.spatial_amp[0] * np.exp(-0.5 * self.inverse_lengths[0] * distances)
        second = self.spatial_amp[1] * np.exp(-0.5 * self.inverse_lengths[1] * distances)
        return first, second

    def covariance(self, query):
        coords = np.vstack((self.anchor, query))
        first, second = self.spatial(squared_distances(coords @ self.warp, coords @ self.warp))
        return coords, first, second

    def forward(self, query):
        coords, first, second = self.covariance(query)
        factor, _ = dpotrf(first + second + self.fixed, lower=True, clean=False)
        inverse, _ = dpotri(factor, lower=True)
        inverse = np.tril(inverse) + np.tril(inverse, -1).T
        weighted = inverse @ self.second_moment
        value = self.genes * (np.log(factor.diagonal()).sum() + 0.5 * np.trace(weighted))
        sensitivity = self.genes * (inverse - weighted @ inverse)
        weights = sensitivity * (self.inverse_lengths[0] * first + self.inverse_lengths[1] * second)
        rows = weights[self.m:]
        gradient = (rows @ coords - rows.sum(axis=1)[:, None] * query) @ self.metric
        return value, gradient

    def grid(self, size):
        axis = np.linspace(-1, 1, size)
        return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)

    def anchor_prediction(self):
        m = self.m
        grid = self.grid(65)
        anchor = self.anchor @ self.warp
        base = sum(self.spatial(squared_distances(anchor, anchor))) + self.fixed[:m, :m]
        factor, _ = dpotrf(base, lower=True)
        inverse = cho_solve((factor, True), np.eye(m), check_finite=False)
        spatial = sum(self.spatial(squared_distances(grid @ self.warp, anchor)))
        projected = spatial @ inverse
        fixed = self.fixed[m:, :m]
        mean = spatial @ (inverse @ self.panel[:m])
        residual = self.panel[m:] - fixed @ (inverse @ self.panel[:m])
        errors = (
            np.einsum("ij,ij->i", mean, mean)[:, None]
            + np.einsum("ij,ij->i", residual, residual)
            - 2 * mean @ residual.T
        )
        variance = (
            self.spatial_amp.sum() + self.fixed.diagonal()[m:]
            - np.einsum("ij,ij->i", projected, spatial)[:, None]
            - 2 * projected @ fixed.T
            - np.einsum("ij,ij->i", fixed @ inverse, fixed)
        )
        score = self.genes * np.log(variance) + errors / variance
        return grid[score.argmin(axis=0)]

    def conditional_proposal(self, query):
        # Recheck possible remote matches using the other nuclei as context.
        grid = self.grid(43)
        coords, first, second = self.covariance(query)
        factor, _ = dpotrf(first + second + self.fixed, lower=True)
        inverse = cho_solve((factor, True), np.eye(len(coords)), check_finite=False)
        alpha = inverse @ self.panel
        spatial = sum(self.spatial(squared_distances(grid @ self.warp, coords @ self.warp)))
        projected = spatial @ inverse
        fixed = self.fixed[self.m:]
        iq = inverse.diagonal()[self.m:]
        correction = projected[:, self.m:] + (fixed @ inverse)[:, self.m:].diagonal()
        variance = (
            self.spatial_amp.sum() + self.fixed.diagonal()[self.m:]
            - np.einsum("ij,ij->i", projected, spatial)[:, None]
            - 2 * projected @ fixed.T
            - np.einsum("ij,ij->i", fixed @ inverse, fixed)
            + correction**2 / iq
        )
        grid_mean = spatial @ alpha
        residual = self.panel[self.m:] - fixed @ alpha
        adjustment = alpha[self.m:] / iq[:, None]
        errors = (
            np.einsum("ij,ij->i", grid_mean, grid_mean)[:, None]
            + np.einsum("ij,ij->i", residual, residual)
            - 2 * grid_mean @ residual.T
            + 2 * correction * ((residual * adjustment).sum(1) - grid_mean @ adjustment.T)
            + correction**2 * np.einsum("ij,ij->i", adjustment, adjustment)
        )
        score = self.genes * np.log(variance) + errors / variance
        current_variance = 1 / iq
        current_score = self.genes * np.log(current_variance) + (
            np.einsum("ij,ij->i", alpha[self.m:], alpha[self.m:]) / iq
        )
        index = score.argmin(axis=0)
        improve = score[index, np.arange(len(query))] < current_score - 3
        return np.where(improve[:, None], grid[index], query)

    def localize(self):
        def objective(flat):
            value, gradient = self(flat.reshape(-1, 2))
            return value, gradient.ravel()

        def refine(start, iterations):
            return minimize(
                objective, start.ravel(), jac=True, method="L-BFGS-B",
                bounds=[(-1, 1)] * start.size,
                options={"maxiter": iterations, "ftol": 1e-11, "gtol": 1e-3},
            )

        result = refine(self.anchor_prediction(), 65)
        query = result.x.reshape(-1, 2)
        proposal = self.conditional_proposal(query)
        if np.any(proposal != query):
            candidate = refine(proposal, 55)
            if candidate.fun < result.fun:
                query = candidate.x.reshape(-1, 2)
        return query
