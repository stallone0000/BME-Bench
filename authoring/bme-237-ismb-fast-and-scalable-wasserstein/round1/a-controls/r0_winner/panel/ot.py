# Modified 2026-12-30, GPL-3.0. Replace training and checkpoint I/O with plate calibration.
import math

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .geometry import Geometry


@njit
def _histograms(distance, derivatives, score, intercept, slope, cuts, noise):
    """Compute the dose-conditional probabilities and their Jacobians."""
    n_parameters = derivatives.shape[2]
    n_bins = cuts.shape[1] + 1
    probabilities = np.zeros((2, distance.shape[0], n_bins))
    jacobian = np.zeros((2, distance.shape[0], n_bins, n_parameters))
    inv_sqrt_two = 1.0 / math.sqrt(2.0)
    inv_sqrt_two_pi = 1.0 / math.sqrt(2.0 * math.pi)
    for detector in range(2):
        sd = noise[detector]
        for dose in range(distance.shape[0]):
            for cell in range(distance.shape[1]):
                if detector == 0:
                    sensitivity = 1.0
                    center = score[cell] + distance[dose, cell]
                else:
                    sensitivity = slope[cell]
                    center = intercept[cell] + sensitivity * distance[dose, cell]
                row = cuts[detector]
                # Beyond nine standard deviations the omitted tail is below 2e-19.
                lo = np.searchsorted(row, center - 9.0 * sd)
                hi = np.searchsorted(row, center + 9.0 * sd)
                prev_left, prev_right, prev_density = 0.0, 1.0, 0.0
                for index in range(lo, hi + 1):
                    if index == hi:
                        left, right, density = 1.0, 0.0, 0.0
                    else:
                        z = (row[index] - center) / sd
                        tail = 0.5 * math.erfc(abs(z) * inv_sqrt_two)
                        if z < 0:
                            left, right = tail, 1.0 - tail
                        else:
                            left, right = 1.0 - tail, tail
                        density = inv_sqrt_two_pi * math.exp(-0.5 * z * z)
                    probability = left - prev_left if left <= 0.5 else prev_right - right
                    probabilities[detector, dose, index] += probability
                    scale = (prev_density - density) * sensitivity / sd
                    for j in range(n_parameters):
                        jacobian[detector, dose, index, j] += scale * derivatives[dose, cell, j]
                    prev_left, prev_right, prev_density = left, right, density
    return probabilities / distance.shape[1], jacobian / distance.shape[1]


def _response(coefficients, basis, log_dose, with_derivatives=True):
    profiles = coefficients.reshape(3, -1) @ basis.T
    amplitude = np.exp(profiles[0])
    hill = np.exp(profiles[2])
    argument = hill * (log_dose[:, None] - profiles[1])
    fraction = expit(argument)
    distance = amplitude * fraction
    if not with_derivatives:
        return distance
    transition = distance * expit(-argument)
    partials = np.stack((distance, -hill * transition, argument * transition), axis=2)
    derivatives = (partials[..., None] * basis[None, :, None, :]).reshape(
        len(log_dose), len(basis), coefficients.size
    )
    return distance, derivatives


@njit
def _project(distance, derivatives, score, cap):
    """Isotonic score fit with monotone bounds and piecewise linear derivatives."""
    n = len(score)
    upper = score + cap
    # An earlier score cannot exceed any later cell's upper bound.
    for i in range(n - 2, -1, -1):
        upper[i] = min(upper[i], upper[i + 1])

    result = np.empty_like(distance)
    jacobian = np.zeros_like(derivatives)
    levels = np.empty(n)
    sizes = np.empty(n, dtype=np.int64)
    for d in range(len(distance)):
        blocks = 0
        for i in range(n):
            levels[blocks] = score[i] + distance[d, i]
            sizes[blocks] = 1
            blocks += 1
            while blocks >= 2 and levels[blocks - 2] > levels[blocks - 1]:
                left, right = blocks - 2, blocks - 1
                size = sizes[left] + sizes[right]
                levels[left] = (sizes[left] * levels[left] + sizes[right] * levels[right]) / size
                sizes[left] = size
                blocks -= 1
        begin = 0
        for block in range(blocks):
            end = begin + sizes[block]
            mean_gradient = np.zeros(derivatives.shape[2])
            for i in range(begin, end):
                mean_gradient += derivatives[d, i]
            mean_gradient /= sizes[block]
            for i in range(begin, end):
                level = levels[block]
                result[d, i] = min(max(level - score[i], 0.0), upper[i] - score[i])
                if score[i] <= level <= upper[i]:
                    jacobian[d, i] = mean_gradient
            begin = end
    return result, jacobian


class _GateFit:
    def __init__(self, score, intercept, slope, cuts, noise, counts, mix, log_dose, cap):
        self.score = score
        self.intercept = intercept
        self.slope = slope
        self.cuts = cuts
        self.noise = noise
        self.mix = mix
        self.log_dose = log_dose
        self.cap = cap
        self.counts = counts.transpose(1, 0, 2).reshape(-1).astype(np.float64)
        self.totals = np.repeat(counts.transpose(1, 0, 2).sum(axis=2).ravel(), counts.shape[2])
        self.observed = np.flatnonzero(self.counts)
        self.empirical = self.counts[self.observed] / self.totals[self.observed]

    def evaluate(self, coefficients, basis, center, precision):
        distance, derivatives = _response(coefficients, basis, self.log_dose)
        fitted, jacobian = _project(distance[::2], derivatives[::2], self.score, self.cap)
        prob, jac = _histograms(
            fitted, jacobian, self.score, self.intercept, self.slope,
            self.cuts, self.noise,
        )
        probability = (self.mix @ prob).reshape(-1)
        jac = (self.mix @ jac.reshape(2, self.mix.shape[1], -1)).reshape(-1, coefficients.size)

        # The floor keeps a trial step with negligible mass in an occupied bin finite.
        probability = np.maximum(probability, 1e-15)
        observed = self.observed
        ratio = self.counts[observed] / probability[observed]
        offset = coefficients - center
        value = self.counts[observed] @ np.log(self.empirical / probability[observed])
        value += 0.5 * np.dot(precision * offset, offset)
        gradient = precision * offset - ratio @ jac[observed]
        information = jac.T @ ((self.totals / probability)[:, None] * jac)
        hessian = information + np.diag(precision)

        return value, gradient, hessian, information

    def fit(self, initial, basis, center, precision, iterations, log_limit=7.0):
        coefficients = initial.copy()
        value, gradient, hessian, information = self.evaluate(
            coefficients, basis, center, precision
        )
        damping = 0.0
        for _ in range(iterations):
            system = hessian + np.diag(damping * hessian.diagonal())
            step = cho_solve(cho_factor(system, check_finite=False), -gradient, check_finite=False)
            largest = np.max(np.abs(step))
            if largest < 2e-5:
                break
            step *= min(1.0, 0.7 / largest)
            if -gradient @ step < 2e-6:
                break
            trial = coefficients + step
            # Extreme log parameters are uninformative and can overflow in trial steps.
            if np.max(np.abs(trial.reshape(3, -1) @ basis.T)) < log_limit:
                candidate = self.evaluate(trial, basis, center, precision)
                if candidate[0] < value:
                    coefficients = trial
                    value, gradient, hessian, information = candidate
                    damping *= 0.25
                    continue
            damping = max(0.001, damping * 8.0)
            if damping > 1e5:
                break
        return coefficients, information, value


def _calibrate_prior(estimates, information, means, variance, n_modes):
    """Fit plate-wide prior scales by marginalizing a local likelihood approximation."""
    constant = slice(None, None, n_modes)
    floor = variance * 0.025
    floor[constant] = 0.30**2
    initial_variance = variance
    initial_precision = 1.0 / variance
    # Remove the original prior from each quadratic approximation to the likelihood.
    target = (information @ estimates[..., None])[..., 0]
    target += (estimates - means) * initial_precision
    for _ in range(16):
        precision = 1.0 / variance
        covariance = np.linalg.inv(information + np.diag(precision))
        posterior = (covariance @ (target + means * precision)[..., None])[..., 0]
        means[constant] = np.mean(posterior[:, constant], axis=0)
        second_moment = (posterior - means)**2 + np.diagonal(covariance, axis1=1, axis2=2)
        variance = np.maximum((second_moment.sum(axis=0) + 2 * initial_variance) /
                              (len(estimates) + 2), floor)
    return variance


class Transport(Geometry):
    def fit_distance_function(self, data):
        """Fit pooled detector histograms and return distances in input cell order."""
        g, n, _ = self.source.shape
        log_dose = np.log(data["dose"])
        order = np.argsort(self.score, axis=1, kind="stable")
        indices = np.arange(g)[:, None]
        score = self.score[indices, order]
        source = self.source[indices, order]
        direction = self.direction[indices, order]
        intercept = np.einsum("gnm,gm->gn", source, data["reporter"]) + data["bias"][:, None]
        slope = np.einsum("gnm,gm->gn", direction, data["reporter"])
        marker_cap = np.full_like(source, np.inf)
        np.divide(source, -direction, out=marker_cap, where=direction < 0.0)
        cap = np.minimum(6.0, marker_cap.min(axis=2))

        # Half-range cosines have flat endpoint derivatives. The sixth harmonic
        # makes three full cycles across fractional rank.
        n_modes = min(7, n)
        rank = (np.arange(n) + 0.5) / n
        basis = np.cos(np.pi * rank[:, None] * np.arange(n_modes))
        scale = np.ones(n_modes)
        scale[1:] = 1.0 / np.arange(1, n_modes)**0.85
        variance = (np.array([0.20, 0.32, 0.23])[:, None] * scale)**2
        variance[:, 0] = [0.85**2, 0.95**2, 0.85**2]
        variance = variance.ravel()
        means = np.zeros(3 * n_modes)
        estimates = np.zeros((g, len(means)))
        information = np.empty((g, len(means), len(means)))
        gates = [
            _GateFit(score[i], intercept[i], slope[i], data["edge"][i], data["sigma"][i],
                     data["counts"][i], data["mix"], log_dose, cap[i])
            for i in range(g)
        ]

        result = np.empty((g, len(log_dose), n), dtype=np.float64)
        constant = slice(None, None, n_modes)
        histogram_df = 6 * (data["counts"].shape[-1] - 1)
        retry_threshold = histogram_df + 5 * np.sqrt(2 * histogram_df)
        with threadpool_limits(limits=1, user_api="blas"):
            for i, gate in enumerate(gates):
                initial, _, _ = gate.fit(
                    means[constant], basis[:, :1], means[constant], 1.0 / variance[constant],
                    24, log_limit=2.5,
                )
                estimates[i, constant] = initial
                estimates[i], information[i], loss = gate.fit(
                    estimates[i], basis, means, 1.0 / variance, 36
                )
                # A constant preliminary fit can confuse a shift in half-response
                # concentration with strong rank variation. Retry poorly fitted gates
                # from centered coefficients before learning the plate-wide prior.
                if 2 * loss > retry_threshold:
                    alternative, alt_information, alt_loss = gate.fit(
                        means, basis, means, 1.0 / variance, 45
                    )
                    if alt_loss < loss:
                        estimates[i], information[i] = alternative, alt_information

            if g >= 12:
                variance = _calibrate_prior(estimates, information, means, variance, n_modes)

            for i, gate in enumerate(gates):
                coefficients, _, _ = gate.fit(estimates[i], basis, means, 1.0 / variance, 32)
                distance = _response(coefficients, basis, log_dose, with_derivatives=False)
                no_derivatives = np.empty((*distance.shape, 0))
                feasible, _ = _project(distance, no_derivatives, score[i], cap[i])
                # Projection is monotone across doses. Remove roundoff at ties.
                result[i][:, order[i]] = np.maximum.accumulate(feasible, axis=0)
        return result
