"""Constrained waveform reconstruction from the recorder's two streams."""

import itertools

import numpy as np
import torch
from scipy import linalg, special
from scipy.fft import irfft, rfft
from scipy.ndimage import convolve1d, gaussian_filter1d


_TAPS = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16
_PRECISE_WORDS = (4, 8, 12)
_PRECISE_DISCREPANCY_LIMIT = 130.
_DAMAGE_PAIRS = np.array(list(itertools.combinations(range(11), 2)))
_PAIR_INCIDENCE = np.eye(11)[_DAMAGE_PAIRS].sum(axis=1)


def _outside_band():
    time = 2 * np.pi * np.arange(800) / 800
    angles = np.r_[1, np.arange(301, 400)][:, None] * time
    return np.vstack((
        np.ones(800) / np.sqrt(800),
        (-1.) ** np.arange(800) / np.sqrt(800),
        np.cos(angles) / 20,
        np.sin(angles) / 20,
    ))


def _smooth(x):
    return convolve1d(x.reshape(4, 200, -1), _TAPS, axis=1, mode="reflect").reshape(x.shape)


def _array(tensor):
    return tensor.detach().numpy().astype(np.float64)


def _normalize(x, eps):
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse_scale = 1 / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + eps)
    return centered * inverse_scale, inverse_scale


def _normalization_gradient(gradient, unit, inverse_scale):
    gradient = gradient - gradient.mean(axis=-1, keepdims=True)
    projected = np.matmul(gradient, unit[..., None]) / unit.shape[-1]
    return (gradient - projected * unit[:, None, :]) * inverse_scale[:, None, :]


class _PatchMeasurements:
    def __init__(self, embedder, scale_offset, indices):
        self.model = embedder
        self.scale_offset = scale_offset
        self.indices = indices
        self.size = embedder.patch_size
        self.layers = []
        for start in range(0, len(embedder.temporal_conv), 3):
            conv, norm, _ = embedder.temporal_conv[start:start + 3]
            self.layers.append((
                _array(conv.weight).ravel(), float(conv.bias.item()),
                float(norm.weight.item()), float(norm.bias.item()), norm.eps,
            ))
        projection, norm, _ = embedder.to_dmodel
        self.projection = _array(projection.weight)
        self.bias = _array(projection.bias)
        self.gain = _array(norm.weight)[indices]
        self.eps = norm.eps
        self.spectral = _array(embedder.spectral_proj[0].weight)[indices]
        self.selector = np.eye(len(self.bias))[indices] * self.gain[:, None]

    def value(self, filtered, offset):
        patches = torch.from_numpy(filtered.astype(np.float32)).view(1, 1, -1, self.size)
        measured = self.model(patches) + self.scale_offset
        measured = measured + offset
        return measured.numpy()[0, 0][:, self.indices]

    def gradient(self, filtered):
        """Differentiate selected outputs with respect to each filtered patch."""
        x = filtered.reshape(-1, self.size)
        temporal = x
        saved = []
        for kernel, bias, gain, shift, eps in self.layers:
            left, center, right = kernel
            convolved = temporal * center + bias
            convolved[:, 1:] += left * temporal[:, :-1]
            convolved[:, :-1] += right * temporal[:, 1:]
            unit, inverse_scale = _normalize(convolved, eps)
            z = unit * gain + shift
            cdf = special.ndtr(z)
            temporal = z * cdf
            derivative = cdf + z * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
            saved.append((kernel, unit, inverse_scale, gain * derivative))
        unit, inverse_scale = _normalize(temporal @ self.projection.T + self.bias, self.eps)
        gradient = _normalization_gradient(self.selector, unit, inverse_scale) @ self.projection
        for kernel, unit, inverse_scale, derivative in reversed(saved):
            gradient = _normalization_gradient(
                gradient * derivative[:, None, :], unit, inverse_scale
            )
            left, center, right = kernel
            propagated = gradient * center
            propagated[..., :-1] += left * gradient[..., 1:]
            propagated[..., 1:] += right * gradient[..., :-1]
            gradient = propagated

        spectrum = rfft(x, axis=-1)
        phase = spectrum / np.maximum(np.abs(spectrum), 1e-15)
        phase[:, 1:-1] *= 0.5
        return gradient + irfft(phase[:, None, :] * self.spectral, axis=-1)


def _initial_precision(received):
    """Estimate stationary spectral powers using available sample pairs."""
    known = np.isfinite(received)
    observed = np.where(known, received, 0.0)
    signal_power = abs(rfft(observed, axis=-1)) ** 2
    mask_power = abs(rfft(known.astype(np.float64), axis=-1)) ** 2
    pairs = irfft(mask_power, axis=-1)
    covariance = irfft(signal_power, axis=-1) / np.maximum(pairs, 1)
    lag = np.minimum(np.arange(800), 800 - np.arange(800))
    covariance *= np.exp(-0.5 * (lag / 40) ** 2)
    power = rfft(covariance, axis=-1).real
    average = gaussian_filter1d(power.mean(axis=1, keepdims=True), 3, axis=-1)
    power = 0.7 * power + 0.3 * average
    return 1 / np.maximum(power, 0.012)


class _PacketFit:
    def __init__(self, models, measurements, deviations):
        self.models = models
        shape = [(800 // model.size, -1, 4) for model in models]
        self.words = np.concatenate([
            y.reshape(s).reshape(-1, 4) for y, s in zip(measurements, shape)
        ]).astype(np.float64)
        self.noise = np.concatenate([
            np.tile(sigma[::4], sh[0]) for sigma, sh in zip(deviations, shape)
        ])
        precise = []
        offset = 0
        for high, model, sigma in zip(_PRECISE_WORDS, models, deviations):
            packets = len(sigma) // 4
            locations = offset + np.arange(800 // model.size)[:, None] * packets
            precise.append((locations + np.arange(high // 4)).reshape(4, -1))
            offset += (800 // model.size) * packets
        self.high = np.concatenate(precise, axis=1)
        self.low = np.setdiff1d(np.arange(offset), self.high.ravel())

    def residual(self, filtered, offset):
        predicted = np.concatenate([
            model.value(filtered, offset).reshape(-1, 4) for model in self.models
        ])
        return predicted - self.words

    def robust(self, residual, floor, weights=True, independent=False):
        good_var = self.noise ** 2 + floor ** 2
        bad_var = good_var + 0.22 ** 2
        square = np.einsum("ij,ij->i", residual, residual)
        bad_loss = square / (2 * bad_var)
        odds = square * (0.5 / good_var - 0.5 / bad_var)
        odds += 2 * np.log(good_var / bad_var)

        if independent:
            log_odds = odds + np.log(0.18 / 0.82)
            cost = (bad_loss - np.logaddexp(-odds, np.log(0.18 / 0.82))).sum()
            if not weights:
                return cost
            good_probability = special.expit(-log_odds)
        else:
            # Marginalize over the two damaged precise packets in each block.
            precise_odds = odds[self.high]
            pair_odds = precise_odds[:, _DAMAGE_PAIRS].sum(axis=-1)
            best_pair = np.argmax(pair_odds, axis=-1)
            shifted_odds = pair_odds - pair_odds[np.arange(len(best_pair)), best_pair, None]
            pair_normalizer = special.logsumexp(shifted_odds, axis=-1)
            low_prior = np.log(0.16 / 0.84)
            low_odds = odds[self.low] + low_prior
            good_mask = 1 - _PAIR_INCIDENCE[best_pair]
            cost = bad_loss.sum() + (precise_odds * good_mask).sum() - pair_normalizer.sum()
            cost -= np.logaddexp(-odds[self.low], low_prior).sum()
            if not weights:
                return cost
            good_probability = np.empty(len(good_var))
            distribution = np.exp(shifted_odds - pair_normalizer[:, None])
            good_probability[self.high] = distribution @ (1 - _PAIR_INCIDENCE)
            good_probability[self.low] = special.expit(-low_odds)
        return cost, good_probability / good_var + (1 - good_probability) / bad_var

    def precise_discrepancy(self, residual):
        normalized = residual[self.high] / self.noise[self.high, None]
        squared = np.einsum("bpi,bpi->bp", normalized, normalized)
        return np.sort(squared, axis=-1)[:, :-2].sum()


def _recover_lead(received, models, offset, measurements, deviations, outside, precision,
                  guide=None):
    missing = np.flatnonzero(np.isnan(received))
    fixed = np.nan_to_num(received.astype(np.float64))
    outside_missing = outside[:, missing]
    left, singular, right = linalg.svd(outside_missing, full_matrices=True, check_finite=False,
                                      lapack_driver="gesdd")
    # Eliminate well-conditioned band constraints. Keep the weak directions
    # in the fit so rounding errors in known voltages are not amplified.
    strong_count = np.count_nonzero(singular >= 0.05)
    target = -left.T @ (outside @ fixed)
    fixed[missing] = right[:strong_count].T @ (target[:strong_count] / singular[:strong_count])
    basis = right[strong_count:].T.copy()
    coordinates = basis.shape[1]
    soft_count = len(singular) - strong_count
    soft = np.zeros(coordinates)
    soft[:soft_count] = singular[strong_count:] / 3e-8
    band_target = np.zeros(coordinates)
    band_target[:soft_count] = target[strong_count:] / 3e-8

    full_basis = np.zeros((800, coordinates))
    full_basis[missing] = basis
    filtered_basis = _smooth(full_basis)
    smooth_basis = [filtered_basis.reshape(-1, model.size, coordinates) for model in models]
    smooth_fixed = _smooth(fixed)

    # Build the stationary Gaussian prior in the orthonormal missing-sample basis.
    prior_matrix = irfft(precision, n=800)[(missing[:, None] - missing) % 800]
    prior = basis.T @ prior_matrix @ basis
    prior_linear = basis.T @ irfft(rfft(fixed) * precision, n=800)[missing]
    band_linear = soft * band_target
    base_linear = prior_linear - band_linear
    base_hessian = prior.copy()
    base_hessian.flat[::coordinates + 1] += soft ** 2

    radius_squared = 800 - fixed @ fixed
    if radius_squared <= 1e-16:
        result = received.copy()
        result[missing] = fixed[missing].clip(-12, 12)
        return result, 0., 0.
    radius = np.sqrt(radius_squared)
    if guide is not None:
        guide_pull = irfft(rfft(guide) * precision, n=800)[missing]
        base_linear = base_linear - basis.T @ guide_pull
    coefficients = linalg.solve(base_hessian, -base_linear, assume_a="pos", check_finite=False)
    if linalg.norm(coefficients) < 1e-15:
        coefficients[-1] = 1.
    fit = _PacketFit(models, measurements, deviations)

    def penalty(point, prior_weight):
        band_error = soft * point - band_target
        return (0.5 * (band_error @ band_error)
                + prior_weight * (0.5 * (point @ prior @ point) + prior_linear @ point))

    initial = coefficients * (radius / linalg.norm(coefficients))
    schedule = (
        (0.040, 6, 1.0), (0.019, 6, 0.5), (0.008, 6, 0.20),
        (0.003, 5, 0.08), (0.0008, 5, 0.04), (0.00015, 4, 0.02),
        (0.000025, 3, 0.01), (0.0, 5, 0.01),
    )

    def solve(start, stages, relax_until=0):
        coefficients = start
        filtered = smooth_fixed + filtered_basis @ coefficients
        residual = fit.residual(filtered, offset)
        for stage, (floor, steps, prior_weight) in enumerate(stages):
            independent = stage < relax_until
            regularizer = prior_weight * prior
            regularizer.flat[::coordinates + 1] += soft ** 2
            linear = prior_weight * prior_linear - band_linear
            for _ in range(steps):
                loss, packet_weights = fit.robust(residual, floor, independent=independent)
                loss += penalty(coefficients, prior_weight)
                weight = np.repeat(np.sqrt(packet_weights), 4)
                jacobian = np.concatenate([
                    (model.gradient(filtered) @ mapping).reshape(-1, coordinates)
                    for model, mapping in zip(models, smooth_basis)
                ])
                jacobian *= weight[:, None]
                hessian = jacobian.T @ jacobian + regularizer
                gradient = (jacobian.T @ (weight * residual.ravel())
                            + regularizer @ coefficients + linear)
                factor = linalg.cho_factor(hessian, check_finite=False)
                direction, normal = linalg.cho_solve(
                    factor, np.column_stack((-gradient, coefficients)), check_finite=False
                ).T
                # Take the Gauss–Newton step in the tangent plane of the energy
                # constraint and return to the sphere along its metric normal.
                direction -= normal * ((coefficients @ direction) / (coefficients @ normal))
                normal /= linalg.norm(normal)
                for step in (1., 0.5, 0.25, 0.125, 0.0625, 0.03125):
                    trial = coefficients + step * direction
                    radial_error = radius_squared - trial @ trial
                    alignment = trial @ normal
                    discriminant = alignment ** 2 + radial_error
                    if discriminant < 0:
                        continue
                    denominator = alignment + np.copysign(np.sqrt(discriminant), alignment)
                    trial += (radial_error / denominator) * normal
                    trial_filtered = smooth_fixed + filtered_basis @ trial
                    trial_residual = fit.residual(trial_filtered, offset)
                    trial_loss = fit.robust(
                        trial_residual, floor, weights=False, independent=independent
                    ) + penalty(trial, prior_weight)
                    if trial_loss < loss:
                        coefficients, filtered, residual = trial, trial_filtered, trial_residual
                        break
                else:
                    break
                if np.max(np.abs(step * direction)) < max(0.3 * floor, 2e-7):
                    break
        return coefficients, residual

    def objective(point, residual):
        return fit.robust(residual, 0., weights=False) + penalty(point, 0.01)

    retry_schedule = (
        (0.035, 10, 1.0), (0.017, 10, 0.5), (0.008, 10, 0.2), (0.003, 10, 0.08)
    ) + schedule[4:]
    if guide is None:
        coefficients, residual = solve(initial, schedule)
        if fit.precise_discrepancy(residual) > _PRECISE_DISCREPANCY_LIMIT:
            # Relax the damage count during the warm start so that several
            # suspect packets can be dropped while the waveform improves.
            retry, retry_residual = solve(initial, retry_schedule, relax_until=4)
            if objective(retry, retry_residual) < objective(coefficients, residual):
                coefficients, residual = retry, retry_residual
    else:
        coefficients, residual = solve(initial, retry_schedule, relax_until=4)

    result = received.copy()
    result[missing] = np.clip(fixed[missing] + basis @ coefficients, -12, 12)
    return result, fit.precise_discrepancy(residual), objective(coefficients, residual)


@torch.inference_mode()
def recover_recordings(receiver, received, indices, side, sigma):
    models = [
        _PatchMeasurements(embedder, offset, ids)
        for embedder, offset, ids in zip(receiver.patch_embedding_list, receiver.scale_embeds, indices)
    ]
    outside = _outside_band()
    precision = _initial_precision(received.astype(np.float64))
    recovered = np.empty_like(received)
    for epoch in range(len(received)):
        discrepancy = np.empty(received.shape[1])
        cost = np.empty_like(discrepancy)
        for lead, trace in enumerate(received[epoch]):
            recovered[epoch, lead], discrepancy[lead], cost[lead] = _recover_lead(
                trace, models, receiver.channel_embeds[lead],
                [values[epoch, lead] for values in side], sigma, outside, precision[epoch, lead]
            )

        # Neighboring leads can suggest a starting waveform for a hard fit.
        # The candidate is selected with the same per-lead telemetry likelihood.
        reliable = discrepancy <= _PRECISE_DISCREPANCY_LIMIT
        if reliable.sum() < 3:
            continue
        predictors = recovered[epoch, reliable].astype(np.float64)
        for lead in np.flatnonzero(~reliable):
            trace = received[epoch, lead]
            known = np.isfinite(trace)
            design = predictors[:, known]
            gram = design @ design.T
            gram.flat[::len(gram) + 1] += 0.005 * known.sum()
            mixing = linalg.solve(gram, design @ trace[known], assume_a="pos", check_finite=False)
            candidate, _, candidate_cost = _recover_lead(
                trace, models, receiver.channel_embeds[lead],
                [values[epoch, lead] for values in side], sigma, outside, precision[epoch, lead],
                guide=mixing @ predictors
            )
            if candidate_cost < cost[lead]:
                recovered[epoch, lead] = candidate
    return recovered
