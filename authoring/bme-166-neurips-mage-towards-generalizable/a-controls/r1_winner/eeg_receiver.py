"""Inference for the band-limited, packetized EEG receiver."""

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular, svd
from scipy.linalg.blas import dsyrk
from scipy.ndimage import convolve1d
from scipy.special import ndtr


PATCH_SIZES = (50, 100, 200)
PRECISE_PACKETS = (1, 2, 3)
CONTACT_RANGES = {
    (36, 40, 32): (0.135, 0.120),
    (40, 40, 44): (0.200, 0.085),
    (32, 36, 40): (0.090, 0.175),
    (40, 32, 36): (0.165, 0.145),
}
ROUNDING_NOISE = 2.8e-8
PRECISION_SCALE = 6e-6


def _double(tensor):
    return tensor.detach().numpy().astype(np.float64)


def _normalize(values, epsilon):
    centered = values - values.mean(axis=-1, keepdims=True)
    inverse = 1 / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + epsilon)
    return centered * inverse, inverse


def _normalization_adjoint(jacobian, standardized):
    return (jacobian - jacobian.mean(axis=-1, keepdims=True)
            - ((jacobian @ standardized[..., None]) / standardized.shape[-1])
            * standardized[:, None, :])


class PatchFeatures:
    """Selected feature values and analytical derivatives of the frozen patch map."""

    def __init__(self, embedder, coordinates, scale_offset, channel_offset):
        self.length = embedder.patch_size
        self.coordinates = coordinates
        self.offset = scale_offset[coordinates] + channel_offset[:, coordinates]
        self.convolutions = []
        layers = embedder.temporal_conv
        for convolution, group_norm in zip(layers[::3], layers[1::3]):
            self.convolutions.append((
                _double(convolution.weight).ravel(),
                float(convolution.bias[0]),
                float(group_norm.weight[0]),
                float(group_norm.bias[0]),
                group_norm.eps,
            ))
        linear, norm = embedder.to_dmodel[:2]
        self.temporal_weight = _double(linear.weight)
        self.temporal_bias = _double(linear.bias)
        self.gain = _double(norm.weight)[coordinates]
        self.bias = _double(norm.bias)[coordinates]
        self.epsilon = norm.eps
        spectral = embedder.spectral_proj[0]
        self.spectral_weight = _double(spectral.weight)[coordinates]
        self.spectral_bias = _double(spectral.bias)[coordinates]
        self.spectral_adjoint = self.spectral_weight.copy()
        self.spectral_adjoint[:, 1:-1] *= 0.5

    def evaluate(self, auxiliary, spectral_floor):
        length = self.length
        waveform = auxiliary.reshape(-1, length)
        values = waveform
        activations = []
        for kernel, bias, gain, shift, epsilon in self.convolutions:
            convolved = values * kernel[1] + bias
            convolved[:, 1:] += kernel[0] * values[:, :-1]
            convolved[:, :-1] += kernel[2] * values[:, 1:]
            standardized, inverse = _normalize(convolved, epsilon)
            argument = gain * standardized + shift
            cdf = ndtr(argument)
            values = argument * cdf
            slope = cdf + argument * np.exp(-0.5 * argument**2) * 0.3989422804014327
            activations.append((kernel, standardized, slope, inverse * gain))

        linear = values @ self.temporal_weight.T + self.temporal_bias
        normalized, inverse = _normalize(linear, self.epsilon)
        prediction = normalized[:, self.coordinates] * self.gain + self.bias
        weight_mean = self.temporal_weight.mean(axis=0)
        jacobian = self.temporal_weight[self.coordinates] - weight_mean
        along_signal = (normalized @ self.temporal_weight) / self.temporal_weight.shape[0]
        jacobian = jacobian - normalized[:, self.coordinates, None] * along_signal[:, None, :]
        jacobian *= (inverse * self.gain)[..., None]

        for kernel, standardized, slope, gain in reversed(activations):
            jacobian = _normalization_adjoint(jacobian * slope[:, None, :], standardized)
            jacobian *= gain[:, None, :]
            adjoint = kernel[1] * jacobian
            adjoint[..., :-1] += kernel[0] * jacobian[..., 1:]
            adjoint[..., 1:] += kernel[2] * jacobian[..., :-1]
            jacobian = adjoint

        spectrum = np.fft.rfft(waveform, axis=-1)
        magnitude = np.abs(spectrum)
        prediction += magnitude @ (self.spectral_weight.T / length) + self.spectral_bias
        # Stabilize the magnitude derivative when a Fourier coefficient is
        # near zero. The feature value still uses the actual magnitude.
        phase = spectrum / np.hypot(magnitude, spectral_floor)
        jacobian += np.fft.irfft(
            phase[:, None, :] * self.spectral_adjoint, n=length, axis=-1
        )
        prediction = prediction.reshape(19, -1, len(self.coordinates)) + self.offset[:, None, :]
        return prediction, jacobian.reshape(19, -1, len(self.coordinates), length)


def _response_matrices():
    identity = np.eye(200)
    smoothed = convolve1d(identity, np.array([1, 4, 6, 4, 1]) / 16, axis=0)
    following = smoothed[np.minimum(np.arange(200) + 1, 199)]
    preceding = smoothed[np.maximum(np.arange(200) - 1, 0)]
    return np.stack((smoothed, (following - preceding) / 2,
                     following + preceding - 2.45 * smoothed))


def _excluded_frequencies():
    time = np.arange(800) * (2 * np.pi / 800)
    phase = np.r_[1, np.arange(301, 400)][:, None] * time
    return np.vstack((np.ones(800) / np.sqrt(800), (-1.) ** np.arange(800) / np.sqrt(800),
                      np.cos(phase) / 20, np.sin(phase) / 20))


class Lead:
    def __init__(self, samples, excluded, response):
        self.missing = np.flatnonzero(np.isnan(samples))
        self.reference = np.nan_to_num(samples.astype(np.float64))
        left, singular, right = svd(excluded[:, self.missing], full_matrices=True,
                                    lapack_driver="gesdd", check_finite=False)
        rhs = -left.T @ (excluded @ self.reference)
        # Resolve well-conditioned Fourier equations directly. Retain the
        # weakly constrained directions and the null space for feature fitting.
        strong = np.count_nonzero(singular > 0.0015)
        observed = np.isfinite(samples)
        rounding = np.spacing(np.abs(samples[observed])).astype(np.float64) / np.sqrt(12)
        rounding_map = (left[:, strong:].T @ excluded[:, observed]) * rounding
        covariance = rounding_map @ rounding_map.T
        covariance.flat[::len(covariance) + 1] += 4e-18
        weak_singular = singular[strong:]
        factor = cholesky(covariance, lower=True, check_finite=False)
        whitener = solve_triangular(factor, np.eye(len(factor)), lower=True, check_finite=False)
        spectral_rows = whitener * weak_singular
        self.spectral_information = spectral_rows.T @ spectral_rows
        self.spectral_observation = spectral_rows.T @ (whitener @ rhs[strong:])

        self.reference[self.missing] = (rhs[:strong] / singular[:strong]) @ right[:strong]
        self.basis = np.ascontiguousarray(right[strong:].T)
        self.modes = self.basis.shape[1]
        self.singular = np.pad(singular[strong:], (0, self.modes - len(singular[strong:])))
        self.target = np.pad(rhs[strong:], (0, self.modes - len(rhs[strong:])))
        self.target[self.singular < 1e-10] = 0
        self.singular[self.singular < 1e-10] = 0

        basis = np.zeros((800, self.modes))
        basis[self.missing] = self.basis
        roughness = np.roll(basis, -1, axis=0) - 2 * basis + np.roll(basis, 1, axis=0)
        reference_roughness = np.roll(self.reference, -1) - 2 * self.reference + np.roll(self.reference, 1)
        weights = self.singular / 0.00008
        gram = roughness.T @ roughness
        gram.flat[::self.modes + 1] += weights**2 + 0.003
        self.coefficients = cho_solve(
            cho_factor(gram, check_finite=False),
            -roughness.T @ reference_roughness + weights * (self.target / 0.00008),
            check_finite=False,
        )

        self.reference_response = (response[:, None] @ self.reference.reshape(4, 200, 1))[..., 0]
        self.basis_response = response[:, None] @ basis.reshape(4, 200, self.modes)
        known = self.reference[observed]
        self.target_energy = max(800 - known @ known, 0.)

    def values(self):
        return self.reference[self.missing] + self.basis @ self.coefficients

    def auxiliary(self, contact):
        components = self.reference_response + self.basis_response @ self.coefficients
        return components[0] + contact[:, :1] * components[1] + contact[:, 1:] * components[2], components

    def linearize(self, channel, contact, components, jacobians, weights, residuals, history):
        n = self.modes
        response = (self.basis_response[0] + contact[:, :1, None] * self.basis_response[1]
                    + contact[:, 1:, None] * self.basis_response[2])
        contact_derivative = components[1:].transpose(1, 2, 0)
        history_size = 0 if history is None else history.shape[-1]
        matrices = []
        vectors = []
        for length, derivative, weight, residual in zip(PATCH_SIZES, jacobians, weights, residuals):
            patches = 800 // length
            derivative = derivative[channel] * weight[channel, :, :, None]
            waveform = derivative @ response.reshape(patches, length, n)
            calibration = derivative @ contact_derivative.reshape(patches, length, 2)
            matrix = np.zeros((4, waveform.size // (4 * n), n + 8 + history_size))
            matrix[:, :, :n] = waveform.reshape(4, -1, n)
            for block in range(4):
                matrix[block, :, n + 2 * block:n + 2 * block + 2] = calibration.reshape(4, -1, 2)[block]
            if history is not None:
                matrix[:, :, n + 8:] = (derivative @ history.reshape(patches, length, history_size)).reshape(
                    4, -1, history_size
                )
            matrices.append(matrix.reshape(-1, n + 8 + history_size))
            vectors.append((residual[channel] * weight[channel]).ravel())
        return np.concatenate(matrices), np.concatenate(vectors)

    def step(self, matrix, residual, contact, contact_prior, floor, damping, energy_weight,
             history, history_factor, transition):
        n = self.modes
        total = matrix.shape[1]
        observation_noise = max(ROUNDING_NOISE, floor * 0.00003)
        spectral_weight = self.singular * (floor / observation_noise)
        spectral_rhs = (self.target - self.singular * self.coefficients) * (floor / observation_noise)
        # Form the upper triangle and pass it directly to Cholesky.
        gram = dsyrk(1.0, matrix, trans=1, lower=0)
        rhs = matrix.T @ residual
        diagonal = gram.diagonal().copy()
        gram.flat[::total + 1] += damping * diagonal + 1e-7
        if floor <= 3e-5:
            count = len(self.spectral_observation)
            gram[:count, :count] += floor**2 * self.spectral_information
            rhs[:count] += floor**2 * (self.spectral_observation
                                        - self.spectral_information @ self.coefficients[:count])
        else:
            gram[:n, :n].flat[::n + 1] += spectral_weight**2
            rhs[:n] += spectral_weight * spectral_rhs

        # A weak contact prior stabilizes the first steps, while fitting each block.
        contact_weight = floor / 0.035
        gram[n:n + 8, n:n + 8].flat[::9] += contact_weight**2
        rhs[n:n + 8] += contact_weight**2 * (contact_prior - contact).ravel()
        if history is not None:
            history_weight = (floor / PRECISION_SCALE)**2
            gram[n + 8:, n + 8:].flat[::len(history) + 1] += history_weight
            rhs[n + 8:] -= history_weight * history

        values = self.values()
        energy_gradient = np.r_[values @ self.basis, np.zeros(total - n)] / np.sqrt(320)
        energy_residual = (self.target_energy - values @ values) / (2 * np.sqrt(320))
        if energy_weight < 1:
            gram += energy_weight**2 * np.outer(energy_gradient, energy_gradient)
            rhs += energy_weight**2 * energy_residual * energy_gradient
            step = cho_solve(cho_factor(gram, check_finite=False), rhs, check_finite=False)
            return step, None, None

        factor = cho_factor(gram, check_finite=False)
        step, normal = cho_solve(factor, np.stack((rhs, energy_gradient), axis=-1),
                                 check_finite=False).T
        energy_variance = max(energy_gradient @ normal, 1e-30)
        step += normal * ((energy_residual - energy_gradient @ step) / energy_variance)
        covariance = None
        history_gain = None
        if history is not None:
            project = np.zeros((total, len(history)))
            project[n + 8:] = history_factor.T
            history_gain = cho_solve(factor, project, check_finite=False)
            history_gain -= np.outer(normal, normal @ project) / energy_variance
        if transition is not None:
            projected = cho_solve(factor, transition.T, check_finite=False)
            projected -= np.outer(normal, transition @ normal) / energy_variance
            covariance = floor**2 * (transition @ projected)
        return step, covariance, history_gain

    def finish(self):
        values = self.values()
        if np.count_nonzero(values) * 12**2 < self.target_energy:
            values[values == 0] = 1e-12
        gain = np.sqrt(self.target_energy / max(values @ values, 1e-30))
        if np.max(np.abs(values) * gain) > 12:
            # Project radially onto the required energy with componentwise clipping.
            upper = 12 / max(np.min(np.abs(values[values != 0]), initial=12), 1e-30)
            lower = 0.
            for _ in range(60):
                gain = (lower + upper) / 2
                clipped = np.clip(gain * values, -12, 12)
                if clipped @ clipped < self.target_energy:
                    lower = gain
                else:
                    upper = gain
        restored = self.reference.copy()
        restored[self.missing] = np.clip(gain * values, -12, 12)
        return restored.astype(np.float32)


def _precise_packet_error(residuals):
    groups = [np.mean(residual[..., :4 * count].reshape(19, 4, -1, 4)**2, axis=-1)
              for residual, count in zip(residuals, PRECISE_PACKETS)]
    squared = np.concatenate(groups, axis=-1)
    # Two arbitrary packets may be damaged in each block.
    third_largest = np.partition(squared, -3, axis=-1)[..., -3]
    return np.sqrt(third_largest.max(axis=1))


def _packet_weights(residuals, sigmas, floor, scale):
    probabilities = []
    log_odds = []
    scales = []
    for residual, sigma in zip(residuals, sigmas):
        squares = np.sum(residual.reshape(*residual.shape[:-1], -1, 4)**2, axis=-1)
        narrow = np.hypot(sigma[::4], floor)
        wide = np.hypot(sigma[::4], 0.22)
        odds = (np.log(5.0) + 4 * np.log(wide / narrow)
                - 0.5 * squares * (narrow**-2 - wide**-2))
        log_odds.append(odds)
        probabilities.append(1 / (1 + np.exp(-np.clip(odds, -65, 65))))
        scales.append((narrow, wide))

    if floor <= 0.004:
        # Condition the precise packets on exactly two damaged packets per block.
        groups = [odds[..., :precise].reshape(19, 4, -1)
                  for odds, precise in zip(log_odds, PRECISE_PACKETS)]
        clean_odds = np.concatenate(groups, axis=-1)
        first, second = np.triu_indices(clean_odds.shape[-1], k=1)
        pair_log_probability = -clean_odds[..., first] - clean_odds[..., second]
        pair_weight = np.exp(pair_log_probability - pair_log_probability.max(axis=-1, keepdims=True))
        pair_weight /= pair_weight.sum(axis=-1, keepdims=True)
        membership = np.eye(clean_odds.shape[-1])[first] + np.eye(clean_odds.shape[-1])[second]
        clean_probability = np.clip(1 - pair_weight @ membership, 0, 1)
        split = np.cumsum([group.shape[-1] for group in groups[:-1]])
        for probability, precise, clean in zip(
            probabilities, PRECISE_PACKETS, np.split(clean_probability, split, axis=-1)
        ):
            probability[..., :precise] = clean.reshape(probability.shape[:2] + (precise,))

    return [scale * np.repeat(np.sqrt(prob / narrow**2 + (1 - prob) / wide**2), 4, axis=-1)
            for prob, (narrow, wide) in zip(probabilities, scales)]


class Receiver:
    def __init__(self):
        self.excluded = _excluded_frequencies()
        self.response = _response_matrices()
        self.predictor = np.zeros((19, 800))
        phase = np.arange(16, 65)[:, None] * (2 * np.pi * np.arange(800) / 800)
        self.predictor_basis = np.concatenate((np.cos(phase), np.sin(phase))).T / 20
        self.predictor_covariance = None
        self.contact = None
        self.epoch = 0

    def recover(self, module, received, indices, side, sigma):
        features = [
            PatchFeatures(embedder, coords, _double(offset), _double(module.channel_embeds))
            for embedder, coords, offset in zip(module.patch_embedding_list, indices, module.scale_embeds)
        ]
        observations = [words[0].astype(np.float64) for words in side]
        limit, loading = CONTACT_RANGES[tuple(map(len, indices))]
        contact_prior = np.broadcast_to([0., loading / 2], (19, 4, 2)).copy()
        if self.epoch % 4 and self.contact is not None:
            contact_prior = 0.62 * self.contact + 0.38 * contact_prior
        contact = contact_prior.copy()
        leads = [Lead(samples, self.excluded, self.response) for samples in received[0]]

        history = None
        if self.predictor_covariance is not None:
            history_factors = np.stack([cholesky(cov, lower=True, check_finite=False)
                                        for cov in self.predictor_covariance]) / PRECISION_SCALE
            history_response = self.predictor_basis @ history_factors
            history = np.zeros(history_factors.shape[:2])
        history_correction = np.zeros_like(self.predictor)
        next_covariances = []
        next_history_cross = []
        history_constraint = None

        # Fit moderate residuals before asking the low-noise packets for precision.
        schedule = (
            (.120, .035, .18), (.085, .018, .24), (.060, .012, .35), (.045, .008, .5),
            (.033, .005, .6), (.025, .004, .8), (.019, .003, 1.), (.014, .002, 1.),
            (.011, .001, 1.), (.009, .001, 1.), (.007, .001, 1.), (.005, .001, 1.),
            (.004, .001, 1.), (.003, .0007, 1.),
            (.002, .0005, 1.), (.001, .0003, 1.), (.00035, .0001, 1.),
            (.00010, .00002, 1.), (.000030, .000005, 1.),
            (.000008, .000001, 1.), (.000002, .0000001, 1.), (0., .00000001, 1.),
        )
        # Repeat a stage only for leads whose precise packets still disagree.
        retry = {
            .019: (.055, 2),
            .009: (.024, 3),
            .004: (.011, 3),
            .001: (.004, 3),
            .00010: (.0006, 3),
        }
        schedule = [(stage, repeat > 0) for stage in schedule
                    for repeat in range(1 + retry.get(stage[0], (None, 0))[1])]
        retry_needed = False
        for iteration, ((floor, damping, energy_weight), repeated) in enumerate(schedule):
            if repeated and not retry_needed:
                continue
            retry_needed = floor in retry
            use_history = history is not None and floor <= .000030
            last = iteration == len(schedule) - 1
            auxiliary = [lead.auxiliary(contact[c]) for c, lead in enumerate(leads)]
            waveforms = (np.stack([waveform.ravel() for waveform, _ in auxiliary])
                         - self.predictor - history_correction)
            spectral_floor = max(.025, floor * 5.) if floor > .000002 else .0001
            predictions, jacobians = zip(*(feature.evaluate(waveforms, spectral_floor)
                                           for feature in features))
            if floor <= .000002:
                # Use the instrument's float32 forward values at the final fit.
                with torch.no_grad():
                    encoded = module(torch.from_numpy(waveforms[None].astype(np.float32)))
                predictions = [values.numpy()[0][..., coords] for values, coords in zip(encoded, indices)]
            residuals = [observed - predicted for observed, predicted in zip(observations, predictions)]
            channels = range(len(leads))
            if repeated:
                channels = np.flatnonzero(_precise_packet_error(residuals) > retry[floor][0])
                retry_needed = len(channels) > 0
                if not retry_needed:
                    continue
            scale = max(floor, PRECISION_SCALE)
            weights = _packet_weights(residuals, sigma, floor, scale)
            steps = []
            gains = []
            for c in channels:
                lead = leads[c]
                history_jacobian = -history_response[c] if use_history else None
                matrix, rhs = lead.linearize(
                    c, contact[c], auxiliary[c][1], jacobians, weights, residuals, history_jacobian
                )
                transition = None
                if last:
                    projection = self.predictor_basis[lead.missing].T @ lead.basis
                    transition = np.zeros((projection.shape[0], matrix.shape[1]))
                    transition[:, :lead.modes] = .19 * projection
                    if use_history:
                        transition[:, lead.modes + 8:] = .62 * history_factors[c]
                step, covariance, history_gain = lead.step(
                    matrix, rhs, contact[c], contact_prior[c], scale, damping, energy_weight,
                    history[c] if use_history else None,
                    history_factors[c] if use_history else None,
                    transition,
                )
                steps.append(step)
                if use_history:
                    gains.append(history_gain)
                if last:
                    next_covariances.append(covariance)
                    if use_history:
                        next_history_cross.append(transition @ history_gain)
            if use_history:
                # The predictor has zero channel mean. Condition the independently
                # linearized lead updates on that shared equality.
                history_constraint = sum(factor @ gain[-factor.shape[0]:]
                                         for factor, gain in zip(history_factors, gains))
                unconstrained = history + np.stack([step[-history.shape[1]:] for step in steps])
                mean_error = (history_factors @ unconstrained[..., None]).sum(axis=0)[:, 0]
                constraint_factor = cho_factor(history_constraint, check_finite=False)
                multiplier = cho_solve(constraint_factor, mean_error, check_finite=False)
                steps = [step - gain @ multiplier for step, gain in zip(steps, gains)]
            for c, step in zip(channels, steps):
                lead = leads[c]
                voltage_step = step[:lead.modes]
                contact_step = step[lead.modes:lead.modes + 8].reshape(4, 2)
                largest = max(np.max(np.abs(lead.basis @ voltage_step)) / 1.1,
                              np.max(np.abs(contact_step)) / 0.15, 1.)
                lead.coefficients += voltage_step / largest
                contact[c] += contact_step / largest
                contact[c] = np.clip(contact[c], [-1.4 * limit, -0.04], [1.4 * limit, loading + 0.04])
                if use_history:
                    history[c] += step[lead.modes + 8:] / largest
            if use_history:
                history_correction = (history_response @ history[..., None])[..., 0]

        restored = np.stack([lead.finish() for lead in leads])[None]
        band = np.fft.rfft(restored[0].astype(np.float64), axis=-1)
        band[:, :16] = 0
        band[:, 65:] = 0
        band -= band.mean(axis=0)
        history_correction -= history_correction.mean(axis=0)
        self.predictor = (0.62 * (self.predictor + history_correction)
                          + 0.19 * np.fft.irfft(band, n=800, axis=-1))
        covariances = np.stack(next_covariances)
        covariances = (1 - 2 / 19) * covariances + covariances.mean(axis=0) / 19
        if history_constraint is not None:
            cross = np.stack(next_history_cross)
            cross -= cross.mean(axis=0)
            for c, row in enumerate(cross):
                sensitivity = cho_solve(constraint_factor, row.T, check_finite=False)
                covariances[c] -= PRECISION_SCALE**2 * (row @ sensitivity)
        # Account for rounding and the hard-resolved voltage modes.
        covariances += np.eye(covariances.shape[-1]) * 9e-14
        self.predictor_covariance = 0.5 * (covariances + covariances.swapaxes(-1, -2))
        self.contact = contact
        self.epoch += 1
        return restored
