"""Causal switching Gaussian filter for the mobile acquisition model."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import ThreadpoolController
import torch

from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias


class PacketFilter:
    members = 32

    def __init__(self, record):
        self.sites = len(record["xyz"])
        self.modes = len(record["freq"])
        self.neural = self.modes - 2
        self.length = record["y"].shape[-1]
        self.offsets = int(record["gap"][0]) + 1
        self.oscillators = 2 * self.modes
        self.state_size = self.oscillators + self.sites + 2
        self.baseline = slice(self.oscillators, self.oscillators + self.sites)
        self.rng = np.random.default_rng(9173)
        self.threads = ThreadpoolController()
        self.kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
        self.kernel.coeff.copy_(torch.tensor(record["coeff"]))

        angles = 2 * np.pi * record["freq"] / 200
        cos, sin = np.cos(angles), np.sin(angles)
        rotation = np.zeros((self.oscillators, self.oscillators))
        rotation[0::2, 0::2] = np.diag(cos * record["decay"])
        rotation[1::2, 1::2] = np.diag(cos * record["decay"])
        rotation[1::2, 0::2] = np.diag(sin * record["decay"])
        rotation[0::2, 1::2] = np.diag(-sin * record["decay"])
        innovation = np.sqrt(1 - record["decay"] ** 2).repeat(2)

        # Columns parameterize the incoming state and independent oscillator
        # innovations. Include the oscillator state at the next gate's start.
        self.rhythms = np.zeros((self.length + 1, self.oscillators,
                                self.state_size + self.length * self.oscillators))
        self.rhythms[0, :, :self.oscillators] = np.eye(self.oscillators)
        for sample in range(1, self.length + 1):
            self.rhythms[sample] = rotation @ self.rhythms[sample - 1]
            start = self.state_size + (sample - 1) * self.oscillators
            self.rhythms[sample, :, start:start + self.oscillators] = np.diag(innovation)

        self.probability = None

    def _predict(self, used, renewal, retention, clock_retention, motion_retention):
        """Interact the previous label-conditioned endpoint distributions."""
        labels = np.r_[used, self.sites]
        shape = (self.offsets, len(labels))
        if self.probability is None:
            mean = np.zeros((*shape, self.state_size))
            covariance = np.eye(self.state_size)
            covariance[self.baseline, self.baseline] = 0
            residual = self._ensemble_noise(self.state_size)
            return (np.broadcast_to(renewal, shape) / self.offsets, mean,
                    np.broadcast_to(covariance, (*shape, *covariance.shape)), residual)

        weights = self.probability[:, labels]
        retained = self._retained(weights, retention, clock_retention)
        renewal_rates = np.ones(self.sites + 1)
        renewal_rates[labels] = 1 - retention
        renewed = (self.probability.sum(axis=0) @ renewal_rates) * renewal / self.offsets
        prior = retained + renewed

        # Work about the global endpoint mean to keep the second-moment update
        # accurate even after a large, well-observed voltage excursion.
        centered = self.means - self.end_mean
        first_moment = self.probability[..., None] * centered
        mean = self._interact(first_moment, labels, renewal, renewal_rates, retention,
                              clock_retention) / prior[..., None]
        second_moment = (self.covariances + centered[..., :, None]
                         * centered[..., None, :]) * self.probability[..., None, None]
        covariance = self._interact(second_moment, labels, renewal, renewal_rates, retention,
                                    clock_retention) / prior[..., None, None]
        covariance -= mean[..., :, None] * mean[..., None, :]
        standardized = solve_triangular(self.end_root, self.residual, lower=True,
                                        check_finite=False)
        mean += self.end_mean
        mean[..., -2:] *= motion_retention
        return prior, mean, covariance, standardized

    @staticmethod
    def _retained(values, retention, clock_retention):
        return retention * (clock_retention * values
                            + (1 - clock_retention) * values.mean(axis=0))

    def _interact(self, moment, labels, renewal, renewal_rates, retention, clock_retention):
        available = moment[:, labels]
        renewal_shape = (-1,) + (1,) * (moment.ndim - 2)
        from_renewal = (moment.sum(axis=0) * renewal_rates.reshape(renewal_shape)).sum(axis=0)
        return (self._retained(available, retention, clock_retention)
                + renewal.reshape(renewal_shape) * from_renewal / self.offsets)

    def _ensemble_noise(self, dimension):
        draws = self.rng.standard_normal((dimension, self.members))
        draws -= draws.mean(axis=1, keepdims=True)
        return draws * np.sqrt(self.members / (self.members - 1))

    @staticmethod
    def _root(covariance):
        symmetric = (covariance + covariance.T) * 0.5
        symmetric.flat[::len(symmetric) + 1] += 1e-12
        return cholesky(symmetric, lower=True, check_finite=False)

    def _operators(self, record, leads):
        """Build clean, measurement and endpoint operators before adding contact."""
        field = self.kernel.lead_field(record["cap"], record["poles"])
        propagation = np.column_stack((field, record["ocular"])) * record["amp"][0]
        alpha = record["dynamics"][0]
        first = self.rhythms[:-1, ::2]
        size = first.shape[-1]
        voltages = (leads @ propagation) @ first
        # Drive is indexed by electrode, time, component.
        voltages[..., self.state_size - 2:self.state_size] += (
            leads @ record["drive"].transpose(1, 0, 2))

        lead_baseline = np.zeros((len(leads), size))
        lead_baseline[:, self.baseline] = leads
        measurement = np.empty_like(voltages)
        for sample, voltage in enumerate(voltages):
            measurement[sample] = voltage - lead_baseline
            lead_baseline = alpha * lead_baseline + (1 - alpha) * voltage

        memory_weights = (1 - alpha) * alpha ** np.arange(self.length - 1, -1, -1)
        terminal = np.zeros((self.state_size, size))
        terminal[:self.oscillators] = self.rhythms[-1]
        terminal[self.baseline] = propagation @ (memory_weights @ first.reshape(
            self.length, -1)).reshape(self.modes, size)
        terminal[self.baseline, self.baseline] = alpha**self.length * np.eye(self.sites)
        terminal[self.baseline, self.state_size - 2:self.state_size] += (
            np.einsum("t,ctw->cw", memory_weights, record["drive"]))
        terminal[-2:, self.state_size - 2:self.state_size] = np.eye(2)

        clean = (first[:, :self.neural] * record["amp"][0, :self.neural, None]).reshape(
            self.length * self.neural, size)
        return measurement.reshape(-1, size), np.vstack((clean, terminal)), memory_weights

    def recover(self, record, field):
        with self.threads.limit(limits=1, user_api="blas"):
            return self._recover(record, field)

    def _recover(self, record, field):
        leads = record["leads"][0]
        used = np.flatnonzero(np.any(leads != 0, axis=0))
        fault_probability, strength, correlation = record["fault"]
        renewal = np.r_[np.full(len(used), fault_probability / len(used)),
                        1 - fault_probability]
        alpha, motion, retention, clock = record["dynamics"]
        prior, predicted, incoming_cov, standardized = self._predict(
            used, renewal, retention, clock, motion)
        state = self.state_size
        measurement, joint, memory_weights = self._operators(record, leads)
        measurement_state = measurement[:, :state].copy()
        joint_state = joint[:, :state].copy()
        measurement_process = measurement[:, state:].copy()
        joint_process = joint[:, state:].copy()
        process_cov = measurement_process @ measurement_process.T
        noise_std = np.tile(record["sigma"][0], self.length)
        process_cov.flat[::len(process_cov) + 1] += noise_std ** 2
        process_cross = joint_process @ measurement_process.T
        end_process = joint_process[-state:] @ joint_process[-state:].T

        predicted_state = predicted.transpose(0, 2, 1)
        measurement_mean = measurement_state @ predicted_state
        joint_mean = joint_state @ predicted_state

        lead_count = len(leads)
        lead_indices, slots = np.nonzero(
            (np.arange(lead_count)[:, None] < lead_count // 2)
            | (np.arange(self.length)[None, :] < self.length - self.offsets + 1))
        in_burst = lead_indices >= lead_count // 2
        observed = record["y"][0, lead_indices, slots]
        times = np.arange(self.length)
        distance = times[:, None] - times
        contact_root = cholesky(strength**2 * correlation**np.abs(distance),
                                lower=True, check_finite=False)
        contact_trace = (np.eye(self.length) - (1 - alpha)
                         * np.tril(alpha**np.maximum(distance - 1, 0), -1)) @ contact_root
        contact_end = memory_weights @ contact_root
        used_rows = self.oscillators + used
        contact_leads = leads[lead_indices[:, None], used].T

        predictive_cov = incoming_cov.copy()
        if self.probability is not None:
            predictive_cov[..., -2:, :] *= motion
            predictive_cov[..., :, -2:] *= motion
            predictive_cov[..., -2:, -2:] += (1 - motion**2) * np.eye(2)

        log_weight = np.log(prior)
        means = np.empty((self.offsets, len(renewal), len(joint)))
        end_covariances = np.empty((*prior.shape, state, state))
        clean_state = joint_state[:-state]
        end_state = joint_state[-state:]
        factors = []
        for offset in range(self.offsets):
            samples = slots + offset * in_burst
            rows = lead_count * samples + lead_indices
            site_response = contact_leads[:, :, None] * contact_trace[samples]
            design = measurement_state[rows]
            state_cross = predictive_cov[offset] @ design.T
            covariance = design @ state_cross + process_cov[np.ix_(rows, rows)]
            covariance[:-1] += site_response @ site_response.transpose(0, 2, 1)
            end_cross = end_state @ state_cross + process_cross[-state:, rows]
            end_cross[np.arange(len(used)), used_rows] += site_response @ contact_end
            end_cov = ((end_state @ predictive_cov[offset]) @ end_state.T + end_process)
            end_cov[np.arange(len(used)), used_rows, used_rows] += contact_end @ contact_end

            factor = np.linalg.cholesky(covariance)
            rhs = np.concatenate((
                (observed[:, None] - measurement_mean[offset, rows]).T[..., None],
                end_cross.transpose(0, 2, 1),
            ), axis=2)
            whitened = np.stack([
                solve_triangular(root, block, lower=True, check_finite=False)
                for root, block in zip(factor, rhs)
            ])
            error = whitened[..., 0]
            end_gain = whitened[..., 1:].transpose(0, 2, 1)
            inverse_error = np.stack([
                solve_triangular(root, vector, lower=True, trans="T", check_finite=False)
                for root, vector in zip(factor, error)
            ])[..., None]
            clean_correction = (clean_state @ (state_cross @ inverse_error)
                                + process_cross[:-state, rows] @ inverse_error)
            log_weight[offset] -= np.log(factor.diagonal(axis1=-2, axis2=-1)).sum(axis=1)
            log_weight[offset] -= 0.5 * np.sum(error**2, axis=1)
            means[offset] = joint_mean[offset].T
            means[offset, :, :-state] += clean_correction[..., 0]
            means[offset, :, -state:] += (end_gain @ error[..., None])[..., 0]
            end_covariances[offset] = (
                end_cov - end_gain @ end_gain.transpose(0, 2, 1))
            factors.append((rows, factor, state_cross, end_gain, site_response))

        probability = np.exp(log_weight - log_weight.max())
        probability /= probability.sum()
        mean = probability.ravel() @ means.reshape(-1, len(joint))
        centered = means - mean
        endpoint = centered[..., -state:]
        weighted = (endpoint * np.sqrt(probability[..., None])).reshape(-1, state)
        total_cov = (weighted.T @ weighted + (
            probability.ravel() @ end_covariances.reshape(-1, state * state)
        ).reshape(state, state))
        self.end_root = self._root(total_cov)
        self.end_mean = mean[-state:]

        # Stratify component draws and keep each continuous residual attached to
        # its member across gates. Center the draws at the exact mixture mean.
        quantiles = (self.rng.permutation(self.members) + self.rng.random(self.members)) / self.members
        cdf = np.cumsum(probability.ravel())
        cdf[-1] = 1.0
        offsets, contacts = np.divmod(np.searchsorted(cdf, quantiles), len(renewal))
        deviations = centered[offsets, contacts].T.copy()
        process_random = self._ensemble_noise(measurement_process.shape[1])
        motion_random = self._ensemble_noise(2)
        contact_random = self._ensemble_noise(self.length)
        lead_random = noise_std[:, None] * self._ensemble_noise(len(measurement))
        for member, (offset, contact) in enumerate(zip(offsets, contacts)):
            rows, factor, state_cross, end_gain, site_response = factors[offset]
            if self.probability is None:
                residual = standardized[:, member].copy()
                residual[self.baseline] = 0
            else:
                residual = self._root(incoming_cov[offset, contact]) @ standardized[:, member]
                residual[-2:] *= motion
                residual[-2:] += np.sqrt(1 - motion**2) * motion_random[:, member]
            process = process_random[:, member]
            obs_noise = (measurement_state[rows] @ residual
                         + measurement_process[rows] @ process + lead_random[rows, member])
            joint_noise = joint_state @ residual + joint_process @ process
            if contact < len(used):
                artifact = contact_random[:, member]
                obs_noise += site_response[contact] @ artifact
                joint_noise[len(joint) - state + used_rows[contact]] += contact_end @ artifact
            whitened_noise = solve_triangular(factor[contact], obs_noise, lower=True,
                                              check_finite=False)
            inverse_noise = solve_triangular(factor[contact], whitened_noise, lower=True,
                                            trans="T", check_finite=False)
            joint_noise[:-state] -= (
                clean_state @ (state_cross[contact] @ inverse_noise)
                + process_cross[:-state, rows] @ inverse_noise)
            joint_noise[-state:] -= end_gain[contact] @ whitened_noise
            deviations[:, member] += joint_noise

        deviations -= deviations.mean(axis=1, keepdims=True)
        self.residual = deviations[-state:].copy()
        self.probability = np.zeros((self.offsets, self.sites + 1))
        self.means = np.zeros((*self.probability.shape, state))
        self.covariances = np.zeros((*self.probability.shape, state, state))
        labels = np.r_[used, self.sites]
        self.probability[:, labels] = probability
        self.means[:, labels] = means[..., -state:]
        self.covariances[:, labels] = end_covariances

        clean_mean = mean[:-state].reshape(self.length, self.neural)
        clean_noise = deviations[:-state].T.reshape(self.members, self.length, self.neural)
        wave = field @ (clean_mean + clean_noise).transpose(0, 2, 1)
        # A common scale per scalp vector preserves the calibrated field space.
        peak = 15 - 1e-12
        wave *= peak / np.maximum(peak, np.max(np.abs(wave), axis=1, keepdims=True))
        return wave, probability.sum(axis=1)[None], self.probability.sum(axis=0)[None]
