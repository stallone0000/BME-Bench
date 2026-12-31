sed -i '/^        raise NotImplementedError$/c\        import numpy as np\n\n        with torch.no_grad():\n            coords = torch.as_tensor(np.concatenate((xyz, poles)), device=self.coeff.device)\n            block = self(coords[None])[0, :len(xyz), len(xyz):].double().cpu().numpy()\n        return (block - block.mean(axis=0)) / block.std(axis=0)' eeg/spatial.py
sed -i '/^        raise NotImplementedError$/c\        from .recovery import PacketFilter\n\n        if int(record["index"][0]) == 0:\n            self._packet_filter = PacketFilter(record)\n        return self._packet_filter.recover(record, field)' eeg/encoder.py
cat > eeg/recovery.py <<'PY'
"""Causal switching Gaussian filter for the mobile acquisition model."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import ThreadpoolController
import torch

from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias


class PacketFilter:
    # The other half of the ensemble uses the opposite residuals.
    pairs = 16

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
            root = np.eye(self.state_size)
            root[self.baseline, self.baseline] = 0
            residual = root @ self.rng.standard_normal((self.state_size, self.pairs))
            return np.broadcast_to(renewal, shape) / self.offsets, mean, root, residual

        weights = self.probability[:, labels]
        retained = retention * (
            clock_retention * weights + (1 - clock_retention) * weights.mean(axis=0)
        )
        momentum = self.probability[..., None] * self.means
        used_momentum = momentum[:, labels]
        retained_momentum = retention * (
            clock_retention * used_momentum
            + (1 - clock_retention) * used_momentum.mean(axis=0)
        )
        renewed = (1 - retention * weights.sum()) * renewal / self.offsets
        renewed_momentum = (momentum.sum(axis=(0, 1))
                            - retention * used_momentum.sum(axis=(0, 1)))
        prior = retained + renewed
        mean = (retained_momentum + renewal[None, :, None] / self.offsets
                * renewed_momentum) / prior[..., None]

        centered = mean - self.end_mean
        weighted = (centered * np.sqrt(prior[..., None])).reshape(-1, self.state_size)
        # Share the average within-component covariance. The discrete transition
        # contributes the part of the previous spread lost by mixing histories.
        covariance = self.total_cov - weighted.T @ weighted
        root = self._root(covariance)
        residual = root @ solve_triangular(self.end_root, self.residual, lower=True,
                                           check_finite=False)

        mean[..., -2:] *= motion_retention
        residual[-2:] *= motion_retention
        residual[-2:] += np.sqrt(1 - motion_retention**2) * self.rng.standard_normal(
            (2, self.pairs))
        covariance[-2:, :] *= motion_retention
        covariance[:, -2:] *= motion_retention
        covariance[-2:, -2:] += (1 - motion_retention**2) * np.eye(2)
        return prior, mean, self._root(covariance), residual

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
            memory_weights @ record["drive"].transpose(0, 2, 1)[..., None])[..., 0, 0]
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
        prior, predicted, root, residual = self._predict(used, renewal, retention,
                                                         clock, motion)
        measurement, joint, memory_weights = self._operators(record, leads)
        state = self.state_size
        lead_count = len(leads)
        predicted_state = predicted.transpose(0, 2, 1)
        measurement_mean = measurement[:, :state] @ predicted_state
        joint_mean = joint[:, :state] @ predicted_state

        measurement_root = measurement.copy()
        measurement_root[:, :state] = measurement[:, :state] @ root
        joint_root = joint.copy()
        joint_root[:, :state] = joint[:, :state] @ root
        measurement_cov = measurement_root @ measurement_root.T
        measurement_cov.flat[::len(measurement_cov) + 1] += np.tile(
            record["sigma"][0] ** 2, self.length)
        cross_cov = joint_root @ measurement_root.T
        end_cov = joint_root[-state:] @ joint_root[-state:].T

        simulation = np.vstack((residual, self.rng.standard_normal(
            (measurement.shape[1] - state, self.pairs))))
        joint_noise = joint @ simulation
        measurement_noise = measurement @ simulation + (
            np.tile(record["sigma"][0], self.length)[:, None]
            * self.rng.standard_normal((len(measurement), self.pairs)))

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
        log_weight = np.log(prior)
        means = np.empty((self.offsets, len(renewal), len(joint)))
        corrections = []
        within = []

        for offset in range(self.offsets):
            samples = slots + offset * in_burst
            rows = lead_count * samples + lead_indices
            factor = cholesky(measurement_cov[np.ix_(rows, rows)], lower=True,
                              check_finite=False)
            contact_obs = contact_leads[:, :, None] * contact_trace[samples]
            # A single triangular solve whitens the residuals, cross-covariances
            # and all rank-L contact updates for this alignment.
            whitened = solve_triangular(factor, np.column_stack((
                observed[:, None] - measurement_mean[offset, rows],
                cross_cov[:, rows].T,
                contact_obs.transpose(1, 0, 2).reshape(len(rows), -1),
                measurement_noise[rows],
            )), lower=True, check_finite=False)
            error = whitened[:, :len(renewal)]
            gain = whitened[:, len(renewal):len(renewal) + len(joint)].T
            fault_design = whitened[:, len(renewal) + len(joint):-self.pairs].reshape(
                len(rows), len(used), self.length).transpose(1, 0, 2).copy()
            noise = whitened[:, -self.pairs:]

            normal = fault_design.transpose(0, 2, 1) @ fault_design
            normal += np.eye(self.length)
            log_det = np.linalg.slogdet(normal)[1]
            inverse = np.linalg.inv(normal)
            fault_error = (fault_design.transpose(0, 2, 1) @
                           error[:, :-1].T[..., None])
            fault_estimate = inverse @ fault_error

            log_weight[offset] -= (np.log(factor.diagonal()).sum()
                                   + 0.5 * np.sum(error**2, axis=0))
            log_weight[offset, :-1] += 0.5 * (
                (fault_estimate * fault_error).sum(axis=(1, 2)) - log_det)

            adjustment = -(gain @ fault_design)
            adjustment[np.arange(len(used)), len(joint) - state + used_rows] += contact_end
            means[offset] = joint_mean[offset].T + (gain @ error).T
            means[offset, :-1] += (adjustment @ fault_estimate)[..., 0]
            end_adjustment = adjustment[:, -state:]
            within.append((
                end_cov - gain[-state:] @ gain[-state:].T,
                (end_adjustment @ inverse) @ end_adjustment.transpose(0, 2, 1),
            ))
            corrections.append((joint_noise - gain @ noise, adjustment, inverse,
                                fault_design.transpose(0, 2, 1) @ noise))

        probability = np.exp(log_weight - log_weight.max())
        probability /= probability.sum()
        mean = probability.ravel() @ means.reshape(-1, len(joint))
        centered = means - mean
        endpoint = centered[..., -state:]
        weighted = (endpoint * np.sqrt(probability[..., None])).reshape(-1, state)
        self.total_cov = weighted.T @ weighted
        for weights, (base, added) in zip(probability, within):
            self.total_cov += weights.sum() * base
            self.total_cov += (weights[:-1] @ added.reshape(len(used), -1)).reshape(
                state, state)
        self.end_root = self._root(self.total_cov)
        self.end_mean = mean[-state:]
        self.probability = np.zeros((self.offsets, self.sites + 1))
        self.means = np.zeros((*self.probability.shape, state))
        labels = np.r_[used, self.sites]
        self.probability[:, labels] = probability
        self.means[:, labels] = means[..., -state:]

        # Stratify the mixture draws, with a fresh permutation so each member
        # keeps its continuous state even when the discrete weights change.
        quantiles = (self.rng.permutation(self.pairs) + self.rng.random(self.pairs)) / self.pairs
        cdf = np.cumsum(probability.ravel())
        cdf[-1] = 1.0
        offsets, contacts = np.divmod(np.searchsorted(cdf, quantiles), len(renewal))
        deviations = centered[offsets, contacts].T.copy()
        contact_noise = self.rng.standard_normal((self.length, self.pairs))
        for offset, (noise, adjustment, inverse, whitened_noise) in enumerate(corrections):
            members = np.flatnonzero(offsets == offset)
            deviations[:, members] += noise[:, members]
            faulty = members[contacts[members] < len(used)]
            e = contacts[faulty]
            innovations = contact_noise[:, faulty].T - whitened_noise[e, :, faulty]
            deviations[:, faulty] += (
                adjustment[e] @ (inverse[e] @ innovations[..., None]))[..., 0].T
        self.residual = deviations[-state:].copy()

        clean_mean = mean[:-state].reshape(self.length, self.neural)
        clean_noise = deviations[:-state].T.reshape(self.pairs, self.length, self.neural)
        wave = field @ np.concatenate((clean_mean + clean_noise,
                                       clean_mean - clean_noise)).transpose(0, 2, 1)
        # A common scale per scalp vector preserves the calibrated field space.
        wave *= 15 / np.maximum(15, np.max(np.abs(wave), axis=1, keepdims=True))
        return wave, probability.sum(axis=1)[None], self.probability.sum(axis=0)[None]
PY
