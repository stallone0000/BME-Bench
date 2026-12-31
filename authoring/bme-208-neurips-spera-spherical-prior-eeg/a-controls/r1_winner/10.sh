python3 - <<'PY'
from pathlib import Path
p=Path('eeg/recovery.py')
s=p.read_text()
start=s.index('        if self.probability is None:')
end=s.index('    @staticmethod\n    def _root',start)
s=s[:start]+'''        if self.probability is None:
            mean = np.zeros((*shape, self.state_size))
            covariance = np.eye(self.state_size)
            covariance[self.baseline, self.baseline] = 0
            residual = self.rng.standard_normal((self.state_size, self.pairs))
            return (np.broadcast_to(renewal, shape) / self.offsets, mean,
                    np.broadcast_to(covariance, (*shape, *covariance.shape)), residual)

        weights = self.probability[:, labels]
        retained = self._retained(weights, retention, clock_retention)
        renewed = (1 - retention * weights.sum()) * renewal / self.offsets
        prior = retained + renewed

        centered = self.means - self.end_mean
        first_moment = self.probability[..., None] * centered
        mean = self._interact(first_moment, labels, renewal, retention,
                              clock_retention) / prior[..., None]
        second_moment = (self.covariances + centered[..., :, None]
                         * centered[..., None, :]) * self.probability[..., None, None]
        covariance = self._interact(second_moment, labels, renewal, retention,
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

    def _interact(self, moment, labels, renewal, retention, clock_retention):
        available = moment[:, labels]
        from_renewal = (moment.sum(axis=(0, 1)) - retention * available.sum(axis=(0, 1)))
        renewal_shape = (-1,) + (1,) * (moment.ndim - 2)
        return (self._retained(available, retention, clock_retention)
                + renewal.reshape(renewal_shape) * from_renewal / self.offsets)

'''+s[end:]
start=s.index('        prior, predicted, root, residual')
s=s[:start]+'''        prior, predicted, incoming_cov, standardized = self._predict(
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
        end_covariances = np.empty((*probability_shape(prior), state, state))
        factors = []
        for offset in range(self.offsets):
            samples = slots + offset * in_burst
            rows = lead_count * samples + lead_indices
            site_response = contact_leads[:, :, None] * contact_trace[samples]
            design = measurement_state[rows]
            state_cross = predictive_cov[offset] @ design.T
            covariance = design @ state_cross + process_cov[np.ix_(rows, rows)]
            covariance[:-1] += site_response @ site_response.transpose(0, 2, 1)
            cross = joint_state @ state_cross + process_cross[:, rows]
            cross[np.arange(len(used)), len(joint) - state + used_rows] += (
                site_response @ contact_end)
            end_cov = ((joint_state[-state:] @ predictive_cov[offset])
                       @ joint_state[-state:].T + end_process)
            end_cov[np.arange(len(used)), used_rows, used_rows] += contact_end @ contact_end

            factor = np.linalg.cholesky(covariance)
            rhs = np.concatenate((
                (observed[:, None] - measurement_mean[offset, rows]).T[..., None],
                cross.transpose(0, 2, 1),
            ), axis=2)
            whitened = np.stack([
                solve_triangular(root, block, lower=True, check_finite=False)
                for root, block in zip(factor, rhs)
            ])
            error = whitened[..., 0]
            gain = whitened[..., 1:].transpose(0, 2, 1)
            log_weight[offset] -= np.log(factor.diagonal(axis1=-2, axis2=-1)).sum(axis=1)
            log_weight[offset] -= 0.5 * np.sum(error**2, axis=1)
            means[offset] = joint_mean[offset].T + (gain @ error[..., None])[..., 0]
            end_covariances[offset] = (
                end_cov - gain[:, -state:] @ gain[:, -state:].transpose(0, 2, 1))
            factors.append((rows, factor, gain, site_response))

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
        # its member across gates. Pairing signs gives the exact mixture mean.
        quantiles = (self.rng.permutation(self.pairs) + self.rng.random(self.pairs)) / self.pairs
        cdf = np.cumsum(probability.ravel())
        cdf[-1] = 1.0
        offsets, contacts = np.divmod(np.searchsorted(cdf, quantiles), len(renewal))
        deviations = centered[offsets, contacts].T.copy()
        process_random = self.rng.standard_normal((measurement_process.shape[1], self.pairs))
        motion_random = self.rng.standard_normal((2, self.pairs))
        contact_random = self.rng.standard_normal((self.length, self.pairs))
        lead_random = noise_std[:, None] * self.rng.standard_normal(
            (len(measurement), self.pairs))
        for member, (offset, contact) in enumerate(zip(offsets, contacts)):
            rows, factor, gain, site_response = factors[offset]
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
            clean_noise = joint_state @ residual + joint_process @ process
            if contact < len(used):
                artifact = contact_random[:, member]
                obs_noise += site_response[contact] @ artifact
                clean_noise[len(joint) - state + used_rows[contact]] += contact_end @ artifact
            deviations[:, member] += clean_noise - gain[contact] @ solve_triangular(
                factor[contact], obs_noise, lower=True, check_finite=False)

        self.residual = deviations[-state:].copy()
        self.probability = np.zeros((self.offsets, self.sites + 1))
        self.means = np.zeros((*self.probability.shape, state))
        self.covariances = np.zeros((*self.probability.shape, state, state))
        labels = np.r_[used, self.sites]
        self.probability[:, labels] = probability
        self.means[:, labels] = means[..., -state:]
        self.covariances[:, labels] = end_covariances

        clean_mean = mean[:-state].reshape(self.length, self.neural)
        clean_noise = deviations[:-state].T.reshape(self.pairs, self.length, self.neural)
        wave = field @ np.concatenate((clean_mean + clean_noise,
                                       clean_mean - clean_noise)).transpose(0, 2, 1)
        # A common scale per scalp vector preserves the calibrated field space.
        peak = 15 - 1e-12
        wave *= peak / np.maximum(peak, np.max(np.abs(wave), axis=1, keepdims=True))
        return wave, probability.sum(axis=1)[None], self.probability.sum(axis=0)[None]
'''
s=s.replace('*probability_shape(prior)', '*prior.shape')
p.write_text(s)
PY
