"""Forward filtering and traffic forecasting for the calibrated device."""

import numpy as np


def log_probability(values):
    with np.errstate(divide='ignore'):
        return np.log(values)


class SampledLikelihood:
    """Two Gaussian densities with their burst weights."""

    def __init__(self, means, covariance, burst):
        self.whitening = np.linalg.inv(np.linalg.cholesky(covariance))
        self.means = means[None] @ self.whitening.transpose(0, 2, 1)
        self.offset = log_probability(burst) + np.log(
            np.diagonal(self.whitening, axis1=1, axis2=2)
        ).sum(axis=1)[:, None]
        self.intercept = self.offset - 0.5 * np.sum(self.means ** 2, axis=-1)

    def __call__(self, observations, *, direct=False):
        whitened = observations[None] @ self.whitening.transpose(0, 2, 1)
        if direct:
            residual = whitened[:, :, None, :] - self.means[:, None, :, :]
            return self.offset[:, None, :] - 0.5 * np.sum(residual ** 2, axis=-1)
        return (
            whitened @ self.means.transpose(0, 2, 1)
            + self.intercept[:, None, :]
            - 0.5 * np.sum(whitened ** 2, axis=-1, keepdims=True)
        )


class FrameLaw:
    def __init__(self, packet, phase, waveform, raw, d, g, k):
        self.k_count, self.r_count = waveform.shape[:2]
        self.capacity = packet['capacity']
        self.buffer_count = len(d)
        self.age_count = packet['hazard'].shape[-1]
        self.group_count = self.buffer_count // self.k_count
        self.latent_count = self.r_count * self.capacity

        self.hazard = packet['hazard'][phase, d, :]
        cardio = packet['cardio'][phase]
        self.exit_weight = (
            packet['change'][phase, d[:, None], d[None, :]]
            * packet['switch'][phase, d[None, :], g[:, None], g[None, :]]
            * cardio[k[:, None], k[None, :]]
        )

        # Each buffer has a contact, preset and morphology. Only a stay
        # preserves contact and preset, while every exit resets age.
        group = np.arange(self.buffer_count) // self.k_count
        can_stay = np.any(self.hazard[:, :-1] < 1, axis=1)
        stay = (
            (group[:, None] == group)
            * can_stay[:, None]
            * cardio[k[:, None], k[None, :]]
        )
        old, new = np.nonzero((self.exit_weight > 0) | (stay > 0))
        edge_index = np.full_like(self.exit_weight, -1, dtype=np.intp)
        edge_index[old, new] = np.arange(len(old))
        self.exit_edges = self.exit_weight[old, new] > 0
        self.exit_old, self.exit_new = old[self.exit_edges], new[self.exit_edges]
        self.exit_factor = self.exit_weight[self.exit_old, self.exit_new]
        self.stay_edges = stay[old, new] > 0
        stay_old, stay_new = old[self.stay_edges], new[self.stay_edges]
        self.stay_group = group[stay_old]
        self.stay_old, self.stay_new = k[stay_old], k[stay_new]
        self.stay_factor = cardio[self.stay_old, self.stay_new]

        self.transition = self._state_transition(stay)
        self.dest_states, self.source_states = np.nonzero(self.transition.T)
        self.dest_buffers = self.dest_states // self.age_count
        self.source_edges = edge_index[self.source_states // self.age_count, self.dest_buffers]
        self.log_transitions = np.log(self.transition[self.source_states, self.dest_states])
        self.reached_states, self.reduction_starts = np.unique(
            self.dest_states, return_index=True
        )

        endpoints = packet['index'][phase][None]
        apertures = 0.5 * (
            np.take_along_axis(raw, endpoints, axis=-1)
            + np.take_along_axis(raw, endpoints + 1, axis=-1)
        )
        apertures = apertures.reshape(self.buffer_count, -1)
        fraction = packet['tap'][phase, d[new], None]
        blended = (1 - fraction) * apertures[new] + fraction * apertures[old]
        burst = packet['burstprob'][phase, d]
        burst = np.stack((1 - burst, burst))
        covariance = packet['cov'][phase]
        self.sampled = SampledLikelihood(blended, covariance, burst[:, new])
        if phase == 0:
            self.initial_sampled = SampledLikelihood(apertures, covariance, burst)

        projections = np.abs(np.einsum('jn,krn->krj', packet['gates'][phase], waveform))
        deposit = np.minimum(
            self.capacity - 1,
            np.floor(packet['sensitivity'][phase, d, None, None] * projections[k])
        ).astype(np.intp)
        running = np.arange(self.capacity)[None, None, :, None] + np.cumsum(
            deposit[:, :, None, :], axis=-1
        )
        pulses = running // self.capacity
        bits = np.diff(pulses, axis=-1, prepend=0).reshape(
            self.buffer_count, self.latent_count, 4
        )
        self.high = pulses[..., -1] >= packet['alarm']
        self.outgoing = running[..., -1] % self.capacity
        # With deposits fixed, incoming and outgoing charges are permutations.
        self.incoming = np.argsort(self.outgoing, axis=-1)
        self.report_log = self._report_table(packet['link'][phase], bits)
        self.report = np.exp(self.report_log)

    def _state_transition(self, stay):
        count = self.buffer_count
        ages = self.age_count
        matrix = np.zeros((count, ages, count, ages))
        matrix[:, :, :, 0] = self.hazard[:, :, None] * self.exit_weight[:, None, :]
        for age in range(ages - 1):
            matrix[:, age, :, age + 1] = (1 - self.hazard[:, age, None]) * stay
        return matrix.reshape(count * ages, count * ages)

    def _report_table(self, link, bits):
        # Four ternary reports fit in a small table for each burst value.
        reports = np.arange(81)[:, None] // (3 ** np.arange(4)) % 3
        log_link = log_probability(link)
        table = np.zeros((2, 81, self.buffer_count, self.latent_count))
        for gate in range(4):
            table += log_link[:, bits[None, :, :, gate], reports[:, None, None, gate]]
        return table

    def forecast(self, following):
        """Extend a first-hit law by one frame, expressed at its source state."""
        shifted = np.take_along_axis(
            following, self.outgoing[:, None, :, :, None], axis=3
        )
        arrival = np.empty((*shifted.shape[:-1], shifted.shape[-1] + 1))
        arrival[..., 0] = self.high[:, None]
        arrival[..., 1:] = shifted * (~self.high[:, None, :, :, None])
        return (self.transition @ arrival.reshape(len(self.transition), -1)).reshape(
            arrival.shape
        )

    def _charge_order(self, weights):
        weights = weights.reshape(
            -1, self.buffer_count, self.age_count, self.r_count, self.capacity
        )
        return np.take_along_axis(weights, self.incoming[None, :, None], axis=-1)

    def advance(self, gaussian, codes, previous, initial):
        """Compute the new unnormalized posterior with batched contractions."""
        gaussian = np.exp(gaussian - gaussian.max(axis=(0, 2), keepdims=True))
        if previous is None:
            likelihood = (
                gaussian[0, :, :, None] * self.report[0, codes]
                + gaussian[1, :, :, None] * self.report[1, codes]
            )
            return self._charge_order(initial[None] * likelihood[:, :, None, :])

        batch = len(codes)
        buffers = self.buffer_count
        ages = self.age_count
        groups = self.group_count
        morphologies = self.k_count
        latent = self.latent_count
        exit_source = (previous * self.hazard[None, :, :, None]).sum(axis=2)
        stay_source = (
            previous[:, :, :-1] * (1 - self.hazard[None, :, :-1, None])
        ).reshape(batch, groups, morphologies, (ages - 1) * latent)

        weights = np.zeros((batch, buffers, ages, latent))
        for u in range(2):
            exit_matrix = np.zeros((batch, buffers, buffers))
            exit_matrix[:, self.exit_new, self.exit_old] = (
                gaussian[u][:, self.exit_edges] * self.exit_factor
            )
            report = self.report[u, codes]
            weights[:, :, 0] += (exit_matrix @ exit_source) * report
            if self.stay_old.size:
                stay_matrix = np.zeros((batch, groups, morphologies, morphologies))
                stay_matrix[:, self.stay_group, self.stay_new, self.stay_old] = (
                    gaussian[u][:, self.stay_edges] * self.stay_factor
                )
                staying = (stay_matrix @ stay_source).reshape(
                    batch, buffers, ages - 1, latent
                )
                weights[:, :, 1:] += staying * report[:, :, None, :]
        return self._charge_order(weights)

    def advance_log(self, gaussian, codes, previous, initial):
        """Filter in log space when density or probability ranges are wide."""
        if previous is None:
            emission = np.logaddexp(
                gaussian[0, :, :, None] + self.report_log[0, codes],
                gaussian[1, :, :, None] + self.report_log[1, codes]
            )
            weights = initial[None] + emission[:, :, None, :]
        else:
            edge = self.source_edges
            dest = self.dest_buffers
            emission = np.logaddexp(
                gaussian[0][:, edge, None] + self.report_log[0, codes][:, dest],
                gaussian[1][:, edge, None] + self.report_log[1, codes][:, dest]
            )
            source = previous.reshape(len(codes), -1, self.latent_count)
            contribution = source[:, self.source_states] + self.log_transitions[:, None]
            contribution += emission
            weights = np.full_like(source, -np.inf)
            weights[:, self.reached_states] = np.logaddexp.reduceat(
                contribution, self.reduction_starts, axis=1
            )
        weights = self._charge_order(weights)
        weights -= np.logaddexp.reduce(weights.reshape(len(codes), -1), axis=1)[
            :, None, None, None, None
        ]
        return weights


class TelemetryFilter:
    def __init__(self, packet, waveform):
        atlas = packet['atlas']
        presets, contacts, channels = packet['gain'].shape
        candidates, probes = waveform.shape[:2]
        d, g, k = np.indices((contacts, presets, candidates)).reshape(3, -1)
        self.output_shape = (contacts, presets, candidates, -1, probes, packet['capacity'])
        raw = np.empty((len(d), channels, 64), dtype=np.float64)
        for c in range(channels):
            source = np.arange(64) - packet['delay'][g, d, c, None]
            raw[:, c] = (
                atlas[k[:, None], c, source.clip(0, 63)]
                * ((0 <= source) & (source < 64))
                * packet['gain'][g, d, c, None]
            )
        self.phases = [FrameLaw(packet, p, waveform, raw, d, g, k) for p in range(4)]

        law = self.phases[0]
        initial = np.zeros((law.buffer_count, law.age_count, probes, law.capacity))
        initial[:, 0, :, 0] = (
            (packet['entry'][d] * packet['prior'][g] * packet['init'][k])[:, None]
            * packet['style']
        )
        self.initial = initial.reshape(law.buffer_count, law.age_count, -1)
        self.initial_log = log_probability(self.initial)
        terminal = np.ones((*initial.shape, 1))
        forecasts = [terminal] * 4
        for _ in range(5):
            forecasts = [
                self.phases[(p + 1) % 4].forecast(forecasts[(p + 1) % 4])
                for p in range(4)
            ]
        self.forecasts = [table.reshape(-1, 6) for table in forecasts]

        self.posterior = None
        self.time = 0
        self.history = []
        self.log_rows = {}
        self.log_normalizer = None

    def _log_step(self, time, y, codes, previous):
        law = self.phases[time % 4]
        likelihood = law.initial_sampled if time == 0 else law.sampled
        return law.advance_log(likelihood(y, direct=True), codes, previous, self.initial_log)

    def _restore_log_rows(self, rows, time, y, codes, posterior):
        # Replay only rows that need the wider range. Previous outputs are
        # committed, and episodes already in log space keep their state.
        for first in range(0, len(rows), 8):
            batch = rows[first:first + 8]
            new = [row for row in batch if row not in self.log_rows]
            if new and time:
                previous = None
                for past, (old_y, old_codes) in enumerate(self.history):
                    previous = self._log_step(past, old_y[new], old_codes[new], previous)
                self.log_rows.update(zip(new, previous))
            previous = np.stack([self.log_rows[row] for row in batch]) if time else None
            weights = self._log_step(time, y[batch], codes[batch], previous)
            self.log_rows.update(zip(batch, weights))
            posterior[batch] = np.exp(weights)

    def step(self, y, symbols):
        time = self.time
        codes = symbols @ np.array([1, 3, 9, 27])
        law = self.phases[time % 4]
        batch = len(y)
        if batch <= 4 or len(self.log_rows) == batch:
            posterior = np.empty((
                batch, law.buffer_count, law.age_count, law.r_count, law.capacity
            ))
            log_rows = np.arange(batch)
        else:
            likelihood = law.initial_sampled if time == 0 else law.sampled
            posterior = law.advance(likelihood(y), codes, self.posterior, self.initial)
            sums = posterior.reshape(batch, -1).sum(axis=1)
            # A succession of small normalizers can amplify an underflowed
            # tail even when every individual frame could be normalized.
            if time == 0:
                self.log_normalizer = np.zeros(batch)
            self.log_normalizer += log_probability(sums)
            usable = (sums > 1e-200) & (self.log_normalizer > -640)
            if self.log_rows:
                usable[list(self.log_rows)] = False
            log_rows = np.flatnonzero(~usable)
            posterior /= np.where(usable, sums, 1)[:, None, None, None, None]
        self._restore_log_rows(log_rows, time, y, codes, posterior)
        if len(self.log_rows) < batch:
            self.history.append((y.copy(), codes))
        else:
            self.history.clear()
        self.time += 1
        self.posterior = posterior.reshape(batch, law.buffer_count, law.age_count, -1)

        # Both outputs own their data so the next frame cannot change them.
        mass = posterior.reshape(batch, *self.output_shape).sum(axis=(1, 2, 4))
        risk = posterior.reshape(batch, -1) @ self.forecasts[time % 4]
        mass /= mass.sum(axis=(1, 2, 3), keepdims=True)
        risk /= risk.sum(axis=1, keepdims=True)
        return mass, risk
