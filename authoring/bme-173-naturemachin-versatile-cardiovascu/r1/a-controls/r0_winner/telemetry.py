"""Exact smoothing for the recorder's pair-dependent observations."""

import numpy as np


def _logsumexp(values, axis):
    """Reduce a scratch array in place, including all-impossible slices."""
    peak = values.max(axis=axis, keepdims=True)
    offset = np.maximum(peak, -np.finfo(values.dtype).max)
    values -= offset
    np.exp(values, out=values)
    with np.errstate(divide='ignore'):
        return np.log(values.sum(axis=axis)) + offset.squeeze(axis)


def _apertures(packet):
    """Project each preset, contact and candidate through each phase's aperture."""
    samples = np.arange(64) - packet['delay'][..., None]
    raw = np.take_along_axis(
        packet['atlas'][None, None], samples[:, :, None].clip(0, 63), axis=-1)
    raw *= packet['gain'][:, :, None, :, None]
    raw *= ((samples >= 0) & (samples < 64))[:, :, None]

    left = packet['index'][:, None, None, None, :, :]
    raw = raw[None]
    exposed = (np.take_along_axis(raw, left, axis=-1)
               + np.take_along_axis(raw, left + 1, axis=-1)) * 0.5
    phases, presets, modes, candidates, channels, samples_per_channel = exposed.shape
    return exposed.reshape(phases, presets, modes * candidates,
                           channels * samples_per_channel)


class _Observation:
    def __init__(self, aperture, covariance, tap, burst):
        self.factor = np.linalg.cholesky(covariance)
        self.raw = np.linalg.solve(self.factor[:, None], aperture.transpose(0, 2, 1)[None])
        self.current = 1 - tap
        self.tap = tap
        self.raw_penalty = 0.5 * np.square(self.raw).sum(axis=-2)
        self.blend_penalty = (
            self.raw_penalty[..., :, None] * tap**2
            + self.raw_penalty[..., None, :] * self.current**2
            + (self.raw.swapaxes(-1, -2) @ self.raw) * (tap * self.current)
        )
        with np.errstate(divide='ignore'):
            self.log_weight = np.log(np.stack((1 - burst, burst)))
        self.log_weight -= np.log(np.diagonal(self.factor, axis1=-2, axis2=-1)).sum(
            axis=-1)[:, None]

    def likelihood(self, y, first):
        # Expand the whitened squared residual using projections on raw buffers.
        # The same whitened observation is used for both sides of each blend.
        whitened = np.linalg.solve(self.factor, y.T[None])
        projection = whitened.transpose(0, 2, 1)[:, None] @ self.raw
        projection = projection.transpose(0, 2, 1, 3)
        base = self.log_weight[:, None, None, :] - (
            0.5 * np.square(whitened).sum(axis=1))[:, :, None, None]
        if first:
            density = projection + base - self.raw_penalty[:, None]
        else:
            density = (projection[..., :, None] * self.tap
                       + (projection * self.current + base)[..., None, :]
                       - self.blend_penalty[:, None])
        return np.logaddexp(density[0], density[1])


def infer_mass(packet):
    """Marginalize fixed preset, contact mode and age for every acquired beat."""
    episodes, beats, _ = packet['y'].shape
    presets = len(packet['prior'])
    modes, ages = packet['hazard'].shape[1:]
    candidates = len(packet['init'])
    states = modes * candidates
    mode_states = np.arange(states).reshape(modes, candidates)

    aperture = _apertures(packet)
    observations = [
        _Observation(aperture[phase], packet['cov'][phase],
                     np.repeat(packet['tap'][phase], candidates),
                     np.repeat(packet['burstprob'][phase], candidates))
        for phase in range(4)
    ]

    with np.errstate(divide='ignore'):
        initial = (np.log(packet['prior'])[:, None, None]
                   + np.log(packet['entry'])[None, :, None]
                   + np.log(packet['init'])[None, None, :])
        cardio = np.tile(np.log(packet['cardio']), (1, modes, modes))
        change = np.repeat(np.repeat(np.log(packet['change']), candidates, axis=1),
                           candidates, axis=2)
        end = np.log(packet['hazard'])[..., None]
        persist = np.log1p(-packet['hazard'][..., :-1, None])

    mass = np.empty((episodes, beats, candidates), dtype=np.float64)
    for start in range(0, episodes, 32):
        stop = min(start + 32, episodes)
        y = packet['y'][start:stop]
        batch = len(y)
        forward = np.full((beats, batch, presets, modes, ages, candidates), -np.inf)
        first = observations[0].likelihood(y[:, 0], first=True)
        forward[0, ..., 0, :] = first.reshape(batch, presets, modes, candidates) + initial
        forward[0] -= forward[0].max(axis=(1, 2, 3, 4), keepdims=True)

        edges = []
        for t in range(1, beats):
            phase = t % 4
            edge = observations[phase].likelihood(y[:, t], first=False)
            edge += cardio[phase]
            same_mode = edge[..., mode_states[:, :, None], mode_states[:, None, :]]
            edge += change[phase]
            edges.append((edge, same_mode))

            previous = forward[t - 1]
            ended = _logsumexp(previous + end[phase], axis=-2).reshape(batch, presets, states)
            new_contact = _logsumexp(edge + ended[..., None], axis=-2)
            current = forward[t]
            current[..., 0, :] = new_contact.reshape(batch, presets, modes, candidates)
            if ages > 1:
                stayed = previous[..., :-1, :] + persist[phase]
                current[..., 1:, :] = _logsumexp(
                    same_mode[:, :, :, None] + stayed[..., None], axis=-2)
            current -= current.max(axis=(1, 2, 3, 4), keepdims=True)

        backward = np.zeros_like(forward[0])
        for t in range(beats - 1, -1, -1):
            marginal = _logsumexp(
                (forward[t] + backward).reshape(batch, -1, candidates), axis=1)
            marginal -= marginal.max(axis=-1, keepdims=True)
            np.exp(marginal, out=marginal)
            mass[start:stop, t] = marginal / marginal.sum(axis=-1, keepdims=True)
            if t == 0:
                break

            phase = t % 4
            edge, same_mode = edges.pop()
            after_end = backward[..., 0, :].reshape(batch, presets, states)
            future = _logsumexp(edge + after_end[..., None, :], axis=-1)
            previous = future.reshape(batch, presets, modes, 1, candidates) + end[phase]
            if ages > 1:
                stayed = _logsumexp(
                    same_mode[:, :, :, None] + backward[..., 1:, None, :], axis=-1)
                np.logaddexp(previous[..., :-1, :], stayed + persist[phase],
                             out=previous[..., :-1, :])
            backward = previous
            backward -= backward.max(axis=(1, 2, 3, 4), keepdims=True)
    return mass
