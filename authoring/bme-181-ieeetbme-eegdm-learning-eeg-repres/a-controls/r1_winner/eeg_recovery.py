"""Gaussian measurements and episode smoothing for the offline EEG codec."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp


def _sample_design(spec):
    waveform = np.einsum("ckd,ki->cid", spec["B"], spec["basis"])
    neural = np.einsum("bvcr,rid->bvcid", spec["mix"], waveform)
    neural *= spec["gain"][None, :, None, None, None]
    delayed = np.zeros_like(neural)
    samples = waveform.shape[1]
    for contact, delays in enumerate(spec["delay"]):
        for view, delay in enumerate(delays):
            if abs(delay) < samples:
                delayed[contact, view, :, max(delay, 0):samples + min(delay, 0)] = (
                    neural[contact, view, :, max(-delay, 0):samples - max(delay, 0)]
                )

    artifact = np.einsum("vcir,brs->bvcis", spec["artifact"], spec["color"])
    return np.concatenate((delayed, artifact), axis=-1)


def _whitened_patterns(spec, views=None):
    """Whiten each observed stream using the actual gaps between its samples."""
    design = _sample_design(spec)
    for pattern in np.unique(spec["pattern"]):
        patches = np.flatnonzero(spec["pattern"] == pattern)
        rows = []
        readings = []
        for view, channel in np.ndindex(spec["sigma"].shape):
            valid = np.flatnonzero(spec["masks"][pattern, view, channel])
            if not valid.size:
                continue
            correlation = spec["rho"][view, channel] ** np.diff(valid)
            scale = spec["sigma"][view, channel] * np.sqrt(
                np.r_[1.0, (1.0 - correlation) * (1.0 + correlation)]
            )
            block = design[:, view, channel][:, valid]
            block[:, 1:] -= correlation[:, None] * block[:, :-1]
            rows.append(block / scale[:, None])
            if views is not None:
                data = views[patches, view, channel][:, valid]
                data[:, 1:] -= correlation * data[:, :-1]
                readings.append(data / scale)
        if rows:
            yield patches, np.concatenate(rows, axis=1), (
                None if views is None else np.concatenate(readings, axis=1)
            )


def encode_source(spec, views):
    """Store the four contact-specific design transposes times whitened data."""
    # The squared whitened data norm is common to all hypotheses.
    code = np.zeros((len(views), 512), dtype=np.float64)
    for patches, design, observed in _whitened_patterns(spec, views):
        projected = (observed @ design).transpose(1, 0, 2)
        code[patches, :64] = projected.reshape(len(patches), 64)
    return code


def _observation_information(spec, code, x, q, transform):
    """Combine the target and source likelihoods in standardized state coordinates."""
    p = len(x)
    d = spec["B"].shape[-1]
    projection = spec["B"].reshape(-1, d)
    target = x.reshape(p, -1) @ projection
    gram = np.zeros((p, 4, 16, 16))
    for patches, design, _ in _whitened_patterns(spec):
        gram[patches] = design.swapaxes(-1, -2) @ design

    relay_sign = np.ones((2, 16))
    relay_sign[1, :d] = -1
    signed_gram = gram[:, :, None] * relay_sign[None, None, :, :, None]
    signed_gram *= relay_sign[None, None, :, None, :]
    signed_vector = code[:, :64].reshape(p, 4, 1, 16) * relay_sign
    signed_gram[..., :d, :d] += q / (1.0 - q) * np.eye(d)
    signed_vector[..., :d] += (np.sqrt(q) / (1.0 - q)) * target[:, None, None]

    mapping = transform[None, :, None, None]
    transpose = mapping.swapaxes(-1, -2)
    precision = (transpose @ signed_gram[:, None]) @ mapping
    vector = (transpose @ signed_vector[:, None, ..., None])[..., 0]
    reference = (0.5 / (1.0 - q)) * np.sum(target * target, axis=-1)
    return projection, precision.reshape(p, 32, 16, 16), vector.reshape(p, 32, 16), reference


def _transpose(matrix):
    return matrix.swapaxes(-1, -2)


def _column(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _filter_episodes(precision, vector, reference, drift):
    """Filter every feasible observed interval, batching start times and labels."""
    patches, labels, size = vector.shape
    identity = np.eye(size)
    transition = np.broadcast_to(drift[:, :, None], (4, 4, 2, 4, size, size))
    transition = transition.reshape(labels, 4, size, size)
    innovation = identity - transition @ _transpose(transition)
    filtered = []
    scores = []
    links = []
    for offset in range(min(5, patches)):
        count = patches - offset
        information = precision[offset:]
        observation = vector[offset:]
        if offset == 0:
            prediction = np.zeros_like(observation)
            root = identity
        else:
            mean, covariance = filtered[-1]
            dynamics = transition[:, offset - 1]
            prediction = _column(dynamics, mean[:count])
            propagated = dynamics @ covariance[:count]
            predicted_cov = innovation[:, offset - 1] + propagated @ _transpose(dynamics)
            predicted_cov = (predicted_cov + _transpose(predicted_cov)) * 0.5
            gain = _transpose(np.linalg.solve(predicted_cov, propagated))
            links.append((gain, prediction, predicted_cov))
            root = np.linalg.cholesky(predicted_cov)

        # In prior-whitened coordinates the updated precision is I + R.T J R.
        update = _transpose(root) @ (information @ root)
        chol = np.linalg.cholesky(identity + (update + _transpose(update)) * 0.5)
        inverse_chol = np.linalg.solve(chol, np.broadcast_to(identity, chol.shape))
        factor = root @ _transpose(inverse_chol)
        predicted_information = _column(information, prediction)
        standardized = _column(_transpose(factor), observation - predicted_information)
        mean = prediction + _column(factor, standardized)
        covariance = factor @ _transpose(factor)
        filtered.append((mean, covariance))

        log_likelihood = np.sum(
            prediction * (observation - 0.5 * predicted_information)
            + 0.5 * standardized * standardized, axis=-1
        )
        log_likelihood -= np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
        log_likelihood -= reference[offset:, None]
        if scores:
            log_likelihood += scores[-1][:count]
        scores.append(log_likelihood)
    return filtered, links, scores


class _ClockSmoother:
    """Forward and backward messages at episode starts and renewal boundaries."""

    def __init__(self, spec):
        shape = (4, 4, 2, 5, 5)
        a, b, e, i, j = np.indices(shape).reshape(5, -1)
        self.label = np.ravel_multi_index((a, b, e), shape[:3])
        self.length = np.minimum(i, j) + 1
        initial = (spec["start"][a, b] * spec["relay"][a, b, e]
                   * spec["duration"][0, a, b, i] * spec["duration"][1, b, a, j])
        with np.errstate(divide="ignore"):
            self.initial = np.log(initial)

        renewing = np.flatnonzero((i == 0) | (j == 0))
        end_index = np.full(a.size, -1, dtype=int)
        end_index[renewing] = np.arange(renewing.size)
        self.boundaries = []
        for length in range(1, 6):
            start = np.flatnonzero(self.length == length)
            elapsed = length - 1
            at_end = np.ravel_multi_index(
                (a[start], b[start], e[start], i[start] - elapsed, j[start] - elapsed), shape
            )
            end = end_index[at_end]
            self.boundaries.append((start, end))

        A, B, E, I, J = a, b, e, i, j
        a, b, e, i, j = (item[renewing, None] for item in (a, b, e, i, j))
        neural = np.where(
            i == 0,
            spec["jump"][0, a, b, A] * spec["duration"][0, A, b, I],
            (A == a) & (I == i - 1),
        )
        contact = np.where(
            j == 0,
            spec["jump"][1, b, a, B] * spec["duration"][1, B, a, J],
            (B == b) & (J == j - 1),
        )
        flip = spec["flip"][a, b, B]
        relay = np.where(j == 0, np.where(E == e, 1.0 - flip, flip), E == e)
        probability = neural * contact * relay
        self.old, self.new = np.nonzero(probability)
        self.log_transition = np.log(probability[self.old, self.new])
        self.transition_shape = probability.shape

    def smooth(self, scores):
        patches = len(scores[0])
        ends, starts = self.transition_shape
        self.start_forward = np.full((patches, starts), -np.inf)
        self.end_forward = np.full((patches - 1, ends), -np.inf)
        self.start_backward = np.full_like(self.start_forward, -np.inf)
        end_backward = np.full_like(self.end_forward, -np.inf)
        self.start_forward[0] = self.initial

        for end_patch in range(patches - 1):
            end_message = self.end_forward[end_patch]
            for offset, (start, end) in enumerate(self.boundaries[:end_patch + 1]):
                p = end_patch - offset
                message = self.start_forward[p, start] + scores[offset][p, self.label[start]]
                end_message[end] = np.logaddexp(end_message[end], message)
            np.logaddexp.at(self.start_forward[end_patch + 1], self.new,
                            end_message[self.old] + self.log_transition)

        for p in range(patches - 1, -1, -1):
            remaining = patches - p
            # An episode reaching the horizon contributes its observed prefix.
            terminal = self.length >= remaining
            if remaining <= 5:
                self.start_backward[p, terminal] = scores[remaining - 1][p, self.label[terminal]]
            for offset, (start, end) in enumerate(self.boundaries[:remaining - 1]):
                self.start_backward[p, start] = (
                    scores[offset][p, self.label[start]] + end_backward[p + offset, end]
                )
            if p:
                np.logaddexp.at(end_backward[p - 1], self.old,
                                self.log_transition + self.start_backward[p, self.new])

        self.log_normalizer = logsumexp(self.initial + self.start_backward[0])
        return np.exp(self.start_forward + self.start_backward - self.log_normalizer)

    def reset_cross_moment(self, scores, first, last, mean):
        """Pair terminal and initial means across independent Gaussian resets."""
        patches, d = mean.shape
        cross = np.empty((patches - 1, d, d))
        for boundary in range(patches - 1):
            end_message = self.end_forward[boundary]
            before = np.zeros((self.transition_shape[0], d))
            for offset, (start, end) in enumerate(self.boundaries[:boundary + 1]):
                p = boundary - offset
                labels = self.label[start]
                log_mass = self.start_forward[p, start] + scores[offset][p, labels]
                log_weight = np.full_like(log_mass, -np.inf)
                np.subtract(log_mass, end_message[end], out=log_weight,
                            where=np.isfinite(end_message[end]))
                before[end] += np.exp(log_weight)[:, None] * (last[offset][p, labels] - mean[boundary])
            p = boundary + 1
            lengths = np.minimum(self.length, patches - p)
            after = np.empty((self.transition_shape[1], d))
            for offset, segment_first in enumerate(first[:patches - p]):
                keep = lengths == offset + 1
                after[keep] = segment_first[p, self.label[keep]] - mean[p]

            log_mass = (end_message[self.old] + self.log_transition
                        + self.start_backward[p, self.new] - self.log_normalizer)
            pair_mass = csr_matrix(
                (np.exp(log_mass), (self.old, self.new)), shape=self.transition_shape
            )
            cross[boundary] = before.T @ (pair_mass @ after)
        return cross


def _continuous_moments(transform, clocks, start_weight, filtered, links, scores):
    """Mix smoothed Gaussian moments, including covariances across renewals."""
    patches = len(start_weight)
    d = transform.shape[-1]
    source = np.repeat(transform, 8, axis=0)
    history = []
    first, last = [], []
    mean = np.zeros((patches, d))
    lengths = clocks.length.reshape(32, 25)[0]
    for offset, (end_mean, end_cov) in enumerate(filtered):
        count = patches - offset
        length = offset + 1
        weights = start_weight[:count].reshape(count, 32, 25)
        mass = weights[..., lengths == length].sum(axis=-1)
        mass[-1] = weights[-1][:, lengths >= length].sum(axis=-1)

        state_mean, state_cov = end_mean, end_cov
        last.append(_column(source, end_mean[..., :d]))
        following = None
        for k in range(offset, -1, -1):
            smoothed_mean = _column(source, state_mean[..., :d])
            smoothed_cov = source @ state_cov[..., :d, :d] @ _transpose(source)
            mean[k:k + count] += np.einsum("pl,pld->pd", mass, smoothed_mean)
            history.append((k, mass, smoothed_mean, smoothed_cov, following))
            if k:
                gain, prediction, predicted_cov = (item[:count] for item in links[k - 1])
                filtered_mean, filtered_cov = (item[:count] for item in filtered[k - 1])
                cross_state = gain @ state_cov
                cross = source @ cross_state[..., :d, :d] @ _transpose(source)
                following = (smoothed_mean, cross)
                state_mean = filtered_mean + _column(gain, state_mean - prediction)
                state_cov = filtered_cov + gain @ (state_cov - predicted_cov) @ _transpose(gain)
        first.append(smoothed_mean)

    covariance = np.zeros((patches, d, d))
    lag = clocks.reset_cross_moment(scores, first, last, mean)
    for k, mass, smoothed_mean, smoothed_cov, following in history:
        count = len(mass)
        center = smoothed_mean - mean[k:k + count, None]
        covariance[k:k + count] += (
            np.einsum("pl,plij->pij", mass, smoothed_cov)
            + np.einsum("pl,pli,plj->pij", mass, center, center)
        )
        if following is not None:
            next_mean, cross = following
            next_center = next_mean - mean[k + 1:k + count + 1, None]
            lag[k:k + count] += (
                np.einsum("pl,plij->pij", mass, cross)
                + np.einsum("pl,pli,plj->pij", mass, center, next_center)
            )
    return mean, (covariance + _transpose(covariance)) * 0.5, lag


def condition_target(spec, code, x, q):
    cholesky = np.linalg.cholesky(spec["prior"])
    d = cholesky.shape[-1]
    transform = np.broadcast_to(np.eye(16), (4, 16, 16)).copy()
    transform[:, :d, :d] = cholesky
    projection, precision, vector, reference = _observation_information(
        spec, code, x, q, transform
    )
    filtered, links, scores = _filter_episodes(precision, vector, reference, spec["drift"])
    clocks = _ClockSmoother(spec)
    start_weight = clocks.smooth(scores)
    mean, covariance, lag = _continuous_moments(
        cholesky, clocks, start_weight, filtered, links, scores
    )

    patches = len(x)
    countdown = np.zeros((patches, 5, 5))
    start_countdowns = start_weight.reshape(patches, 32, 5, 5).sum(axis=1)
    for offset in range(min(5, patches)):
        countdown[offset:, :5 - offset, :5 - offset] += (
            start_countdowns[:patches - offset, offset:, offset:]
        )
    clean = (mean @ projection.T).reshape(x.shape)
    return (x - np.sqrt(q) * clean) / np.sqrt(1.0 - q), (covariance, lag, countdown)
