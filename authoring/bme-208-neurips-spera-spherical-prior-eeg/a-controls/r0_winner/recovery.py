"""Gaussian state-space inference for the split-bank acquisition model."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.linalg.lapack import dpotrf, dtrtrs
from scipy.special import softmax
from threadpoolctl import threadpool_limits


_PATH_DRAWS = 16


class GateFactor(NamedTuple):
    # Canonical Gaussian parameters on the two boundary states, for each
    # offset/contact pair. The inter-boundary transition is included.
    left: np.ndarray
    right: np.ndarray
    cross: np.ndarray
    h_left: np.ndarray
    h_right: np.ndarray
    constant: np.ndarray

    def select(self, indices):
        return GateFactor(*(item[indices] for item in self))

    def reverse(self):
        return GateFactor(
            self.right, self.left, self.cross.swapaxes(-1, -2),
            self.h_right, self.h_left, self.constant,
        )


def _symmetric(a):
    return (a + a.swapaxes(-1, -2)) * 0.5


def _whiten_batch(precision, rhs):
    """Return L^-1 rhs and the half log determinant for precision = L L^T."""
    # Use contiguous Fortran-order slices so LAPACK can work in place.
    roots = precision.transpose(0, 2, 1).copy().transpose(0, 2, 1)
    white = rhs.transpose(0, 2, 1).copy().transpose(0, 2, 1)
    for root, target in zip(roots, white):
        _, info = dpotrf(root, lower=True, clean=False, overwrite_a=True)
        if info != 0:
            raise np.linalg.LinAlgError("Gate precision is not positive definite")
        dtrtrs(root, target, lower=True, overwrite_b=True)
    half_logdet = np.log(np.diagonal(roots, axis1=-2, axis2=-1)).sum(axis=-1)
    return white, half_logdet


def _eliminate(factor, message):
    """Integrate out the left boundary against an incoming Gaussian."""
    precision = factor.left + message[0]
    linear = factor.h_left + message[1]
    rhs = np.concatenate((factor.cross, linear[..., None]), axis=-1)
    white, half_logdet = _whiten_batch(precision, rhs)
    gram = white.swapaxes(-1, -2) @ white
    right = _symmetric(factor.right - gram[..., :-1, :-1])
    h_right = factor.h_right - gram[..., :-1, -1]
    return right, h_right, factor.constant + 0.5 * gram[..., -1, -1] - half_logdet


def _distribution(precision, linear, constant, moments=False):
    white, half_logdet = _whiten_batch(precision, linear[..., None])
    log_weight = constant + 0.5 * np.sum(white[..., 0]**2, axis=-1) - half_logdet
    probabilities = softmax(log_weight)
    if not moments:
        return probabilities
    cov = _symmetric(np.linalg.inv(precision))
    mean = (cov @ linear[..., None])[..., 0]
    average = probabilities @ mean
    centered = mean - average
    covariance = np.einsum("h,hij->ij", probabilities, cov)
    covariance += (centered.T * probabilities) @ centered
    return probabilities, average, _symmetric(covariance)


class Dynamics:
    """Common transition and Gaussian bridge within a gate."""

    def __init__(self, record):
        _, leads, length = record["y"].shape
        gap = int(record["gap"][0])
        self.length = length
        self.gap = gap
        self.n_modes = len(record["freq"])
        self.size = 2 * self.n_modes

        time = np.arange(length + 1)
        decay = record["decay"]
        angles = time[:, None] * (2 * np.pi / 200 * record["freq"])
        power = decay ** time[:, None]
        variance = -np.expm1(time[:, None] * (2 * np.log(decay)))
        sine = np.sin(angles)
        cosine = np.cos(angles)
        transition = np.zeros((self.size, self.size))
        real = np.arange(0, self.size, 2)
        imag = real + 1
        transition[real, real] = transition[imag, imag] = power[-1] * cosine[-1]
        transition[real, imag] = -power[-1] * sine[-1]
        transition[imag, real] = power[-1] * sine[-1]
        inv_variance = 1 / np.repeat(variance[-1], 2)
        precision_cross = -transition.T * inv_variance
        self.transition_precision = (
            -precision_cross @ transition, np.diag(inv_variance), precision_cross,
        )

        # First-component means conditional on the first sample in this gate
        # and the first sample in the next (a virtual sample for the last gate).
        ratio = variance[:-1] * power[:0:-1] / variance[-1]
        first = power[:-1] * variance[:0:-1] / variance[-1]
        self.boundary = np.zeros((length, self.n_modes, 2 * self.size))
        modes = np.arange(self.n_modes)
        self.boundary[:, modes, real] = first * cosine[:-1]
        self.boundary[:, modes, imag] = -first * sine[:-1]
        self.boundary[:, modes, self.size + real] = ratio * cosine[:0:-1]
        self.boundary[:, modes, self.size + imag] = ratio * sine[:0:-1]

        t = time[:-1, None]
        u = time[None, :-1]
        delta = np.abs(t - u)
        self.bridge = (
            variance[np.minimum(t, u)] * power[delta] * cosine[delta]
            * variance[length - np.maximum(t, u)] / variance[-1]
        )
        self.bridge_root = np.linalg.cholesky(self.bridge[1:, 1:].transpose(2, 0, 1))

        _, artifact_scale, persistence = record["fault"]
        self.artifact_cov = artifact_scale**2 * persistence**delta
        self.artifact_root = cholesky(self.artifact_cov, lower=True)

        long_leads = leads // 2
        indices = np.arange(leads * length).reshape(leads, length)
        self.indices = [
            np.concatenate((indices[:long_leads].ravel(),
                            indices[long_leads:, d:d + length - gap].ravel()))
            for d in range(gap + 1)
        ]
        self.stored = np.concatenate((indices[:long_leads].ravel(),
                                      indices[long_leads:, :length - gap].ravel()))


class Gate:
    """Observation law for one gate, with the offset in the sample index."""

    def __init__(self, model, record, field, b):
        self.model = model
        leads = record["leads"][b]
        self.sites = np.flatnonzero(np.any(leads != 0, axis=0))
        self.signs = np.column_stack((leads[:, self.sites], np.zeros(len(leads))))
        self.mixing = (leads @ field) * record["amp"][b]
        self.clean = field[:, :-2] * record["amp"][b, :-2]
        self.y = record["y"][b].ravel()[model.stored]
        self.noise = np.repeat(record["sigma"][b], model.length)[model.stored]
        length = model.length
        mixing = self.mixing
        pairwise = mixing[:, None, :] * mixing[None, :, :]
        self.covariance = (
            pairwise @ model.bridge.reshape(length**2, model.n_modes).T
        ).reshape(len(leads), len(leads), length, length).transpose(0, 2, 1, 3)
        self.covariance = self.covariance.reshape(len(leads)*length, -1)
        self.design = np.einsum("mk,tkd->mtd", mixing, model.boundary).reshape(
            len(leads) * length, 2 * model.size
        )

    def observations(self, offset):
        idx = self.model.indices[offset]
        lead, time = np.divmod(idx, self.model.length)
        cov = self.covariance[np.ix_(idx, idx)]
        cov.flat[::len(idx) + 1] += self.noise**2
        return lead, time, cov, self.design[idx]

    def factors(self, event_probability):
        model = self.model
        n_contacts = len(self.sites)
        log_prior = np.full(n_contacts + 1, np.log(event_probability / n_contacts))
        log_prior[-1] = np.log1p(-event_probability)
        grams = []
        constants = []
        for d in range(model.gap + 1):
            lead, time, cov, design = self.observations(d)
            root = cholesky(cov, lower=True, overwrite_a=True, check_finite=False)
            target = np.column_stack((design, self.y))
            white = solve_triangular(root, target, lower=True, check_finite=False)
            gram = white.T @ white
            logdet_root = np.log(root.diagonal()).sum()
            artifact = (
                self.signs[lead, None, :n_contacts]
                * model.artifact_root[time, :, None]
            )
            artifact = solve_triangular(
                root, artifact.reshape(len(lead), -1), lower=True, check_finite=False,
            ).reshape(len(lead), model.length, n_contacts).transpose(2, 1, 0)
            small = artifact @ artifact.transpose(0, 2, 1)
            small += np.eye(model.length)
            projection, fault_logdet = _whiten_batch(small, artifact @ white)
            fault_grams = gram - projection.transpose(0, 2, 1) @ projection
            grams.extend([*fault_grams, gram])
            constants.extend(log_prior - logdet_root - np.r_[fault_logdet, 0.0])

        gram = _symmetric(np.asarray(grams))
        size = model.size
        left, right, cross = model.transition_precision
        return GateFactor(
            gram[:, :size, :size] + left,
            gram[:, size:-1, size:-1] + right,
            gram[:, :size, size:-1] + cross,
            gram[:, :size, -1],
            gram[:, size:-1, -1],
            constants - 0.5 * gram[:, -1, -1],
        )

    def scalp(self, labels, boundary_mean, boundary_noise, rng):
        """Condition Gaussian bridge draws using simulated observations."""
        model = self.model
        length = model.length
        n_draws = len(labels)
        design = model.boundary.reshape(length * model.n_modes, -1)
        mean = (design @ boundary_mean).reshape(length, model.n_modes, n_draws)
        noise = (design @ boundary_noise).reshape(length, model.n_modes, n_draws)
        bridge_white = rng.standard_normal((model.n_modes, length - 1, n_draws))
        noise[1:] += (model.bridge_root @ bridge_white).transpose(1, 0, 2)
        artifact = model.artifact_root @ rng.standard_normal((length, n_draws))
        sensor_noise = self.noise[:, None] * rng.standard_normal((len(self.y), n_draws))

        n_contacts = len(self.sites) + 1
        offsets = labels // n_contacts
        for offset in np.unique(offsets):
            lead, time, covariance, _ = self.observations(offset)
            mixing = self.mixing[lead]
            cross = model.bridge[:, time, :-2] * mixing[None, :, :-2]
            cross = cross.transpose(0, 2, 1).reshape(length * self.clean.shape[1], -1)
            for hypothesis in np.unique(labels[offsets == offset]):
                members = np.flatnonzero(labels == hypothesis)
                sign = self.signs[lead, hypothesis % n_contacts]
                cov = covariance + (sign[:, None] * sign) * model.artifact_cov[np.ix_(time, time)]
                root = cholesky(cov, lower=True, overwrite_a=True, check_finite=False)
                residual = self.y[:, None] - np.einsum("ok,oks->os", mixing, mean[time][:, :, members])
                negative_noise = -np.einsum("ok,oks->os", mixing, noise[time][:, :, members])
                negative_noise -= sensor_noise[:, members] + sign[:, None] * artifact[time][:, members]
                correction = cross @ cho_solve(
                    (root, True), np.column_stack((residual, negative_noise)), check_finite=False,
                )
                correction = correction.reshape(length, self.clean.shape[1], 2 * len(members))
                mean[:, :-2, members] += correction[:, :, :len(members)]
                noise[:, :-2, members] += correction[:, :, len(members):]

        return self.clean @ mean[:, :-2], self.clean @ noise[:, :-2]


def _initial_probabilities(factors, prior, terminal):
    """Use Gaussian projections to pass approximate messages in both directions."""
    identity = prior[0]
    prefix = [prior]
    for factor in factors:
        j, h, c = _eliminate(factor, prefix[-1])
        _, mean, cov = _distribution(j, h, c, moments=True)
        precision = _symmetric(np.linalg.inv(cov))
        prefix.append((precision, precision @ mean))

    suffix = terminal
    probabilities = [None] * len(factors)
    for b in range(len(factors) - 1, -1, -1):
        j, h, c = _eliminate(factors[b].reverse(), suffix)
        probabilities[b] = _distribution(j + prefix[b][0], h + prefix[b][1], c)
        _, mean, cov = _distribution(j + identity, h, c, moments=True)
        values, vectors = np.linalg.eigh(cov)
        # Project onto an observation message with nonnegative precision.
        posterior_j = (vectors * (1 / np.minimum(values, 1.0))) @ vectors.T
        suffix = (_symmetric(posterior_j - identity), posterior_j @ mean)
    return probabilities


def _scan(factors, indices, incoming, start, labels, rng, reverse, draw):
    """Collapsed Gibbs scan. Each candidate sums out the full Gaussian path."""
    count = len(factors)
    order = range(count - 1, -1, -1) if reverse else range(count)
    outgoing = [None] * (count + 1)
    outgoing[count if reverse else 0] = start
    conditionals = [None] * count
    probabilities = [None] * count
    for b in order:
        src, dst = (b + 1, b) if reverse else (b, b + 1)
        candidates = indices[b]
        factor = factors[b]
        if reverse:
            factor = factor.reverse()
        message = outgoing[src]
        j, h, c = _eliminate(factor, message)
        right_j, right_h = incoming[dst]
        weights = _distribution(j + right_j, h + right_h, c)
        sample = min(np.searchsorted(weights.cumsum(), rng.random()), len(weights) - 1)
        labels[b] = candidates[sample]
        probabilities[b] = weights
        outgoing[dst] = (j[sample], h[sample])

        if draw:
            precision = factor.left[sample] + message[0]
            linear = factor.h_left[sample] + message[1]
            covariance = _symmetric(np.linalg.inv(precision))
            conditionals[b] = (
                covariance @ linear, -covariance @ factor.cross[sample],
                cholesky(covariance, lower=True, check_finite=False),
            )

    if not draw:
        return outgoing, probabilities, None

    end = 0 if reverse else count
    covariance = _symmetric(np.linalg.inv(outgoing[end][0] + incoming[end][0]))
    size = len(covariance)
    mean = np.empty((count + 1, size, 1))
    noise = np.empty((count + 1, size, 2))
    white = rng.standard_normal(noise.shape)

    mean[end, :, 0] = covariance @ (outgoing[end][1] + incoming[end][1])
    noise[end] = cholesky(covariance, lower=True, check_finite=False) @ white[end]
    for b in reversed(order):
        src, dst = (b + 1, b) if reverse else (b, b + 1)
        center, gain, root = conditionals[b]
        mean[src] = center[:, None] + gain @ mean[dst]
        noise[src] = root @ white[src] + gain @ noise[dst]

    return outgoing, probabilities, (labels.copy(), mean, noise)


def _sample_paths(factors, size, rng):
    count = len(factors)
    prior = np.eye(size), np.zeros(size)
    terminal = np.zeros((size, size)), np.zeros(size)
    initial = _initial_probabilities(factors, prior, terminal)
    labels = np.array([p.argmax() for p in initial])
    indices = [np.arange(len(p)) for p in initial]

    messages = [None] * count + [terminal]
    for b in range(count - 1, -1, -1):
        factor = factors[b].select(slice(labels[b], labels[b] + 1)).reverse()
        j, h, _ = _eliminate(factor, messages[b + 1])
        messages[b] = (j[0], h[0])

    ranking = [p.copy() for p in initial]
    baseline = [0.6 * p for p in initial]
    for sweep in range(2):
        reverse = bool(sweep % 2)
        messages, probabilities, _ = _scan(
            factors, indices, messages, terminal if reverse else prior,
            labels, rng, reverse, draw=False,
        )
        for score, full, p in zip(ranking, baseline, probabilities):
            np.maximum(score, p, out=score)
            full += 0.2 * p

    # Most gates have only a handful of plausible hypotheses. Keep more
    # candidates for diffuse gates, and preserve the omitted diagnostic mass
    # from the full passes.
    for b, (score, full) in enumerate(zip(ranking, baseline)):
        ordered = np.argsort(-score)[:64]
        coverage = np.searchsorted(np.cumsum(full[ordered]), 0.9999) + 1
        retained = ordered[:max(coverage, 8)]
        retained = retained[score[retained] > score.max() * 1e-5]
        indices[b] = np.union1d(retained, labels[b:b + 1])
    shortlisted = [factor.select(idx) for factor, idx in zip(factors, indices)]

    draws = []
    averaged = [np.zeros_like(p) for p in initial]
    for sweep in range(_PATH_DRAWS):
        reverse = bool(sweep % 2)
        messages, probabilities, draw = _scan(
            shortlisted, indices, messages, terminal if reverse else prior,
            labels, rng, reverse, draw=True,
        )
        draws.append(draw)
        for result, candidates, p in zip(averaged, indices, probabilities):
            result[candidates] += p / _PATH_DRAWS

    for full, mc, candidates in zip(baseline, averaged, indices):
        retained_mass = full[candidates].sum()
        full[candidates] = 0.08 * full[candidates] + 0.92 * retained_mass * mc[candidates]
    return draws, baseline


def recover_record(record, field):
    rng = np.random.default_rng(64183)
    model = Dynamics(record)
    n_gates = len(record["y"])
    n_sites = len(field)
    mixing_field = np.column_stack((field, record["ocular"]))

    with threadpool_limits(limits=1, user_api="blas"):
        factors = [
            Gate(model, record, mixing_field, b).factors(record["fault"][0])
            for b in range(n_gates)
        ]
        draws, probabilities = _sample_paths(factors, model.size, rng)
        labels = np.repeat(np.stack([draw[0] for draw in draws], axis=1), 2, axis=1)
        boundary_mean = np.repeat(np.concatenate([draw[1] for draw in draws], axis=-1), 2, axis=-1)
        boundary_noise = np.concatenate([draw[2] for draw in draws], axis=-1)

        wave = np.empty((labels.shape[1], n_sites, n_gates * model.length))
        clock = np.empty((n_gates, model.gap + 1))
        contact = np.zeros((n_gates, n_sites + 1))
        event_probability = record["fault"][0]
        for b in range(n_gates):
            gate = Gate(model, record, mixing_field, b)
            joint = probabilities[b].reshape(model.gap + 1, -1)
            clock[b] = (1 - 1e-6) * joint.sum(axis=1) + 1e-6 / (model.gap + 1)
            fault = joint.sum(axis=0) * (1 - 1e-6)
            contact[b, gate.sites] = fault[:-1] + 1e-6 * event_probability / len(gate.sites)
            contact[b, -1] = fault[-1] + 1e-6 * (1 - event_probability)

            mean, noise = gate.scalp(
                labels[b], boundary_mean[b:b+2].reshape(2 * model.size, -1),
                boundary_noise[b:b+2].reshape(2 * model.size, -1), rng,
            )
            noise -= noise.mean(axis=-1, keepdims=True)
            samples = mean + np.sqrt(len(wave) / (len(wave) - 1)) * noise
            samples -= samples.mean(axis=1, keepdims=True)
            samples /= np.maximum(1.0, np.max(np.abs(samples), axis=1, keepdims=True) / 15)
            wave[:, :, b*model.length:(b+1)*model.length] = samples.transpose(2, 1, 0)

    return wave.astype(np.float32), clock, contact
