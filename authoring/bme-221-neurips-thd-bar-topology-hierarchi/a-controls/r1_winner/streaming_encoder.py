"""Causal inference on the cap tree with a per-electrode contact filter."""

import numpy as np
from scipy.special import expit


LEVEL_START = (0, 1, 4, 16, 52, 142)
PATH_COUNTS = (5, 25, 125, 625, 3125)


def robust_statistics(eeg, bank, aux):
    """Fit the bank and out-of-bank monitors with a contaminated noise model."""
    monitor_bank = aux @ bank.T / 100.0
    outside = aux - monitor_bank @ bank
    design = np.concatenate((bank, outside))
    design_t = np.ascontiguousarray(design.T)
    # This small penalty is only for finding residuals when a monitor is silent.
    ridge = np.diag([1e-8] * 6 + [0.35] * 3)
    fit = np.linalg.solve(design @ design_t + ridge, design @ eeg.T).T
    impulse_variance = 95.0**2 + 1.5**2
    background_variance = 1.5**2
    impulse_rate = 0.085
    for iteration in range(10):
        residual = eeg - fit @ design
        square = residual**2
        if iteration < 4:
            weights = 1.0 / np.sqrt(1.0 + square / 3.0**2)
        else:
            log_odds = (
                np.log(impulse_rate / (1.0 - impulse_rate))
                + 0.5 * np.log(background_variance / impulse_variance)
                + 0.5 * square * (1.0 / background_variance - 1.0 / impulse_variance)
            )
            impulse = expit(log_odds)
            weights = (1.0 - impulse) / background_variance + impulse / impulse_variance
            impulse_rate = np.clip(impulse.mean(), 0.05, 0.12)
        weighted = design[None, :, :] * weights[:, None, :]
        gram = weighted @ design_t
        rhs = (weighted @ eeg[:, :, None])
        fit = np.linalg.solve(gram + ridge, rhs)[..., 0]

    # Eliminate the freely fitted band coefficients to isolate the broadband
    # evidence. Retain the effective narrowband monitor mixing after elimination.
    band_cov = np.linalg.inv(gram[:, :6, :6])
    projection = band_cov @ gram[:, :6, 6:]
    band_fit = band_cov @ rhs[:, :6]
    broad_precision = gram[:, 6:, 6:] - gram[:, 6:, :6] @ projection
    broad_rhs = rhs[:, 6:] - gram[:, 6:, :6] @ band_fit
    mixing = monitor_bank.T + projection
    return band_fit, band_cov, mixing, broad_precision, broad_rhs


def contact_likelihood(eeg, bank, aux, sigma, field, prior_mean, prior_cov, weights):
    """Condition each gain component on broadband data, then marginalize it."""
    y, noise, mixing, precision, rhs = robust_statistics(eeg, bank, aux)
    diag = np.arange(6)
    noise[:, diag, diag] += sigma**2

    prior_precision = np.linalg.inv(prior_cov)
    contact_cov = np.linalg.inv(prior_precision + precision[:, None])
    information = rhs[:, None] - precision[:, None] @ prior_mean
    shift = contact_cov @ information
    mean = prior_mean + shift
    log_weight = (
        np.log(weights)
        + 0.5 * (
            np.linalg.slogdet(contact_cov)[1] - np.linalg.slogdet(prior_cov)[1]
            + (shift * information).sum(axis=(-1, -2))
            + (prior_mean * (2 * rhs[:, None] - precision[:, None] @ prior_mean))
            .sum(axis=(-1, -2))
        )
    )
    covariance = noise[:, None] + mixing[:, None] @ contact_cov @ mixing[:, None].swapaxes(-1, -2)
    chol = np.linalg.cholesky(covariance)
    whiten = np.linalg.inv(chol)
    log_weight -= np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    residual = y[:, None, None, :, 0] - (mixing[:, None] @ mean)[:, :, None, :, 0] - field[:, None]
    target = (whiten[:, :, None] @ residual[..., None])[..., 0]
    kalman = contact_cov @ mixing[:, None].swapaxes(-1, -2) @ whiten.swapaxes(-1, -2)
    posterior_cov = contact_cov - kalman @ kalman.swapaxes(-1, -2)
    return whiten, target, log_weight, mean[..., 0], kalman, posterior_cov


def leaf_messages(paths, whiten, target, weight, log_transition):
    """Integrate the two contact components and the leaf token for each prefix."""
    white_paths = paths @ whiten.swapaxes(-1, -2)
    path_square = np.einsum("nckd,nckd->nck", white_paths, white_paths)
    target_square = np.einsum("ncud,ncud->ncu", target, target)
    log_mass = target @ white_paths.swapaxes(-1, -2)
    log_mass -= 0.5 * path_square[:, :, None]
    log_mass += (weight[:, :, None] - 0.5 * target_square)[..., None]
    log_mass = log_mass.reshape(-1, 2, 3, 625, 5)
    log_mass += np.tile(log_transition, (1, 125, 1))[:, None, None]
    offset = log_mass.max(axis=(1, 4), keepdims=True)
    mass = np.exp(log_mass - offset)
    total = mass.sum(axis=(1, 4), keepdims=True)
    message = (offset + np.log(total))[:, 0, :, :, 0]
    return message, mass / total


def contact_moments(mass, paths, outer_paths, whiten, target, mean, kalman, covariance):
    """Integrate the linear gain update over pickup states and tree paths."""
    joint = mass.reshape(-1, 2, 3, 3125)
    weight = joint.sum(axis=-1)
    update = kalman @ whiten
    intercept = mean[:, :, None] + (kalman @ target.swapaxes(-1, -2)).swapaxes(-1, -2)
    normalizer = np.maximum(weight, 1e-300)
    clean_mean = (joint @ paths) / normalizer[..., None]
    clean_second = ((joint @ outer_paths) / normalizer[..., None]).reshape(-1, 2, 3, 6, 6)
    clean_cov = clean_second - clean_mean[..., :, None] * clean_mean[..., None, :]
    center = intercept - (update @ clean_mean.swapaxes(-1, -2)).swapaxes(-1, -2)
    spread = covariance[:, :, None] + update[:, :, None] @ clean_cov @ update[:, :, None].swapaxes(-1, -2)
    gain = (weight[..., None] * center).sum(axis=(1, 2))
    second = (weight[..., None, None] * (
        spread + center[..., :, None] * center[..., None, :]
    )).sum(axis=(1, 2))
    cov = second - gain[..., :, None] * gain[..., None, :]
    return gain, 0.5 * (cov + cov.swapaxes(-1, -2)) + 1e-8 * np.eye(3)


class StreamingEncoder:
    def __init__(self, names, levels):
        self.index = {name: i for i, name in enumerate(names)}
        self.channel_nodes = np.array([
            [next(i for i, group in enumerate(level) if name in group)
             + LEVEL_START[scale] for scale, level in enumerate(levels)]
            for name in names
        ])
        self.parents = np.zeros(142, dtype=np.int64)
        for path in self.channel_nodes:
            self.parents[path[1:]] = path[:-1]
        self.temporal = np.zeros((3, 5, 5, 5, 5))
        self.temporal[0, 0, 0, 0, 0] = 1.0
        self.gain = np.zeros((90, 3))
        self.cov = np.tile(np.eye(3), (90, 1, 1))
        self.age = np.zeros(90, dtype=int)
        self.started = False

    def initialize_book(self, frame):
        book = frame["book"]
        self.contribution = np.ascontiguousarray(
            0.5 * (book[None] + book @ frame["kernels"].swapaxes(-1, -2))
        )
        paths = np.zeros((1, 6))
        for rows in self.contribution:
            paths = (paths[:, None] + rows).reshape(-1, 6)
        self.paths = paths
        self.outer_paths = (paths[:, :, None] * paths[:, None, :]).reshape(-1, 36)
        self.amplitudes = np.linalg.norm(paths.reshape(-1, 3, 2), axis=-1)
        self.contribution_amplitudes = np.linalg.norm(
            self.contribution.reshape(5, 5, 3, 2), axis=-1
        )

    def predict_temporal(self, frame):
        # Retain the joint posterior over the persistent pickup, root and zones.
        # Source transitions do not depend on the previous local tokens.
        temporal = np.einsum("upabc,uv,pr->vrabc", self.temporal, frame["switch"],
                             frame["global_p"], optimize=True)
        for zone, axes in enumerate(("vrabc,rai->vribc", "vribc,rbj->vrijc",
                                     "vrijc,rck->vrijk")):
            temporal = np.einsum(axes, temporal, frame["zone_p"][zone], optimize=True)
        return temporal

    def predict_contact(self, channels):
        # Last observed posterior versus a reset at some point in the gap.
        elapsed = self.age[channels]
        hazard = 0.065
        drift_var = 0.05**2
        retained = (1.0 - hazard) ** elapsed
        reset = 1.0 - retained
        since_reset = np.zeros_like(retained)
        gaps = elapsed > 0
        since_reset[gaps] = (1.0 - hazard) / hazard - elapsed[gaps] * retained[gaps] / reset[gaps]
        identity = np.eye(3)
        means = np.stack((self.gain[channels], np.zeros((len(channels), 3))), axis=1)
        covariances = np.stack((
            self.cov[channels] + (elapsed * drift_var)[:, None, None] * identity,
            (1.0 + since_reset * drift_var)[:, None, None] * identity,
        ), axis=1)
        return means[..., None], covariances, np.maximum(np.stack((retained, reset), axis=1), 1e-300)

    def __call__(self, frame):
        if not self.started:
            self.initialize_book(frame)
        local = frame["local_p"]
        log_local = np.log(local)
        temporal = self.predict_temporal(frame)
        row_order = sorted(range(len(frame["names"])), key=lambda i: self.index[frame["names"][i]])
        channels = np.array([self.index[frame["names"][i]] for i in row_order], dtype=int)

        # Upward messages are log evidence indexed by pickup and ancestor path.
        evidence = np.zeros((142, 3, 625))
        nodes = self.channel_nodes[channels, -1]
        batches = []
        if len(channels):
            means, covs, weights = self.predict_contact(channels)
            whiten, target, weight, mean, kalman, covariance = contact_likelihood(
                frame["eeg"][row_order], frame["bank"], frame["aux"],
                frame["sigma"][row_order], frame["field"][:, row_order].transpose(1, 0, 2),
                means, covs, weights,
            )
            for start in range(0, len(channels), 12):
                batch = slice(start, start + 12)
                message, mass = leaf_messages(
                    self.paths, whiten[batch], target[batch], weight[batch],
                    log_local[nodes[batch] - 4],
                )
                np.add.at(evidence, self.parents[nodes[batch]], message)
                batches.append((batch, mass))

        conditional = np.zeros((52, 3, 625))
        for level in (3, 2):
            start, stop = LEVEL_START[level:level + 2]
            size = PATH_COUNTS[level]
            transition = log_local[start - 4:stop - 4]
            transition = np.tile(transition, (1, size // 25, 1))
            log_mass = evidence[start:stop, :, :size].reshape(-1, 3, size // 5, 5)
            log_mass = log_mass + transition[:, None]
            offset = log_mass.max(axis=-1, keepdims=True)
            mass = np.exp(log_mass - offset)
            total = mass.sum(axis=-1, keepdims=True)
            conditional[start:stop, :, :size] = (mass / total).reshape(-1, 3, size)
            for parent, message in zip(self.parents[start:stop], (offset + np.log(total))[..., 0]):
                evidence[parent, :, :size // 5] += message

        zone_evidence = evidence[1:4, :, :25].reshape(3, 3, 5, 5)
        log_temporal = (
            np.log(np.maximum(temporal, 1e-300))
            + zone_evidence[0, :, :, :, None, None]
            + zone_evidence[1, :, :, None, :, None]
            + zone_evidence[2, :, :, None, None, :]
        )
        posterior = np.exp(log_temporal - log_temporal.max())
        self.temporal = posterior / posterior.sum()

        prob = np.empty((142, 5))
        prob[0] = self.temporal.sum(axis=(0, 2, 3, 4))
        for zone, axes in enumerate(((3, 4), (2, 4), (2, 3)), start=1):
            joint = self.temporal.sum(axis=axes)
            conditional[zone, :, :25] = joint.reshape(3, 25)
            prob[zone] = joint.sum(axis=(0, 1))

        for level in (2, 3):
            start, stop = LEVEL_START[level:level + 2]
            size = PATH_COUNTS[level]
            joint = conditional[start:stop, :, :size].reshape(-1, 3, size // 5, 5)
            joint *= conditional[self.parents[start:stop], :, :size // 5, None]
            prob[start:stop] = joint.sum(axis=(1, 2))

        amplitude = np.empty((90, 3))
        present = np.zeros(90, dtype=bool)
        present[channels] = True
        missing_nodes = self.channel_nodes[~present, -1]
        missing_prefix = conditional[self.parents[missing_nodes]].sum(axis=1)
        missing_path = missing_prefix[..., None] * np.tile(local[missing_nodes - 4], (1, 125, 1))
        prob[missing_nodes] = missing_path.sum(axis=1)
        amplitude[~present] = missing_path.reshape(len(missing_nodes), 3125) @ self.amplitudes
        for batch, mass in batches:
            batch_nodes = nodes[batch]
            prefix = conditional[self.parents[batch_nodes]]
            joint = mass * prefix[:, None, :, :, None]
            path = joint.sum(axis=(1, 2))
            prob[batch_nodes] = path.sum(axis=1)
            amplitude[channels[batch]] = path.reshape(-1, 3125) @ self.amplitudes
            self.gain[channels[batch]], self.cov[channels[batch]] = contact_moments(
                joint, self.paths, self.outer_paths, whiten[batch], target[batch],
                mean[batch], kalman[batch], covariance[batch],
            )

        self.started = True
        self.age[channels] = 0
        self.age += 1

        prob /= prob.sum(axis=-1, keepdims=True)
        path_prob = prob[self.channel_nodes]
        decoded = np.einsum("csk,skd->cd", path_prob, self.contribution)
        lower = np.linalg.norm(decoded.reshape(-1, 3, 2), axis=-1)
        upper = np.einsum("csk,skb->cb", path_prob, self.contribution_amplitudes)
        return prob, np.clip(amplitude, lower, np.minimum(upper, 100.0))
