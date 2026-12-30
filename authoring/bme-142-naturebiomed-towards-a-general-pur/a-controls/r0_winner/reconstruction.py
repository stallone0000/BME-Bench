"""Robust reconstruction in the calibrated temporal and spatial bases."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, qr, solve_triangular
from scipy.ndimage import map_coordinates
from scipy.special import expit
from scipy.stats import chi2


def _coefficient_precision(packet):
    """Marginalize the Gaussian design amplitudes into the mode priors."""
    design = packet["design"]
    modes, frames, _ = design.shape
    lag = np.subtract.outer(np.arange(frames), np.arange(frames)) * float(packet["tr"])
    precision = np.zeros((frames * modes, frames * modes))
    for k, (amp, tau) in enumerate(zip(packet["amp"], packet["tau"])):
        covariance = amp**2 * np.exp(-0.5 * (lag / tau)**2)
        covariance.flat[::frames + 1] += amp**2 * 0.0001
        covariance += design[k] @ design[k].T
        block = cho_solve(cho_factor(covariance), np.eye(frames))
        precision[k::modes, k::modes] = (block + block.T) * 0.5
    return precision


def _spike_weight(residual):
    # A broad outlier likelihood is nearly flat at the scale of receiver noise.
    return np.maximum(1e-6, expit(7.2 - 0.5 * residual**2))


class _Readout:
    """An orthogonal compression of one echo and scanner frame."""

    def __init__(self, values, signal, coils, drift, indices, local_signal_size):
        design = np.column_stack((signal, coils, np.ones(len(values))))
        basis, triangular, order = qr(design, mode="economic", pivoting=True,
                                      check_finite=False)
        diagonal = np.abs(triangular.diagonal())
        rank = np.count_nonzero(diagonal > diagonal.max() * 1e-11)
        self.basis = np.ascontiguousarray(basis[:, :rank])
        self.values = values
        self.indices = indices

        projected = triangular[:rank, np.argsort(order)]
        self.offset = projected[:, -1]
        receiver = (projected[:, local_signal_size:-1, None] * drift).reshape(rank, -1)
        self.operator = np.concatenate((projected[:, :local_signal_size], receiver), axis=1)

        self.sample_weights, self.noise_reliability = self._screen_samples()
        self.reliability = self.noise_reliability
        self.coherent_limit = chi2.isf(2e-5, rank)
        self._compress(self.sample_weights)

    def _screen_samples(self):
        q, values = self.basis, self.values
        count, rank = q.shape
        if count - rank < max(8, count // 5):
            return np.ones(count), 1.0

        leverage_scale = np.sqrt(np.maximum(1.0 - np.einsum("ij,ij->i", q, q), 0.08))
        fit = q @ (q.T @ values)
        # Protect the local receiver-noise estimate against isolated transients.
        for _ in range(3):
            residual = (values - fit) / leverage_scale
            scale = max(1.0, np.median(np.abs(residual)) / 0.67449)
            weight = 1 / np.maximum(1.0, np.abs(residual) / (2.4 * scale))
            fit = q @ self._weighted_fit(weight)
        residual = (values - fit) / leverage_scale
        scale = max(1.0, np.median(np.abs(residual)) / 0.67449)
        weights = _spike_weight(residual / scale)
        fit = q @ self._weighted_fit(weights)
        residual = (values - fit) / leverage_scale
        weights = _spike_weight(residual / scale)

        # This scale statistic has bounded sensitivity to individual spikes.
        # Its clean expectation is about 0.956 (squared normal clipped at 2.25 SD).
        energy = np.mean(np.minimum(residual**2, 2.25**2))
        limit = 1.035 + 4.4 / np.sqrt(count - rank)
        excess = max(0.0, (energy - limit) * np.sqrt(count - rank))
        reliability = np.exp(-0.45 * excess**2)
        return weights, max(1e-5, reliability)

    def _weighted_fit(self, weights):
        q = self.basis
        matrix = q.T @ (weights[:, None] * q)
        rhs = q.T @ (weights * self.values)
        return cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False)

    def _compress(self, weights):
        q = self.basis
        gram = q.T @ (weights[:, None] * q)
        rhs = q.T @ (weights * self.values)
        lower = cho_factor(gram, lower=True, check_finite=False)[0]
        root = np.tril(lower).T
        self.weights = weights
        self.root = root
        self.compressed_operator = root @ self.operator
        self.compressed_offset = root @ self.offset
        self.compressed_data = solve_triangular(lower, rhs, lower=True, check_finite=False)
        self.gram = self.compressed_operator.T @ self.compressed_operator
        self.rhs = self.compressed_operator.T @ self.compressed_data

    def _predict_readout(self, mean, covariance):
        """Predict this readout from the other observations and the prior."""
        operator = self.compressed_operator
        residual = self.compressed_data - operator @ mean[self.indices]
        leverage = operator @ covariance[np.ix_(self.indices, self.indices)] @ operator.T
        eigenvalues, vectors = eigh(leverage, check_finite=False)
        eigenvalues = np.clip(eigenvalues, 0, (1 - 1e-9) / self.reliability)
        # Remove the readout's own information from its predictive test.
        retained = 1 - self.reliability * eigenvalues
        predictive_sd = np.sqrt(1 + eigenvalues / retained)
        cavity_residual = (vectors.T @ residual) / retained
        cavity_mean = vectors.T @ self.compressed_data - cavity_residual
        return vectors, cavity_mean, cavity_residual / predictive_sd, predictive_sd

    def _affine_test(self, vectors, cavity_mean, standardized, predictive_sd):
        offset = (vectors.T @ self.compressed_offset) / predictive_sd
        offset /= max(np.linalg.norm(offset), 1e-15)
        offset_stat = offset @ standardized
        gain = cavity_mean / predictive_sd
        gain -= offset * (offset @ gain)
        gain_norm = max(np.linalg.norm(gain), 1e-10)
        gain_stat = (gain @ standardized) / gain_norm
        return offset_stat, gain_stat, gain_norm

    def coherent_score(self, mean, covariance):
        vectors, cavity_mean, standardized, predictive_sd = self._predict_readout(mean, covariance)
        general_score = (standardized @ standardized) / self.coherent_limit
        # Test receiver offsets and attenuation with their spatial templates.
        offset, gain, _ = self._affine_test(vectors, cavity_mean, standardized, predictive_sd)
        artifact_score = (offset**2 + min(0.0, gain)**2) / 23.0
        return max(general_score, artifact_score)

    def screen_sparse_spikes(self, mean, covariance):
        """Check whether a few samples account for a readout discrepancy."""
        count, rank = self.basis.shape
        if count - rank >= max(8, count // 5) or self.noise_reliability < 0.9:
            return False
        vectors, cavity_mean, _, predictive_sd = self._predict_readout(mean, covariance)
        inverse = solve_triangular(self.root, vectors, check_finite=False)
        prediction = self.basis @ inverse
        variance = prediction**2 @ (predictive_sd**2 - 1)
        residual = np.abs(self.values - prediction @ cavity_mean) / np.sqrt(1 + variance)
        extreme = residual > 5.5
        if not 0 < extreme.sum() <= max(1, count // 10):
            return False
        if np.count_nonzero(residual > 3.5) > max(1, count // 6):
            return False
        if np.max(self.sample_weights[extreme]) < 0.01:
            return False
        self.sample_weights[extreme] = 1e-6
        self._compress(self.sample_weights)
        return True

    def recover_affine_readout(self, mean, covariance):
        """Retain spatial contrasts if offset and gain explain the transient."""
        if self.reliability > 0.35 or self.noise_reliability < 0.9:
            return
        count, rank = self.basis.shape
        if count < max(40, rank + 12) or rank < 4:
            return
        vectors, cavity_mean, standardized, predictive_sd = self._predict_readout(mean, covariance)
        offset, gain, gain_norm = self._affine_test(vectors, cavity_mean, standardized, predictive_sd)
        explained = offset**2 + gain**2
        attenuation = 1 + gain / gain_norm
        if explained < 30 or not 0.25 <= attenuation <= 1.15:
            return
        if standardized @ standardized - explained > chi2.isf(0.05, rank - 2):
            return

        # Integrate broad uncertainty in the offset and in the fitted gain.
        # The residual constraints constrain spatial contrasts in the readout.
        directions = np.column_stack((self.compressed_offset, vectors @ cavity_mean))
        directions, _ = qr(directions, mode="economic", check_finite=False)
        operator = self.compressed_operator
        corrected = attenuation * (operator - directions @ (directions.T @ operator))
        data = self.compressed_data - directions @ (directions.T @ self.compressed_data)
        self.gram = corrected.T @ corrected
        self.rhs = corrected.T @ data
        self.reliability = 0.5

    def refine_samples(self, mean, covariance):
        local_covariance = covariance[np.ix_(self.indices, self.indices)]
        uncertainty = self.operator @ local_covariance @ self.operator.T
        variance = np.einsum("ij,ij->i", self.basis @ uncertainty, self.basis)
        residual = self.values - self.basis @ (self.operator @ mean[self.indices])
        retained = np.maximum(1 - self.reliability * self.weights * variance, 0.10)
        residual /= np.sqrt(retained * (retained + variance))
        weights = _spike_weight(residual)
        # Local screening is more informative in unreliable readouts.
        weights = self.reliability * weights + (1 - self.reliability) * self.sample_weights
        self._compress(weights)


def _readouts(y, packet):
    """Build local observation operators for the available scanner readings."""
    maps, coil = packet["maps"], packet["coil"]
    modes, d, h, w = maps.shape
    frames = y.shape[-1]
    coil = coil.reshape(len(coil), -1).T
    drift = packet["drift"]
    drift_size = coil.shape[1] * len(drift)
    indices = np.arange(frames * modes + len(y) * drift_size)
    timing = np.broadcast_to(packet["timing"], (d, h, w)).ravel()
    coordinates = np.indices((d, h, w), dtype=np.float64).reshape(3, -1)
    echo_scale = np.ones((len(y), modes))
    echo_scale[:, :int(packet["split"])] = packet["te"][:, None] / 30

    for frame in range(frames):
        measurements = y[..., frame].reshape(len(y), -1)
        observed = np.isfinite(measurements)
        locations = np.flatnonzero(observed.any(axis=0))
        if not len(locations):
            continue

        points = coordinates[:, locations] + packet["delta"][frame, :, None]
        np.clip(points, 0, np.array([d, h, w])[:, None] - 1, out=points)
        sampled = np.stack([map_coordinates(mode, points, order=1, prefilter=False)
                            for mode in maps], axis=1)
        last = frame == frames - 1
        if not last:
            fraction = timing[locations, None]
            sampled = np.concatenate((sampled * (1 - fraction), sampled * fraction), axis=1)
        signal_indices = indices[frame * modes:min(frame + 2, frames) * modes]

        for echo, (readings, noise) in enumerate(zip(measurements, packet["sd"])):
            selected = observed[echo, locations]
            voxels = locations[selected]
            if not len(voxels):
                continue
            scale = echo_scale[echo] if last else np.tile(echo_scale[echo], 2)
            offset = frames * modes + echo * drift_size
            group_indices = np.concatenate((signal_indices, indices[offset:offset + drift_size]))
            yield frame, _Readout(readings[voxels] / noise, sampled[selected] * scale / noise,
                                  coil[voxels] / noise, drift[:, frame],
                                  group_indices, len(signal_indices))


def _posterior(groups, prior, identity=None):
    """Solve the clip-wide Gaussian system for the current reliability weights."""
    precision = prior.copy()
    rhs = np.zeros(len(prior))
    for _, group in groups:
        idx = group.indices
        precision[np.ix_(idx, idx)] += group.reliability * group.gram
        rhs[idx] += group.reliability * group.rhs
    factor = cho_factor(precision, check_finite=False)
    mean = cho_solve(factor, rhs, check_finite=False)
    if identity is None:
        return mean
    return mean, cho_solve(factor, identity, check_finite=False)


def recover(y, packet):
    """Return reference-space BOLD and log-amplitude fields."""
    maps = packet["maps"]
    modes, *spatial_shape = maps.shape
    frames = y.shape[-1]
    signal_size = frames * modes
    nuisance_size = len(y) * packet["coil"].shape[0] * packet["drift"].shape[0]
    identity = np.eye(signal_size + nuisance_size)
    prior = identity.copy()
    prior[:signal_size, :signal_size] = _coefficient_precision(packet)
    groups = list(_readouts(y, packet))

    for _ in range(4):
        mean, covariance = _posterior(groups, prior, identity)
        scores = np.array([group.coherent_score(mean, covariance) for _, group in groups])
        changed_frames = []
        for index in np.argsort(-scores):
            frame, group = groups[index]
            score = scores[index]
            if score <= 1:
                break
            # Treat the strongest incompatible readout first in a frame
            # neighborhood, then retest its neighbors against the new fit.
            if any(abs(frame - other_frame) <= 1 for other_frame in changed_frames):
                continue
            if group.screen_sparse_spikes(mean, covariance):
                changed_frames.append(frame)
                continue
            reliability = max(1e-5, group.noise_reliability / score**4)
            if reliability < 0.8 * group.reliability:
                group.reliability = reliability
                changed_frames.append(frame)
        if not changed_frames:
            break

    for _ in range(2):
        mean, covariance = _posterior(groups, prior, identity)
        for _, group in groups:
            group.refine_samples(mean, covariance)

    if any(group.reliability <= 0.35 and group.noise_reliability >= 0.9
           for _, group in groups):
        mean, covariance = _posterior(groups, prior, identity)
        for _, group in groups:
            group.recover_affine_readout(mean, covariance)
    mean = _posterior(groups, prior)
    coefficients = mean[:signal_size].reshape(frames, modes)
    split = int(packet["split"])
    flattened = maps.reshape(modes, -1)
    bold = flattened[:split].T @ coefficients[:, :split].T
    amplitude = flattened[split:].T @ coefficients[:, split:].T
    return np.stack((bold, amplitude)).reshape(2, *spatial_shape, frames)
