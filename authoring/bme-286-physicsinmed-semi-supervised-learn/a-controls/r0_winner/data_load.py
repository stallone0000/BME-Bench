"""Quantitative coronal image loader. Complete recover for a batch of views."""
import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter, gaussian_filter1d, maximum_filter
from threadpoolctl import threadpool_limits


class Dose_Data:
    def __init__(self, ct, pet, mask, exposure, sigma, floor):
        self.ct, self.pet, self.mask = ct, pet, mask
        self.exposure, self.sigma, self.floor = exposure, sigma, floor
        self.image_list = range(len(ct))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        # All six organ triplets for one acquisition, channel last.
        ct = np.broadcast_to(self.ct[idx], self.mask[idx].shape)
        pet = np.broadcast_to(self.pet[idx], self.mask[idx].shape)
        mask = self.mask[idx]
        array = np.stack((ct, pet, mask), axis=-1)
        return array

    def recover(self):
        """Return one row of quantitative image descriptors per acquisition."""
        out = np.empty((len(self), 14), dtype=np.float64)
        # The small profile systems and projection products use one BLAS
        # worker. This also avoids oversubscription when invoked by training.
        with threadpool_limits(limits=1, user_api="blas"):
            for i in self.image_list:
                out[i] = _recover_scan(
                    np.asarray(self.ct[i], dtype=np.float64),
                    np.asarray(self.pet[i], dtype=np.float64),
                    np.asarray(self.mask[i], dtype=np.float64),
                    float(self.exposure[i]), self.sigma[i], float(self.floor[i]),
                )
        return out


# The first four organs can move independently in the abdominal row direction.
_ROW_SHIFTS = (np.arange(-4, 5),) * 4 + (np.arange(-2, 3),) * 3
_OFFSETS = np.cumsum([0] + [len(shifts) for shifts in _ROW_SHIFTS[:-1]])
_GLOBAL_ROWS = np.tile(np.arange(5), 5)
_GLOBAL_COLS = np.repeat(np.arange(5), 5)
_RELATIVE_ROWS = np.indices((5, 5, 5, 5)).reshape(4, -1).T


def _translate(image, shift, axis):
    moved = np.zeros_like(image)
    source = [slice(None)] * image.ndim
    target = source.copy()
    if shift >= 0:
        source[axis] = slice(0, image.shape[axis] - shift)
        target[axis] = slice(shift, None)
    else:
        source[axis] = slice(-shift, None)
        target[axis] = slice(0, shift)
    moved[tuple(target)] = image[tuple(source)]
    return moved


def _projection_bank(paths, sigma):
    rows = np.stack([
        _translate(path, shift, 0)
        for path, shifts in zip(paths, _ROW_SHIFTS)
        for shift in shifts
    ])
    rows = gaussian_filter1d(rows, sigma[0], axis=1, mode="constant") if sigma[0] > 0 else rows
    bank = np.stack([_translate(rows, shift, 2) for shift in range(-2, 3)])
    if sigma[1] > 0:
        bank = gaussian_filter1d(bank, sigma[1], axis=3, mode="constant")
    return bank.reshape(5, len(rows), -1)


def _normal_equations(bank, signal, weight):
    weighted = bank * weight.ravel()
    gram = weighted @ bank.transpose(0, 2, 1)
    rhs = (weighted @ signal.ravel()[:, None])[..., 0]
    return gram, rhs


def _profile(gram, rhs, cols, indices):
    normal = gram[cols[..., None, None], indices[..., :, None], indices[..., None, :]]
    projection = rhs[cols[..., None], indices]
    diagonal = np.diagonal(normal, axis1=-2, axis2=-1)
    # A small ridge keeps absent or nearly coincident paths well conditioned.
    normal[..., np.arange(7), np.arange(7)] += 0.0002 * diagonal + 1e-8
    concentration = np.linalg.solve(normal, projection[..., None])[..., 0]
    # Score in the same units as half the squared standardized residual.
    # Negative fits are screened here and solved on their active bounds later.
    cost = -0.5 * np.sum(projection * concentration, axis=-1)
    cost += 0.5 * np.sum(diagonal * np.minimum(concentration, 0) ** 2, axis=-1)
    return cost, concentration, normal, projection


def _motion_search(gram, rhs):
    base = _OFFSETS + _GLOBAL_ROWS[:, None]
    cols = _GLOBAL_COLS[:, None, None]
    indices = np.broadcast_to(base[:, None, :], (25, 3, 7)).copy()
    indices[..., :4] += np.array([0, 2, 4])[None, :, None]
    # Screen every rigid pose using three starts for the abdominal offsets.
    for _ in range(2):
        for organ in range(4):
            trials = np.repeat(indices[:, :, None, :], 5, axis=2)
            trials[..., organ] = base[:, None, None, organ] + np.arange(5)
            cost, _, _, _ = _profile(gram, rhs, cols, trials)
            indices[..., organ] = base[:, None, organ] + cost.argmin(axis=-1)

    cost, _, _, _ = _profile(gram, rhs, cols[..., 0], indices)
    best_poses = np.argsort(cost.min(axis=1), kind="stable")[:4]

    # Resolve coupled organ shifts jointly at the strongest rigid poses.
    trials = np.repeat(base[best_poses, None, :], len(_RELATIVE_ROWS), axis=1)
    trials[..., :4] += _RELATIVE_ROWS
    return _GLOBAL_COLS[best_poses, None], trials


def _shortlist(gram, rhs, cols, trials):
    cost, fit, normal, projection = _profile(gram, rhs, cols, trials)
    best = np.argsort(cost.ravel(), kind="stable")[:64]
    cols = np.broadcast_to(cols, cost.shape).ravel()[best]
    indices = trials.reshape(-1, 7)[best]
    fit = fit.reshape(-1, 7)[best]
    normal = normal.reshape(-1, 7, 7)[best]
    projection = projection.reshape(-1, 7)[best]

    # Enforce nonnegative concentrations with coordinate minimization for
    # candidates whose unconstrained solutions leave the physical range.
    bounded = (fit < 0).any(axis=1)
    if bounded.any():
        system, target = normal[bounded], projection[bounded]
        values = np.maximum(fit[bounded], 0)
        for _ in range(16):
            for organ in range(7):
                diagonal = system[:, organ, organ]
                residual = target[:, organ] - np.sum(system[:, organ] * values, axis=1)
                values[:, organ] = np.maximum(values[:, organ] + residual / diagonal, 0)
        fit[bounded] = values

    cost = np.sum(fit * (0.5 * (normal @ fit[..., None])[..., 0] - projection), axis=-1)
    return cols, indices, fit, cost, normal


def _contamination_weights(counts, mean, sigma):
    # Detect spatially coherent positive residuals, using the count variance
    # under the fitted projection. The filter is normalized to unit sum.
    residual = counts - mean
    evidence = np.zeros_like(residual)
    for width in (0.85, max(1.25, float(np.mean(sigma)))):
        radius = int(4 * width + 0.5)
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / width) ** 2)
        kernel /= kernel.sum()
        smooth = gaussian_filter(residual, width, mode="constant")
        variance = correlate1d(mean, kernel ** 2, axis=0, mode="constant")
        variance = correlate1d(variance, kernel ** 2, axis=1, mode="constant")
        evidence = np.maximum(evidence, smooth / np.sqrt(np.maximum(variance, 0.04)))
    excess = np.maximum(evidence - 2.8, 0)
    excess = maximum_filter(excess, size=3, mode="constant")
    excess = gaussian_filter(excess, 0.65, mode="constant")
    return 1 / (1 + 0.6 * excess ** 2)


def _recover_scan(ct, counts, masks, exposure, sigma, floor):
    remaining = np.maximum(ct - masks.sum(axis=0), 0)
    paths = np.concatenate((masks, remaining[None]), axis=0)
    bank = _projection_bank(paths, sigma)
    signal = counts / exposure - floor

    # A smoothed count image initializes the Poisson weights. Recompute them
    # from the forward model to avoid coupling the final weights to shot noise.
    weight = exposure ** 2 / np.maximum(gaussian_filter(counts, 1.15), 1.0)
    gram, rhs = _normal_equations(bank, signal, weight)
    cols, trials = _motion_search(gram, rhs)
    best_cols, indices, fit, cost, _ = _shortlist(gram, rhs, cols, trials)
    best = cost.argmin()
    expected_signal = fit[best] @ bank[best_cols[best], indices[best]]
    mean = exposure * (expected_signal.reshape(counts.shape) + floor)
    reliability = _contamination_weights(counts, mean, sigma)

    weight = reliability * exposure ** 2 / np.maximum(mean, 0.7)
    gram, rhs = _normal_equations(bank, signal, weight)
    if reliability.min() < 0.65:
        cols, trials = _motion_search(gram, rhs)
    _, _, fit, cost, normal = _shortlist(gram, rhs, cols, trials)

    # Average close fits when counts do not distinguish their displacements.
    probability = np.exp(np.maximum(cost.min() - cost, -80))
    probability /= probability.sum()
    concentration = probability @ fit
    information = np.linalg.inv(normal)
    uncertainty = np.sqrt(probability @ np.diagonal(information, axis1=-2, axis2=-1))
    return np.concatenate((concentration, uncertainty))
