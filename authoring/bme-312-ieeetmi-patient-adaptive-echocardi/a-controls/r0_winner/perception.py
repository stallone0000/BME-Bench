import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates


class Perception:
    def __init__(self, calibration):
        self.calibration = calibration.copy()
        self.grid = np.indices(calibration.shape, dtype=np.float64)
        self.displacement = np.zeros_like(self.grid)
        self.velocity = np.zeros_like(self.grid)
        self.appearance = np.zeros_like(calibration)

    @staticmethod
    def _warp(image, coordinates):
        return map_coordinates(image, coordinates, order=1, mode="nearest",
                               prefilter=False)

    def _register(self, observed, lines):
        """Fit a smooth backward flow using only the acquired scanlines."""
        initial = self.displacement + 0.65 * self.velocity
        displacement = gaussian_filter(initial, (0, 1.4, 1.4), mode="nearest")
        height, width = self.calibration.shape
        moments = np.zeros((9, height, width))

        for depth_scale, window, iterations in [
            (1.75, (11.0, 11.0), 5),
            (0.75, (8.5, 8.5), 4),
            (0.25, (6.5, 7.5), 4),
        ]:
            target = gaussian_filter1d(observed, depth_scale, axis=0, mode="nearest")
            for _ in range(iterations):
                # Estimate the local Jacobian on the same lines as the residual.
                estimate = self._warp(self.calibration, self.grid + displacement)
                estimate = gaussian_filter1d(estimate, depth_scale, axis=0, mode="nearest")
                axial, lateral = np.gradient(estimate)
                axial, lateral = axial[:, lines], lateral[:, lines]
                error = target - estimate[:, lines]
                weight = 1.0 / np.sqrt(1.0 + (error / 0.033) ** 2)
                moments[:, :, lines] = np.stack([
                    weight, weight * axial, weight * lateral, weight * error,
                    weight * axial ** 2, weight * axial * lateral,
                    weight * lateral ** 2, weight * axial * error,
                    weight * lateral * error,
                ])
                sums = gaussian_filter(moments, (0, *window), mode="constant")
                mass = np.maximum(sums[0], 1e-8)
                _, ar, ac, e, rr, rc, cc, re, ce = sums / mass
                # Marginalize a local intensity offset during motion fitting.
                # A weak flow prior stabilizes regions with little texture.
                rr -= 0.88 * ar * ar
                rc -= 0.88 * ar * ac
                cc -= 0.88 * ac * ac
                re -= 0.88 * ar * e
                ce -= 0.88 * ac * e
                ridge = 0.035 * (rr + cc) + 0.000025
                rr += ridge
                cc += ridge
                determinant = rr * cc - rc ** 2
                update = np.stack([(cc * re - rc * ce) / determinant,
                                   (rr * ce - rc * re) / determinant])
                update = gaussian_filter(update, (0, 1.6, 2.0), mode="nearest")
                displacement += 0.76 * np.clip(update, -1.55, 1.55)
                displacement = gaussian_filter(displacement, (0, 1.8, 2.0), mode="nearest")
        return displacement

    @staticmethod
    def _interpolate(residual, lines, width):
        """Condition depth bands on the observed angular samples."""
        slow = gaussian_filter1d(residual, 2.3, axis=0, mode="nearest")
        smooth = gaussian_filter1d(residual, 0.80, axis=0, mode="nearest")
        bands = (slow, smooth - slow, residual - smooth)
        angular_offset = np.arange(width)[:, None] - lines
        correction = np.zeros((residual.shape[0], width))
        innovation = np.zeros_like(residual)
        for band, scale, nugget in zip(bands, (12.0, 4.4, 1.9), (0.03, 0.12, 0.28)):
            covariance = (1 + np.abs(angular_offset) / scale) * np.exp(
                -np.abs(angular_offset) / scale
            )
            sampled_covariance = covariance[lines] + nugget * np.eye(len(lines))
            precision = np.linalg.inv(sampled_covariance)
            coefficients = band @ precision
            correction += coefficients @ covariance.T
            # The precision diagonal converts the fit into leave-one-line-out errors.
            innovation += coefficients / precision.diagonal()
        return correction, innovation

    def posterior_sample(self, measurements, mask, previous, seed):
        current_mask = mask[..., -1]
        lines = np.flatnonzero(np.any(current_mask, axis=0))
        observed = measurements[:, lines, -1]
        displacement = self._register(observed, lines)
        material = self.grid + displacement
        self.velocity = displacement - self.displacement
        # Invert the preceding material map to carry appearance in tissue coordinates.
        coordinates = self.grid + self.velocity
        for _ in range(3):
            coordinates = material - np.stack([
                self._warp(component, coordinates) for component in self.displacement
            ])
        self.displacement = displacement
        appearance = 0.92 * self._warp(self.appearance, coordinates)
        prediction = self._warp(self.calibration, material) + appearance
        correction, innovation = self._interpolate(
            observed - prediction[:, lines], lines, prediction.shape[1]
        )
        center = np.clip(prediction + correction, 0, 1)
        self.appearance = center - (prediction - appearance)

        offsets = self.grid[1, 0, :, None] - lines
        distance = np.min(np.abs(offsets), axis=-1)
        depth_error = gaussian_filter1d(innovation ** 2, 4.0, axis=0, mode="nearest")
        weights = np.exp(-0.5 * (offsets / 9.0) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        local_error = np.sqrt(depth_error @ weights.T)
        dr, dc = np.gradient(center)
        gradient = np.sqrt(gaussian_filter(dr ** 2 + dc ** 2, 1.15, mode="nearest"))
        radius = (0.004 + 1.04 * local_error + 0.22 * gradient)
        radius *= np.sqrt(1 - np.exp(-distance / 2.3))

        # Keep the interval centered in expectation even at the envelope limits.
        lower = np.minimum(radius, np.minimum(center, 3 * (1 - center)))
        upper = np.minimum(radius, np.minimum(1 - center, 3 * center))
        middle = 0.5 * (lower - upper)
        variation = 0.42 * np.minimum(middle + lower, upper - middle)

        result = np.empty((4, *measurements.shape), dtype=np.float64)
        if previous is None:
            result[..., 0] = 0
            result[..., 1] = self.calibration
        else:
            result[..., :2] = previous[..., 1:]
        result[..., 2] = np.clip(np.stack([
            center - lower,
            center + middle - variation,
            center + middle + variation,
            center + upper,
        ]), 0, 1)
        result[..., 2][:, current_mask] = measurements[..., 2][current_mask]
        return result
