"""Organ-specific quantitative features for the scalar log-dose heads."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        """Return [acquisition, organ, feature] for the fixed training loop."""
        uptake = np.asarray(x[:, :7], dtype=np.float64)
        error = np.asarray(x[:, 7:], dtype=np.float64)
        typical_tissue = np.maximum(np.median(uptake[:, :5], axis=1), 1e-6)
        blood = np.maximum(uptake[:, 6], 0.015 * typical_tissue)

        # Soft floors temper the logarithm of a weak, noisy compartment.
        # Limit the uncertainty term for paths with very little information.
        noise_floor = np.minimum(error[:, :6], blood[:, None])
        offset = 0.10 * blood[:, None] + 0.25 * noise_floor
        log_uptake = np.log(uptake[:, :6] + offset)
        log_blood = np.log(blood + 0.015 * typical_tissue)
        log_volume = np.log(np.maximum(volume, 1e-5))
        log_activity = log_uptake + log_volume

        features = np.empty((*log_volume.shape, 5), dtype=np.float64)
        features[..., 0] = log_uptake
        features[..., 1] = log_blood[:, None]
        features[..., 2] = log_volume
        features[..., 3] = log_activity[:, 1, None]
        features[:, 1, 3] = 0.5 * (log_uptake[:, 0] + log_uptake[:, 2])
        features[..., 4] = log_activity[:, 5, None]
        features[:, 5, 4] = 0.5 * (log_uptake[:, 0] + log_uptake[:, 2])
        return features
