# Apache-2.0. Modified extract for scalar face statistics.
import numpy as np


def get_1d_mahalanobis_distance(
    values: np.ndarray, mean: float, std: float
) -> np.ndarray:
    """
    Calculate the Mahalanobis distance for 1-dimensional data. This is equivalent
    to the z-score.

    Parameters
    ----------
    values : np.ndarray
        Array of values.
    mean : float
        Mean value.
    std : float
        Standard deviation.

    Returns
    -------
    distance : np.ndarray
        Array of Mahalanobis distances.

    """
    distance = np.abs(values - mean) / np.maximum(std, 1e-9)
    return distance
