import numpy as np
def energy_features(magnitude, x, y, z):
    """ Compute energy features of the acceleration signal.

    Parameters:
        :param magnitude: (array-like) The vector magnitude of the acceleration signal.
        :param x: (array-like) The x component.
        :param y: (array-like) The y component.
        :param z: (array-like) The z component.

    Returns:
        :return: (dict) Dictionary containing computed energy features.

    Energy Features:
        - sma_mag: Signal Magnitude Area (SMA) of the acceleration signal.
        - power: Average power of the acceleration signal.
        - rms_mag: Root Mean Square (RMS) of the magnitude of the acceleration signal. """
    return {
        'sma_mag': np.sum(np.abs(x)) + np.sum(np.abs(y)) + np.sum(np.abs(z)),
        'power': np.mean(x ** 2 + y ** 2 + z ** 2),
        'rms_mag': np.sqrt(np.mean(np.square(magnitude))),
    }

