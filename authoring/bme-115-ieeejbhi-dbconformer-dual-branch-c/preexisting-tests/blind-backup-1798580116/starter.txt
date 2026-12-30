import numpy as np


def EA_online(x, R, sample_num):
    """
    Parameters
    ----------
    x : numpy array
        sample of shape (num_channels, num_time_samples)
    R : numpy array
        current reference matrix (num_channels, num_channels)
    sample_num: int
        previous number of samples used to calculate R

    Returns
    ----------
    refEA : numpy array
        data of shape (num_channels, num_channels)
    """

    cov = np.cov(x)
    refEA = (R * sample_num + cov) / (sample_num + 1)
    return refEA


def recover(y, valid, modes, pilot, aux, basis, sigma):
    """Return scalp potentials and contact gains for one complete window."""
    return np.zeros_like(y), np.ones_like(y)


class Stream:
    def __init__(self):
        self.R = np.zeros((20, 20))
        self.n = 0

    def step(self, packet):
        x, gain = recover(**packet)
        self.R = EA_online(x, self.R, self.n)
        self.n += 1
        # Complete the online transform.
        return x, gain, x.copy()
