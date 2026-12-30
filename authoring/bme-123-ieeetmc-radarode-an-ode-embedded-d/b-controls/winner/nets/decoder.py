from torch import nn


class CNNLSTMDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, radar, quiet, kernel, count):
        # EDIT BELOW
        from scipy.ndimage import gaussian_filter1d, uniform_filter1d
        from scipy.signal import fftconvolve, firwin
        import numpy as np

        high = firwin(41, 0.70, pass_zero=False)
        quiet_high = fftconvolve(quiet, high[None, :], mode="same")[:, 20:-20]
        receiver = np.sqrt(np.mean(quiet_high**2, axis=1) / (high @ high))
        receiver = np.maximum(receiver, 1e-6)
        noise = quiet / receiver[:, None]
        data = radar / receiver[:, None]
        atoms = kernel / receiver[None, None, :, None]

        # Estimate the motion subspace in the packet band, above breathing.
        band = firwin(81, [0.055, 0.34], pass_zero=False)
        motion = fftconvolve(noise, band[None, :], mode="same")[:, 40:-40]
        covariance = motion @ motion.T / (motion.shape[1] * (band @ band))
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        modes = eigenvectors[:, -4:]
        power = np.maximum(eigenvalues[-4:] - 1.25, 0.)
        transform = np.eye(len(receiver)) + (
            modes * (1. / np.sqrt(1. + 2.4 * power) - 1.)
        ) @ modes.T

        # Bursts also raise the power above the usable packet frequencies.
        high_data = fftconvolve(data, high[None, :], mode="same")
        local_power = uniform_filter1d(high_data**2, 31, axis=-1) / (high @ high)
        burst = gaussian_filter1d(np.maximum(local_power - 2.6, 0.0), 4., axis=-1)
        weights = 1. / np.sqrt(1. + burst)

        data -= gaussian_filter1d(data, 11., axis=-1, mode="nearest")
        atoms = np.pad(atoms, ((0, 0), (0, 0), (0, 0), (19, 19)))
        atoms -= gaussian_filter1d(atoms, 11., axis=-1, mode="constant")
        atoms = atoms.transpose(0, 1, 3, 2).copy()
        return (data.T.copy(), atoms, weights.T.copy(), count,
                transform, modes, power)
