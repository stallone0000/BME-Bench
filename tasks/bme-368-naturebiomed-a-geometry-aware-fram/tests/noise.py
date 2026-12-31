import numpy as np


def add_noise_with_snr(data, snr, noise_cov):
    """Inject scaled noise while preserving the requested SNR across variants.

    :param data: Sensor time series shaped (n_channels, n_samples).
    :param snr: Target signal-to-noise ratio in decibels.
    :param noise_cov: Empirical noise covariance defining correlated samples.
    :return: Tuple ``(covariant, iid, diagonal)`` noisy versions of ``data``.
    """
    n_chan, n_samples = data.shape
    signal_power_total = np.sum(data**2)
    noise_power_total = signal_power_total / 10 ** (snr / 10)

    # Diagonalise the symmetrised covariance so correlated noise samples can be drawn analytically.
    eig_values, eig_vectors = np.linalg.eigh((noise_cov.data + noise_cov.data.T) / 2)
    eig_values[0] = 0

    # Rescale eigenbasis noise to match the target total noise power set by the SNR.
    cov_noise = (
        eig_vectors @ np.diag(np.sqrt(eig_values)) @ np.random.randn(n_chan, n_samples)
    )
    cov_noise *= np.sqrt(noise_power_total / np.sum(cov_noise**2))

    # Generate an iid reference realisation to benchmark against the correlated draw.
    noise_I = np.random.normal(
        0, np.sqrt(noise_power_total / (n_chan * n_samples)), data.shape
    )

    # Draw per-channel scales to build a diagonal noise model with heterogeneous variances.
    random_std_devs = np.random.rand(n_chan) * np.sqrt(
        noise_power_total / (n_chan * n_samples)
    )
    diag_noise = np.random.randn(n_chan, n_samples) * random_std_devs[:, np.newaxis]
    diag_noise *= np.sqrt(noise_power_total / np.sum(diag_noise**2))

    noisy_signal_cov = data + cov_noise
    noisy_signal_I = data + noise_I
    noisy_signal_diag = data + diag_noise

    return noisy_signal_cov, noisy_signal_I, noisy_signal_diag


def expand_topomap(leadfield, benchmark, snr, total_length, noise_cov):
    """Pad a benchmark activation, project to sensors, and add noisy variants.

    :param leadfield: Forward model shaped (n_channels, n_sources).
    :param benchmark: Source activity shaped (n_sources, n_times).
    :param snr: Desired signal-to-noise ratio in decibels.
    :param total_length: Final number of samples for the constructed signal.
    :param noise_cov: Noise covariance used for the correlated sample draw.
    :return: Tuple ``(covariant, iid, diagonal)`` sensor time series.
    """

    # Project the benchmark sources to sensor space via the leadfield.
    topomap = leadfield @ benchmark  # shape (n_channels, time_points)
    n_channels, topomap_len = topomap.shape

    pre_zeros = total_length // 2
    post_zeros = total_length - pre_zeros - topomap_len

    if post_zeros < 0:
        raise ValueError(
            "Benchmark is too long to fit into total_length with pre_zeros = total_length // 2."
        )

    zeros_front = np.zeros((n_channels, pre_zeros))
    zeros_end = np.zeros((n_channels, post_zeros))

    data = np.hstack([zeros_front, topomap, zeros_end])

    # Produce multiple noise variants from the same projected signal for later comparisons.
    noisy_signal_cov, noisy_signal_I, noisy_signal_diag = add_noise_with_snr(
        data, snr, noise_cov
    )
    return noisy_signal_cov, noisy_signal_I, noisy_signal_diag
