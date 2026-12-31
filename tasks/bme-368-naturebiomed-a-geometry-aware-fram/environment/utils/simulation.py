"""Sensor preparation and prior adaptation for simulated evoked EEG."""
import numpy as np


def prepare_sim_data(eeg_data, leadfield, xyz, evals, emodes):
    """Return response, whitener and prior factor. See CONTRACT.md."""
    # Replace the incomplete stationary preparation.
    half_len = eeg_data.shape[1] // 2
    data_first_half = eeg_data[:, :half_len]
    data_second_half = eeg_data[:, half_len:]
    noise_cov = np.cov(data_first_half)
    W = np.eye(len(noise_cov))
    F = np.eye(evals.size)
    return data_second_half.copy(), W, F
