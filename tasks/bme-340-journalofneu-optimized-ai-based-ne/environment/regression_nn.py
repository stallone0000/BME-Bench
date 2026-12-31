"""Interface between response estimation and calibrated readouts."""
import numpy as np


def standardize(train_betas, test_betas):
    epsilon = 1e-10
    norm_mean_train = np.mean(train_betas, axis=0)
    norm_std_train = np.std(train_betas, axis=0, ddof=1)
    train_betas = (train_betas - norm_mean_train) / (norm_std_train+epsilon)
    test_betas = (test_betas - norm_mean_train) / (norm_std_train+epsilon)
    return train_betas, test_betas


# Estimation extension
def recover(data, train_betas, response, state):
    """Return one physical beta vector per unknown stimulus."""
    raise NotImplementedError
