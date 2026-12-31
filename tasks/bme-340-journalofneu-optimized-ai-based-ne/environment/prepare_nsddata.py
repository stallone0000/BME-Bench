"""Localizer preparation and event response estimation."""
import numpy as np


def average(fmri, labels):
    train_im_idx = np.unique(labels)
    sig_train = {idx: np.flatnonzero(labels == idx) for idx in train_im_idx}
    fmri_array = np.zeros((len(train_im_idx), fmri.shape[1]))
    for i, idx in enumerate(train_im_idx):
        fmri_data = []
        for sig_idx in sorted(sig_train[idx]):
            fmri_data.append(fmri[sig_idx])
        fmri_array[i] = np.mean(fmri_data, axis=0)
    return fmri_array


# Estimation extension
def estimate(data, train_betas):
    """Return (response, state) for the second stage."""
    raise NotImplementedError
