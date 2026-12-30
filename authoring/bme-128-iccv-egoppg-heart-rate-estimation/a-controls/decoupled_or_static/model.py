"""Optical pulse reconstruction."""
import numpy as np


def diff_standardize_label(label):
    """Difference frames and normalization labels"""
    diff_labels = np.diff(label, axis=0)
    diff_standardize_labels = diff_labels / np.std(diff_labels)
    diff_standardize_labels = np.append(diff_standardize_labels, np.zeros(1), axis=0)  # (1, 3)
    diff_standardize_labels[np.isnan(diff_standardize_labels)] = 0
    return diff_standardize_labels


def forward(dc, weighted, support, quality, imu, fs):
    # Stationary top and bottom skin strips, frame exposure correction.
    d = weighted/(quality[:,None,None]*support*dc)
    rim = np.isin(np.arange(dc.shape[1])%20,[0,19])
    rest = d[:,:,rim].mean((1,2))
    strips = d[:,[0,1,2,-3,-2,-1]][:,:,~rim]
    return np.median(strips,axis=(1,2))-rest
