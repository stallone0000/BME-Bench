"""Pointwise Gaussian velocity scores."""

import torch


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    squared_error = (v_pred - v_target).square()
    return 0.5 * (torch.exp(-log_vars_map) * squared_error + log_vars_map)
