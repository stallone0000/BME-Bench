"""Training diagnostic. Adapt the reduction for spatial risk tracking."""
import torch


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    log_vars_map = torch.clamp(log_vars_map, min=-10.0, max=10.0)
    precision = torch.exp(-log_vars_map)
    loss_map = 0.5 * precision * (v_pred - v_target) ** 2 + 0.5 * log_vars_map
    return loss_map.mean()
