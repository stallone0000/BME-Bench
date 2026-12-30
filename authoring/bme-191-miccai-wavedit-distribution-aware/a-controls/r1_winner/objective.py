"""Spatial Gaussian velocity scores."""


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    residual = v_pred - v_target
    return 0.5 * ((-log_vars_map).exp() * residual.square() + log_vars_map)
