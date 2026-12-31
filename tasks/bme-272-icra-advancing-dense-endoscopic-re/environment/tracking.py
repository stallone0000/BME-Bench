"""Frame tracking and projective residuals."""
import torch
import numpy as np


def get_loss(render_points, real_points, real_normal, mask):
    """Absolute projective depth and normal residuals on a valid subset."""
    losses = {}
    depth = render_points[..., 2]
    mask_point = mask.reshape(-1)
    normal_real_vec = real_normal.reshape(-1, 3)[mask_point][..., None]
    point_err = (render_points.reshape(-1, 3)[mask_point] -
                 real_points.reshape(-1, 3)[mask_point])[:, None, :]
    real_dir_dist = torch.bmm(point_err, normal_real_vec)
    losses['point2plane'] = torch.abs(real_dir_dist).flatten()
    losses['depth'] = torch.abs(real_points[..., 2] - depth)[mask]
    return losses


def track(cloud, normals, scale2, K, prior):
    """Return world-to-camera poses and optional private mapping state."""
    raise NotImplementedError
