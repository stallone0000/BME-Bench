"""Surface initialization and map update."""
import numpy as np
import torch


def initialize_params(init_pt_cld, mean3_sq_dist):
    num_pts = init_pt_cld.shape[0]
    means3D = init_pt_cld[:, :3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1))
    logit_opacities = torch.zeros((num_pts, 1), dtype=torch.float)
    params = {
        'means3D': means3D,
        'rgb_colors': init_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist.clamp_min(1.e-12)))[..., None], (1, 2)),
    }
    return params


def update(cloud, normals, scale2, K, poses, state):
    """Return refined poses, dense anchor depth and canonical RGB, optionally followed by scan coefficients."""
    raise NotImplementedError
