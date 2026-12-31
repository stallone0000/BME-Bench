"""Online calibrated reconstruction. Extend this class at the pose update."""
import numpy as np
import torch


class Reconstruction:
    def __init__(self, rest, shape, intrinsics, topology):
        self.rest, self.shape = rest, shape
        self.K, self.topology = intrinsics, topology

    @staticmethod
    def _solve_rigid(src: torch.Tensor, dst: torch.Tensor):
        src_mean = src.mean(dim=0, keepdim=True)
        dst_mean = dst.mean(dim=0, keepdim=True)
        cov_m = (src - src_mean).transpose(0, 1) @ (dst - dst_mean)
        U, _, Vh = torch.linalg.svd(cov_m)
        rot_m = Vh.transpose(-2, -1) @ U.transpose(-2, -1)
        if torch.det(rot_m) < 0:
            Vh[-1, :] *= -1
            rot_m = Vh.transpose(-2, -1) @ U.transpose(-2, -1)
        trans_v = dst_mean.squeeze(0) - rot_m @ src_mean.squeeze(0)
        return rot_m, trans_v


    def estimate(self, tracks, prior, stats, previous, surface):
        """Return the right increment from the last camera to this camera."""
        return np.zeros(6)
