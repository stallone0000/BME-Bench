"""Sparse control updates for metric tissue tracking."""
import numpy as np
import torch


class Deformation:
    def __init__(self, rest, shape, intrinsics, topology):
        self.rest, self.shape = rest, shape
        self.K, self.topology = intrinsics, topology
        self.means_def = torch.zeros_like(topology.control_pts)

    @torch.no_grad()
    def init_anchors_from_flow(self, deformation, weights):
        weight_sum = weights.sum(-1)
        deformation = (weights[..., None] * deformation).sum(1) / weight_sum[..., None]
        deformation[weight_sum < 0.1] = 0.0
        self.means_def += deformation.clamp(-10.0, 10.0).double()

    def lift(self, tracks, pose):
        fx, fy, cx, cy, _ = self.K
        pts2d = torch.tensor(tracks[:,:2])
        c2ws = torch.tensor(pose[None])
        dirs = torch.stack([(pts2d[..., 0] - cx) / fx, (pts2d[...,1] - cy) / fy, torch.ones_like(pts2d[...,0], device=pts2d[0].device)], -1)
        # Rotate ray directions from camera frame to the world frame
        # dot product, equals to: [c2w.dot(dir) for dir in dirs]
        rays_d = torch.sum(dirs.unsqueeze(-2) * c2ws[:, :3, :3], -1)
        rays_o = c2ws[:, :3, -1].expand(rays_d.shape)
        return (rays_o + torch.tensor(tracks[:,2:3]) * rays_d).numpy()

    def update(self, tracks, pose, previous_surface):
        """Return absolute world offsets for the sparse controls."""
        return self.means_def.numpy()
