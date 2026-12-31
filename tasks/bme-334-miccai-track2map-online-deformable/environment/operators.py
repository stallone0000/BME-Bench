"""Shared geometry for calibrated camera tracks and sparse map readout."""
import torch
from scipy.spatial import KDTree
from pose_utils import apply_se3_delta


class Motion:
    flow_dir_gate_min_mag = 0.12
    pose_no_prior_vo_static_skip_use_tool_mask = True
    flow_dir_gate_min_pixels = 4
    flow_dir_gate_max_points = 0
    flow_dir_gate_use_magnitude_weight = False

    def _estimate_motion_from_flow_components(self, flow_x, flow_y, tool_mask=None):
        if flow_x is None or flow_y is None:
            return None
        if flow_x.ndim == 3:
            flow_x = flow_x.squeeze(0)
        if flow_y.ndim == 3:
            flow_y = flow_y.squeeze(0)
        flow_mag = torch.sqrt(flow_x * flow_x + flow_y * flow_y)
        valid = torch.isfinite(flow_x) & torch.isfinite(flow_y) & torch.isfinite(flow_mag)
        valid &= flow_mag >= self.flow_dir_gate_min_mag

        if self.pose_no_prior_vo_static_skip_use_tool_mask and tool_mask is not None:
            if tool_mask.ndim == 4:
                tool_valid = tool_mask[:, 0].squeeze(0).bool()
            elif tool_mask.ndim == 3:
                tool_valid = tool_mask.squeeze(0).bool()
            else:
                tool_valid = tool_mask.bool()
            valid &= tool_valid

        valid_idx = torch.where(valid)
        n_valid = int(valid_idx[0].numel())
        if n_valid < self.flow_dir_gate_min_pixels:
            return None

        if self.flow_dir_gate_max_points > 0 and n_valid > self.flow_dir_gate_max_points:
            perm = torch.randperm(n_valid, device=flow_x.device)[: self.flow_dir_gate_max_points]
            ys = valid_idx[0][perm]
            xs = valid_idx[1][perm]
        else:
            ys = valid_idx[0]
            xs = valid_idx[1]

        theta = torch.atan2(flow_y[ys, xs], flow_x[ys, xs])
        mag = flow_mag[ys, xs]
        if self.flow_dir_gate_use_magnitude_weight:
            weights = mag.clamp_min(1e-6)
            weights = weights / weights.sum().clamp_min(1e-6)
            mean_cos = torch.sum(torch.cos(theta) * weights)
            mean_sin = torch.sum(torch.sin(theta) * weights)
            mean_mag = float(torch.sum(mag * weights).item())
        else:
            mean_cos = torch.mean(torch.cos(theta))
            mean_sin = torch.mean(torch.sin(theta))
            mean_mag = float(torch.mean(mag).item())

        resultant = torch.sqrt(mean_cos * mean_cos + mean_sin * mean_sin).clamp(1e-6, 1.0)
        flow_dir_std = float(torch.sqrt(torch.clamp(-2.0 * torch.log(resultant), min=0.0)).item())
        flow_dir_mean = float(torch.atan2(mean_sin, mean_cos).item())
        return {
            'flow_dir_std': flow_dir_std,
            'flow_dir_mean': flow_dir_mean,
            'flow_dir_resultant': float(resultant.item()),
            'flow_mag_mean': mean_mag,
            'flow_valid_points': int(theta.shape[0]),
        }

    def statistics(self, previous, current):
        visible = (previous[:,3] > 0) & (current[:,3] > 0)
        flow = torch.tensor(current[:,:2] - previous[:,:2]).T
        return self._estimate_motion_from_flow_components(
            flow[0:1], flow[1:2], torch.tensor(visible[None]))


class SparseMap:
    def __init__(self, rest, ids):
        self.means = torch.as_tensor(rest)
        self.init_topology(self.means, torch.as_tensor(ids), k=9)
        self.rot_def = torch.zeros((len(ids), 4), dtype=torch.float64)

    def init_topology(self, means, anchor_ids, classes=None, k=4, eps=0.0):
        """
            select a subset of points from the collection of Gaussians as control points
            init topology between control points
            init Gaussian kernel weights for all Gaussians for fast interpolation
        """
        means_np = means.detach().cpu().numpy()
        anchor_ids_np = anchor_ids.cpu().numpy()
        tree = KDTree(means_np[anchor_ids_np])
        neighbour_dists, neighbours = tree.query(means_np, k=k, eps=eps)

        self.control_pts = means[anchor_ids].detach()
        self.neighbour_dists = torch.tensor(neighbour_dists, device=means.device, dtype=means.dtype)
        self.neighbours = torch.tensor(neighbours, device=means.device)
        self.neighbour_weights = torch.exp(-0.57*(self.neighbour_dists))
        self.neighbour_weights_sum = self.neighbour_weights.sum(dim=-1).clamp(1e-2)
        self.means_cache, self.rot_cache = [None, None], [None, None]

    def interpolate(self, time=None):
        """
            fast approximation to Gaussian Kernel Interpolation using pre-computed weights of k-most important
            control points
        """
        assert self.means_def.shape[0] > self.neighbours.max()
        means_def = (self.neighbour_weights[...,None] * self.means_def[self.neighbours]).sum(dim=1) / self.neighbour_weights_sum[...,None]
        rot_def = (self.neighbour_weights[...,None] * self.rot_def[self.neighbours]).sum(dim=1) / self.neighbour_weights_sum[...,None]
        return means_def, rot_def

    def get_deformed_means(self, means):
        return means + self.interpolate()[0]

    def read(self, offsets):
        self.means_def = torch.as_tensor(offsets, dtype=torch.float64)
        return self.get_deformed_means(self.means).numpy()


def compose(previous, delta):
    return apply_se3_delta(torch.tensor(previous), torch.as_tensor(delta, dtype=torch.float64)).numpy()
