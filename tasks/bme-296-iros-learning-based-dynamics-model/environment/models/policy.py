import torch
from torch import nn


class Policy(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self._policy = Planner(dynamics)
        self.u_clip = 10.

    def forward(self, input, h):
        obs, last, ref, loads = input
        origin_control = self._policy(obs, h, last, ref, loads)
        denormed_control = origin_control.cumsum(1) + last[:, None, :]
        return denormed_control.contiguous().flatten(1)

    def constrain_control(self, u):
        """
        Constrain the control output.

        Args:
            u: Tensor [bs, output_dim=len*9], control of this step, unclamped

        Returns:
            control: Tensor [bs, output_dim=len*9], control of this step, clamped
        """
        original_shape = u.shape # [bs, len*9]
        bs = u.shape[0]

        # zeros constraint
        u = u.view(bs, -1, 3, 3)
        mean = u.mean(dim=3, keepdim=True)
        u = u - mean
        u = u.view(bs, -1, 9)

        # norm constraint
        max_val = u.abs().max(dim=2, keepdim=True).values
        scale = torch.clamp(self.u_clip / (max_val + 1e-5), max=1.0)
        u = u * scale

        return u.view(original_shape)

    def recur_forward(self, input, h):
        """
        Adapted to output control for this step.

        Args:
            input: Tensor [bs, ref_dim * ref_horizon + obs_dim],
                last ctl(if "u" in input_type), this obs and future ref_horizon ref_ee concatenated
            h: Tensor [bs, hidden_layers, hidden_dim], history embedding at current step
                or [bs, history_window, his_dim_per_step] for mlp

        Returns:
            control: Tensor [bs, output_dim], control of this step, clamped
        """
        denormed_control = self.forward(input, h)  # [bs, output_dim]
        denormed_control = self.constrain_control(denormed_control)
        return denormed_control


# EDIT BELOW
class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.dynamics = dynamics

    def forward(self, obs, h, last, ref, loads):
        """Return increments between successive motor commands."""
        return obs.new_zeros((len(obs), 30, 9))
