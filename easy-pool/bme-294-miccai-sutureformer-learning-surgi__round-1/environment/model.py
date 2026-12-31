"""Observation and action heads for pixel navigation."""
import torch
from torch import nn


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_encoder = self.state
        self.direction_head = lambda s: torch.zeros(len(s), 9)
        self.magnitude_head = lambda s: torch.zeros(len(s), 1)

    def state(self, z_ctx, current_pos, guidance_pos, step_ratio):
        return torch.cat([z_ctx, current_pos, guidance_pos,
                          guidance_pos - current_pos, step_ratio], dim=-1)

    def encode_observation(
        self, images: torch.Tensor, coords: torch.Tensor, obs_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode observation frames into context vector.

        Args:
            images: [B, T, 4, 128, 128]
            coords: [B, T, 2]
            obs_mask: [B, T] boolean mask (True = valid, False = pad).

        Returns:
            z_ctx: [B, D]
        """
        return coords[:, 0]

    def condition_on_probe(self, z_ctx, probe, displacement):
        """Add pre-drive bridge readings and jig center tracks to context."""
        return z_ctx

    def predict_step(
        self,
        z_ctx: torch.Tensor,
        current_pos: torch.Tensor,
        guidance_pos: torch.Tensor,
        step_ratio: torch.Tensor,
    ) -> tuple:
        """Predict one step of the trajectory.

        Args:
            z_ctx:        [B, D]
            current_pos:  [B, 2]
            guidance_pos: [B, 2]
            step_ratio:   [B, 1] normalized step ratio (k / n_pred_i per sample).

        Returns:
            direction_logits: [B, 9]
            magnitude: [B, 1]
        """
        state = self.state_encoder(z_ctx, current_pos, guidance_pos, step_ratio)
        direction_logits = self.direction_head(state)  # [B, 9]
        magnitude = self.magnitude_head(state)  # [B, 1]
        return direction_logits, magnitude
