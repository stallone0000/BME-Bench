"""Wrong control 2: standalone-bypass Navigator (ignores guidance_pos)."""
import torch
from torch import nn


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_observation(self, images, coords, obs_mask):
        B = coords.shape[0]
        vel = torch.zeros(B, 2, dtype=torch.float32, device=coords.device)
        for b in range(B):
            n = int(obs_mask[b].sum().item())
            if n >= 2:
                vel[b] = coords[b, n - 1] - coords[b, n - 2]
        return vel

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        # Completely ignores guidance_pos and just moves by last velocity
        B = current_pos.shape[0]
        logits = torch.zeros(B, 9, dtype=torch.float32, device=current_pos.device)
        logits[:, 2] = 2.0
        mag = z_ctx.norm(dim=-1, keepdim=True).clamp(0.0, 0.01)
        return logits, mag
