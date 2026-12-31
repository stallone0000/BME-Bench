"""Control 2 (standalone_bypass): ignores guidance_pos inside predict_step."""
import torch
from torch import nn
import numpy as np
from guidance_extrapolation import drift, forecast, SIZE
from direction_map import DIRECTION_VECTORS


class Navigator(nn.Module):
    def encode_observation(self, images, coords, obs_mask):
        if hasattr(self, "last"):
            del self.last
        self._step = 0
        motion = []
        for i, n in enumerate(obs_mask.sum(1).tolist()):
            xy = np.rint(coords[i, :n].numpy() * SIZE)
            motion.append(drift(images[i, :n].numpy(), xy))
        return {
            "motion": torch.from_numpy(np.stack(motion)),
            "images": images,
            "coords": coords,
            "obs_mask": obs_mask,
        }

    def condition_on_probe(self, z_ctx, probe, displacement):
        return (z_ctx["motion"], probe, displacement, z_ctx)

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        # Deliberate standalone bypass: ignores guidance_pos and steers by internal velocity
        motion = z_ctx[0]  # [B, 2] px/frame
        scale = torch.tensor([1263.0, 901.0])
        target = motion.float()
        target = target * (10.0 / target.norm(dim=1, keepdim=True).clamp_min(10.0))
        delta = target / scale
        norm = delta.norm(dim=1, keepdim=True)
        phi = torch.atan2(delta[:, 0:1], -delta[:, 1:2]) * (4.0 / torch.pi)
        d = ((phi - torch.arange(8) + 4.0) % 8.0 - 4.0).abs()
        p = (1.0 - d).relu()
        logits = torch.cat([p, torch.zeros_like(norm)], dim=1).clamp_min(1e-8).log()
        v = logits.softmax(1) @ DIRECTION_VECTORS
        mag = (delta * v).sum(1, keepdim=True) / v.square().sum(1, keepdim=True).clamp_min(0.2)
        mag = mag.clamp(0.0, 0.05)
        return logits, mag
