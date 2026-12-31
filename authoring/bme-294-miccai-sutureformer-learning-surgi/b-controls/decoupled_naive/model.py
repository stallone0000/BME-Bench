"""Wrong control 3: clean optimal 2-neighbor Navigator tracking guidance_pos."""
import math
import torch
from torch import nn

from direction_map import DIRECTION_VECTORS


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dirs", DIRECTION_VECTORS.clone())

    def encode_observation(self, images, coords, obs_mask):
        return coords[:, 0].clone()

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        B = current_pos.shape[0]
        device = current_pos.device
        delta = guidance_pos - current_pos  # [B, 2] normalized
        logits = torch.full((B, 9), -30.0, dtype=torch.float32, device=device)
        mags = torch.zeros((B, 1), dtype=torch.float32, device=device)

        dirs = self.dirs[:8].to(device)
        # Angles of the 8 unit vectors (clockwise from up = -pi/2)
        dir_angles = torch.atan2(dirs[:, 1], dirs[:, 0])

        for b in range(B):
            dx = float(delta[b, 0].item())
            dy = float(delta[b, 1].item())
            norm = math.hypot(dx, dy)
            if norm < 1e-6:
                logits[b, 8] = 0.0
                mags[b, 0] = 0.0
                continue

            # Find two adjacent directions straddling (dx, dy)
            ang = math.atan2(dy, dx)
            # Direction indices in clockwise order: 0(-pi/2),1(-pi/4),2(0),3(pi/4),4(pi/2),5(3pi/4),6(pi),7(-3pi/4)
            # Map angle to sector in [0, 8)
            sector_f = ((ang + math.pi / 2.0) % (2.0 * math.pi)) / (math.pi / 4.0)
            i0 = int(math.floor(sector_f)) % 8
            i1 = (i0 + 1) % 8
            alpha = (sector_f - math.floor(sector_f)) * (math.pi / 4.0)

            s0 = math.sin(math.pi / 4.0 - alpha)
            s1 = math.sin(alpha)
            denom = s0 + s1
            p0 = max(s0 / denom, 1e-7)
            p1 = max(s1 / denom, 1e-7)

            logits[b, i0] = math.log(p0)
            logits[b, i1] = math.log(p1)

            wdir = p0 * dirs[i0] + p1 * dirs[i1]
            wn = float(wdir.norm().item())
            mag = min(norm / max(wn, 1e-6), 0.05)
            mags[b, 0] = mag

        return logits, mags
