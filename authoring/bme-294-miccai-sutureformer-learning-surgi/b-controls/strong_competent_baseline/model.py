"""Wrong control 4: Strong competent multi-modal Navigator.

- encode_observation estimates constant tissue velocity v_tissue via masked phase correlation
  on the red-brown endoscopic tissue background across consecutive observed crops.
- predict_step computes exact 2-neighbor convex-combination direction logits + magnitude
  in normalized (1263, 901) space, minimizing Direction Brier while exactly tracking guidance_pos.
"""

import math
import cv2
import numpy as np
import torch
from torch import nn

from direction_map import DIRECTION_VECTORS


def _estimate_tissue_velocity(frames_rgb: np.ndarray, obs_px: np.ndarray) -> np.ndarray:
    """Estimate constant tissue velocity (vx, vy) in px/frame via phase correlation on masked crops."""
    n = len(frames_rgb)
    if n < 2:
        return np.zeros(2, dtype=np.float32)

    # Use red channel minus blue penalty, masking out metallic shank (B > R) and black border padding
    hann = cv2.createHanningWindow((128, 128), cv2.CV_32F)
    vels = []
    for t in range(n - 1):
        f0 = frames_rgb[t]
        f1 = frames_rgb[t + 1]
        # Grayscale emphasizing warm tissue texture
        g0 = (0.65 * f0[:, :, 0] + 0.35 * f0[:, :, 1]).astype(np.float32)
        g1 = (0.65 * f1[:, :, 0] + 0.35 * f1[:, :, 1]).astype(np.float32)

        # Mask out shank / specular / black border
        m0 = (f0[:, :, 0] > 0.08) & ((f0[:, :, 2] - f0[:, :, 0]) < 0.05) & (f0[:, :, 2] < 0.85)
        m1 = (f1[:, :, 0] > 0.08) & ((f1[:, :, 2] - f1[:, :, 0]) < 0.05) & (f1[:, :, 2] < 0.85)
        med0 = float(np.median(g0[m0])) if m0.any() else 0.5
        med1 = float(np.median(g1[m1])) if m1.any() else 0.5
        g0 = np.where(m0, g0 - med0, 0.0) * hann
        g1 = np.where(m1, g1 - med1, 0.0) * hann

        (sx, sy), resp = cv2.phaseCorrelate(g0, g1)
        # In crop coords, tissue moved by (sx, sy); crop center moved by obs_px[t+1] - obs_px[t]
        dp = obs_px[t + 1] - obs_px[t]
        v_est = np.array([sx + dp[0], sy + dp[1]], dtype=np.float64)
        if np.linalg.norm(v_est) <= 2.5 and resp > 0.05:
            vels.append(v_est)

    if not vels:
        return np.zeros(2, dtype=np.float32)
    v_med = np.median(np.stack(vels, axis=0), axis=0)
    norm = float(np.linalg.norm(v_med))
    if norm > 2.0:
        v_med = v_med * (2.0 / norm)
    return v_med.astype(np.float32)


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dirs", DIRECTION_VECTORS.clone())

    def encode_observation(self, images: torch.Tensor, coords: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        device = images.device
        scale = np.array([1263.0, 901.0], dtype=np.float64)
        out = torch.zeros(B, 2, dtype=torch.float32, device=device)
        for b in range(B):
            n = int(obs_mask[b].sum().item())
            rgb = images[b, :n, :3].permute(0, 2, 3, 1).cpu().numpy()
            obs_px = coords[b, :n].cpu().numpy().astype(np.float64) * scale
            v = _estimate_tissue_velocity(rgb, obs_px)
            out[b] = torch.from_numpy(v).to(device)
        return out

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        B = current_pos.shape[0]
        device = current_pos.device
        delta = guidance_pos - current_pos
        logits = torch.full((B, 9), -30.0, dtype=torch.float32, device=device)
        mags = torch.zeros((B, 1), dtype=torch.float32, device=device)
        dirs = self.dirs[:8].to(device)

        for b in range(B):
            dx = float(delta[b, 0].item())
            dy = float(delta[b, 1].item())
            norm = math.hypot(dx, dy)
            if norm < 1e-6:
                logits[b, 8] = 0.0
                mags[b, 0] = 0.0
                continue

            # Clamp single step to safe operating limit (12.5 px)
            px_dx = dx * 1263.0
            px_dy = dy * 901.0
            px_norm = math.hypot(px_dx, px_dy)
            if px_norm > 12.5:
                sc = 12.5 / px_norm
                dx *= sc
                dy *= sc
                norm = math.hypot(dx, dy)

            ang = math.atan2(dy, dx)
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
            mags[b, 0] = min(norm / max(wn, 1e-6), 0.05)

        return logits, mags
