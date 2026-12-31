# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import numpy as np
from functools import partial
import torch
import torch.nn as nn

def unsqueeze_xdim(z, xdim):
    bc_dim = (...,) + (None,) * len(xdim)
    return z[bc_dim]

class PETNoiseModulator(nn.Module):
    """
    Learn a spatial noise modulation factor from PET + semantic context.

    The model uses:
    - PET spatial features
    - Body part semantics
    - Organ presence semantics

    to decide the noise strength per pixel.

    Output is constrained to [min_scale, max_scale].
    """
    def __init__(
        self,
        in_ch: int = 1,
        hidden_ch: int = 32,
        min_scale: float = 0.3,
        max_scale: float = 1.5,
        # Semantic conditioning.
        num_body_parts: int = 11,
        num_organs: int = 36,
        semantic_embed_dim: int = 64,
    ):
        """
        Args:
            in_ch: Input channel count (PET is usually 1)
            hidden_ch: Hidden channel count
            min_scale: Minimum noise scale
            max_scale: Maximum noise scale
            num_body_parts: Number of body-part classes
            num_organs: Number of organ classes
            semantic_embed_dim: Semantic embedding dimension
        """
        super().__init__()
        self.min_scale = min_scale
        self.max_scale = max_scale

        # ===================== Semantic Embeddings =====================
        # Body part embedding (discrete labels).
        self.body_part_embed = nn.Embedding(num_body_parts + 1, semantic_embed_dim)  # +1 for unknown

        # Organ embedding (multi-label linear projection).
        self.organ_proj = nn.Linear(num_organs, semantic_embed_dim)

        # Semantic fusion MLP: body_part + organ -> modulation feature.
        self.semantic_mlp = nn.Sequential(
            nn.Linear(semantic_embed_dim * 2, hidden_ch),
            nn.SiLU(),
            nn.Linear(hidden_ch, hidden_ch),
        )

        # ===================== Spatial Feature Encoder =====================
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
        )

        # Semantic-spatial fusion (FiLM style).
        self.semantic_scale = nn.Linear(hidden_ch, hidden_ch)
        self.semantic_shift = nn.Linear(hidden_ch, hidden_ch)

        # Output head.
        self.head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch // 2, 3, padding=1),
            nn.GroupNorm(4, hidden_ch // 2),
            nn.SiLU(),
            nn.Conv2d(hidden_ch // 2, 1, 1),
            nn.Sigmoid(),  # Output in [0, 1].
        )

    def forward(
        self,
        pet: torch.Tensor,
        body_part: torch.Tensor = None,
        organ_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pet: PET image [B, 1, H, W]
            body_part: Body part index [B] (long tensor)
            organ_mask: Multi-hot organ mask [B, num_organs] (float tensor)

        Returns:
            noise_scale: Noise scale [B, 1, H, W] in [min_scale, max_scale]
        """
        batch = pet.shape[0]
        device = pet.device

        # ===================== PET Spatial Features =====================
        feat = self.encoder(pet)  # [B, hidden_ch, H, W]

        # ===================== Semantic Conditioning =====================
        # Body Part embedding
        if body_part is not None:
            bp_embed = self.body_part_embed(body_part)  # [B, semantic_embed_dim]
        else:
            # Use 0 (unknown) by default.
            bp_embed = self.body_part_embed(torch.zeros(batch, dtype=torch.long, device=device))

        # Organ embedding (multi-hot -> embed)
        if organ_mask is not None:
            organ_embed = self.organ_proj(organ_mask)  # [B, semantic_embed_dim]
        else:
            organ_embed = torch.zeros(batch, bp_embed.shape[-1], device=device)

        # Fuse semantic features.
        semantic_feat = torch.cat([bp_embed, organ_embed], dim=-1)  # [B, semantic_embed_dim * 2]
        semantic_feat = self.semantic_mlp(semantic_feat)  # [B, hidden_ch]

        # ===================== FiLM Modulation =====================
        # Modulate spatial features: feat = scale * feat + shift.
        scale = self.semantic_scale(semantic_feat).unsqueeze(-1).unsqueeze(-1)  # [B, hidden_ch, 1, 1]
        shift = self.semantic_shift(semantic_feat).unsqueeze(-1).unsqueeze(-1)  # [B, hidden_ch, 1, 1]

        feat = scale * feat + shift

        # ===================== Predict Noise Scale =====================
        scale_01 = self.head(feat)  # [B, 1, H, W], range [0, 1]

        # Map to [min_scale, max_scale].
        noise_scale = self.min_scale + (self.max_scale - self.min_scale) * scale_01

        return noise_scale

def compute_gaussian_product_coef(sigma1, sigma2):
    """ Given p1 = N(x_t|x_0, sigma_1**2) and p2 = N(x_t|x_1, sigma_2**2)
        return p1 * p2 = N(x_t| coef1 * x0 + coef2 * x1, var) """

    denom = sigma1**2 + sigma2**2
    coef1 = sigma2**2 / denom
    coef2 = sigma1**2 / denom
    var = (sigma1**2 * sigma2**2) / denom
    return coef1, coef2, var

class Diffusion():
    def __init__(self, betas, device):

        self.device = device

        # compute analytic std: eq 11
        std_fwd = np.sqrt(np.cumsum(betas))
        std_bwd = np.sqrt(np.flip(np.cumsum(np.flip(betas))))
        mu_x0, mu_x1, var = compute_gaussian_product_coef(std_fwd, std_bwd)
        std_sb = np.sqrt(var)

        # tensorize everything
        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.betas = to_torch(betas).to(device)
        self.std_fwd = to_torch(std_fwd).to(device)
        self.std_bwd = to_torch(std_bwd).to(device)
        self.std_sb  = to_torch(std_sb).to(device)
        self.mu_x0 = to_torch(mu_x0).to(device)
        self.mu_x1 = to_torch(mu_x1).to(device)

    def get_std_fwd(self, step, xdim=None):
        std_fwd = self.std_fwd[step]
        return std_fwd if xdim is None else unsqueeze_xdim(std_fwd, xdim)

    def q_sample(self, step, x0, x1, ot_ode=False, noise_scale=None):
        """
        Sample q(x_t | x_0, x_1), i.e. eq 11

        Args:
            step: Timestep [B] or scalar
            x0: Target image (T2) [B, C, H, W]
            x1: Source image (T1) [B, C, H, W]
            ot_ode: Whether to use OT-ODE (deterministic, no random noise)
            noise_scale: Optional spatial noise scale [B, 1, H, W]
                        from PETNoiseModulator for PET-guided noise injection

        Returns:
            xt: Noised image [B, C, H, W]
        """
        assert x0.shape == x1.shape
        batch, *xdim = x0.shape

        mu_x0  = unsqueeze_xdim(self.mu_x0[step],  xdim)
        mu_x1  = unsqueeze_xdim(self.mu_x1[step],  xdim)
        std_sb = unsqueeze_xdim(self.std_sb[step], xdim)

        xt = mu_x0 * x0 + mu_x1 * x1
        if not ot_ode:
            noise = torch.randn_like(xt)
            if noise_scale is not None:
                # PET-guided spatially adaptive noise.
                xt = xt + std_sb * noise_scale * noise
            else:
                xt = xt + std_sb * noise
        return xt.detach()


    def correct_source(self, x1, pet, body, scale, table, step, xt, sigma):
        """Return the estimated clean coil-corrected source."""
        raise NotImplementedError
