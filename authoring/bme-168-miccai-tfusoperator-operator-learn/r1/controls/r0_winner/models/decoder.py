from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import SinusoidalPE3D


# ---------------------------------------------------------------------------
# Plain cross-attention block (K and V from the same source)
# ---------------------------------------------------------------------------

class CrossAttentionBlock(nn.Module):
    """
    Pre-norm cross-attention with K and V drawn from the same tensor.

    Forward:
        q_n  = LN(q)
        kv_n = LN(kv)
        q   <- q + Attn(q_n, kv_n, kv_n)
        q   <- q + MLP(LN(q))
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(dropout)

        hidden = int(dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # q: (B, Nq, d) | kv: (B, Nkv, d)
        B, Nq, d = q.shape
        Nkv = kv.size(1)
        H, Hd = self.num_heads, self.head_dim

        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)

        qh = self.to_q(qn).view(B, Nq, H, Hd).transpose(1, 2)
        kh, vh = self.to_kv(kvn).chunk(2, dim=-1)
        kh = kh.view(B, Nkv, H, Hd).transpose(1, 2)
        vh = vh.view(B, Nkv, H, Hd).transpose(1, 2)

        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, Nq, d)
        out = self.proj_drop(self.proj(out))

        q = q + out
        q = q + self.mlp(self.norm_mlp(q))
        return q


# ---------------------------------------------------------------------------
# Patch unembedding and folding back to a volume
# ---------------------------------------------------------------------------

def fold_patches_to_volume(
    patch_voxels: torch.Tensor,         # (B, Np, P, P, P)
    grid_shape: tuple[int, int, int],   # (Gx, Gy, Gz)
) -> torch.Tensor:
    """Fold z-fastest patch tokens into x,y,z order."""
    B, Np, P, _, _ = patch_voxels.shape
    Gx, Gy, Gz = grid_shape
    voxels = patch_voxels.view(B, Gx, Gy, Gz, P, P, P)

    # Within each patch, we used Conv3d(k=s=P) on input (H, W, D). The kernel
    # iterates over (P_x, P_y, P_z) in the same order as the spatial axes.
    # So patch_voxels[..., px, py, pz] sits at absolute voxel
    #     (ix*P + px, iy*P + py, iz*P + pz).
    # We assemble the volume by interleaving:
    #   final_x = ix * P + px,  final_y = iy*P + py,  final_z = iz*P + pz
    # Achieve this via permute + reshape:
    #     current axes: (B, Gx, Gy, Gz, Px, Py, Pz)
    #     target axes : (B, Gx, Px, Gy, Py, Gz, Pz)
    voxels = voxels.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    volume = voxels.view(B, Gx * P, Gy * P, Gz * P)
    return volume

def _build_intra_patch_coords(P: int, dtype=torch.float32) -> torch.Tensor:
        """
        Local coords of P^3 voxels inside one patch, in [-1, 1]^3.
        Order matches the row-major z-fastest convention used by fold_patches_to_volume:
            local index l = lz + P * (ly + P * lx),  lz fastest.
        Returns (P^3, 3).
        """
        # P samples in [-1+1/P, 1-1/P]: voxel centers within the patch.
        s = (torch.arange(P, dtype=dtype) + 0.5) / P * 2 - 1   # (P,)
        LX, LY, LZ = torch.meshgrid(s, s, s, indexing='ij')     # (P, P, P) each
        coords = torch.stack([LX, LY, LZ], dim=-1).reshape(-1, 3)  # (P^3, 3)
        return coords

# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Map latent z^L (B, M, d) + focal patch coords -> output volume (B, H, W, D).

    Args:
        embed_dim:     d. Must match encoder/processor.
        patch_size:    P. Must match encoder.
        grid_shape:    (Gx, Gy, Gz) patch grid of the focal ROI.
                       For a 112^3 input with P=4 this is (28, 28, 28).
        num_heads:     attention heads for the decoder cross-attention.
        mlp_ratio:     MLP expansion in the cross-attention block.
        dropout:       dropout in attention/MLP.
        coord_pe_bands: number of sinusoidal bands per axis. None -> d//6.

    Forward inputs:
        z          : (B, M, d) — latent processor output.
        focal_coords: (B, N_A, 3) — patch-center coords in normalized frame,
                      in the same token order as the encoder produced
                      (z-fastest within (Gx, Gy, Gz)).

    Returns:
        p_max_pred: (B, Gx*P, Gy*P, Gz*P) — predicted output field.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        patch_size: int = 4,
        grid_shape: tuple[int, int, int] = (28, 28, 28),
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        coord_pe_bands: int | None = None,
        intra_pe_bands: int | None = None,
        coord_max_freq: float | None = None,
    ):
        super().__init__()
        if embed_dim % 6 != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by 6")
        Gx, Gy, Gz = grid_shape
        self.grid_shape = grid_shape
        self.patch_size = patch_size
        self.num_patches = Gx * Gy * Gz

        # Decoder owns its own coord PE + MLP, distinct from the encoder's.
        self.coord_pe = SinusoidalPE3D(embed_dim, num_bands=coord_pe_bands,
                                       max_freq=coord_max_freq)
        self.coord_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Cross-attention: Q from focal coords, K=V from z^L.
        self.xattn = CrossAttentionBlock(
            dim=embed_dim, num_heads=num_heads,
            mlp_ratio=mlp_ratio, dropout=dropout,
        )

        # Unembed each patch token to P^3 voxel values (scalar output channel).
        # self.unembed = nn.Linear(embed_dim, patch_size ** 3, bias=True)

        # --- intra-patch coord-query head (replaces Linear(d, P^3)) ---
        # local coord -> PE -> MLP -> d-dim "basis" vector.
        # Then voxel value = <patch_token, basis(x_local)>.
        self.intra_pe = SinusoidalPE3D(embed_dim, num_bands=intra_pe_bands,
                                       max_freq=coord_max_freq)
        self.intra_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Pre-compute intra-patch local coords as buffer.
        local = _build_intra_patch_coords(patch_size)         # (P^3, 3)
        self.register_buffer("intra_local_coords", local, persistent=False)

    def forward(self, z: torch.Tensor, focal_coords: torch.Tensor) -> torch.Tensor:
        """
        z           : (B, M, d)
        focal_coords: (B, N_A, 3) with N_A == Gx*Gy*Gz, in normalized [-1, 1]^3.

        Returns:
            (B, Gx*P, Gy*P, Gz*P)
        """
        B, M, d = z.shape
        Np = focal_coords.size(1)
        if Np != self.num_patches:
            raise ValueError(
                f"focal_coords has {Np} tokens but grid_shape implies "
                f"{self.num_patches}"
            )

        # Build queries from focal patch coordinates.
        q_pe = self.coord_pe(focal_coords)                  # (B, Np, d)
        q = self.coord_mlp(q_pe)                            # (B, Np, d)

        # Cross-attend into the latent.
        patch_tokens = self.xattn(q=q, kv=z)                # (B, Np, d)

        # Unembed each token to P^3 voxel values.
        P = self.patch_size
        # patch_voxels = self.unembed(patch_tokens)           # (B, Np, P^3)
        # patch_voxels = patch_voxels.view(B, Np, P, P, P)    # (B, Np, P, P, P)

        # # Fold back to the volume.
        # volume = fold_patches_to_volume(patch_voxels, self.grid_shape)
        # return volume                                       # (B, Gx*P, Gy*P, Gz*P)

        # local coords -> basis vectors of shape (P^3, d).
        # intra_pe expects (B, N, 3); we add a singleton batch dim and squeeze back.
        local = self.intra_local_coords.unsqueeze(0)          # (1, P^3, 3)
        basis = self.intra_mlp(self.intra_pe(local))          # (1, P^3, d)
        basis = basis.squeeze(0)                              # (P^3, d)

        # voxel value = inner product between patch_token and basis row.
        # patch_tokens: (B, Np, d). basis: (P^3, d).
        # out: (B, Np, P^3)
        patch_voxels = torch.einsum("bnd,pd->bnp", patch_tokens, basis)

        # Reshape to (B, Np, P, P, P) using the same row-major (z-fastest within patch)
        # order assumed by fold_patches_to_volume.
        patch_voxels = patch_voxels.view(B, Np, P, P, P)

        # Fold back to volume.
        volume = fold_patches_to_volume(patch_voxels, self.grid_shape)
        return volume

    # Extension point
    def carriers(self, case, raw):
        """Attach propagation phase to the frozen sector magnitudes."""
        import numpy as np

        offsets = np.arange(12) - 5.5
        voxels = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"),
                          axis=-1).reshape(-1, 3)
        distance = voxels @ case["axis"].T
        phase = (2 * np.pi / 1.5) * (case["hz"][:, None, None] / 1e6) * distance
        magnitude = raw.detach().numpy().reshape(3, 16, -1).transpose(0, 2, 1)
        return np.clip(magnitude, 0, 1) * np.exp(1j * phase)

    def compound(self, case, kernel, delay, log_tx):
        """Synthesize the peak magnitude of the coherent sector sum."""
        import numpy as np

        from .calibration import sector_response

        gain = sector_response(case["hz"] / 1e6, delay, log_tx)
        pressure = np.abs((case["drive"] * gain[:, None, :])
                          @ kernel.transpose(0, 2, 1))
        return pressure.reshape(3, -1, 12, 12, 12)
