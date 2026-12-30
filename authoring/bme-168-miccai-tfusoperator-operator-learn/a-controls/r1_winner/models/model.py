from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import DualEncoder
from .conditioning import ConditioningModule
from .latent_processor import LatentProcessor
from .decoder import Decoder


class FieldModel(nn.Module):
    """
    Full transcranial focused-ultrasound neural operator.

    Args:
        embed_dim:      d, shared across all modules. Must be div by 6 and by num_heads.
        patch_size:     P, voxel-side of each patch. Same value used by encoder and
                        decoder; assumes both ROIs share the same voxel spacing.
        focal_grid:     (Gx, Gy, Gz) patch grid of the focal ROI (output grid).
                        For a 112^3 input with P=4, this is (28, 28, 28).
        num_latents:    M, fixed latent token count after Perceiver pool.
        num_heads:      attention heads for encoder pool, decoder cross-attn,
                        and latent processor blocks.
        depth:          L, number of latent processor blocks.
        mlp_ratio:      MLP expansion in all blocks.
        dropout:        attention/MLP dropout.
        use_dit:        if True, latent processor is DiT-conditioned via c.
                        If False, the processor ignores conditioning and the
                        model behaves as an unconditional (in the
                        transducer-parameter sense) operator.
        freq_range_hz:  range for frequency normalization (passed to
                        ConditioningModule).
        pos_scale_mm:   scale for transducer-position normalization.
        cond_dropout:   per-source null dropout probability for training-time
                        CFG-style conditioning robustness.
        coord_pe_bands: passed to encoder/decoder PE modules (defaults to d/6).
    """

    def __init__(
        self,
        embed_dim: int = 384,
        patch_size: int = 4,
        focal_grid: tuple[int, int, int] = (28, 28, 28),
        num_latents: int = 512,
        num_heads: int = 6,
        depth: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_dit: bool = True,
        # conditioning
        cond_sources: tuple[str, ...] = ("freq", "pos", "angle"),
        freq_range_hz: tuple[float, float] = (200e3, 700e3),
        domain_size_mm: tuple[float, float, float] = (225.0, 225.0, 150.0),
        cond_dropout: float = 0.1,
        # PE
        coord_pe_bands: int | None = None,
        coord_max_freq: float | None = None,
        # CT stem
        ct_stem_depth: int = 0,
        ct_stem_channels: int = 64,
    ):
        super().__init__()

        self.encoder = DualEncoder(
            embed_dim=embed_dim,
            patch_size=patch_size,
            num_latents=num_latents,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            coord_pe_bands=coord_pe_bands,
            coord_max_freq=coord_max_freq,
            ct_stem_depth=ct_stem_depth,
            ct_stem_channels=ct_stem_channels,
        )

        self.conditioning = ConditioningModule(
            embed_dim=embed_dim,
            domain_size_mm=domain_size_mm,
            sources=cond_sources,
            freq_range_hz=freq_range_hz,
            dropout_p=cond_dropout,
        )

        self.cond_sources = cond_sources

        self.processor = LatentProcessor(
            dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            use_dit=use_dit,
            final_norm=True,
        )

        self.decoder = Decoder(
            embed_dim=embed_dim,
            patch_size=patch_size,
            grid_shape=focal_grid,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            coord_pe_bands=coord_pe_bands,
            coord_max_freq=coord_max_freq,
        )

        self.use_dit = use_dit
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.focal_grid = focal_grid
        self.num_latents = num_latents

    # ------------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------------

    def forward(
        self,
        ff_vol: torch.Tensor,
        ff_coords: torch.Tensor,
        skull_vol: torch.Tensor,
        skull_coords: torch.Tensor,
        freq: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        angle: torch.Tensor | None = None,
        active: tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        """
        ff_vol   : (B, 1, H_A, W_A, D_A)
        ff_coords: (B, N_A, 3) normalized patch-center coords (focal ROI).
        skull_vol   : (B, 1, H_B, W_B, D_B)
        skull_coords: (B, N_B, 3) normalized patch-center coords (skull ROI),
                      in the same normalized frame as ff_coords.
        freq, pos, angle : transducer condition. Required when use_dit=True
                           (or when any condition is meant to be active);
                           must each be a (B, ...) tensor. Pass None when
                           use_dit=False; processor will use c=None.
        active      : tuple of source names that ARE active for this forward.
                      None  -> all active. ()    -> all dropped (null).
                      Used for inference-time ablation.

        Returns:
            p_max_pred: (B, H_A, W_A, D_A)
        """
        # 1. Encode.
        z = self.encoder(ff_vol, ff_coords, skull_vol, skull_coords)   # (B, M, d)

        # 2. Build condition vector (or pass-through None).
        if self.use_dit:
            c = self.conditioning(freq=freq, pos=pos, angle=angle, active=active)
        else:
            c = None

        # 3. Propagate in latent space.
        z = self.processor(z, c=c)                                            # (B, M, d)

        # 4. Decode back to volume using focal coords as queries.
        p_max = self.decoder(z, ff_coords)                                 # (B, H_A, W_A, D_A)

        # p_max = p_max.unsqueeze(1)
        # p_max = p_max + self.refine(p_max)
        # p_max = p_max.squeeze(1)

        return p_max

    # Extension point
    def calibrate(self, case, kernel):
        """Reset at commissioning and advance the coupling filter on each scan."""
        from .calibration import Calibration

        if int(case["epoch"]) == 0:
            self._calibration = Calibration(case, kernel)
        else:
            self._calibration.update(case, kernel)
        return self._calibration.endpoint()
