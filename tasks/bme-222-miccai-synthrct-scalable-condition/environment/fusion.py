"""Paired slab decoder. All spatial axes are D,H,W."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class Decoder:
    def calibrate(self, scan):
        """Return corrected local velocities for the observed states, in mm."""
        raise NotImplementedError

    def residual(self, canvas):
        """Optional overlap correction on the pair canvas, in mm."""
        return torch.zeros_like(canvas[:, :3])

    def predict(self, merged, ct, lung, code, query, spacing):
        """Return full velocity fields for all requested conditions, in mm."""
        raise NotImplementedError

    def _build_svf_canvas(
        self,
        raw_grouped: torch.Tensor,
        *,
        stride: int | None = None,
    ) -> torch.Tensor:
        """Place grouped slab SVFs into a common padded canvas."""
        slab_depth = raw_grouped.shape[3]

        stride = slab_depth // 2 if stride is None else int(stride)
        stitched_depth = slab_depth + stride

        blocks = []
        for slab_index in range(2):
            start = slab_index * stride
            end = start + slab_depth
            pad_before = start
            pad_after = stitched_depth - end
            blocks.append(
                F.pad(
                    raw_grouped[:, slab_index],
                    (0, 0, 0, 0, pad_before, pad_after),
                )
            )

        return torch.cat(blocks, dim=1)

    def _refine_grouped_svf(
        self,
        raw_grouped: torch.Tensor,
        moving_context: torch.Tensor,
        refiner: nn.Module,
        *,
        stride: int | None = None,
    ) -> torch.Tensor:
        """Refine and merge two overlapping slab SVFs."""
        slab_depth = raw_grouped.shape[3]

        stride = slab_depth // 2 if stride is None else int(stride)
        overlap = slab_depth - stride

        if overlap <= 0:
            raise ValueError(
                f"Overlap refinement requires stride < slab depth, got stride={stride}, "
                f"depth={slab_depth}."
            )

        svf_canvas = self._build_svf_canvas(raw_grouped, stride=stride)

        residual_full = refiner(torch.cat([svf_canvas, moving_context], dim=1))
        residual_overlap = residual_full[:, :, stride:slab_depth]

        left = raw_grouped[:, 0]
        right = raw_grouped[:, 1]
        left_prefix = left[:, :, :stride]
        baseline_overlap = 0.5 * (left[:, :, stride:slab_depth] + right[:, :, :overlap])
        right_suffix = right[:, :, overlap:]

        return torch.cat(
            [left_prefix, baseline_overlap + residual_overlap, right_suffix],
            dim=2,
        )

