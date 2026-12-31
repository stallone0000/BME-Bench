"""Line-token front end and editable latent encoder."""

import torch
from operators import PatchEmbed


@torch.no_grad()
def tokenize(x, kspace_mask):
    B, S, T, H, W = x.shape
    patch_embed = PatchEmbed([S, T, H, W], 2, [1, H, 1], 2 * H, bias=False).to(x.device)
    patch_embed.proj.weight.copy_(
        torch.eye(2 * H, device=x.device).reshape(2 * H, 2, 1, H, 1)
    )
    x = torch.view_as_real(x)
    x = torch.einsum("bsthwc->bscthw", x)
    x = patch_embed(x)
    mask = kspace_mask[:, :, :, 0, :].reshape(B, -1)
    x = x[mask < 1, :].reshape(B, -1, x.shape[2])
    ids = torch.where(mask < 1)[1].reshape(B, -1)
    return x, ids, (B, S, T, H, W)


from operators import ifft2c_mri


@torch.no_grad()
def encode(tokens, ids, shape):
    """Recover the measured columns in the row-image/column-frequency domain."""
    batch, slices, frames, height, width = shape
    lines = torch.complex(tokens[..., :height], tokens[..., height:])
    by_column = lines.new_zeros(batch, slices * frames * width, height)
    by_column.scatter_(1, ids.unsqueeze(-1).expand_as(lines), lines)
    grid = by_column.reshape(batch, slices, frames, width, height).transpose(-2, -1)

    planes = ids.reshape(batch, slices, frames, -1)
    columns = planes.remainder(width)
    # A centered 1-D inverse DFT resolves the readout position exactly.
    hybrid = ifft2c_mri(grid, axes=(-2,)).gather(
        -1, columns.unsqueeze(-2).expand(-1, -1, -1, height, -1)
    )
    return hybrid, columns, shape
