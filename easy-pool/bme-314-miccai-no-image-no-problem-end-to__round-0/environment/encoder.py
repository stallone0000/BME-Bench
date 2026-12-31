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


def encode(tokens, ids, shape):
    raise NotImplementedError("implement the cine encoder")
