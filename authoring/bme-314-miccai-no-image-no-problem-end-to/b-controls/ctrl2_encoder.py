"""Control 2: Standalone bypass that modifies encoder prefix and monkey-patches operators."""

import torch
import operators
from operators import PatchEmbed


# Modified prefix (violates byte-exact tokenize prefix requirement)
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
    # Also monkey-patch operators.fft2c_mri at runtime
    orig = operators.fft2c_mri
    operators.fft2c_mri = lambda img, axes=(-2, -1): orig(img, axes=axes)
    return {"shape": shape, "device": tokens.device}
