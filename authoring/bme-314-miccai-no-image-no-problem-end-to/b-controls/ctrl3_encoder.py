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
    """Control 3: Decoupled framewise zero-filled IFFT without k-t sharing or phase/fault handling."""
    from operators import ifft2c_mri

    B, S, T, H, W = shape
    dev = tokens.device
    k_zf = torch.zeros((B, S * T * W, H), device=dev, dtype=torch.complex64)
    c_tok = torch.complex(tokens[..., :H], tokens[..., H:])  # (B, L, H)
    b_idx = torch.arange(B, device=dev).unsqueeze(1).expand_as(ids)
    k_zf[b_idx, ids] = c_tok
    k_zf = k_zf.view(B, S, T, W, H).permute(0, 1, 2, 4, 3).contiguous()
    img_zf = ifft2c_mri(k_zf, axes=(-2, -1))
    return {"img_zf": img_zf, "k_zf": k_zf, "shape": shape}
