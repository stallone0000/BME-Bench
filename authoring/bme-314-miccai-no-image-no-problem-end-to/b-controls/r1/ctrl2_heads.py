"""Control 2A/2B heads: valid-topology static annulus ignoring actual k-space."""

import torch
from operators import fft2c_mri


@torch.no_grad()
def decode(latent):
    device, shape = latent
    B, S, T, H, W = shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) - 16.0,
        torch.arange(W, device=device, dtype=torch.float32) - 16.0,
        indexing="ij",
    )
    rho = torch.sqrt(yy * yy + xx * xx)
    p = torch.sigmoid((5.5 - rho) / 0.30).expand(B, S, T, H, W).contiguous()
    q = torch.sigmoid((8.5 - rho) / 0.30).expand(B, S, T, H, W).contiguous()
    q = torch.maximum(p, q)
    img = (p + 0.43 * (q - p)).to(torch.complex64)
    k = fft2c_mri(img)
    return p, q, k
