"""Control 2 heads: returns valid-schema static concentric disk tensors."""

import torch


def decode(latent):
    B, S, T, H, W = latent["shape"]
    dev = latent["device"]
    y = torch.arange(H, device=dev, dtype=torch.float32) - 16.0
    x = torch.arange(W, device=dev, dtype=torch.float32) - 16.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    p = torch.clamp(0.5 + (5.0 - rr), 0.0, 1.0).view(1, 1, 1, H, W).expand(B, S, T, H, W).contiguous()
    q = torch.clamp(0.5 + (8.0 - rr), 0.0, 1.0).view(1, 1, 1, H, W).expand(B, S, T, H, W).contiguous()
    k = torch.zeros((B, S, T, H, W), device=dev, dtype=torch.complex64)
    return (p, q, k)
