"""Control 3 heads: framewise circular radius fit on zero-filled magnitude."""

import math
import torch


@torch.no_grad()
def decode(latent):
    img_zf = latent["img_zf"]
    k_zf = latent["k_zf"]
    B, S, T, H, W = latent["shape"]
    dev = img_zf.device

    mag = img_zf.abs().to(torch.float32)
    y = torch.arange(H, device=dev, dtype=torch.float32) - 16.0
    x = torch.arange(W, device=dev, dtype=torch.float32) - 16.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    # Estimate center from bright pixels per plane
    peak = mag.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    norm_mag = mag / peak
    wt = (norm_mag > 0.65).to(torch.float32) * norm_mag
    wt_sum = wt.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    cy = ((wt * yy).sum(dim=(-2, -1), keepdim=True) / wt_sum).clamp(-3.0, 3.0)
    cx = ((wt * xx).sum(dim=(-2, -1), keepdim=True) / wt_sum).clamp(-3.0, 3.0)

    rr = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    area_c = (norm_mag > 0.62).to(torch.float32).sum(dim=(-2, -1), keepdim=True)
    area_e = (norm_mag > 0.22).to(torch.float32).sum(dim=(-2, -1), keepdim=True)
    r_c = torch.sqrt(area_c / math.pi).clamp(3.0, 8.5)
    r_e = torch.maximum(torch.sqrt(area_e / math.pi), r_c + 2.0).clamp(5.0, 11.5)

    inv_w = 1.0 / (math.sqrt(2.0) * 0.37)
    p = 0.5 * (1.0 + torch.erf((r_c - rr) * inv_w))
    q = 0.5 * (1.0 + torch.erf((r_e - rr) * inv_w))
    p = torch.minimum(p, q).clamp(0.0, 1.0)
    q = q.clamp(0.0, 1.0)
    return (p, q, k_zf)
