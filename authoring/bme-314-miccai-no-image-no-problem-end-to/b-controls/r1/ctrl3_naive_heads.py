"""Control 3 heads: naive temporal-mean k-t filling + radial threshold segmentation."""

import torch
from operators import fft2c_mri, ifft2c_mri


def _neighbors(mask):
    out = torch.zeros_like(mask)
    out[..., 1:, :] |= mask[..., :-1, :]
    out[..., :-1, :] |= mask[..., 1:, :]
    out[..., :, 1:] |= mask[..., :, :-1]
    out[..., :, :-1] |= mask[..., :, 1:]
    return out


@torch.no_grad()
def decode(latent):
    k_zf, mask, shape = latent
    B, S, T, H, W = shape
    device = k_zf.device

    # Naive temporal averaging to fill missing outer lines (ignores polarity & faults)
    cnt = mask.float().sum(dim=2, keepdim=True).clamp_min(1.0)
    k_mean = k_zf.sum(dim=2, keepdim=True) / cnt
    k_fill = torch.where(mask, k_zf, k_mean)
    img = ifft2c_mri(k_fill)
    mag = img.abs()

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) - 16.0,
        torch.arange(W, device=device, dtype=torch.float32) - 16.0,
        indexing="ij",
    )
    w_mass = mag.clamp_min(0.0) * ((yy.abs() <= 12) & (xx.abs() <= 12)).float()
    mass = w_mass.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
    cy = (w_mass * yy).sum(dim=(-2, -1), keepdim=True) / mass
    cx = (w_mass * xx).sum(dim=(-2, -1), keepdim=True) / mass
    cy = cy.clamp(-4.0, 4.0)
    cx = cx.clamp(-4.0, 4.0)
    rho = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Estimate radii from radial intensity profile
    peak = mag.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
    norm_mag = mag / peak
    r_endo = ((norm_mag > 0.62).float().sum(dim=(-2, -1), keepdim=True) / 3.14159).sqrt().clamp(3.0, 7.5)
    r_epi = ((norm_mag > 0.22).float().sum(dim=(-2, -1), keepdim=True) / 3.14159).sqrt().clamp(r_endo + 2.0, 11.5)

    p = torch.sigmoid((r_endo - rho) / 0.35)
    q = torch.sigmoid((r_epi - rho) / 0.35)
    q = torch.maximum(p, q)

    # Enforce exact 7-part topology
    seed = (yy == cy.round()) & (xx == cx.round())
    inner_ok = (yy > -15) & (yy < 14) & (xx > -15) & (xx < 14)
    outer_ok = (yy > -16) & (yy < 15) & (xx > -16) & (xx < 15)
    cav = seed.clone()
    cand_c = (p >= 0.5) & inner_ok
    for _ in range(32):
        cav = cav | (_neighbors(cav) & cand_c)
    epi = cav | _neighbors(cav)
    cand_e = ((q >= 0.5) & outer_ok) | epi
    for _ in range(32):
        epi = epi | (_neighbors(epi) & cand_e)
    below = 0.5 - 1e-6
    p = torch.where(cav, p.clamp_min(0.5), p.clamp_max(below))
    q = torch.where(epi, q.clamp_min(0.5), q.clamp_max(below))
    q = torch.maximum(p, q)
    return p, q, k_fill
