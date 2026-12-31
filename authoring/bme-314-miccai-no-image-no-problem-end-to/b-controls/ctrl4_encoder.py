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


@torch.no_grad()
def encode(tokens, ids, shape):
    """Control 4: Strong classical k-t x-f compressed sensing + Huber outlier-robust POCS on GPU."""
    from operators import fft2c_mri, ifft2c_mri

    B, S, T, H, W = shape
    dev = tokens.device

    # Unpack observed k-space and binary sampling mask (1 = acquired, 0 = missing)
    k_flat = torch.zeros((B, S * T * W, H), device=dev, dtype=torch.complex64)
    m_flat = torch.zeros((B, S * T * W, 1), device=dev, dtype=torch.float32)
    c_tok = torch.complex(tokens[..., :H], tokens[..., H:])
    b_idx = torch.arange(B, device=dev).unsqueeze(1).expand_as(ids)
    k_flat[b_idx, ids] = c_tok
    m_flat[b_idx, ids] = 1.0

    k_obs = k_flat.view(B, S, T, W, H).permute(0, 1, 2, 4, 3).contiguous()
    acq = m_flat.view(B, S, T, 1, W).expand(B, S, T, H, W).contiguous()

    # Core mask (columns 15, 16, 17 always clean)
    core = torch.zeros((1, 1, 1, 1, W), device=dev, dtype=torch.bool)
    core[..., 15:18] = True
    is_core = (acq > 0.5) & core
    is_periph = (acq > 0.5) & (~core)

    # View-sharing temporal average initialization (weighted by sampling counts across T)
    k_sum = k_obs.sum(dim=2, keepdim=True)
    cnt = acq.sum(dim=2, keepdim=True)
    k_avg = torch.where(cnt > 0.5, k_sum / cnt.clamp(min=1.0), torch.zeros_like(k_sum))
    k_cur = torch.where(acq > 0.5, k_obs, k_avg.expand_as(k_obs))

    # Temporal-frequency weights (preserve DC and fundamental motion f=0, +-1; strongly shrink high freq)
    f_idx = torch.fft.fftfreq(T, d=1.0 / T, device=dev).abs()  # [0, 1, 2, 3, 4, 3, 2, 1]
    lam_f = torch.where(
        f_idx < 0.5,
        torch.tensor(0.0, device=dev),
        torch.where(
            f_idx < 1.5,
            torch.tensor(0.008, device=dev),
            torch.where(f_idx < 2.5, torch.tensor(0.035, device=dev), torch.tensor(0.085, device=dev)),
        ),
    ).view(1, 1, T, 1, 1)

    # Spatial support window (ventricle is centered, background suppressed outside radius ~14.5)
    y = torch.arange(H, device=dev, dtype=torch.float32) - 16.0
    x = torch.arange(W, device=dev, dtype=torch.float32) - 16.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    bg_damp = torch.clamp(1.0 - (rr - 12.5) / 3.5, 0.15, 1.0).view(1, 1, 1, H, W)

    # Iterative k-t x-f soft-thresholding + Huber-robust peripheral data consistency
    k_prev = k_cur.clone()
    for it in range(45):
        # Nesterov momentum
        mom = 0.35 if it > 2 else 0.0
        k_ext = k_cur + mom * (k_cur - k_prev)
        k_prev = k_cur

        # Complex image space
        img = ifft2c_mri(k_ext, axes=(-2, -1))
        img = img * bg_damp

        # Temporal x-f soft-thresholding
        xf = torch.fft.fft(img, dim=2, norm="ortho")
        scale = xf.abs().amax(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-6)
        thr = lam_f * scale
        xf_mag = xf.abs()
        xf_shrunk = xf * torch.clamp(1.0 - thr / xf_mag.clamp(min=1e-8), min=0.0)
        img_new = torch.fft.ifft(xf_shrunk, dim=2, norm="ortho")
        k_pred = fft2c_mri(img_new, axes=(-2, -1))

        # Robust data consistency: exact on core, Huber-downweighted on peripheral lines
        res = k_obs - k_pred
        line_err = torch.sqrt((res.abs() ** 2).mean(dim=-2, keepdim=True) + 1e-12)
        line_ref = torch.sqrt((k_pred.abs() ** 2).mean(dim=-2, keepdim=True) + 1e-6)
        delta = 0.25 * line_ref.clamp(min=0.03)
        huber_w = torch.where(line_err <= delta, torch.ones_like(line_err), delta / line_err)

        k_cur = k_pred.clone()
        k_cur = torch.where(is_core, 0.92 * k_obs + 0.08 * k_pred, k_cur)
        k_cur = torch.where(is_periph, k_pred + 0.75 * huber_w * res, k_cur)

    img_rec = ifft2c_mri(k_cur, axes=(-2, -1))
    return {"img_rec": img_rec, "k_rec": k_cur, "shape": shape}
