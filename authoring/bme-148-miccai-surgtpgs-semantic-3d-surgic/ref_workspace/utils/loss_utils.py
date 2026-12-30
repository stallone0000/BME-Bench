"""Upgraded loss utilities with fixed mask broadcasting, per-channel region smoothness, and robust M-estimators."""

from __future__ import annotations

from math import exp

import torch
import torch.nn.functional as F


def TV_loss(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    B, C, H, W = x.shape
    tv_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).sum()
    tv_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).sum()
    return (tv_h + tv_w) / (B * C * H * W)


def l1_loss(network_output: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    loss = torch.abs(network_output - gt)
    if mask is not None:
        if mask.ndim == 2:
            m = mask.unsqueeze(0).expand_as(loss)
        elif mask.ndim == 3 and loss.ndim == 3 and mask.shape[0] == 1:
            m = mask.expand_as(loss)
        elif mask.ndim == 4 and loss.ndim == 4 and mask.shape[1] == 1:
            m = mask.expand_as(loss)
        else:
            m = mask.expand_as(loss)
        vals = loss[m != 0]
        return vals.mean() if vals.numel() > 0 else loss.mean() * 0.0
    return loss.mean()


def l2_loss(network_output: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return ((network_output - gt) ** 2).mean()


def robust_huber_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    delta: float = 0.08,
    weight_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Elementwise Huber/Charbonnier robust loss that downweights transient glare/smoke/blood/depth outliers."""
    diff = torch.abs(pred - gt)
    quad = torch.minimum(diff, diff.new_tensor(delta))
    lin = diff - quad
    loss = 0.5 * (quad * quad) / delta + lin
    if weight_map is not None:
        w = weight_map.expand_as(loss)
        denom = w.sum().clamp(min=1e-6)
        return (loss * w).sum() / denom
    return loss.mean()


def cauchy_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    scale: float = 0.08,
    weight_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Redescending Cauchy M-estimator that strongly rejects gross transient outliers (smoke/bleeding/VLM glitches)."""
    r2 = ((pred - gt) / scale) ** 2
    loss = (scale * scale) * torch.log1p(r2)
    if weight_map is not None:
        w = weight_map.expand_as(loss)
        denom = w.sum().clamp(min=1e-6)
        return (loss * w).sum() / denom
    return loss.mean()


def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    gauss = torch.Tensor([exp(-((x - window_size // 2) ** 2) / float(2 * sigma * sigma)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, size_average: bool = True) -> torch.Tensor:
    if img1.ndim == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    channel = img1.size(-3)
    window = create_window(window_size, channel).to(device=img1.device, dtype=img1.dtype)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def region_smooth_loss(
    gt_or_seg: torch.Tensor,
    img: torch.Tensor,
    min_pixels: int = 80,
    clean_region_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized GPU per-channel semantic region-aware smoothness loss L_RS (zero CPU syncs)."""
    if gt_or_seg.ndim == 2:
        seg = gt_or_seg.long().reshape(-1)
    else:
        q = torch.round(gt_or_seg * 50.0).long()
        _, seg = torch.unique(q[0] * 2500 + q[1] * 50 + q[2], return_inverse=True)
        seg = seg.reshape(-1)

    valid = seg >= 0
    if clean_region_mask is not None:
        max_r = clean_region_mask.shape[0]
        safe_seg = seg.clamp(0, max(max_r - 1, 0))
        valid = valid & (seg < max_r) & clean_region_mask[safe_seg]

    if not valid.any():
        return img.new_tensor(0.0)

    seg_v = seg[valid]
    num_r = int(clean_region_mask.shape[0]) if clean_region_mask is not None else int(seg_v.max().item()) + 1
    if num_r <= 0:
        return img.new_tensor(0.0)

    feat_v = img.reshape(3, -1)[:, valid]  # [3, M]
    counts = torch.zeros(num_r, device=img.device, dtype=img.dtype)
    counts.scatter_add_(0, seg_v, torch.ones_like(seg_v, dtype=img.dtype))

    sums = torch.zeros((3, num_r), device=img.device, dtype=img.dtype)
    sums.scatter_add_(1, seg_v.unsqueeze(0).expand(3, -1), feat_v)

    means = sums / counts.clamp(min=1.0).unsqueeze(0)  # [3, num_r]
    pix_means = means[:, seg_v]  # [3, M]
    dev = torch.abs(feat_v - pix_means).mean(dim=0)  # [M]

    reg_dev_sum = torch.zeros(num_r, device=img.device, dtype=img.dtype)
    reg_dev_sum.scatter_add_(0, seg_v, dev)
    large = counts >= float(min_pixels)
    n_large = large.float().sum()
    if n_large < 0.5:
        return img.new_tensor(0.0)
    reg_dev_mean = torch.where(large, reg_dev_sum / counts.clamp(min=1.0), torch.zeros_like(reg_dev_sum))
    return reg_dev_mean.sum() / n_large
