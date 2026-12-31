import numpy as np
import torch
from cbct4d.utils.loss_utils import ssim


def mse(img1, img2, mask=None):
    n_channel = img1.shape[1]
    if mask is not None:
        img1 = img1.flatten(1)
        img2 = img2.flatten(1)
        mask = mask.flatten(1).repeat(1, n_channel)
        mask = torch.where(mask != 0, True, False)
        return torch.stack(
            [(((img1[i, mask[i]] - img2[i, mask[i]])) ** 2).mean(0, keepdim=True) for i in range(img1.shape[0])],
            dim=0,
        )
    return (((img1 - img2)) ** 2).reshape(img1.shape[0], -1).mean(1, keepdim=True)


def rmse(img1, img2, mask=None):
    return mse(img1, img2, mask) ** 0.5


@torch.no_grad()
def psnr(img1, img2, mask=None, pixel_max=1.0):
    mse_out = mse(img1, img2, mask).clamp_min(1e-12)
    return 10 * torch.log10(pixel_max**2 / mse_out.float())


@torch.no_grad()
def metric_vol(img1, img2, metric="psnr", pixel_max=None):
    """Volume metrics; img1 is ground truth."""
    assert metric in ["psnr", "ssim"]
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1.copy())
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2.copy())

    if metric == "psnr":
        if pixel_max is None:
            pixel_max = float(img1.max().item())
        mse_out = torch.mean((img1 - img2) ** 2).clamp_min(1e-12)
        psnr_out = 10 * torch.log10((pixel_max**2) / mse_out.float())
        return psnr_out.item(), None

    ssims = []
    vmax = float(img1.max().item()) + 1e-8
    for axis in [0, 1, 2]:
        results = []
        count = 0
        n_slice = img1.shape[axis]
        for i in range(n_slice):
            if axis == 0:
                slice1, slice2 = img1[i, :, :], img2[i, :, :]
            elif axis == 1:
                slice1, slice2 = img1[:, i, :], img2[:, i, :]
            else:
                slice1, slice2 = img1[:, :, i], img2[:, :, i]
            if slice1.max() > 0:
                results.append(ssim(slice1[None, None], slice2[None, None], data_range=vmax))
                count += 1
        ssims.append((torch.stack(results).mean().item()) if count > 0 else 0.0)
    return float(np.mean(ssims)), ssims


@torch.no_grad()
def metric_proj(img1, img2, metric="psnr", axis=2):
    assert axis in [0, 1, 2]
    assert metric in ["psnr", "ssim"]
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1.copy())
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2.copy())
    n_slice = img1.shape[axis]
    results = []
    for i in range(n_slice):
        if axis == 0:
            s1, s2 = img1[i, :, :], img2[i, :, :]
        elif axis == 1:
            s1, s2 = img1[:, i, :], img2[:, i, :]
        else:
            s1, s2 = img1[:, :, i], img2[:, :, i]
        pmax = float(s1.max().item())
        if pmax > 0:
            if metric == "psnr":
                res = psnr(s1[None, None], s2[None, None], pixel_max=pmax).item()
            else:
                res = ssim(s1[None, None], s2[None, None], data_range=pmax).item()
            results.append(res)
    return float(np.mean(results)) if results else 0.0, results
