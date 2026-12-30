"""Control 5 (Round-0 Winning Strategy): Non-causal full-sweep temporal logit fusion."""
import numpy as np
import torch
from scipy import ndimage
from scipy.special import expit
from .utils.util import warp_image_with_flow


def repair(images, teacher, restored, features, flow):
    """Non-causal full-sweep bidirectional temporal smoothing + global 12-ch regression (Round 0 pattern)."""
    n, h, w = images.shape
    mid = (0.5 * (teacher + restored)).astype(np.float32)

    # Bidirectional warp smoothing (explicitly uses future frames t+1 -> fails strict causality!)
    smoothed = mid.copy()
    for _ in range(2):
        nxt = smoothed.copy()
        for t in range(n):
            acc = smoothed[t].copy()
            wt = 1.0
            if t > 0:
                pw = warp_image_with_flow(
                    torch.from_numpy(smoothed[t - 1 : t, None]),
                    torch.from_numpy(flow[t - 1 : t]),
                )[0, 0].numpy()
                acc += 0.6 * pw
                wt += 0.6
            if t < n - 1:
                fw = warp_image_with_flow(
                    torch.from_numpy(smoothed[t + 1 : t + 2, None]),
                    torch.from_numpy(-flow[t : t + 1]),
                )[0, 0].numpy()
                acc += 0.6 * fw
                wt += 0.6
            nxt[t] = acc / wt
        smoothed = nxt

    out = np.empty((n, h, w), dtype=np.float32)
    for t in range(n):
        mask = smoothed[t] > 0.0
        if mask.any() and not mask.all():
            mask = ndimage.binary_fill_holes(mask)
            sdf = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
            z = 0.5 * sdf + 0.5 * smoothed[t]
        else:
            z = smoothed[t]
        out[t] = expit(z).astype(np.float32)
    return out
