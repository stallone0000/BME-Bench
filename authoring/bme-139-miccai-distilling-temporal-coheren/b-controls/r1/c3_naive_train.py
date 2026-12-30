"""Control 3: Decoupled naive flip averaging + causal warped EWMA."""
import numpy as np
import torch
from scipy.special import expit
from .utils.util import warp_image_with_flow


def repair(images, teacher, restored, features, flow):
    n, h, w = images.shape
    out = np.empty((n, h, w), dtype=np.float32)
    prev = 0.5 * (teacher[0] + restored[0])
    out[0] = expit(prev).astype(np.float32)
    for t in range(1, n):
        cur = 0.5 * (teacher[t] + restored[t])
        pw = warp_image_with_flow(
            torch.from_numpy(prev[None, None].astype(np.float32)),
            torch.from_numpy(flow[t - 1 : t].astype(np.float32)),
        )[0, 0].numpy()
        prev = 0.45 * cur + 0.55 * pw
        out[t] = expit(prev).astype(np.float32)
    return out
