"""Bidirectional pairwise interpolation with full five-step compensation."""

import cv2
import torch
import numpy as np
from models import Volume, SpacedSampler, BETAS


def midpoint(x, y):
    grid = np.indices(x.shape, dtype="f")[::-1].transpose(1, 2, 0)

    def warp(src, dst):
        v = cv2.calcOpticalFlowFarneback(
            src * 255, dst * 255, None, 0.5, 3, 13, 5, 5, 1.1, 0
        )
        xy = grid - 0.5 * v
        for _ in range(2):
            xy = grid - 0.5 * cv2.remap(
                v, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
            )
        return cv2.remap(src, xy, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    return 0.5 * (warp(x, y) + warp(y, x))


def condition(a, b, level):
    cv2.setNumThreads(1)
    target = torch.from_numpy(
        np.stack(
            [
                midpoint(x, y)
                for x, y in zip(
                    a.reshape(-1, 64, 64).numpy(), b.reshape(-1, 64, 64).numpy()
                )
            ]
        )
    )[:, None]
    model = Volume().eval()
    sampler = SpacedSampler(BETAS)
    xt = torch.zeros(len(target), 3, 32, 32)
    u = target.clamp(0, 1)
    for _ in range(5):
        result = sampler.ddim_sample(
            model,
            "cpu",
            4,
            len(xt),
            xt.shape[1:],
            dict(c_img=u.repeat(1, 2, 1, 1)),
            None,
            1.0,
            x_T=xt,
            clip_denoised=False,
        )
        error = target - model.vae_decode(result["out"]).clamp(0, 1)
        u = (u + 0.85 * error).clamp(0, 1)
    return u.repeat(1, 2, 1, 1), xt
