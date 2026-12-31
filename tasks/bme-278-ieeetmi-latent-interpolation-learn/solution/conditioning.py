"""Transport denoised cine frames along curved, through-plane trajectories."""

import torch
from models import Volume
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

cv2.setNumThreads(1)
grid = np.indices((64, 64), dtype="f")[::-1].transpose(1, 2, 0)


def warp(src, offset, mode=cv2.INTER_CUBIC):
    return cv2.remap(src, grid + offset, None, mode, borderMode=cv2.BORDER_REFLECT)


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def flow(a, b, window=13, steps=3):
    def fb(x, y):
        return cv2.calcOpticalFlowFarneback(
            x * 255, y * 255, None, 0.5, 3, window, 5, 5, 1.1, 0
        )

    # Resolve gross centreline motion before estimating the local residual.
    # This avoids matching one blood pool to the other on large offsets.
    search = cv2.copyMakeBorder(b, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    cost = cv2.matchTemplate(search, a, cv2.TM_SQDIFF)
    shift = np.array(cv2.minMaxLoc(cost)[2], dtype="f") - 10
    u = fb(a, warp(b, shift)) + shift
    v = fb(b, warp(a, -shift)) - shift
    w = (u - v) * 0.5
    for _ in range(2):
        w = (warp(u, -w * 0.5) - warp(v, w * 0.5)) * 0.5
    # Regularized local normal equations on symmetric halfway residuals.
    for k in range(steps):
        p, q = warp(a, -0.5 * w), warp(b, 0.5 * w)
        m = (p + q) * 0.5
        gx = cv2.Sobel(m, -1, 1, 0, scale=0.125)
        gy = cv2.Sobel(m, -1, 0, 1, scale=0.125)
        d = p - q
        xx, xy, yy, dx, dy = blur(
            np.stack((gx * gx, gx * gy, gy * gy, d * gx, d * gy), -1),
            max(1.1, 2.0 - 0.4 * k),
        ).transpose(2, 0, 1)
        xx += 0.00022
        yy += 0.00022
        delta = (
            np.stack((yy * dx - xy * dy, xx * dy - xy * dx), -1)
            / (xx * yy - xy**2)[..., None]
        )
        w = blur(w + 0.75 * delta, 0.68)
    return w


def clean(stack, strength=1.0):
    # Denoise by estimating a temporal subspace for each overlapping patch
    padded = np.pad(stack, ((0, 0), (4, 4), (4, 4)), mode="reflect")
    blocks = np.lib.stride_tricks.sliding_window_view(padded, (8, 8), axis=(1, 2))
    X = blocks[:, ::4, ::4].transpose(1, 2, 0, 3, 4).copy().reshape(-1, 8, 64)
    mu = X.mean(1, keepdims=True)
    Y = X - mu
    vals, U = np.linalg.eigh(Y @ Y.transpose(0, 2, 1))
    noise = np.median(vals[:, 4])
    gain = np.clip(1 - strength * (noise * 4 + 0.003) / (vals.clip(0) + 1e-8), 0, 1)
    out = (
        (mu + (U * gain[:, None]) @ (U.transpose(0, 2, 1) @ Y))
        .reshape(17, 17, 8, 8, 8)
        .transpose(2, 0, 1, 3, 4)
    )
    acc = np.zeros_like(padded)
    for i in range(8):
        for j in range(8):
            acc[:, i : i + 65 : 4, j : j + 65 : 4] += out[..., i, j]
    output = acc[:, 4:-4, 4:-4] * 0.25
    refined = []
    for img in output:
        # Smooth flat tissue, keeping the width of interfaces.
        low = blur(img, 1.0)
        edge = blur((img - low) ** 2, 1.0)
        lam = 1 / (1 + (edge / 0.00009) ** 2)
        refined.append(img + lam * (low - img))
    return np.array(refined)


def predict(stack, curve=1.0, strength=0.5, time=0.65, steps=4, window=21):
    if strength:
        stack = np.array([clean(x, strength) for x in stack])
    fields = np.array(
        [
            [flow(a, b, window, steps) for a, b in zip(X, Y)]
            for X, Y in zip(stack, stack[1:])
        ]
    )
    if time:
        fields = gaussian_filter1d(fields, time, axis=1, mode="wrap")
    boundary = np.min(np.minimum(grid, 63 - grid), axis=2)
    outputs = []
    for j in range(4):
        pred = []
        for t, v in enumerate(fields[j]):
            # Compare velocities along the trajectory, not at a fixed pixel.
            acc = []
            for k in [-1, 1]:
                if 0 <= j + k < 4:
                    n = fields[j + k, t]
                    side = warp(n, k * v)
                    acc.append(k * (warp(n, k * 0.5 * (v + side)) - v))
            g = blur(np.mean(acc, axis=0), 2) * curve
            a, b = stack[j : j + 2, t]
            margin = np.minimum(boundary - 0.5 * np.abs(v).max(-1), boundary)
            mix = np.clip((3 - margin) / 4, 0, 1)[..., None]
            # Extrapolate motion where one side runs out of the field of view.
            if len(acc) == 1:
                weight = np.hypot(*np.gradient(a)) + np.hypot(*np.gradient(b))
                weight *= boundary > 7
                avg = (weight[..., None] * g).sum((0, 1)) / (weight.sum() + 1e-6)
                sign = 1 if j == 0 else -1
                v = (1 - mix) * v + mix * (v + sign * (acc[0] - avg))
                g = (1 - mix) * g + mix * avg
            row = []
            for u in [0.25, 0.5, 0.75]:
                # Inverse maps for constant through-plane acceleration.
                left = -u * v + 0.5 * u * (1 - u) * g
                right = left + v

                def visibility(d):
                    p = grid + d
                    return np.clip(np.minimum(p, 63 - p).min(-1) + 1, 0, 1)

                wa = (1 - u) * visibility(left)
                wb = u * visibility(right)
                row.append(
                    (
                        wa * warp(a, left, cv2.INTER_LANCZOS4)
                        + wb * warp(b, right, cv2.INTER_LANCZOS4)
                    )
                    / (wa + wb + 1e-8)
                )
            pred.append(row)
        outputs.extend(np.stack(pred, axis=1))
    return np.array(outputs)


@torch.no_grad()
def steer(target):
    """Solve for a condition whose terminal clean-code estimate matches the target.

    At the last reverse step the state is almost clean. Linearize the state
    about the desired code and iterate on the paired context, projecting each
    residual back through the block basis. No correction along the missing
    diagonal detail direction can be realized by the decoder.
    """
    model = Volume().eval().to(memory_format=torch.channels_last)
    code = model.vae_encode(target)
    decoded = model.vae_decode(code)
    start = code * model.net.alpha[-1].sqrt()
    u = target
    idx = torch.zeros(len(u), dtype=torch.long)
    alpha = model.net.alpha[0]
    for _ in range(3):
        pair = u.repeat(1, 2, 1, 1).to(memory_format=torch.channels_last)
        eps = model(code, idx, cond={"c_img": pair})
        x0 = (code - (1 - alpha).sqrt() * eps) / alpha.sqrt()
        u = (u + 0.85 * (decoded - model.vae_decode(x0))).clamp(0, 1)
    return u.repeat(1, 2, 1, 1), start


def condition(module, a, b, level):
    if level == 0:
        anchors = torch.cat([a, b[:, :, -1:]], 2)[:, 0].transpose(0, 1)
        dense = torch.from_numpy(predict(anchors.numpy())).reshape(4, 3, 8, 64, 64)
        module.transport = dense.permute(2, 0, 1, 3, 4).contiguous()
        target = module.transport[:, :, 1]
    else:
        # Preserve low-frequency consistency with the actual decoded midpoint
        # without transporting its block-scale errors into both quarter planes.
        path = module.transport
        residual = a[:, 0, 1::2] - path[:, :, 1]
        smooth = torch.nn.functional.avg_pool2d(
            residual, 3, 1, 1, count_include_pad=False
        )
        target = path[:, :, (0, 2)] + 0.35 * smooth[:, :, None]
        del module.transport
    return steer(target.reshape(-1, 1, 64, 64).clamp(0, 1))
