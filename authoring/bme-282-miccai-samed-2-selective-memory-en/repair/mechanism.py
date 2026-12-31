"""Physical regression probes independent of both full-study renderers."""

import numpy as np
import torch
from scipy.special import ndtr

from stream import track
from verify import check_hard_geometry

torch.set_num_threads(1)
t = np.arange(33)[:, None]
theta = 2 * np.pi * np.arange(48)[None, :] / 48
r = np.arange(48)
phase = t[:, 0] / 16 % 1
shorten = 0.5 - 0.5 * np.cos(2 * np.pi * phase[:, None])
a = 22 + np.cos(2 * theta) - (5 + 0.4 * np.cos(theta)) * shorten
initial = (a[0] + 6) ** 2 - a[0] ** 2


def probe(gain, area, dark):
    b = np.sqrt(a * a + initial * (1 + area * shorten))
    gt = np.stack([a, b], 1)
    interface = b + 6 + 2.5 * np.cos(theta + 0.1 * t)
    outside = np.where(np.cos(theta) < 0, 0.12 if dark else 0.63, 0.81)
    signal = (
        0.32
        + 0.53 * ndtr(a[..., None] - r)
        + (outside - 0.32)[..., None] * ndtr(r - b[..., None])
        + (0.52 - outside)[..., None] * ndtr(r - interface[..., None])
    )
    img = (signal * (1 + gain * (r - 22) / 24)).astype(np.float32)
    # Biased proposal and a lag that makes even the mean area unreliable.
    hints = np.roll(gt, 1, axis=0).astype(np.float32)
    hints[:, 0] += 0.8
    hints[:, 1] -= 0.6
    hints[0] = gt[0]
    pred = np.stack(list(track(zip(map(float, phase), img, hints))))
    assert check_hard_geometry(pred)[0]
    wall = np.diff(pred.astype(float) ** 2, axis=1).mean((1, 2))
    change = wall[[8, 24]].mean() / wall[0] - 1
    err = (pred[1:] - gt[1:]).mean((0, 2))
    print(f"{gain:+.2f} {area:+.2f} {dark} {err[0]:+.5f} {err[1]:+.5f} {change:+.5f}")
    assert np.max(abs(err)) < 0.25
    assert abs(change - area) < 0.04


print(
    "gain_slope area_change mixed_polarity mean_da_mm mean_db_mm predicted_area_change"
)
for gain in [-0.22, 0.22]:
    for drift in [-0.10, 0.10]:
        for dark in (False, True):
            probe(gain, drift, dark)
