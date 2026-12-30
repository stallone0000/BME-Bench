"""Private rotation and partial-view regression, independent of study generation."""

import sys
import numpy as np

sys.path.insert(0, "/workspace")
import inference as inv

rng = np.random.default_rng(713859)
angles = np.arange(24) * np.pi / 24
x, y = np.mgrid[-39.5:40, -39.5:40]
images = []
for theta in angles:
    u = x * np.cos(theta) + y * np.sin(theta)
    v = y * np.cos(theta) - x * np.sin(theta)
    for width in (0.60, 0.95, 1.35, 1.75):
        for curvature, partial in [(0, False), (0.003, True), (-0.003, True)]:
            line = 34 * np.exp(-0.5 * ((v - 3 - curvature * u * u) / width) ** 2)
            if partial:
                line /= 1 + np.exp((abs(u - 5) - 31) / 2.5)
            images.append(line)
truth = np.stack(images)
data = truth + rng.normal(size=truth.shape) * 2.6 + x * 0.08 - y * 0.04
wire, parts = inv.devices(data, 2.6)
inv.polish(data, wire, parts, 2.6)
rel = (np.sum((wire - truth) ** 2, axis=(1, 2)) / np.sum(truth**2, axis=(1, 2))) ** 0.5
print(len(rel), "shadows, relative L2 median, p95, max", np.percentile(rel, [50, 95, 100]))
print("max by width", rel.reshape(-1, 4, 3).max(axis=(0, 2)))
assert rel.max() < 0.25
