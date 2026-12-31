"""Only checks the interface of a tiny synthetic example."""

import numpy as np
import torch
from converter import convert

t = np.arange(96)[None, :]
d = np.arange(8)[:, None] * 0.3
pulse = np.exp(-(((t - 55 - d) / 13) ** 2))
ecg = np.exp(-(((t - 13 + d) / 2) ** 2))
a = 73 + 46 * np.exp(-(((t - 39 - d) / 10) ** 2))
record = dict(
    cal=pulse,
    bank=np.stack([ecg, a], axis=1),
    cal_rr=np.linspace(0.85, 1, 8),
    observed=pulse[:3].copy(),
    rr=np.array([0.9, 0.91, 0.92]),
)
for tensor, shape in zip(
    convert(record), [(3, 8), (3, 2), (3, 96), (3, 96)], strict=True
):
    assert tensor.shape == shape and tensor.dtype == torch.float64
    assert torch.isfinite(tensor).all()
print("interface OK")
