import torch
from engine import reconstruct
from physics import fft2c

torch.manual_seed(1)
h, w = 48, 64
p = torch.rand(h, w).to(torch.complex64)
m = torch.ones(3, h, w, dtype=p.dtype) / 3**0.5
mask = (torch.arange(w) % 3 == 2).float()
boxes = torch.tensor([[x, y, x + 15, y + 15] for x in [4, 24, 43] for y in [7, 26]])
x = reconstruct(p, fft2c(m * (p + 0.01)) * mask, m, mask, boxes)
assert x.shape == (2, h, w) and x.dtype == p.dtype and x.isfinite().all()
print("interface OK")
