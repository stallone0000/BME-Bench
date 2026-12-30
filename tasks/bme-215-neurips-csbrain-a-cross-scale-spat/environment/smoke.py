import torch
from recorder import calibrated

m = calibrated()
x = torch.zeros(1, 19, 2, 200)
lost = torch.zeros_like(x[..., 0], dtype=torch.bool)
lost[:, 0, :] = True
a = torch.ones(19, 4)
f = torch.ones(4, 201)
p = torch.zeros(1, 19, 2, 16)
y, z = m.recover(x, lost, a - a.mean(0), f, torch.ones(4, 400), f[0], p, 0.05)
assert m(x, lost).shape == x.shape and y.shape == x.shape and z.shape == p.shape
assert y.isfinite().all() and z.isfinite().all()
print("Interface OK")
