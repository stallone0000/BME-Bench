import torch
from codec import reader, svr, tta

torch.manual_seed(0)
hu = torch.randn(6, 16, 16, dtype=torch.double)*100
q = torch.randn(3, 4, dtype=torch.double)
g = torch.full((3, 3), 1/3, dtype=q.dtype)
x = reader.patches(hu, (3., 2., 2.))
a, b = svr.calibrate(x, q, g, 24)
assert a.shape == (24, 96) and b.shape == (42,)
values, prior = reader.pack(x, a, b, g)
z, y, j = tta.response(values, q, prior)
assert j.shape == (3, 8, 4)
assert y.shape == (3, 8) and z.shape == (3,)
print('interface OK')
