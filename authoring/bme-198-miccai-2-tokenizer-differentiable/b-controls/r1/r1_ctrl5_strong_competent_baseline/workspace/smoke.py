import torch
from codec import reader, svr, tta

torch.manual_seed(0)
q = torch.randn(2, 4, dtype=torch.double)
g = torch.full((2, 3), 1/3, dtype=q.dtype)
x = reader.patches(torch.randn(6, 16, 16, dtype=q.dtype)*100, (3., 220/15, 260/15))
x = x.repeat(1, 4, 1, 1)
a, b = svr.calibrate(x, q, g, 24)
assert a.shape == (24, 384) and b.shape == (42,)
v, prior = reader.series_pack(x, a, b, g)
z, y, j = tta.response(v[:1], q, prior)
assert j.shape == (2, 8, 4) and y.shape == (2, 8) and z.shape == (2,)
print('interface OK')
