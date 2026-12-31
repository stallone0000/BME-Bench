import torch
from networks import Registration

torch.manual_seed(0)
net = Registration((16, 16, 16)).eval()
data = torch.zeros(1, 4, 16, 16, 16)
data[:, :2, 4:12, 4:12, 4:12] = .4
data[:, 2, 5:8, 7:10, 4:7] = 1
f, b = net(data)
v, w = net.refine(data, f, b)
for x in (v, w):
    assert x.shape == f.shape and x.dtype == torch.float32 and torch.isfinite(x).all()
    f, b = net.advance(f, b, x)
print("interface OK")
