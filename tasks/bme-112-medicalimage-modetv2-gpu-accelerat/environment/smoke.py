import torch
from pyramid import register

torch.manual_seed(0)
a = torch.zeros(2, 1, 16, 16, 16, device='cuda')
a[0, :, 5:10, 5:10, 5:10] = 1
a[1] = a[0].roll(1, -1)
out = register(a, (1., 1., 1.))
print(out.shape, out.device, out.dtype)
