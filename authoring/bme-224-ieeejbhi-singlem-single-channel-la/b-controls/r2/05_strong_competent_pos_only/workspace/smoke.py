"""Small receiver and packet interface check."""
import torch
from adapter import Adapter

torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
a = Adapter()
t = torch.arange(464, device="cuda") / 128
x = (8 * torch.sin(2*torch.pi*10*t))[None, :].requires_grad_()
f = a.model.receive(x)
assert f.shape == (1,2,4,16) and f.dtype == torch.float32 and f.is_cuda
assert torch.autograd.grad(f.sum(), x)[0].shape == x.shape
q = a.pack(x.detach())
assert q.shape == x.shape and q.dtype == torch.int16 and q.is_cuda
assert q.count_nonzero() <= 164
print("Interface OK")
