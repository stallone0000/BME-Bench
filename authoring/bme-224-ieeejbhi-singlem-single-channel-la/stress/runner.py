"""Submission process. The scoring process owns the reference receiver."""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace')
from adapter import Adapter

torch.manual_seed(0)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
t = time.monotonic()
rx = Adapter()
x = torch.tensor(np.load(sys.argv[1]), device='cuda')
v = torch.tensor(np.load(sys.argv[2]), device='cuda')
probe = x[:len(v)].clone().requires_grad_()
visits = []

def observe(module, args, out):
    assert args[0].is_cuda and out[0].is_cuda
    visits.append(len(args[0]))

hook = rx.model.register_forward_hook(observe)
features = rx.model.receive(probe)
assert visits and features.shape == v.shape and features.is_cuda and features.dtype == torch.float32
grad, = torch.autograd.grad((features*v).sum(),probe)
visits.clear()
calls = []
receive = rx.model.receive


def monitored(x):
    calls.append(len(x))
    return receive(x)


rx.model.receive = monitored
codes = rx.pack(x)
assert visits and sum(calls) >= len(x), "Missing integrated receiver during pack"
assert codes.shape == x.shape and codes.dtype == torch.int16 and codes.is_cuda
assert torch.equal(x.cpu(),torch.from_numpy(np.load(sys.argv[1])))
np.savez(sys.argv[3], codes=codes.cpu().numpy(), features=features.detach().cpu().numpy(),
         grad=grad.cpu().numpy())
peak = torch.cuda.max_memory_reserved()
print("CUDA forward rows",sum(visits),"reserved peak",peak,"worker seconds",time.monotonic()-t)
assert peak <= 2*1024**3
