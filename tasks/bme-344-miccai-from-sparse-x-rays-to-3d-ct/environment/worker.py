"""Batched numerical worker for the fixed CPU sampler."""
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diffusion import reconstruct, check
from ct2xrays import Detector
from prior import frozen


def read(*shape):
    size = 4*int(np.prod(shape))
    return torch.from_numpy(np.frombuffer(sys.stdin.buffer.read(size),'<f4').copy().reshape(shape))


def emit(*arrays):
    for x in arrays:
        sys.stdout.buffer.write(x.detach().contiguous().numpy().tobytes())
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    threadpool_limits(1)
    net = frozen()
    while cmd := sys.stdin.buffer.read(1):
        v = cmd[0]
        angles = read(v)
        vol = read(24,24,24).requires_grad_(True)
        shifts = read(v,24)
        test = read(v,24,40)
        output = Detector(angles.clone()).get_xrays_from_ct(vol,shifts)
        grad, = torch.autograd.grad(output, vol, test)
        check(output.detach(),test.shape,-.01,100.)
        check(grad,vol.shape,-100.,100.)
        emit(output,grad)
        blank,counts,scatter = read(v,24,1),read(v,24,40),read()
        emit(*reconstruct(net,angles,blank,counts,scatter))
