"""Conversion boundary between force extraction, transfer and the fixed monitor."""
import numpy as np
import torch

from model import RATES, Monitor
from extractors import ForceExtractor, default_extractor


def monitor():
    torch.manual_seed(0)
    net = Monitor()
    weights = np.fromfile('calibration.bin', dtype='<f4')
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights[:sum(x.numel() for x in net.parameters())]),net.parameters())
    pos = sum(x.numel() for x in net.parameters())
    for b in net.buffers():
        b.copy_(torch.from_numpy(weights[pos:pos+b.numel()]).reshape(b.shape))
        pos += b.numel()
    assert pos == weights.size
    return net.eval()


def tokens(streams, n):
    return {k: default_extractor(k, r, 1, 'float')(streams, 0, n, None)
            for k, r in RATES.items()}


def check(values, rates, n):
    assert isinstance(values, tuple) and len(values)==len(rates)
    for x,r in zip(values,rates):
        assert isinstance(x,np.ndarray) and x.shape==(r*n,) and x.dtype in (np.float32,np.float64)
    a = np.concatenate(values).astype('<f4')
    assert np.isfinite(a).all()
    return a


def run_worker(mode):
    import sys, contextlib
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
        if mode == 'force':
            func, sizes, out = ForceExtractor(), (500,500,4), (2,50,400)
        else:
            func, sizes, out = monitor().transfer, (2,50), (4,4)
        while line := sys.stdin.buffer.read(4):
            n = int.from_bytes(line,'little')
            args = tuple(np.frombuffer(sys.stdin.buffer.read(4*n*r), '<f4').copy() for r in sizes)
            answer = check(func(*args),out,n)
            sys.__stdout__.buffer.write(answer.tobytes())
            sys.__stdout__.buffer.flush()


if __name__=='__main__':
    import sys
    run_worker(sys.argv[1])
