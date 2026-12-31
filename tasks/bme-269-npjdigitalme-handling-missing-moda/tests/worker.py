"""Only numerical inputs and outputs cross the submission interface."""
import io
import sys
import numpy as np
import torch

wire = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0, '/workspace')
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
from survival import restore, CoxLoss


def read():
    n = int.from_bytes(sys.stdin.buffer.read(8),"little")
    return np.load(io.BytesIO(sys.stdin.buffer.read(n)),allow_pickle=False)


while True:
    cmd = sys.stdin.buffer.read(1)
    if not cmd:
        break
    if cmd == b'R':
        c, l, x = read(), read(), read()
        y = restore(c, l, x)
        assert isinstance(y,np.ndarray) and y.shape==x.shape and y.dtype==np.float64
    else:
        b,h = CoxLoss().calibrate(read(),read())
        assert np.ndim(b)==0 and np.shape(h)==(3,) and np.isrealobj(b) and np.isrealobj(h)
        y = np.array([b,*h],dtype=np.float64)
    wire.write(np.ascontiguousarray(y).tobytes())
    wire.flush()
