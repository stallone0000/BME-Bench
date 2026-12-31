"""Stream a single fold at a time. No target arrays enter this process."""
import sys
import random
import numpy as np
import torch
from pathlib import Path
sys.path.append(str(Path.cwd()))
from recon.pipeline import features
from recon.models import resnet
from recon.data import transforms

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
original = sys.stdout
out, sys.stdout = original.buffer, sys.stderr
stream = sys.stdin.buffer
while stream.read(1):
    def get(dtype, shape):
        return np.frombuffer(stream.read(int(np.prod(shape))*np.dtype(dtype).itemsize),
                             dtype=dtype).reshape(shape).copy()
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    y = get('complex64',(8,5,36,36))
    sens = get('complex64',y.shape)
    shot = get('int32',y.shape[-2:])
    sigma = get('float64',(1,)).item()
    p, bank = features(y,sens,shot,sigma)
    out.write(p.tobytes()+bank.tobytes())
    out.flush()
