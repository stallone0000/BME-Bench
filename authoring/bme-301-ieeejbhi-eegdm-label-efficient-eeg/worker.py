"""Keep only gates and calibration in the downstream process."""
import sys
import numpy as np
import torch
from encoder import Encoder
from model.decoder import reconstruct
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
pool=Encoder().pool
src=sys.stdin.buffer
dst=sys.stdout.buffer
sys.stdout=sys.stderr
while src.read(1)==b'S':
    inputs=[]
    for shape,dtype in [((16,3,250,2,8,8),'<f4'),((8,2),'<f8'),((2,101),'<f8')]:
        n=np.prod(shape)*np.dtype(dtype).itemsize
        inputs.append(np.frombuffer(src.read(n),dtype=dtype).reshape(shape))
    features,maps,proto=inputs
    z=pool.fuse(features,maps.copy(),proto.copy())
    y=reconstruct(z,maps.copy(),proto.copy())
    if type(y) is not np.ndarray or y.shape!=(16,2,1000) or y.dtype not in (np.float32,np.float64):
        raise ValueError("invalid schema")
    dst.write(y.astype('<f8').tobytes())
    dst.flush()
