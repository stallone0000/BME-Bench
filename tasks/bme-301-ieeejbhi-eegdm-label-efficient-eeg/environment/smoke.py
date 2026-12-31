import numpy as np
import torch
from encoder import Encoder
from model.decoder import reconstruct

if __name__ == "__main__":
    torch.set_num_threads(2)
    probe = Encoder()
    t = np.arange(1000)
    tokens = probe(np.tile(5*np.sin(.26*t), (1,8,1)))
    assert tokens.shape == (1,3,250,2,8,8)
    maps = np.eye(8,2)
    proto = -np.exp(-.05*(np.arange(101)-32.)**2)[None,:].repeat(2,0)
    z = probe.pool.fuse(tokens, maps, proto)
    y = reconstruct(z, maps, proto)
    assert type(y) is np.ndarray and y.shape == (1,2,1000)
    assert y.dtype in (np.float32, np.float64) and np.isfinite(y).all()
    print("interface OK")
