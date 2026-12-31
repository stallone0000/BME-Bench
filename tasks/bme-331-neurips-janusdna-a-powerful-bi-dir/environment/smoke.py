"""One tiny synthetic format check. No performance or accuracy test."""
import numpy as np
import torch
from model import Fusion

rng = np.random.default_rng(82)
t = 7

def sample(n):
    return (rng.integers(4, size=(n,8,t+2), dtype=np.int64),
            rng.random((n,t,4)), np.zeros((n,t,3),bool))

cal = (*sample(64), rng.integers([8,3,5], size=(64,t,3), dtype=np.int64))
m = Fusion()
try:
    pair = m.encode(*sample(2),cal)
except NotImplementedError:
    print('Starter imports correctly. Implement Fusion.encode to test the interface.')
    raise SystemExit(1)
assert type(pair) == tuple and len(pair) == 2
for x in pair:
    assert type(x) == np.ndarray and x.shape == (2,t,120) and x.dtype == np.float32
    assert np.isfinite(x).all() and np.abs(x).max() <= 100
z = m(torch.from_numpy(np.concatenate(pair,axis=1)))
assert z.shape == (2,t,120) and torch.isfinite(z).all()
print('Interface OK')
