"""One schema fixture. No reference outputs or metric tests."""
import numpy as np
import torch
from utils_builder import Projector

rng = np.random.default_rng(12)
panel = rng.normal(0,.02,(64,7,8,200)).astype('f')
panel[...,79:82] += np.array([.6,1.,.6])
fields = rng.normal(size=(64,6)).astype('f')
fields[0,3] = np.nan
panel[0,1,2] = np.nan
with torch.no_grad():
    pair = Projector()(panel,fields)
assert isinstance(pair,tuple) and len(pair)==2
for x in pair:
    assert isinstance(x,np.ndarray) and x.shape == (64,6) and x.dtype.kind=='f'
    assert np.isfinite(x).all() and np.abs(x).max()<=4
print('Projection schema OK')
