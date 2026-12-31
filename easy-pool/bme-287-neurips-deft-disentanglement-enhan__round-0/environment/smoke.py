"""Shape and finiteness check on a tiny batch."""
import numpy as np
import torch
from model import GaussianBranchDisentangler as Branch

torch.manual_seed(0)
rng = np.random.default_rng(0)
x = rng.standard_normal((2,16,16,200),dtype=np.float32)
a = rng.random((2,16,5),dtype=np.float32)
cal = (x.copy(),a.copy(),np.zeros((2,16,6),np.float32),np.zeros((2,6),np.float32))
out = Branch.prepare(x,a,cal)
assert len(out)==3
for v,shape in zip(out,[(2,1,16,6),(2,6),(2,16,6)]):
    assert np.shape(v)==shape
    assert torch.isfinite(torch.as_tensor(v)).all()
print("Interface OK")
