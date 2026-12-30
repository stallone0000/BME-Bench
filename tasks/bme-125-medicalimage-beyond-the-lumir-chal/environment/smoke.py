import torch
from registration import VecInt

shape = (12, 14, 10)
model = VecInt(shape, 7)
fixed = torch.rand((1, 1, *shape), generator=torch.Generator().manual_seed(5))
spacing = (2., 2., 2.)
v = model.estimate(fixed, fixed.clone(), spacing)
assert v.shape == (1, 3, *shape) and v.dtype == fixed.dtype
flows = model(torch.cat([v, -v]) / 2)
assert flows.shape == (2, 3, *shape) and torch.isfinite(flows).all()
print("Interface OK")
