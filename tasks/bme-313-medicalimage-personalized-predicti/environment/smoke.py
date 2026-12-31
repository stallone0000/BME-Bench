from scan import scan
from glioma import PDE
from losses import Losses
import numpy as np

b = np.ones((5,5,5))
mask = np.zeros_like(b, dtype=bool)
mask[2,2,2] = True
d = scan(b, b, mask, mask, mask*.6, b>0, .6)
pde = PDE(d)
theta = np.asarray(Losses(d).infer(pde))
assert theta.shape == (7,)
frames = np.asarray(pde.forecast(theta))
assert frames.shape == (3,*b.shape)
print("Interface OK")
