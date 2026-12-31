"""One small artificial shape check. Values have no physiological meaning."""
import numpy as np
from pipeline import EchoViewAggregator, encode, prepare, pool

rng = np.random.default_rng(4)
x = prepare(rng.standard_normal((10,12,5,192),dtype=np.float32))
rr = rng.uniform(.8,1.,(10,5))
views = np.tile([0.,.7,90.,3000.,80.,2100.],(10,10,1))
views[:,:,0] = np.arange(10)*np.pi/10
pad = np.zeros((10,10),bool)
pad[:,8:] = True
views[pad] = 0
model = EchoViewAggregator()
try:
    tokens = model.project(views[:8],pad[:8])
    assert tokens.shape == (8,10,3)
    assert np.all(tokens[pad[:8]]==0)
    study = pool(tokens,pad[:8])
    y = encode(x[:8],rr[:8],study,x[8:],rr[8:])
    assert y.shape == (2,2) and np.isfinite(y).all()
    assert model.project(views[8:],pad[8:]).shape == (2,10,3)
except NotImplementedError:
    print("Starter imports OK. Complete both functions for the shape check.")
else:
    print("Interface shapes OK.")
