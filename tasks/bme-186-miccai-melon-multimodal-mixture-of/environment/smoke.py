import numpy as np
from model import Monitor

t = np.arange(2400)/20
x = np.stack((.08*np.sin(6*t), .02*np.cos(6*t), np.ones_like(t)), -1)[None]
y = Monitor().eval()(x.copy(), np.zeros_like(x), .003)
for v, shape in zip(y, [(1,2400,3),(1,4,5),(1,4,33,36),(1,4,4)], strict=True):
    assert v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all()
print("interface OK")
