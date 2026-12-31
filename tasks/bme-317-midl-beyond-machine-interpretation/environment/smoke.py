import numpy as np
from stream import process

t = np.arange(2500) / 250
x = np.sin(2*np.pi*t) * np.linspace(.05, .1, 12)[:, None]
m = np.arange(250, 2251, 250)
for a in process(np.stack([x, x*.8]).astype('f'), np.stack([m, m])):
    assert np.isfinite(a).all()
    print(a.shape)
