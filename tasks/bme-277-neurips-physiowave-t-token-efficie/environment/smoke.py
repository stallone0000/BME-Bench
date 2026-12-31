import numpy as np
import torch
from frontend import Mixer

with torch.no_grad():
    t = np.arange(1024) / 256
    x = np.sin(2*np.pi*9*t + np.arange(19)[:, None])[None].astype('f')
    m = np.zeros((1, 19, 8), bool)
    m[:, 0, 2] = True
    x[:, 0, 256:384] = 0
    y, q, h = Mixer(256).eval().restore(x, m)
    assert y.shape == x.shape and q.shape == m.shape
    assert np.isfinite(y).all() and np.isfinite(q).all()
    assert np.all((0 <= q) & (q <= 1)) and not q[m].any()
    assert h.shape == x.shape[:2] and not h.any()
    print("interface OK")
