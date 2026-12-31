import numpy as np
import pandas as pd
from service import Service

rng = np.random.default_rng(42)
x = rng.normal(size=(7, 192, 12))
x[:, :, :2] = rng.integers(2, size=x[:, :, :2].shape)
x[:, :, 2] = 62 + x[:, :, 2]*10
x[:, :, 3] += 3
x[:, :, -3:] = rng.random((7, 192, 3))
y = rng.integers(2, size=(7, 192, 3)).astype(float)
s = Service(x, y, pd.DataFrame([np.zeros(12), np.ones(12)], index=['mean','std']), 2)
for n in [6, 0]:
    o = s.update(x[:2, :n])
    assert np.isfinite(o).all() and (o >= 0).all() and (o <= 1).all()
    assert np.max(abs(o[:, :7].sum(1)-1)) <= 1e-7 and (o[:, 7] <= o[:, 8]).all()
print("interface OK")
