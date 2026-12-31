"""One shape check. There is no ground truth in this example."""
import numpy as np
from scanner import load, recover

x = np.full((1, 9, 4, 5, 5, 5), 410., np.float32)
t = np.full((1, 9, 4, 3), np.nan, np.float32)
t[0, 1, 3, 1] = 0.
h, p = recover(load(), x, t)
assert h.shape == (1, 9, 4) and p.shape == (1, 9, 4, 4)
assert np.isfinite(h).all() and np.isfinite(p).all()
assert np.max(abs(p.sum(-1)-1)) <= 1e-5
assert np.max(abs(p.sum(-2)-1)) <= 1e-5
print("interface OK")
