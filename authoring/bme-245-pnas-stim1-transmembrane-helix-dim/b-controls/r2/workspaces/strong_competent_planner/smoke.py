"""One import/shape check with dummy arrays."""
import numpy as np
from driver import run

n, m = 9, 8
cv = np.full((n, m, 77), .5)
cv[..., :75] = np.linspace(.15, .9, n)[:, None, None]
t = np.full((n, m), 12.)
c = np.full((n, m, 4), 10, dtype=int)
c[0, :, 0] = c[-1, :, 1] = 0
a = run(cv, t, c, np.array([16, 25, 49]), np.array([[2,0],[1,1],[0,2]]))
assert a.shape == (3, n-2, m) and np.isfinite(a).all()
assert (a > 0).all() and (a[0] < 1).all() and np.allclose(a[1:].sum((1,2)), 1)
print('interface OK')
