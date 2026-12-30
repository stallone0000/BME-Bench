import numpy as np
import wall
from fit import identify

tiny = dict(n=4, a0=.31, b0=.42, pressure=[2., 4.], p_std=.05,
            sigma=[.0005, .001, .006, .0001, .0005],
            readings=[[.09,.06,-9.,.002,.46],[.17,.1,-8.,.003,.45]])
m = np.asarray(identify(tiny), float)
assert m.shape in ((8,), (11,)) and np.isfinite(m).all()
print('material interface OK')
try:
    print('state shape', wall.sweep(tiny, m[:8], tiny['pressure']).shape)
except ArithmeticError as e:
    print('no converged states:', e)
