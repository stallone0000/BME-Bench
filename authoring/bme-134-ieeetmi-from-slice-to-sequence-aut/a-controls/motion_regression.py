"""Independent, noiseless shared-step check for the installed finalizer."""
import sys
sys.path.insert(0, '/workspace')
import numpy as np
from evaluation_hook import finish

series = []
for i, start in enumerate((0, 1, 3, 5)):
    z = start + np.arange(8)
    phase = np.arange(8) - 3.5
    center = np.array([24 + 23*i, 33 + 9*i]) + phase[:, None] * [.12*i, -.3]
    center += ((z >= 4) & (z < 8))[:, None] * [-3.2, 2.1]
    half = np.sqrt(1-(phase[:, None]/4)**2) * [4., 5.]
    series.append(np.column_stack((z, center-half, center+half, np.ones(len(z)))))
for path in series:
    corners = finish(path, (.8,.8,2.), tuple(series))
    delta = corners-path[:,1:5]
    error = .8*np.linalg.norm((delta[:,:2]+delta[:,2:])/2, axis=1)
    print('maximum displacement error (mm)', error.max())
    assert error.max() < .1

# A visible edge can coincide with the field border even when a fitted
# transverse profile would put it outside. Keep each correction feasible.
for axis,limit in enumerate((144.,120.)):
    path = series[0].copy()
    path[:,1+axis] = limit - (path[:,3+axis] - path[:,1+axis])
    path[:,3+axis] = limit
    corrected = finish(path,(.8,.8,2.),(path,))
    assert (corrected[:,2:] <= [144,120]).all()
    assert (corrected[:,:2] >= 0).all()
    assert abs(corrected-path[:,1:5]).max() <= 2
print('Field boundary OK')
