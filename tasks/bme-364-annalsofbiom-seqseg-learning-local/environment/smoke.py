import numpy as np
from runner import trace

meta = dict(shape=[19]*3, half=5, seed=[9,9,5], spacing=[1.,1.,1.],
            radius=2., direction=[0.,0.,1.], budget=2, noise=.1, blur=[0.7, 0.9])
calls = []


def scan(center):
    calls.append(center)
    x, y, z = center
    k, j, i = np.mgrid[-5:6,-5:6,-5:6]
    p = ((i+x-9)**2 + (j+y-9)**2 <= 4) & (k+z >= 0) & (k+z < 19)
    return np.array([p,p], np.float32)


p = np.asarray(trace(meta, scan))
assert p.shape == (len(calls),11,11,11)
assert np.all((p >= 0) & (p <= 1))
print('Interface OK')
