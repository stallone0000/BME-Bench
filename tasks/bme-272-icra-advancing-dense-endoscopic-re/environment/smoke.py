import numpy as np
from engine import reconstruct
from renderer import lift, render

K = np.array([[18., 0, 9.5], [0, 18., 7.5], [0, 0, 1.]])
z = np.full((7, 16, 20), 40., np.float32)
rgb = np.full(z.shape+(3,), .4, np.float32)
poses = np.tile(np.eye(4), (7, 1, 1))
lift(z[0], rgb[0], K)
render(z[0], rgb[0], K, np.array([1., 0, 0, 0, 0, 0, 0]))
try:
    for a in reconstruct(z, rgb, K, poses):
        print(a.shape, np.isfinite(a).all())
except NotImplementedError:
    print('Geometry imports OK. Reconstruction incomplete.')
