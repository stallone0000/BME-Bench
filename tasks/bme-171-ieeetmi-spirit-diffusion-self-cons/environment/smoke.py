"""Small signature and shape check only."""
import numpy as np
from sde_lib import reconstruct

rng = np.random.default_rng(842)
n, c, a = 24, 3, 8
labels = np.full((n,n), -1)
labels[::3] = 1
labels[8:16,8:16] = 0
shape = (c,n,n)
data = (rng.normal(size=shape)+1j*rng.normal(size=shape))*.1*(labels>=0)
nominal = np.full(shape,1/np.sqrt(c),complex)
image, pose = reconstruct(data=data, labels=labels, nominal=nominal,
                          nacs=a, monitor=np.zeros((2,3)), noise=.01)
assert image.shape == shape and pose.shape == (2,3)
print('interface OK')
