import numpy as np
from helpers import recover
from pipeline import validate, features

z, a = 16, 64
p = np.full((z, a), 59.)
off = np.arange(-16., 17.)
c = dict(plan=p, target=p-4, mask=p+3, jaw=np.array([[0., -30., 36.]]),
         fx=np.array([1]), history=np.empty((0,z,a)), offset=off, sigma=np.ones(1),
         anchors=np.column_stack((20*np.cos(np.arange(24)),20*np.sin(np.arange(24)),
                                  np.repeat([0.,21.,45.],8))),
         bone=np.zeros((1, 24, 2)), plastic=np.full_like(p, .65),
         thickness=np.array(2.), hu=np.broadcast_to(
             np.where(off < 0, 0., np.where((off >= 3) & (off < 5), -350., -1000.)),
             (1, z, a, len(off))).copy())
r = validate(recover(c), c)
print(r.shape, [v.shape for v in features(r, c)])
