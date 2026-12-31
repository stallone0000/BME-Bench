import numpy as np
from helpers import recover
from pipeline import validate, features

z, a = 16, 64
p = np.full((z, a), 59.)
off = np.arange(-16., 17.)
c = dict(plan=p, target=p-4, mask=p+3, jaw=np.array([[0., -30., 36.]]),
         fx=np.array([1, 3, 5]), offset=off, sigma=np.ones(3),
         bone=np.zeros((3, 24, 2)), plastic=np.full_like(p, .65),
         thickness=np.array(2.), hu=np.broadcast_to(
             np.where(off < 0, 0., np.where((off >= 3) & (off < 5), -350., -1000.)),
             (3, z, a, len(off))).copy())
r = validate(recover(c), c)
print(r.shape, [v.shape for v in features(r, c)])
