import numpy as np
from action_utils import reconstruct, stereo, fields

q = np.tile([0.,0.,88.,0.,0.,0.,0.,.28,.24], (10,1))
uv = stereo(q,550.,6.)
enc = np.pad(q,((3,3),(0,0)),mode='edge')
try:
    x = reconstruct(uv,enc,550.,6.,.6)
except NotImplementedError:
    print("Imports OK. Tracking extension missing.")
else:
    assert x.shape == q.shape and x.dtype == np.float64 and np.isfinite(x).all()
    _,sem,p = next(fields(x,550.))
    assert sem.shape == (120,160,3) and len(p)==6
    print("Interface OK")
