import numpy as np
from acquisition import measure
from ecg_mesh_model import Encoder
import phantom as p

b = 2
cal = dict(tick=np.array(0.), mv=np.ones(12), tp=np.array(176.), sigma=np.array(.04), ar=np.array(.3))
s = dict(**cal, radii=np.array([28., 26., 78.]), rho=np.zeros(b-1),
         cov=np.eye(5), rhythm=np.zeros(b), drift=np.zeros(b), retention=np.zeros(b),
         response=np.broadcast_to(np.eye(20,3)*2.45, (b,20,3)), span=np.full((b,64), 4.),
         vertex=np.zeros((b, 64), dtype=int),
         frame=np.tile(np.arange(64)%50, (b, 1)), beam=np.ones((b, 64, 3))/np.sqrt(3),
         tags=np.zeros((b, 64)), noise=np.array(.45), bias=np.array(.25))
model = Encoder()
trace, _, _, _ = p.render(model, np.zeros((b, 5, 5)), s)
a, d = measure(trace, cal)
assert a.shape == d.shape == (b, 12, 4) and np.all(d > 0)
x = model.recover(a, d, s)
assert x.shape == (b, 5, 5) and np.isfinite(x).all()
print('interfaces OK')
