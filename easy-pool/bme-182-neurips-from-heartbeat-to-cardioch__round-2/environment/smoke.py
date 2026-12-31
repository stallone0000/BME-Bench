import numpy as np
from acquisition import measure
from ecg_mesh_model import Encoder
import phantom as p

b = 2
cal = dict(echo=np.full(12, .5), tap=np.full(12, 12.),
           tick=np.array(0.), mv=np.ones(12), tp=np.array(176.), sigma=np.array(.04), ar=np.array(.3))
az = np.arange(24)*2*np.pi/24
xy = np.column_stack([np.cos(az), np.sin(az)])
s = dict(**cal, marker=9*xy, ray=xy, pitch=np.ones(24),
         fringe=np.zeros((b,24)), unlocked=np.ones(b), radii=np.array([28., 26., 78.]), rho=np.zeros(b-1),
         cov=np.eye(5), rhythm=np.zeros(b), drift=np.zeros(b), retention=np.zeros(b),
         response=np.broadcast_to(np.eye(20,3)*2.45, (b,20,3)), span=np.full((b,64), 4.),
         vertex=np.zeros((b, 64), dtype=int),
         frame=np.tile(np.arange(64)%50, (b, 1)), beam=np.ones((b, 64, 3))/np.sqrt(3),
         tags=np.zeros((b, 64)), noise=np.array(.45), bias=np.array(.25))
model = Encoder()
trace, _, _, _ = p.render(model, np.zeros((b, 5, 5)), s)
trace = (trace+.5*np.roll(trace,12,axis=2))/1.5
a, d = measure(trace, cal)
assert a.shape == d.shape == (b, 12, 4) and np.all(d > 0)
x = model.recover(a, d, s)
assert x.shape == (b, 5, 5) and np.isfinite(x).all()
print('interfaces OK')
