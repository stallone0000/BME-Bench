import numpy as np
import engine

rng = np.random.default_rng(71)
v = rng.normal(size=(32,3)) * 10
from scipy.spatial import ConvexHull
faces = ConvexHull(v).simplices.astype(np.int64)
d = 200 + rng.normal(size=(6,8)) * 5
src = rng.normal(size=(32,32))
src /= np.linalg.norm(src,axis=1,keepdims=True)
raw = dict(V=v, F=faces, depth=d, K=np.array([[45.,0,4],[0,45,3],[0,0,1]]),
           mask=d>0, sample=np.arange(32), src=src, dst=src.copy(),
           bulk=rng.normal(size=(32,3,6)), local=rng.normal(size=(32,3,16)), gate=np.ones(32),
           material=v/np.linalg.norm(v,axis=1,keepdims=True))
seq = engine.Sequence()
raw = seq.frame(dict(raw, epoch=np.array(0), retention=np.full(22,.5), load=np.ones(2),
                     pressure=np.array(0.), line=2*(np.arange(6)%2)-1))
f = engine.prepare(raw)
assert f['confidence'].shape == (32,32) and f['target'].shape == (32,3)
engine.replay(raw, np.r_[1.,np.arange(32),np.ones(32),1.,np.zeros(6+22)])
print('Frame interface OK. Estimators were not exercised.')
