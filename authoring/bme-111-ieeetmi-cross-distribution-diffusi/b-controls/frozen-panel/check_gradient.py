import numpy as np
import scipy.optimize
from scans import exam,replay
from strong.leapCT import CTReconstructor

rng=np.random.default_rng(8712)
def probe(fun,start,**kw):
    point=start.copy()
    point[:2*48**2]=rng.uniform(.2,1.2,2*48**2)
    value,grad=fun(point)
    for indices in (slice(0,2*48**2),slice(2*48**2,-81),slice(-81,None)):
        v=np.zeros_like(start)
        v[indices]=rng.normal(size=point[indices].shape)
        v/=np.linalg.norm(v)
        eps=1e-5
        fd=(fun(point+eps*v)[0]-fun(point-eps*v)[0])/(2*eps)
        error=abs(fd-grad@v)/max(1,abs(fd))
        print(error)
        assert error<2.e-5
    return scipy.optimize.OptimizeResult(x=start)
scipy.optimize.minimize=probe
memory=np.ones((2,81))
reference=np.zeros((2,48,48))
flat=np.zeros(81)
for q,x,d,c,H in exam(3):
    q.update(memory=memory,reference=reference,flat=flat)
    engine=CTReconstructor(q)
    for stage in range(4):
        engine.apply_data_consistency(reference,stage)
    _,memory,_=replay(q,x,d,c,memory)
    reference=x
    flat=c
