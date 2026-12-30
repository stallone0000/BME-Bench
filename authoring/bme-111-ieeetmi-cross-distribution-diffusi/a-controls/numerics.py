"""Check the analytic chain through response, acquisition and regularization."""
import numpy as np
import leapCT
from scans import generate
from geometry import fan
from types import SimpleNamespace
rng=np.random.default_rng(81272)
for i in (0,7,10):
    dat,_=generate(i)
    eng=leapCT.CTReconstructor(dat)
    x=rng.uniform(.1,1.5,(2,dat['n'],dat['n']))*dat['mask']
    g=rng.normal(size=dat['y'].shape)
    assert abs(np.vdot(eng.A(x),g)-np.vdot(x,eng.AT(g)))<1.e-9
    def check(obj,start,**kw):
        start=start.copy()
        val,grad=obj(start)
        for _ in range(6):
            vec=rng.normal(size=start.shape)
            eps=1.e-6
            fd=(obj(start+eps*vec)[0]-obj(start-eps*vec)[0])/(2*eps)
            got=grad@vec
            np.testing.assert_allclose(got,fd,rtol=1.e-5,atol=1.e-5)
        return SimpleNamespace(x=start)
    leapCT.minimize=check
    for j in range(4):
        eng.apply_data_consistency(x.copy(),j)
m=fan(16,np.array([[0.],[np.pi/2]]),17,50.,1.)
for a in m:
    assert abs((a@np.ones(256))[8]-16)<1e-9
print('72 directional derivatives, 3 adjoint identities, 2 central rays OK')
