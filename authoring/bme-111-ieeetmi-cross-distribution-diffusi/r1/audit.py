"""Private numerical checks of candidate-free generation and solution physics."""
import sys
import numpy as np
sys.path[:0]=['/tests','/workspace']
from scans import exam,acquire,project,response,families,repeats
import scans
from detector import Response
rng = np.random.default_rng(80493)
maxima = np.zeros(4)
for seed in sys.argv[1:]:
    scans.SEED = int(seed)
    for i in range(repeats*len(families)):
        memory = None
        for a,x,d,c,clean in exam(i):
            if memory is None:
                memory = np.ones((2,len(c)))
            a.update(memory=memory,flat=c)
            op = Response(a)
            op.d = d
            y,flux,der = op.readout(op.project(x))
            ref,memory = acquire(a,x,d,c,memory)
            f,g = rng.normal(size=x.shape),rng.normal(size=y.shape)
            lhs = np.vdot(op.project(f),g)
            rhs = np.vdot(f,op.backproject(g))
            dd,dc = rng.normal(size=d.shape),rng.normal(size=c.shape)
            v = op.pullback(g,flux,der)
            derivative = (np.vdot(f,op.backproject(v))
                          + np.vdot(v,op.shear(op.raw(x))*dd[...,None])
                          + np.vdot(g,dc/op.I))
            def at(step):
                return np.vdot(g,acquire(a,x+step*f,d+step*dd,c+step*dc,a['memory'])[0])
            numeric = (at(1.e-5)-at(-1.e-5))/2.e-5
            maxima = np.maximum(maxima,[abs(y-ref).max(),abs(clean-ref).max(),
                                        abs(lhs-rhs),abs(numeric-derivative)])
            assert 0<=x.min()<=x.max()<=2.5 and not x[:,~a['mask']].any()
            assert np.array_equal(a['encoder'][~a['valid'].any(2)],d[~a['valid'].any(2)])
            assert np.allclose(op.mix.sum(1)+sum(w*r**np.arange(y.shape[1]*2).reshape(-1,2).T.ravel()
                             for w,r in zip(a['fraction'],a['retention'])),1.,rtol=0,atol=1e-14)
    print(seed,'max errors readout, state replay, adjoint, directional derivative',maxima)
    assert np.all(maxima<[1.e-10,1.e-14,1.e-9,1.e-5])
