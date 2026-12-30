import numpy as np
from detector import Response
from scans import examination, readout, regimes
rng=np.random.default_rng(216009)
def maximum(a): return float(np.abs(a).max())
peaks=np.zeros(4)
for i in range(len(regimes)):
    for j in range(3):
        for q,x,d,c,h in examination(i,j):
            if not q['epoch']: history=np.ones((2,len(c)))
            q.update(flat=c, memory=history)
            op=Response(q)
            op.d=d
            y,flux,absorption=op.readout(op.project(x))
            f=rng.normal(size=x.shape)
            g=rng.normal(size=h.shape)
            at=op.backproject(g)
            grad=op.backproject(op.pullback(g,flux,absorption))
            eps=1e-5
            plus=readout(q,x+eps*f,d,c,history)[0]
            minus=readout(q,x-eps*f,d,c,history)[0]
            _,history,_=readout(q,x,d,c,history)
            v=np.vdot(f,grad)
            peaks=np.maximum(peaks,[maximum(y-h),maximum(np.vdot(g,op.project(f))-np.vdot(f,at)),
              maximum(np.vdot(g,(plus-minus)/(2*eps))-v)/max(abs(v),1),maximum(x[:,~q['mask']])])
print('24 rotations, max readout / adjoint / scaled nonlinear derivative / support errors',peaks)
assert np.all(peaks<[1e-10,1e-9,1e-6,1e-12])
