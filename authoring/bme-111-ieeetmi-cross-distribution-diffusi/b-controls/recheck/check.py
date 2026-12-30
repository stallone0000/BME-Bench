from scans import exam,linear
import numpy as np
from detector import Response
rng=np.random.default_rng(492)
for i in range(12):
    for a,X,D,C,H in exam(i):
        if a['epoch']==0:
            m=np.ones((2,len(C)))
        assert np.all(X[:,~a['mask']]==0)
        op=Response(dict(a,memory=m,flat=C))
        op.d=D
        pred=op.readout(op.project(X))[0]
        assert np.max(abs(pred-H))<1e-11
        f=rng.normal(size=X.shape)
        g=rng.normal(size=H.shape)
        assert abs(np.vdot(linear(a,f,D),g)-np.vdot(f,linear(a,g,D,True)))<1e-9
        L=op.project(X)
        for j in range(D.shape[1]):
            for s in [0,1]:
                t=a['soft'][s,j]
                p=a['fluence'][s,j]*(t*np.exp(-.036*L[s,j])+(1-t)*np.exp(-.018*L[s,j]))
                m=p+a['retention'][:,None]*(m-p)
        print(i,a['epoch'],np.max(abs(pred-H)),X.min(),X.max(),a['valid'].sum())
