import numpy as np
import scans
rng=np.random.default_rng(310)
diff=[]
for i in range(12):
    p,x,d,c,y=scans.scan(i)
    f=rng.normal(size=x.shape)
    g=rng.normal(size=y.shape)
    a=scans.forward(p['rays'],f,d,len(c))
    at=scans.adjoint(p['rays'],g,d,p['n'])
    diff.append(abs(np.vdot(a,g)-np.vdot(f,at)))
print(max(diff))
