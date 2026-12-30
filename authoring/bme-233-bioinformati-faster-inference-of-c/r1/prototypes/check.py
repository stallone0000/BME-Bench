from fixtures import cases
from sfs import *
import sys,time
sys.path.insert(0,'/tmp')
import lift
import numpy as np
np.set_printoptions(precision=4,suppress=True)
for name,ns,r,e,p in list(cases(int(__import__('os').environ.get('SEED','33017'))))[:]:
    t0=time.monotonic()
    aux=lift_cm_aux(OrderedDict(zip("AB", (n + 1 for n in ns))), [("A", "B"), ("B", "A")])
    x,f=lift_cm(aux,e)
    u,v,c,L,R=pack(x,f,ns,r)
    y=u@c@v.T
    y[1:]+=L@v.T+u@R.transpose(0,2,1)
    print(name,ns,r,round(time.monotonic()-t0,2),np.linalg.svd(c[0],compute_uv=False)[-1],np.max(abs((x-y).sum(1))))
    scores=lift.objective(ns,x,f,*lift.panels(ns))(y,1e-3)
    print(scores.max(axis=(0,1)),scores.max(axis=2))
