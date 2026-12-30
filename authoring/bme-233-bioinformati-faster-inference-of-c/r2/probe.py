import numpy as np,time
from sfs import evaluate
from sfs.lift import *
from verify import PANEL_SPECS, decode_H
from sfs import lift_cm,lift_cm_aux
from collections import OrderedDict
for fam,ns,r,cap,hist in PANEL_SPECS:
 for name,k,seed,ep in hist:
    t=time.monotonic()
    aux=lift_cm_aux(OrderedDict(zip("AB", np.add(ns,1))),["AB","BA"])
    x,f=lift_cm(aux,ep)
    z=pack(x,f,ns,r)
    h=decode_H(*z)
    loss=objective(ns,x,f,*panels(ns))
    print(name,round(time.monotonic()-t,2),np.linalg.svd(z[2][0],compute_uv=False)[-1],loss(h,64)[0],flush=True)
