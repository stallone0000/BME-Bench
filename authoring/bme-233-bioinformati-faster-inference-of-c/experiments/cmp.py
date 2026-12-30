from als import *
from histories import suites
import time,sfs
np.set_printoptions(precision=3)
start=time.time()
for ns,e,r,p in suites(202701):
    aux=sfs.lift_cm_aux(dict(zip('AB',np.add(ns,1))),['AB','BA'])
    x,f=sfs.lift_cm(aux,e)
    print(ns, r*fit(x,r,ns), r*als(x,r,ns),flush=True)
print(time.time()-start)
