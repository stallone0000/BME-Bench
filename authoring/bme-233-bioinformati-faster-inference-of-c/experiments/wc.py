from special import oracle
from worst import *
from histories import suites
import time,sfs
np.set_printoptions(precision=3)
start=time.time()
for ns,e,r,p in suites(202701):
    aux=sfs.lift_cm_aux(dict(zip('AB',np.add(ns,1))),['AB','BA'])
    x,f=sfs.lift_cm(aux,e)
    print(ns, np.array([oracle(x,r,ns)[0],best(x,r,ns)[0]]),flush=True)
print(time.time()-start)
