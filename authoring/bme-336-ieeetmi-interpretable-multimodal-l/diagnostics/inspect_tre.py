import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from phantom import suite
from preprocess_reg import *
np.set_printoptions(precision=2,suppress=True)
for i,(f,(d,(p,x))) in enumerate(suite(28471)):
    if f!=9:continue
    for v,z in enumerate(d["prior"]):
        mask=d['sampled'][v].reshape(-1,48)
        k=d['k'][v].reshape(-1,48,48)
        q=initial(d,v)
        def dists(q):
            diff=(q-p[v].reshape(-1,4))*[14,14,1,1]
            return np.linalg.norm(diff,axis=1).reshape(2,10)
        init=dists(q)
        for width,c in [(2.5,4),(3,3),(4,2),(5,1),(6,.65),(8,.4),(10,.24),(12,.17),(14,.13)]:
            q=fit(k,mask,z,q,width,c)
        if dists(q).max()>2: print(i,v,init,dists(q))
