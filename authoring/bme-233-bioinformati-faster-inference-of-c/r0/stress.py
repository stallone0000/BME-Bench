"""Independently seeded reciprocal histories with randomized change points."""
import sys
sys.path[:0]=['/tests']
from histories import REGIMES
import numpy as np
import verify

def reciprocal(seed):
    rng=np.random.default_rng(seed)
    for ns,r,history in reversed(REGIMES):
        n=ns[::-1]
        z=np.asarray(history,float)[:,[0,3,4,1,2,7,8,5,6]]
        z[:,1:5]*=1000.
        z[:,5:]*=1e-4
        z[:,0]*=rng.uniform(.92,1.08,len(z))
        z[:,1:5]*=np.exp(rng.uniform(-.095,.095,(len(z),4)))
        z[:,5:]*=np.exp(rng.uniform(-.15,.15,(len(z),4)))
        d=(n[0]+1)*(n[1]+1)-2
        p=rng.beta(.4,.6,(d,9))
        p[:,0]=1.
        p[:,1]=np.arange(d)==d-1
        yield n,z,r,p

verify.suites=reciprocal
verify.verify(8104519)
