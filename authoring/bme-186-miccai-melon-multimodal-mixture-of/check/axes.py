import sys
sys.path[:0]=['/tests','/workspace']
import verify_monitor as v
import numpy as np
import model
m=model.Monitor().eval()
def axes(err,env,gap):
    mask=(env[:,1:]>.85)&(env[:,:-1]>.85)
    valid=mask&~gap[:,1:]&~gap[:,:-1]
    dy=np.diff(err,axis=1)
    return [np.sqrt(np.mean(dy[mask]**2)),np.abs(dy[mask]).mean(),np.sqrt(np.mean(dy[valid]**2)),np.abs(dy[valid]).mean(),np.sqrt(np.mean(err[env>.85]**2))]
for offset in map(int,sys.argv[1:]):
    rows=[]
    for name,family,seed,cfg in v.REGIMES:
        s,r,y,n,e,g=v.generate_shift(cfg,seed+470000+offset)
        x,*_=m(y,r,n)
        rows.append(axes(x-s,e,g))
        print(name,np.array(rows[-1]),flush=True)
    print(offset,'means',np.mean(rows,axis=0),'max',np.max(rows,axis=0),flush=True)
