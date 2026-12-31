from phantom import scene
from costComputation import TrackingCost
import numpy as np
for seed in (30021,3976343190):
 for k in (7,9):
    print(seed,k)
    for j in range(16):
        obs,p,n=scene(k,j,seed)
        est=TrackingCost().estimate(obs)
        misses=np.diff(np.r_[-1,np.where(np.isfinite(obs['fix'][:,0]))[0],112])-1
        err=np.linalg.norm(p-est[:,:3],axis=1)*1000
        print(j,misses.max(),round(err.mean(),3),round(err.max(),2))
