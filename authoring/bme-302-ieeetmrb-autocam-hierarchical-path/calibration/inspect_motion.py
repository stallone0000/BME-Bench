import numpy as np
from phantom import scene
from costComputation import TrackingCost
for seed in (30021,2006993568):
 for k,j in [(9,4),(10,8)]:
    obs,p,n=scene(k,j,seed)
    e=TrackingCost().estimate(obs)
    err=np.linalg.norm(p-e[:,:3],axis=1)*1e3
    print(seed,k,j,err.max(),np.where(err>2.5)[0],np.round(err[err>2.5],1))
