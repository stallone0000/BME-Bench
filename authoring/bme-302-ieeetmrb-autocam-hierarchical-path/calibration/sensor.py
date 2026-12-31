from phantom import scene
from costComputation import TrackingCost
import numpy as np,sys
for seed in map(int,sys.argv[1:]):
 for k in range(12):
    out=[]
    for j in range(16):
        obs,p,n=scene(k,j,seed)
        est=TrackingCost().estimate(obs)
        err = np.linalg.norm((est[:,:3]-p)*1000,axis=1)
        out.append(np.mean(err**2))
        if out[-1]>6: print(k,j,np.round(err,1)[err>4][:14],err.argmax(),flush=True)
    print(k, np.mean(out)**.5,flush=True)
