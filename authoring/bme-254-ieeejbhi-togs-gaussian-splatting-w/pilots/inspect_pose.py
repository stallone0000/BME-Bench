from phantom import *
from driver import reconstruct
for seed in [230117041,23815788,603701882]:
    for j in range(6):
        scan,truth=make(11,[seed,11,j])
        pred=reconstruct(scan)
        err=np.linalg.norm(pred[2]-truth[2],axis=1)
        print(seed,j,np.round(err,3),flush=True)
