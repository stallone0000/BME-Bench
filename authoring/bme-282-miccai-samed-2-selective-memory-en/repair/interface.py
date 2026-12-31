import numpy as np
import torch
from stream import track
from phantom import generate_study
from verify import score_study
torch.set_num_threads(1)
for seed,r in ((1236516302,2),(20260401,2),(20260401,11),(20260401,3)):
    scores=[]
    for j in range(10):
        d=generate_study(r,j,seed)
        gt=d['gt']
        z=np.stack(list(track(zip(map(float,d['phases']),d['images'],d['hints']))))
        row=np.array([v.mean() for v in score_study(z,gt).values()])
        scores.append(row)
        def relative(p):
            da,db=(p-p[:1]).transpose(1,0,2)
            rel=db-da*(p[:,0]+p[0,0])/(p[:,1]+p[0,1])
            return np.abs(rel-np.median(rel,axis=1,keepdims=True)).max(1).mean()
        if r==2:
            print(j,round(relative(gt),2),round(relative(z),2), 'err range', round((z-gt).min(),1), round((z-gt).max(),1), row.round(4),flush=True)
    print(seed,r,np.mean(scores,0),flush=True)
