import numpy as np
import torch
import adapter
from stream import track
from phantom import generate_study
from verify import score_study
torch.set_num_threads(1)
orig=adapter.tissue_priors
def measure(image,x):
    target,r = orig(image,x)
    contrast = target[:,2]
    measures.append([abs(contrast).mean(),abs(contrast.mean()),(abs(contrast).mean()-abs(contrast.mean()))])
    return target,r
adapter.tissue_priors=measure
for seed in (3656117,20260401):
    scores=[]
    for j in range(10):
        measures=[]
        d=generate_study(8,j,seed)
        gt=d['gt']
        pred=np.stack(list(track(zip(map(float,d['phases']),d['images'],d['hints']))))
        row=np.array([v.mean() for v in score_study(pred,gt).values()])
        scores.append(row)
        print(j,'contrast',np.mean(measures,0).round(3),'signed errors', (pred-gt).mean((0,2)).round(3), 'wall',round(row[3],4),flush=True)
    print(seed,np.mean(scores,0),flush=True)
