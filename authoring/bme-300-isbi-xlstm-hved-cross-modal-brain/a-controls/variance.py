import sys
sys.path[:0]=['/tests','/workspace']
from grade import make, score, np
from engine import infer,torch
for seed in (56422790,911763,81264731,37518062):
    errors=[]
    for j in range(24,80):
        ex,t,y=make(seed,0,j)
        x = {k: torch.from_numpy(v) if k!='psf' else float(v) for k,v in ex.items()}
        lab,pred=infer(**x)
        errors.append(score(lab.numpy(),pred.numpy(),t,y,ex['present'])[0])
    print(seed,np.mean(errors,axis=0),flush=True)
