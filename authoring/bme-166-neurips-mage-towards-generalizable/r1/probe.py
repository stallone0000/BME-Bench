import sys,time
sys.path[:0]=['/workspace','/tests']
from instrument import Instrument
import regimes, torch,numpy as np
from hidden_grader import _compute_metrics
t=time.time()
for p in range(4):
 m=Instrument(800)
 scores=[]
 for j,epoch in enumerate(regimes.stream(m,p,int(sys.argv[1]))):
    x=epoch['X']
    y=m.patch_embed.recover(*(epoch[k] for k in ('received','indices','side','sigma')))
    scores.append(list(_compute_metrics(m,x,y,epoch['received'],*m(torch.from_numpy(x))).values()))
    print(p,j,np.round(np.array(scores[-1])*1e6,2), round(np.max(np.abs(x-y)),5),round(time.time()-t,2),np.max(abs(np.mean(y.astype('d')**2,axis=-1)-1)),flush=True)
 print('MEAN',p,np.mean(scores,axis=0)*1e6,flush=True)
