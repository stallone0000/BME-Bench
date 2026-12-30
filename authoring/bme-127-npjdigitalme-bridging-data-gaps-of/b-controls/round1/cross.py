import sys, json
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
from cohort import make
from dataset.snapshot import ReplayBank
from models import AutoregressiveDecoder, ConditionLinearDiscriminator
from models.replay import ReplayEncoder
from dataset.replay import ReplaySampler, path
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
np.random.seed(0)
expected=json.load(open('/expected.json'))['cases']
L=np.array([[.65**(i-j) if j<=i else 0 for j in range(4)] for i in range(4)])
T=np.vstack([L,.5*L.cumsum(0)])
for i in range(12):
    args,ids,(demo,x,y,d)=make(i)
    k=args[-1]
    torch.manual_seed(27043+123*i)
    models=tuple(m.double().eval() for m in (ReplayEncoder(1,3,6,10),AutoregressiveDecoder(20,6),ConditionLinearDiscriminator(k+1,1,20,12)))
    blocks=ReplayBank(models[0].responses(*models[1:],demo,x,y,d),models,demo,x)
    y,d=y.numpy(),d.numpy()
    W=ReplaySampler.compress(blocks,d,y)
    G=[]
    for w,(a,B) in zip(W,path(blocks,d,y)):
        v=np.hstack(B)*a[:,None]
        denom=np.full(v.shape[1],0.)
        for s in np.unique(2*d+y):
            m=2*d+y==s
            n=m.sum()
            p=n/(d==s//2).sum()
            v[m]-=v[m].mean(0)
            denom+=(v[m]**2).sum(0)*p**2*(1/(1 if s%2 else 3)-1/n)/(n-1)
        G.append([g/np.sqrt(z.sum()+1e-24) for g,z in zip(np.split(w@v,[18,40,58]),np.split(denom,[18,40,58]))])
    scores=[np.linalg.norm(T@np.stack(b))/2 for b in zip(*G)]
    print(i,len(d),scores,max(abs(np.array(scores)-expected[i]['E'])),flush=True)
    np.testing.assert_allclose(scores,expected[i]['E'],rtol=0,atol=1e-8)
