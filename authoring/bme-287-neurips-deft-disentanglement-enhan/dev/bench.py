import time, sys, torch, numpy as np
sys.path[:0]=['/tests','/workspace','/solution','/controls']
from phantom import cohort
from model import GaussianBranchDisentangler as G
from importlib import import_module
torch.set_num_threads(2)
torch.manual_seed(0)

def score(c,s,x,y):
    def rms(v):return np.sqrt(np.mean(v**2))
    d=c-x
    return np.array([rms(d[x<-.35]),rms(s-y),rms(np.diff(d,axis=1)),
        rms(d[:,3:14,[0,3]]-d[:,3:14,[2,5]]),
        rms(s[:,None]+np.exp(.5*s[:,None])*c-y[:,None]-np.exp(.5*y[:,None])*x)])
tt=time.time()
allr=[]
for i in range(int(sys.argv[2])):
    data = cohort(int(sys.argv[3]),i)
    r=[]
    for method in sys.argv[1].split(','):
        fn=import_module(method).prepare
        g,p,l=fn(*[v[48:] for v in data[:2]],tuple(v[:48] for v in data))
        c,s=G(6,num_transition_components=2,remove_gate_init=6).decode(*[torch.as_tensor(v,dtype=torch.float32) for v in (g,p,l)])
        r.append(score(c.numpy(),s.numpy(),data[2][48:],data[3][48:]))
    print(i,np.round(r,5), round(time.time()-tt,2),flush=True)
    allr.append(r)
print('mean',np.mean(allr,0),'max',np.max(allr,0))
