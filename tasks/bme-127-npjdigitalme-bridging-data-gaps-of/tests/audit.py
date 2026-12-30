import inspect, json, sys, os, hashlib
from pathlib import Path
import torch
import numpy as np
sys.path[:0]=['/tests',os.getcwd()]
from cohorts import cohort,ranking,names
from truth import trajectory,strata,score,models,LSTMBasedModel
# Free public helper names after loading the private references.
sys.path.remove('/tests')
for module in ('truth','cohorts'):
    del sys.modules[module]
from dataset.snapshot import ReplayBank
from dataset.sampler import IPSWeightedSampler

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(items):
    h=hashlib.sha256()
    for item in items:
        a=item.detach().numpy() if torch.is_tensor(item) else item
        h.update(str((a.dtype,a.shape,a.strides)).encode())
        h.update(a.tobytes())
    return h.digest()

def checked(a,shape):
    require(isinstance(a,np.ndarray) and a.shape==shape and a.dtype==np.float64
            and np.isfinite(np.asarray(a)).all(),'invalid numeric array')
    return np.array(a,copy=True)

def run(i,cache):
    data,state,history,rank=cache
    demo,x,y,d=data
    k=int(d.max())
    n=len(y)
    e,target,ids=rank
    before=digest([e,*data])
    result=S.sources(e,target,k)
    require(isinstance(result,np.ndarray) and result.dtype.kind in 'iu'
            and np.array_equal(np.asarray(result),ids),'source ordering')
    net=(E(1,3,6,10).double().eval(),*models(k)[1:])
    for m,sd in zip(net,state):
        m.load_state_dict(sd)
    def intact():
        require(before==digest([e,*data]),'input mutation')
        for m,sd in zip(net,state):
            require(all(not a.training for a in m.modules()) and
                    all(p.requires_grad and p.grad is None for p in m.parameters())
                    and m.state_dict().keys()==sd.keys() and all(torch.equal(v,sd[key])
                    for key,v in m.state_dict().items()),'model mutation')
    out=net[0].responses(*net[1:],*data)
    intact()
    require(isinstance(out,(list,tuple)) and len(out)==4,'response structure')
    for j,(a,r) in enumerate(zip(out,history[0][0])):
        require(np.allclose(checked(a,r.shape),r,atol=2e-9,rtol=2e-8),f'response {j}')
    bank=ReplayBank(out,net,demo,x)
    initial=digest(bank)
    w=S.compress(bank,d.numpy(),y.numpy())
    intact()
    require(initial==digest(bank) and bank.models is net and bank.demo is demo and bank.x is x,'bank mutation')
    if isinstance(w,np.ndarray) and w.shape==(n,):
        w=np.tile(w,(4,1))
    w=checked(w,(4,n))
    pos=w>0
    require((w>=0).all() and (pos==pos[0]).all() and (w[pos]>=.055-1e-9).all()
            and (w<=.5+1e-9).all(),'support or bounds')
    for mask,frac,b in strata(d.numpy(),y.numpy()):
        require(pos[0,mask].sum()==b and (abs(w[:,mask].sum(1)-frac)<=1e-8).all(),'stratum conservation')
    return score(w,history,d.numpy(),y.numpy())

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
np.random.seed(0)
suite=[]
for i in range(12):
    data=cohort(i)
    suite.append((data,*trajectory(i,data),ranking(i,int(data[-1].max()))))
from dataset.replay import ReplaySampler as S
from models.replay import ReplayEncoder as E
require(S.__bases__==(IPSWeightedSampler,) and E.__bases__==(LSTMBasedModel,)
        and S.__name__=='ReplaySampler' and E.__name__=='ReplayEncoder','direct bases')
for cls,name,args in [(S,'sources','embedding target count'),(S,'compress','blocks domain y'),
                      (E,'responses','self decoder critic demo x y domain')]:
    params=inspect.signature(getattr(cls,name)).parameters
    method=vars(cls)[name]
    require(isinstance(method,staticmethod) if cls is S else inspect.isfunction(method),'method type')
    require(list(params)==args.split() and all(p.kind==p.POSITIONAL_OR_KEYWORD
            and p.default is p.empty for p in params.values()),'signature')
for i,c in enumerate(suite):
    row=dict(id=i,family=names[i//2])
    try:
        row['scores']=run(i,c)
    except Exception as ex:
        row['error']=type(ex).__name__+' '+str(ex)[:180]
    with open(sys.argv[1],'a') as f:
        print(json.dumps(row,allow_nan=False),file=f)
