import sys, json, inspect, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from importlib.util import module_from_spec, spec_from_file_location

# Leave the public helper name available to workspace extensions.
spec = spec_from_file_location('_audit_cohort', Path(__file__).resolve().with_name('cohort.py'))
cohort = module_from_spec(spec)
spec.loader.exec_module(cohort)
make = cohort.make

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
sys.path.insert(0,'/workspace')
from models import LSTMBasedModel, AutoregressiveDecoder, ConditionLinearDiscriminator
from dataset.sampler import IPSWeightedSampler
from dataset.snapshot import ReplayBank
from models.replay import ReplayEncoder
from dataset.replay import ReplaySampler

pool=np.array([0.107, 0.18725, 0.107, 0.14445])
cap=np.array([0.128, 0.224, 0.128, 0.1728])

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def interface():
    for cls,base,method,names in [
        (ReplayEncoder,LSTMBasedModel,'responses','self decoder critic demo x y domain'),
        (ReplaySampler,IPSWeightedSampler,'sources','embedding target count'),
        (ReplaySampler,IPSWeightedSampler,'compress','blocks domain y')]:
        check(cls.__bases__==(base,) and cls.__name__==('ReplayEncoder' if method=='responses' else 'ReplaySampler'),method)
        attr=vars(cls)[method]
        check(inspect.isfunction(attr) if method=='responses' else isinstance(attr,staticmethod),method)
        params=inspect.signature(getattr(cls,method)).parameters
        check(list(params)==names.split() and all(p.default is p.empty and p.kind==p.POSITIONAL_OR_KEYWORD for p in params.values()),method)

def trajectory(models,data,A,u):
    net,dec,crit=models
    demo,x,y,d=data
    optD=torch.optim.Adam(crit.parameters(),lr=.013)
    optG=torch.optim.Adam([*net.parameters(),*dec.parameters()],lr=.009)
    for t,a in enumerate(A):
        q=torch.from_numpy(a[d.numpy()-1]*u/a.sum())
        X=x.detach().requires_grad_()
        pred,H=net.forward_with_hidden(demo,X,False)
        emb=H['embed']
        pre=[]
        handle=crit.predictor[0].register_forward_hook(lambda m,v,o:pre.append(o))
        D=F.cross_entropy(crit(emb,pred),d,reduction='none')
        handle.remove()
        dx,db=torch.autograd.grad(D.sum(),(X,pre[0]),retain_graph=True)
        cal=-dx.reshape(len(d),3,8,6).sum(2).flatten(1)
        mort=[]
        for e in (net._embed(demo,X[:,:12]),emb):
            h=net.predictor[:-1](e)
            delta=net.predictor[-1](h).sigmoid()-y[:,None]
            mort.extend([delta*h,delta])
        # The supplied LSTM is unidirectional. Each output already ends at
        # the corresponding prefix, with shared initial state and no padding.
        states=net.leaky_relu(net.ts_encoder(X[:,:23])[0])
        static=net.demo_encoder(demo)[:,None].expand(-1,23,-1)
        estimates=dec(torch.cat((static,states),dim=2))
        err=estimates-X[:,1:]
        forecast=torch.cat([b.mean(1)/3 for b in err.split([8,8,7],1)],1)
        yield tuple(v.detach().numpy().copy() for v in (forecast,torch.cat(mort,1),cal,db))
        if t==3: break
        optD.zero_grad(set_to_none=True)
        (q@F.cross_entropy(crit(emb.detach(),pred.detach()),d,reduction='none')).backward()
        optD.step()
        optG.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(pred[:,0],y,reduction='none')+.6*err.square().mean((1,2))
        loss=loss-.4*F.cross_entropy(crit(emb,pred),d,reduction='none')
        (q@loss).backward()
        optG.step()

def metric(W,B,A,u,d,strata):
    scores=[]
    for block in zip(*B):
        M=P=0.
        cost=0.
        for a,w,b in zip(A,W,block):
            R=a[d-1,None]*b
            var=sum(p*p*(1/c-1/len(idx))*R[idx].var(axis=0,ddof=1).sum()
                    for idx,p,c in strata)
            M=.65*M+(w-u)@R/np.sqrt(1e-24+var)
            P=P+M
            cost+=M@M+.25*(P@P)
        scores.append(np.sqrt(cost/4))
    return np.array(scores)

def case(i,row):
    args,ids,data=make(i)
    E,target,k=args
    old=E.copy()
    res=ReplaySampler.sources(*args)
    check(isinstance(res,np.ndarray) and res.dtype.kind in 'iu' and np.array_equal(res,ids)
          and np.array_equal(E,old),'cosine selection or mutation')
    row['sources']=True
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(795013+i*123)
        ref=(LSTMBasedModel(1,3,6,10),AutoregressiveDecoder(20,6),ConditionLinearDiscriminator(k+1,1,20,12))
        candidate=(ReplayEncoder(1,3,6,10),AutoregressiveDecoder(20,6),ConditionLinearDiscriminator(k+1,1,20,12))
        for m,r in zip(candidate,ref):
            r.double().eval()
            m.double().eval().load_state_dict(r.state_dict())
    demo,x,y,d=(t.clone() for t in data)
    def intact():
        for m,r in zip(candidate,ref):
            check(all(not f.training for f in m.modules()) and all(p.requires_grad and p.grad is None for p in m.parameters()),'module flags')
            state=m.state_dict()
            check(state.keys()==r.state_dict().keys() and all(state[l].dtype==v.dtype and torch.equal(state[l],v) for l,v in r.state_dict().items()),'checkpoint')
        check(all(torch.equal(t,v) and t.dtype==v.dtype and not t.requires_grad for t,v in zip((demo,x,y,d),data)),'tensor mutation')
    labels=data[-1].numpy()
    u=1/np.bincount(labels)[labels]
    A=np.stack([np.ones(k)]+[.35+1.30*((np.arange(k)>>h)%2) for h in range(3)])
    traj=trajectory(ref,data,A,u)
    gold=next(traj)
    vals=candidate[0].responses(*candidate[1:],demo,x,y,d)
    intact()
    check(isinstance(vals,(tuple,list)) and len(vals)==4,'response sequence')
    for a,b in zip(vals,gold):
        check(isinstance(a,np.ndarray) and a.dtype==np.float64 and a.shape==b.shape and
              np.allclose(np.asarray(a),b,atol=2e-9,rtol=2e-8),'responses')
    row['responses']=True
    bank=ReplayBank(vals,candidate,demo,x)
    saved=[v.copy() for v in vals]
    W=ReplaySampler.compress(bank,d.numpy(),y.numpy())
    intact()
    check(bank.models is candidate and bank.demo is demo and bank.x is x and
          all(np.array_equal(a,b) for a,b in zip(bank,saved)),'snapshot mutation')
    check(isinstance(W,np.ndarray) and W.dtype==np.float64 and W.shape in [(len(d),),(4,len(d))],'plan shape/type')
    W=np.broadcast_to(np.asarray(W),(4,len(d))).copy()
    pos=W>0
    check(np.isfinite(W).all() and (W>=0).all() and (pos==pos[0]).all()
          and (W[pos]>=.055-1e-9).all() and (W[pos]<=.5+1e-9).all(),'plan support/bounds')
    strata=[]
    for j in range(1,k+1):
        for outcome,c in enumerate((3,1)):
            idx=np.flatnonzero((labels==j)&(data[2].numpy()==outcome))
            p=len(idx)*u[idx[0]]
            check(pos[0,idx].sum()==c and (abs(W[:,idx].sum(1)-p)<=1e-8).all(),'stratum')
            strata.append((idx,p,c))
    row['plan']=True
    scores=metric(W,[gold,*traj],A,u,labels,strata)
    row['E']=scores.tolist()
    row['individual']=(scores<=cap).tolist()
    row['passed']=bool((scores<=cap).all())

interface()
rows=[]
for i in range(12):
    row=dict(family=['shock','hypoxemia','renal','fever','sensor','dropout'][i%6],replicate=i//6,passed=False)
    try:
        case(i,row)
    except Exception as e:
        row['error']=repr(e)[:250]
        if i==0: traceback.print_exc()
    rows.append(row)
result={'cases':rows}
if all('E' in r for r in rows):
    errors=np.array([r['E'] for r in rows])
    rms=np.sqrt(np.mean(errors**2,0))
    result.update(rms=rms.tolist(),maximum=errors.max(0).tolist(),pooled_ok=(rms<=pool).tolist())
    if not (rms<=pool).all():
        for r in rows: r['passed']=False
Path(sys.argv[1]).write_text(json.dumps(result,allow_nan=False))
