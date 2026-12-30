import json
import inspect
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '/workspace')
from dataset.snapshot import ReplayBank
from dataset.sampler import IPSWeightedSampler
from models import LSTMBasedModel

# The submission may have its own top-level bank module.
spec = importlib.util.spec_from_file_location(
    '_replay_verifier_bank', Path(__file__).resolve().with_name('bank.py'))
_bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_bank)
cohort, families, reference = _bank.cohort, _bank.families, _bank.reference

names = ['forecast','mortality','calibration','domain']
pool = np.array([0.081, 0.14175, 0.0791, 0.10935])
single = np.array([0.1055, 0.189, 0.1055, 0.1458])


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def matrix(a,shape):
    require(isinstance(a,np.ndarray) and a.shape==shape and a.dtype==np.float64
            and np.isfinite(a).all(),'invalid array')
    return np.array(a,copy=True)


def audit(history,d,y,w):
    require((w>=0).all(),'negative weight')
    require(np.all((w>0)==(w[0]>0)), 'changed support')
    u = np.empty(len(d))
    strata = []
    for j in np.unique(d):
        n = (d==j).sum()
        u[d==j] = 1/n
        for label,budget in [(0,3),(1,1)]:
            mask = (d==j)&(y==label)
            size = mask.sum()
            p = size/n
            pos = w[:,mask & (w[0]>0)]
            require(pos.shape[1]==budget and pos.min()>=.055-1e-9
                    and pos.max()<=.5+1e-9,'support or box')
            require(np.max(abs(pos.sum(axis=1)-p))<=1e-8,'event mass')
            strata.append((mask,p*p*(1/budget-1/size)))
    errors = []
    for b in range(4):
        velocity = displacement = 0.
        total = 0.
        for t,(exposure,blocks) in enumerate(history):
            v = blocks[b]*exposure[:,None]
            scale = np.sqrt(1e-24 + sum(factor*v[m].var(0,ddof=1).sum()
                                        for m,factor in strata))
            innovation = (w[t]-u)@v/scale
            velocity = .65*velocity + innovation
            displacement = displacement + velocity
            total += velocity@velocity + .25*(displacement@displacement)
        errors.append(np.sqrt(total/4))
    return np.array(errors)


def run(i):
    import copy
    args,ids,data,nets = cohort(i)
    history = _bank.trajectory(data,copy.deepcopy(nets))
    e = args[0].copy()
    got = S.sources(*args)
    require(isinstance(got,np.ndarray) and got.dtype.kind in 'iu' and
            np.array_equal(got,ids) and np.array_equal(e,args[0]),'source order or mutation')
    enc = E(1,3,6,10).double().eval()
    enc.load_state_dict(nets[0].state_dict())
    models = (enc,*nets[1:])
    demo,x,y,d = (v.clone() for v in data)
    state = [v.clone() for m in models for v in m.state_dict().values()]
    def intact():
        current = [v for m in models for v in m.state_dict().values()]
        require(len(current)==len(state) and
                all(torch.equal(a,b) for a,b in zip(state,current)) and
                all(not sub.training for m in models for sub in m.modules()) and
                all(p.requires_grad and p.grad is None for m in models for p in m.parameters()) and
                all(torch.equal(a,b) for a,b in zip(data,(demo,x,y,d))), 'state mutation')
    blocks = enc.responses(*models[1:],demo,x,y,d)
    intact()
    require(isinstance(blocks,(tuple,list)) and len(blocks)==4,'blocks')
    copies = []
    for name,v,ref in zip(names,blocks,history[0][1]):
        copies.append(matrix(v,ref.shape))
        require(np.allclose(copies[-1],ref,atol=2e-9,rtol=2e-8),name+' response')
    bank = ReplayBank(blocks,models,demo,x)
    tape = S.compress(bank,d.numpy(),y.numpy())
    if isinstance(tape,np.ndarray) and tape.shape==(len(y),):
        tape = np.tile(tape,(4,1))
    w = matrix(tape,(4,len(y)))
    intact()
    require(all(np.array_equal(v,z) for v,z in zip(blocks,copies)),'block mutation')
    return audit(history,data[3].numpy(),data[2].numpy(),w)


def save():
    complete = all('errors' in c for c in cases)
    rms = np.sqrt(np.mean([np.square(list(c['errors'].values())) for c in cases],0)) if complete else None
    passed = sum(c['pass'] for c in cases)
    result = dict(counts=dict(total=12,**{'pass':passed,'fail':12-passed}),
                  families={f:sum(c['pass'] for c in cases if c['family']==f) for f in families},
                  cases=cases, pooled=dict(zip(names,rms)) if complete else None,
                  reward=float(passed==12 and (rms<=pool).all()))
    tmp = Path('new.json')
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2))
    tmp.replace('results.json')


cases = [dict(id=i,family=families[i%6],**{'pass':False}) for i in range(12)]
save()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
np.random.seed(0)
from models.replay import ReplayEncoder as E
from dataset.replay import ReplaySampler as S
require(E.__bases__==(LSTMBasedModel,) and S.__bases__==(IPSWeightedSampler,), 'bases')
for fn,params in [(E.responses,'self decoder critic demo x y domain'),
                  (S.sources,'embedding target count'),(S.compress,'blocks domain y')]:
    require(list(inspect.signature(fn).parameters)==params.split(),'signature')
for name in ['sources','compress']:
    require(isinstance(vars(S)[name],staticmethod),'static')
for i,c in enumerate(cases):
    try:
        errors = run(i)
        c.update(errors=dict(zip(names,errors)), **{'pass':bool((errors<=single).all())})
    except BaseException as exc:
        c['error'] = type(exc).__name__+' '+str(exc)[:160]
    save()
