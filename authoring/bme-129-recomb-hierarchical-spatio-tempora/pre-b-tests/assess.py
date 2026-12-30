import json, os, sys, time, traceback
from pathlib import Path
tmp=Path(sys.argv[1])
if len(sys.argv)>2:
    Path('/logs/verifier/results.json').write_text(json.dumps(dict(
        counts=dict(total=1, **{'pass':0},fail=1),families={'assessment':False},
        cases=[dict(name='assessment',ok=False,error='guard or assessment failure')])))
    sys.exit()
sys.path[:0]=['/tests/instrument','/tests']
import numpy as np
import torch
from models import Encoder
from acquisition import scanner
from runs import generate,RUNS
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(1873)
names='Short Archive Change System Missing Motion'.split()
pooled=np.array([.0271,.0081,.03205,.012,.0115,.00262])
cases=[]
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def authenticate():
    for mod in ['models','patch_embed','acquisition','rotary']:
        ref=Path('instrument',mod+'.py').read_bytes()
        file=Path('/workspace',mod+'.py')
        data=file.read_bytes()
        check(not file.is_symlink() and not file.with_suffix('').is_dir(),mod)
        if mod in ('models','patch_embed'):
            end=ref.index(b'\n',ref.index(b'def reconstruct(' if mod=='models' else b'def windows('))+1
            data,ref=data[:end],ref[:end]
        check(data==ref,'frozen '+mod)

def worker(r,shapes,out):
    os.chdir('/workspace')
    sys.path[:2]=['/workspace']
    for m in ['models','patch_embed','rotary','acquisition','runs']:
        sys.modules.pop(m,None)
    import models,patch_embed
    arg={k:v.clone() if torch.is_tensor(v) else v for k,v in r.items()}
    def preserved():
        check(arg.keys()==r.keys(),'keys')
        for k,v in r.items():
            if torch.is_tensor(v):
                torch.testing.assert_close(arg[k],v,rtol=0,atol=0,equal_nan=True)
            else:
                check(type(arg[k])==type(v) and arg[k]==v,k)
    def validate(x,j):
        check(torch.is_tensor(x) and x.device.type=='cpu' and x.dtype==torch.double
              and tuple(x.shape)==shapes[j] and torch.isfinite(x).all(),'tensor '+str(j))
        return x.detach().clone()
    pair=models.Encoder().eval().reconstruct(arg)
    check(isinstance(pair,(tuple,list)) and len(pair)==2,'pair')
    b,p=[validate(x,j) for j,x in enumerate(pair)]
    preserved()
    ans=[b,p]
    for d in (2,r['width']):
        block=b.clone()
        ans.append(validate(patch_embed.windows(block,arg['mean'],arg['sd'],d),len(ans)))
        check(torch.equal(block,b),'changed blocks')
        preserved()
    check(torch.get_num_threads()==1,'thread count')
    with out.open('wb') as f:
        for x in ans:
            f.write(x.numpy().tobytes())

def evaluate(r):
    n=len(r['mean'])
    k=len(r['fine'])
    shapes=[(n,16,16),(k,),(n-1,16,16),(k,16,16)]
    out=tmp/'arrays'
    out.unlink(missing_ok=True)
    pid=os.fork()
    if not pid:
        try:
            worker(r,shapes,out)
        except BaseException:
            traceback.print_exc(limit=4)
            os._exit(1)
        os._exit(0)
    while True:
        mem=Path('/sys/fs/cgroup/memory.current')
        if mem.exists() and int(mem.read_text())>=3*1024**3:
            os.kill(pid,9)
            os.waitpid(pid,0)
            raise ValueError('memory')
        done,status=os.waitpid(pid,os.WNOHANG)
        if done: break
        time.sleep(.05)
    check(status==0,'worker failed')
    sizes=np.array([np.prod(s) for s in shapes])
    check(out.stat().st_size==8*sizes.sum(),'size')
    flat=torch.from_numpy(np.fromfile(out,dtype=np.float64))
    check(torch.isfinite(flat).all(),'nonfinite')
    return [x.reshape(s) for x,s in zip(flat.split(sizes.tolist()),shapes)]

def physical(r,b,p,s,a):
    check(p.min()>=0 and p.max()<=1,'motion range')
    for x in [b,s,a]:
        check(x.abs().max()<=1+1e-7 and (x-x.mT).abs().max()<=1e-7 and
              (x.diagonal(dim1=1,dim2=2)-1).abs().max()<=1e-7,'correlation')
        e=torch.linalg.eigvalsh((x+x.mT)/2)
        check(e.min()>=-1e-7,'PSD')
        if x is b:
            check((e>1e-7).sum(1).max()<r['length'],'rank')
    m,v=r['mean'],r['sd']
    for d,y in [(2,s),(r['width'],a)]:
        for j,z in enumerate(y):
            sl=slice(j,j+d)
            u=m[sl]-m[sl].mean(0)
            cov=(b[sl]*v[sl,:,None]*v[sl,None,:]).sum(0)+u.T@u
            std=(v[sl].square()+u.square()).sum(0).sqrt()
            check((cov/std[:,None]/std-z).abs().max()<=1e-7,'window pooling')

def rms(x):
    return x.square().mean().sqrt().item()
def scores(model,r,targets,b,p,s,a):
    u,v,h,canon=targets
    delta=s-u
    i,j=torch.triu_indices(16,16,1)
    short=delta[:,i,j]
    contrasts=[]
    for g in range(4):
        for f in range(g,4):
            contrasts.append(short[:,(i//4==g)&(j//4==f)].mean(1))
    pred=model(scanner(a,r['mixing'],r['nuisance']+p[:,None,None]*r['motion']))
    erased=torch.cat([(x-y)[r[key].isnan()] for x,y,key in zip(pred,canon,['fine','coarse'])])
    return np.array(list(map(rms,[short,(a-v)[:,i,j],short.diff(dim=0),
                                   torch.stack(contrasts),erased,p.sqrt()-h.sqrt()])))

def record(family,name,ok,**kw):
    cases.append(dict(family=family,name=name,ok=bool(ok),**kw))
def report():
    families={}
    def counts(rows):
        n=sum(x['ok'] for x in rows)
        return {'total':len(rows),'pass':n,'fail':len(rows)-n}
    for f in sorted(set(x['family'] for x in cases)):
        families[f]=counts([x for x in cases if x['family']==f])
    totals=counts(cases)
    (tmp/'reward.txt').write_text('0.0\n' if totals['fail'] else '1.0\n')
    (tmp/'results.json').write_text(json.dumps(dict(counts=totals,families=families,cases=cases),indent=2))
    print(totals,flush=True)

try:
    authenticate()
except Exception as exc:
    record('source','frozen',False,error=str(exc))
    report()
    sys.exit()
record('source','frozen',True)
all_scores=[]
for index,(tag,*_) in enumerate(RUNS):
    model=Encoder().eval()
    r,truth=generate(index,model)
    scale=1.25 if r['width']*r['length'] > 30 else 1.
    limits=[.036*scale,.0101,.045*scale,.015*scale,.0171,.00412]
    try:
        result=evaluate(r)
        physical(r,*result)
        row=scores(model,r,truth,*result)
        check(np.isfinite(row).all(),'invalid scores')
        all_scores.append(row)
        record(tag,'physical and interface',True)
        print(tag,row,flush=True)
    except Exception as exc:
        row=[None]*6
        record(tag,'physical and interface',False,error=str(exc))
    for axis,val,cap in zip(names,row,limits):
        record(tag,axis,val is not None and val<=cap,value=val,limit=cap)
avg=np.sqrt(np.mean(np.square(all_scores),0)) if len(all_scores)==12 else [None]*6
for axis,val,cap in zip(names,avg,pooled):
    record('pooled',axis,val is not None and val<=cap,value=val,limit=cap)
report()
