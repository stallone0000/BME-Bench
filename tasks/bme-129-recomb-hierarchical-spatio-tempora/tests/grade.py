import json, os, sys, subprocess, time, signal
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=['/tests/instrument','/tests']
from regimes import generate, RUNS, scanner, Encoder

torch.set_num_threads(1)
torch.manual_seed(127)
TMP=Path(sys.argv[1])
LOG=Path('/logs/verifier')
KEYS='Short Archive Change System Missing Motion'.split()
POOL=np.array([.0271,.0081,.03205,.012,.0115,.00262])
LOCAL=np.array([.036,.0101,.045,.015,.0171,.00412])
cases=[]
peak=0

def require(cond,why):
    if not cond:
        raise ValueError(why)

def authenticate():
    for name,marker in [('acquisition',None),('rotary',None),('models',b'    def reconstruct(self, record):\n'),
                        ('patch_embed',b'def windows(blocks, mean, sd, width):\n')]:
        path=Path('/workspace')/(name+'.py')
        ref=(Path('/tests/instrument')/path.name).read_bytes()
        candidate=path.read_bytes()
        require(not path.is_symlink() and (candidate==ref if not marker else
                candidate.startswith(ref[:ref.index(marker)+len(marker)])),name+' source')

def predict(rec):
    global peak
    inp=TMP/'input.npz'
    out=TMP/'answer'
    out.unlink(missing_ok=True)
    np.savez(inp,**{k:v.numpy() if torch.is_tensor(v) else v for k,v in rec.items()})
    with subprocess.Popen([sys.executable,'-IB','/tests/worker.py',inp,out],cwd='/workspace',
                          stdout=subprocess.DEVNULL) as proc:
        try:
            while proc.poll() is None:
                mem=Path('/sys/fs/cgroup/memory.current')
                if mem.exists():
                    used=int(mem.read_text())
                else:
                    used=sum(int(line.split()[1])*1024 for pid in ('self',proc.pid)
                             for line in Path(f'/proc/{pid}/status').read_text().splitlines()
                             if line.startswith('VmRSS:'))
                peak=max(peak,used)
                require(used<3*1024**3,'memory')
                time.sleep(.05)
            require(proc.returncode==0,'worker exit '+str(proc.returncode))
        finally:
            if proc.poll() is None:
                proc.kill()
    p,k=len(rec['mean']),len(rec['fine'])
    shapes=[(p,16,16),(k,),(p-1,16,16),(k,16,16)]
    require(out.stat().st_size==8*sum(map(np.prod,shapes)),'output size')
    with out.open('rb') as f:
        return [torch.from_numpy(np.fromfile(f,np.float64,np.prod(sh)).reshape(sh)) for sh in shapes]

def score(rec,truth,pred):
    b,h,s,r=pred
    for x in pred:
        require(torch.isfinite(x).all(),'finite')
    require(((h>=0)&(h<=1)).all(),'power')
    eps=1e-7
    for x in (b,s,r):
        require(x.abs().max()<=1+eps and (x-x.mT).abs().max()<=eps and
                (x.diagonal(dim1=-2,dim2=-1)-1).abs().max()<=eps,'correlation')
        eig=torch.linalg.eigvalsh((x+x.mT)/2)
        require(eig.min()>=-eps,'PSD')
        if x is b:
            require((eig>eps).sum(-1).max()<rec['length'],'rank')
    sd=rec['sd']
    cov=b*sd[:,:,None]*sd[:,None,:]
    for d,x in [(2,s),(rec['width'],r)]:
        mu=rec['mean'].unfold(0,d,1)
        v=mu-mu.mean(-1,True)
        pooled=cov.unfold(0,d,1).sum(-1)+v@v.mT
        scale=pooled.diagonal(dim1=1,dim2=2).sqrt()
        require((x-pooled/scale[:,:,None]/scale[:,None,:]).abs().max()<=eps,'pooling')
    short,archive,power,target=truth
    error=s-short
    i,j=torch.triu_indices(16,16,1)
    links=error[:,i,j]
    groups=[links[:,(i//4==g)&(j//4==f)].mean(1) if g!=f else
            error[:,4*g:4*g+4,4*g:4*g+4][:,~torch.eye(4,dtype=torch.bool)].mean(1)
            for g in range(4) for f in range(g,4)]
    measured=scanner(r,rec['mixing'],rec['nuisance']+h[:,None,None]*rec['motion'])
    missing=torch.cat([(x-y)[rec[key].isnan()] for x,y,key in
                       zip(Encoder().eval()(measured),target,('fine','coarse'))])
    return np.array([x.square().mean().sqrt().item() for x in
                     (links,(r-archive)[:,i,j],links.diff(dim=0),torch.stack(groups),missing,
                      h.sqrt()-power.sqrt())])

def add(family,name,ok,**info):
    cases.append(dict(family=family,name=name,passed=bool(ok),**info))

def metrics(name,values,limits):
    for key,val,lim in zip(KEYS,values,limits):
        add(key,name,np.isfinite(val) and val<=lim,value=float(val) if np.isfinite(val) else None,limit=float(lim))

def save():
    def counts(rows):
        n=sum(row['passed'] for row in rows)
        return {'total':len(rows),'pass':n,'fail':len(rows)-n}
    report=dict(counts=counts(cases),families={key:counts([r for r in cases if r['family']==key])
                for key in sorted(set(r['family'] for r in cases))},cases=cases,peak_bytes=peak)
    (LOG/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    if len(cases)==91 and not report['counts']['fail']:
        (LOG/'reward.txt').write_text('1.0\n')

try:
    authenticate()
except Exception as exc:
    add('source','frozen',False,error=str(exc))
    save()
    sys.exit()
add('source','frozen',True)
rows=[]
for name in RUNS:
    rec,truth=generate(name)
    try:
        values=score(rec,truth,predict(rec))
        add('physical',name,True)
    except Exception as exc:
        add('physical',name,False,error=str(exc))
        values=np.full(6,np.nan)
    rows.append(values)
    limits=LOCAL.copy()
    if rec['width']*rec['length']>30:
        limits[[0,2,3]]*=1.25
    metrics(name,values,limits)
    print(name,values,flush=True)
metrics('pooled',np.sqrt(np.mean(np.square(rows),axis=0)),POOL)
save()
