import json, sys, time, subprocess
from pathlib import Path
import torch as T
root = Path('/tests/instrument')
sys.path.insert(0,str(root))
from models import Encoder
from acquisition import scanner
from cohort import make, design

axes = 'Short Archive Change System Missing Motion'.split()
pool = [0.0304, 0.00935, 0.0354, 0.0129, 0.01465, 0.0108]
local = [0.035, 0.01184, 0.0414, 0.0164, 0.0193, 0.0149]
cases = []
def add(name,ok,**info):
    cases.append(dict(name=name,**{'pass':bool(ok)},**info))
def require(ok,why):
    if not ok:
        raise ValueError(why)
def source():
    for f in root.glob('*.py'):
        raw = f.read_bytes()
        sub = (Path('/workspace')/f.name).read_bytes()
        marker = {'models.py':b'    def reconstruct(self, record):\n',
                  'patch_embed.py':b'def windows(blocks, mean, sd, width):\n'}.get(f.name)
        require(sub.startswith(raw[:raw.index(marker)+len(marker)]) if marker else sub==raw,f.name)
def measure(r,truth,file,encoder):
    p,w = len(r['mean']),r['width']
    k = p-w+1
    sizes = [p*256,k,(p-1)*256,k*256]
    require(file.stat().st_size==8*sum(sizes),'size')
    values = T.from_file(str(file),size=sum(sizes),dtype=T.float64)
    require(T.isfinite(values).all(),'finite')
    b,h,s,a = [x if i==1 else x.reshape(-1,16,16) for i,x in enumerate(values.split(sizes))]
    require(h.min()>=0 and h.max()<=1,'power')
    eps = 1e-7
    for x in (b,s,a):
        require(x.abs().max()<=1+eps and (x-x.mT).abs().max()<=eps and
                (x.diagonal(dim1=1,dim2=2)-1).abs().max()<=eps,'correlation')
        ev = T.linalg.eigvalsh((x+x.mT)/2)
        require(ev.min()>=-eps and (x is not b or (ev>eps).sum(1).max()<r['length']),'PSD/rank')
    sd = r['sd']
    cov = sd[:,:,None]*b*sd[:,None,:]
    for d,x in [(2,s),(w,a)]:
        m = r['mean'].unfold(0,d,1)
        z = m-m.mean(-1,keepdim=True)
        c = cov.unfold(0,d,1).sum(-1)+z@z.mT
        scale = (sd.square().unfold(0,d,1).sum(-1)+z.square().sum(-1)).sqrt()
        require((x-c/scale[:,:,None]/scale[:,None,:]).abs().max()<=eps,'windows')
    st,at,full,power = truth
    err = s-st
    upper = T.ones(16,16,dtype=T.bool).triu(1)
    g = T.arange(16)//4
    system = T.stack([err[:,(g[:,None]==i)&(g==j)&~T.eye(16,dtype=T.bool)].mean(1)
                      for i in range(4) for j in range(i,4)])
    pred = encoder(scanner(a,r['mixing'],r['nuisance']+h[:,None,None]*r['motion']))
    missing = T.cat([(x-y)[r[key].isnan()] for x,y,key in zip(pred,full,['fine','coarse'])])
    return [float(v.square().mean().sqrt()) for v in
            (err[:,upper],(a-at)[:,upper],err.diff(dim=0)[:,upper],system,missing,h-power)]

def main():
    start = time.monotonic()
    source()
    add('source',True)
    enc = Encoder().eval()
    T.set_num_threads(1)
    rows = []
    peak = 0
    wd = Path(sys.argv[1])
    items = [make(i,enc) for i in range(len(design))]
    for i,(r,_) in enumerate(items):
        T.save(r,wd/f'{i}.input')
    proc = subprocess.Popen([sys.executable,'-IB','/tests/submit.py',str(len(items))],
                            cwd=wd,stdout=subprocess.DEVNULL)
    try:
        while proc.poll() is None:
            mem = Path('/sys/fs/cgroup/memory.current')
            if mem.exists():
                peak = max(peak,int(mem.read_text()))
                require(peak<3*1024**3,'memory')
            require(time.monotonic()-start<570,'timeout')
            time.sleep(.1)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    for i,(r,truth) in enumerate(items):
        name = 'run%02d'%i
        try:
            require(proc.returncode==0,'worker')
            row = measure(r,truth,wd/f'{i}.answer',enc)
            rows.append(row)
            factor = 6*r['width']/(5*r['length'])
            caps = [v*factor if j in (0,2,3) else v for j,v in enumerate(local)]
            add(name,all(x<=y for x,y in zip(row,caps)),scores=dict(zip(axes,row)),
                limits=dict(zip(axes,caps)))
        except Exception as exc:
            add(name,False,error=str(exc)[:160])
    add('memory',peak<3*1024**3 and peak>0,peak_bytes=peak)
    for j,key in enumerate(axes):
        value = (sum(x[j]**2 for x in rows)/12)**.5 if len(rows)==12 else None
        add(key,value is not None and value<=pool[j],score=value,limit=pool[j])
    source()

try:
    main()
except Exception as exc:
    add('verification',False,error=str(exc)[:160])
n = len(cases)
p = sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps(dict(counts=dict(total=n,fail=n-p,**{'pass':p}),
    families={c['name']:c['pass'] for c in cases},cases=cases),allow_nan=False,indent=2))
if n==p==20:
    Path('reward.txt').write_text('1.0\n')
