import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path

root = Path('/tests')
sys.path[:0] = [str(root/'instrument'),str(root)]
import torch as t
from models import Encoder
from acquisition import scanner
from series import runs,generate

t.set_num_threads(1)
t.manual_seed(932)
limits = dict(short=0.0239,archive=0.00795,change=0.0289,system=0.01006,missing=0.0115,motion=0.002425)
individual = [0.031, 0.0098, 0.0365, 0.0144, 0.01428, 0.00308]
cases = []
target = Path('/logs/verifier')
def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def authenticate():
    for name,marker in [('models',b'    def reconstruct('),('patch_embed',b'def windows('),
                        ('rotary',None),('acquisition',None)]:
        path = name+'.py'
        reference = (root/'instrument'/path).read_bytes()
        submission = (Path('/workspace')/path).read_bytes()
        if marker:
            end = reference.index(b'\n',reference.index(marker))+1
            reference,submission = reference[:end],submission[:end]
        require(reference==submission,'changed instrument '+name)

def matrix(x):
    e = 1e-7
    require(x.abs().max()<=1+e,'magnitude')
    require((x-x.mT).abs().max()<=e,'symmetry')
    require((x.diagonal(dim1=1,dim2=2)-1).abs().max()<=e,'diagonal')
    vals = t.linalg.eigvalsh((x+x.mT)*.5)
    require(vals.min()>=-e,'PSD')
    return vals

def rms(x):
    return x.square().mean().sqrt().item()

def score(path,r,truth,encoder):
    p = len(r['mean'])
    l,w = r['length'],r['width']
    k = p-w+1
    sizes = [p*256,k,(p-1)*256,k*256]
    require(path.stat().st_size==sum(sizes)*8,'output size')
    data = t.from_file(str(path),size=sum(sizes),dtype=t.double)
    require(t.isfinite(data).all(),'nonfinite')
    b,h,s,a = data.split(sizes)
    b,s,a = [x.reshape(-1,16,16) for x in (b,s,a)]
    require(((matrix(b)>1e-7).sum(1)<l).all(),'rank')
    require((h>=0).all() and (h<=1).all(),'power')
    m,u = r['mean'],r['sd']
    cov = b*u[:,:,None]*u[:,None,:]
    for d,out in [(2,s),(w,a)]:
        matrix(out)
        for i,y in enumerate(out):
            z = m[i:i+d]-m[i:i+d].mean(0)
            v = cov[i:i+d].sum(0)+z.T@z
            norm = v.diag().sqrt()
            require((y-v/norm[:,None]/norm).abs().max()<=1e-7,'Pearson')
    short,archive,power,canonical = truth
    err = s-short
    i,j = t.triu_indices(16,16,1)
    links = err[:,i,j]
    systems = []
    for g in range(4):
        for f in range(g,4):
            sel = err[:,4*g:4*g+4,4*f:4*f+4]
            mask = ~t.eye(4,dtype=t.bool) if f==g else t.ones(4,4,dtype=t.bool)
            systems.append(sel[:,mask].mean(1))
    pred = encoder(scanner(a,r['mixing'],r['nuisance']+h[:,None,None]*r['motion']))
    missing = t.cat([(x-y)[r[key].isnan()] for x,y,key in zip(pred,canonical,['fine','coarse'])])
    return [rms(x) for x in [links,(a-archive)[:,i,j],links.diff(dim=0),t.stack(systems),missing,h.sqrt()-power.sqrt()]]

def record(name,values,bounds):
    errors = [key for key,x,y in zip(limits,values,bounds) if not x<=y]
    cases.append(dict(family=name,passed=not errors,failed=errors,scores=dict(zip(limits,values)),
                      ceilings=dict(zip(limits,bounds))))
    print(name,values,errors,flush=True)

def grade():
    authenticate()
    read,write = os.pipe()
    proc = subprocess.Popen([sys.executable,'-IB',str(root/'worker.py'),str(write)],
                            stdin=subprocess.PIPE,pass_fds=(write,),cwd='/workspace')
    os.close(write)
    encoder = Encoder().eval()
    rows = []
    try:
        for idx,(name,p,l,w,*_) in enumerate(runs):
            with tempfile.TemporaryDirectory(dir=sys.argv[1]) as folder:
                r,truth = generate(idx,encoder)
                t.save(r,Path(folder)/'input.pt')
                proc.stdin.write((folder+'\n').encode())
                proc.stdin.flush()
                require(os.read(read,1)==b'1','candidate failed')
                values = score(Path(folder)/'answer.bin',r,truth,encoder)
                rows.append(values)
                factor = 6*w/(5*l)
                record(name,values,[v*factor if j in (0,2) else v for j,v in enumerate(individual)])
        proc.stdin.close()
        require(proc.wait()==0,'worker failed')
        record('pooled',[rms(t.tensor(x,dtype=t.double)) for x in zip(*rows)],list(limits.values()))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

try:
    grade()
except Exception as exc:
    print(repr(exc),flush=True)
    error = str(exc)[:240]
    for name in [r[0] for r in runs]+['pooled']:
        if name not in [c['family'] for c in cases]:
            cases.append(dict(family=name,passed=False,failed=[error]))
passed = sum(c['passed'] for c in cases)
total = len(cases)
result = dict(counts=dict(total=total,**{'pass':passed,'fail':total-passed}),
              families={c['family']:int(c['passed']) for c in cases},cases=cases)
(target/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
(target/'reward.txt').write_text('1.0\n' if passed==total==13 else '0.0\n')
