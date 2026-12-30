import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import numpy as np
import torch

sys.path.insert(0,'/tests')
from pins import PINS
from limits import POOLED, WORST

def require(condition, message):
    if not condition:
        raise ValueError(message)

# Load only the unchanged source of the instrument into the scoring process.
for name, (marker, digest) in PINS.items():
    src = Path('/workspace',name+'.py').read_text()
    if marker:
        src = src.split(marker)[0]
    require(hashlib.sha256(src.encode()).hexdigest()==digest, 'changed instrument: '+name)
    sys.modules[name] = mod = types.ModuleType(name)
    exec(compile(src,name+'.py','exec'),mod.__dict__)

from phantoms import SITES, phantom
from acquisition import scanner
from models import Encoder

def pool(b, m, s, w):
    out = []
    for i in range(len(b)+1-w):
        sl = slice(i,i+w)
        centered = m[sl]-m[sl].mean(0)
        within = s[sl,:,None] * b[sl] * s[sl,None,:]
        cov = within.sum(0) + centered.T @ centered
        norm = cov.diag().sqrt()
        out.append(cov/torch.outer(norm,norm))
    return torch.stack(out)

def correlation(t, rank=None):
    require(torch.isfinite(t).all() and (t.abs()<=1+1.e-7).all(), 'correlation bounds')
    require((t-t.mT).abs().max()<=1.e-7 and (t.diagonal(dim1=1,dim2=2)-1).abs().max()<=1.e-7,
            'correlation symmetry or diagonal')
    ev = torch.linalg.eigvalsh((t+t.mT)*.5)
    require(ev.min()>=-1.e-7, 'indefinite')
    if rank:
        require((ev>1.e-7).sum(1).max()<=rank,'infeasible sample rank')

def score(path, item, model):
    r, short, long, ideal, true_power = item
    p, w = len(r['mean']), r['width']
    k = p+1-w
    sizes = [p*256,k,(p-1)*256,k*256]
    require(path.stat().st_size == 8*sum(sizes), 'result size')
    b, power, s, z = torch.from_numpy(np.fromfile(path,dtype='float64')).split(sizes)
    b,s,z = [x.reshape(-1,16,16) for x in (b,s,z)]
    correlation(b,r['length']-1)
    require(((power>=0)&(power<=1)).all(),'power bounds')
    for result,width in [(s,2),(z,w)]:
        correlation(result)
        ref = pool(b,r['mean'],r['sd'],width)
        require((result-ref).abs().max()<=1.e-7,'inconsistent window statistics')
    off = torch.triu_indices(16,16,1)
    def edges(a):
        return a[:,off[0],off[1]]
    diff = s-short
    blocks = diff.reshape(p-1,4,4,4,4).permute(0,1,3,2,4).sum((-1,-2))
    blocks = blocks/(16.-4.*torch.eye(4,dtype=b.dtype))
    blocks = blocks[:,*torch.triu_indices(4,4)]
    predicted = model(scanner(z,r['mixing'],r['nuisance']+power[:,None,None]*r['motion']))
    missing = torch.cat([(y-t)[r[name].isnan()] for y,t,name in zip(predicted,ideal,('fine','coarse'))])
    return [v.square().mean().sqrt().item() for v in
            (edges(diff),edges(z-long),edges(diff.diff(dim=0)),blocks,missing,power-true_power)]

def run():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = Encoder().eval()
    items = [phantom(i,model) for i in range(len(SITES))]
    with tempfile.TemporaryDirectory() as d:
        paths = [Path(d,f'{i:02}.npz') for i in range(len(items))]
        for path, item in zip(paths,items):
            np.savez(path,**item[0])
        subprocess.run([sys.executable,'-IB','/tests/worker.py',d],cwd='/workspace',check=True)
        scores = np.array([score(path.with_suffix('.out'),item,model) for path,item in zip(paths,items)])
    pooled = np.sqrt((scores**2).mean(0))
    worst = scores.max(0)
    result = dict(regimes=scores.tolist(),pooled=pooled.tolist(),worst=worst.tolist(),
                  violations=(scores>WORST).sum(1).tolist())
    print(json.dumps(result),flush=True)
    return np.all(pooled<=POOLED) and np.all(worst<=WORST)

if __name__=='__main__':
    start=time.monotonic()
    passed=run()
    print('seconds',time.monotonic()-start)
    sys.exit(0 if passed else 1)
