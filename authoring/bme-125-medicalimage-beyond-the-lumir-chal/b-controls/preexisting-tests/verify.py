from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,'/tests')
from phantom import CASES,pair
from metrics import score,POOL,EACH,NAMES


def pull(src,flow):
    coords = []
    for k,n in enumerate(src.shape[2:]):
        axis = [1]*3
        axis[k] = n
        g = torch.arange(n, dtype=src.dtype).reshape(axis)
        coords.append(2*((g+flow[:,k])/(n-1)-.5))
    return F.grid_sample(src,torch.stack(coords[::-1],-1),
                         mode='bilinear',padding_mode='border',align_corners=True)


def fields(v,n):
    u = v/(2**n)
    for _ in range(n):
        u = u + pull(u,u)
    return u


def read(path,shape,dtype):
    size = int(np.prod(shape))
    if path.is_symlink() or not path.is_file() or path.stat().st_size != np.dtype(dtype).itemsize*size:
        raise ValueError('invalid or missing output '+path.name)
    a = np.fromfile(path,dtype=dtype,count=size).reshape(shape)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite '+path.name)
    return a


def probes(root):
    rng = np.random.default_rng(972)
    expected = {}
    for i,(shape,dtype) in enumerate([((2,4,9,12,7),'d'),((1,2,11,8,14),'f')]):
        x = torch.tensor(rng.normal(size=shape).astype(dtype),requires_grad=True)
        u = torch.tensor(rng.uniform(-2,2,(shape[0],3,*shape[2:])).astype(dtype),requires_grad=True)
        w = torch.tensor(rng.normal(size=shape).astype(dtype))
        for k,t in zip('xuw',(x,u,w)):
            np.save(root/f'{k}{i}',t.detach().numpy())
        y = pull(x,u)
        dx,du = torch.autograd.grad(y,(x,u),w)
        for k,t in [('y',y),('dx',dx),('du',du)]:
            expected[k+str(i)] = t.detach().numpy()
        for n in (0,3,7):
            expected[f'v{i}_{n}'] = fields(.2*u.detach(),n).numpy()
    return expected


def compare(name,actual,expected):
    tol = 5e-5 if expected.dtype==np.float32 else 1e-9
    if not np.allclose(actual,expected,atol=tol,rtol=tol):
        raise ValueError(f'{name} failed, maximum absolute difference {np.max(abs(actual-expected)):.6g}')


def verify(root):
    torch.set_num_threads(1)
    checks = probes(root)
    cases = [pair(i) for i in range(len(CASES))]
    for i,((f,m,s),_) in enumerate(cases):
        with (root/f'{i:02}.pair').open('wb') as out:
            np.savez(out,f=f,m=m,s=s)
    # UID separation for the numerical worker only. The container and verifier stay root.
    for p in root.iterdir():
        p.chmod(0o644)
    root.chmod(0o755)
    os.chown(root,65534,65534)
    script = Path('/tests/worker.py').read_text()
    subprocess.run([sys.executable,'-I','-B','-c',script],cwd=root,
                   user=65534,group=65534,extra_groups=[],check=True,
                   env={**os.environ,'HOME':str(root)})
    for name,ref in checks.items():
        compare(name,read(root/name,ref.shape,ref.dtype),ref)
    print('operators OK',flush=True)
    results = []
    passed = True
    for i,(data,truth) in enumerate(cases):
        name = f'{i:02}.pair'
        shape = (3,*data[0].shape)
        v = read(root/(name+'.velocity'),shape,'f')
        actual = read(root/(name+'.fields'),(2,*shape),'f')
        px = torch.from_numpy(v)/torch.tensor(data[2])[:,None,None,None]
        ref = fields(torch.stack([px,-px]),7).numpy()
        compare(name,actual,ref)
        row,safe = score(data,truth,actual.astype(float))
        results.append(row)
        passed &= safe and np.all(row<=EACH)
        print('case',i,*[f'{x:.9f}' for x in row], 'safe',safe,
              'over',*[n for n,x,y in zip(NAMES,row,EACH) if x>y],flush=True)
    mean = np.mean(results,axis=0)
    print('mean',*[f'{x:.9f}' for x in mean],
          'over',*[n for n,x,y in zip(NAMES,mean,POOL) if x>y])
    return passed and np.all(mean<=POOL)


if __name__=='__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        ok = verify(Path(folder))
    print('seconds',round(time.monotonic()-start,3))
    sys.exit(0 if ok else 1)
