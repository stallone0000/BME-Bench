import sys, subprocess, time, hashlib, types, json
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import subject, REGIMES
from limits import POOLED, CAPS

def trusted():
    for row in (HERE/'pins').read_text().splitlines():
        digest,filename = row.split()
        path = Path('/workspace')/filename
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('changed fixed file '+filename)
        if filename.endswith('.py'):
            mod = types.ModuleType(path.stem)
            sys.modules[path.stem] = mod
            mod.__file__ = str(path)
            exec(compile(data,path,'exec'),mod.__dict__)
    # These classes come from the clean, frozen image.
    for row in (HERE/'frozen-pins').read_text().splitlines():
        digest, filename = row.split()
        path = Path('/opt/frozen')/filename
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('damaged reference modules')
        name = path.stem
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        exec(compile(data,path,'exec'),mod.__dict__)
    from losses import HierarchyConsistencyLoss
    import model
    return model, model.frozen(), HierarchyConsistencyLoss(1.).double()

def metrics(y,x,p,raw,target,tree):
    diff = (y-x).reshape(600,4,3,3)
    norm = lambda d: np.abs(d).mean()
    gravity = diff[:,:,0]-diff[:,:,1]
    g = y.reshape(600,4,3,3)
    if np.max(np.abs(np.linalg.norm(g[:,:,0]-g[:,:,1],axis=-1)-9.81))>1.e-4:
        raise ValueError('gravity')
    for a in p:
        if np.min(a)<0 or np.max(a)>1 or np.max(abs(a.sum(1)-1))>1.e-7:
            raise ValueError('probability')
    b,c,f = map(torch.from_numpy,p)
    if max((f@tree.fine_to_coarse_mat-c).abs().max(),(c@tree.coarse_to_binary_mat-b).abs().max())>1.e-7:
        raise ValueError('marginals')
    if tree(*(torch.log(z+1e-12) for z in (b,c,f))).item()>1e-7:
        raise ValueError('divergence')
    scores=[]
    for i,(key,a) in enumerate(target.items()):
        if a.shape[1]==1:
            scores.append(norm(raw[key]-a))
        else:
            q = p[i] if i<3 else softmax(raw[key],axis=1)
            scores.append(.5*np.abs(q-softmax(a,axis=1)).sum(1).mean())
    return np.array([norm(diff[:,:,1]),norm(diff[:,:,2]),norm(gravity),
                     norm(np.diff(diff[:,2:,1],axis=0)),np.mean(scores)])

def run(seed=28713,count=24):
    start=time.monotonic()
    torch.manual_seed(0)
    model,net,tree = trusted()
    torch.set_num_threads(2)
    rows=[]
    with subprocess.Popen(['/usr/bin/python3','-IB','-c',(HERE/'worker.py').read_text(),str(count*len(REGIMES))],
                         user=65534,group=65534,extra_groups=[],cwd='/tmp',
                         stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        def read(width,t=5):
            data = proc.stdout.read(t*width*8)
            if len(data)!=t*width*8:
                raise ValueError("worker did not return a complete array")
            return np.frombuffer(data,dtype='<f8').reshape(t,width).copy()
        try:
            for j in range(len(REGIMES)):
                vals=[]
                for i in range(count):
                    stride,obs,x=subject(seed,j,i)
                    proc.stdin.write(stride.tobytes()+obs.tobytes())
                    proc.stdin.flush()
                    target=model.evaluate(net,stride,x)
                    y=read(36,600)
                    if not np.isfinite(y).all() or np.abs(y).max()>200:
                        raise ValueError('range')
                    raw=model.evaluate(net,stride,y)
                    proc.stdin.write(b''.join(a.tobytes() for a in raw.values()))
                    proc.stdin.flush()
                    p=[read(n) for n in (2,3,8)]
                    if not all(np.isfinite(z).all() for z in p):
                        raise ValueError('nonfinite')
                    vals.append(metrics(y,x,p,raw,target,tree))
                rows.append(np.mean(vals,0))
                print(j,rows[-1],round(time.monotonic()-start,2),flush=True)
            if proc.wait(timeout=20)!=0:
                raise RuntimeError("worker exit")
        finally:
            if proc.poll() is None:
                proc.kill()
    avg=np.mean(rows,0)
    passed=bool(np.all(np.array(rows)<=CAPS) and np.all(avg<=POOLED))
    print('RESULT',json.dumps(dict(pooled=avg.tolist(),regimes=np.array(rows).tolist(),passed=passed)))
    return passed

if __name__=='__main__':
    sys.exit(0 if run() else 1)
