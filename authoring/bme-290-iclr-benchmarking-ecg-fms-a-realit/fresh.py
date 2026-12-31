import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import sample, profiles

POOLED = np.array([.0096, .0205, .0163, .0140, .0535])
WORST = np.array([.0123, .0250, .0197, .0180, .0760])
SEED = 98520606753915
N = 96

def install(dst):
    for name,(prefix,digest) in json.loads((HERE/'hashes.json').read_text()).items():
        raw = (Path('/workspace')/name).read_bytes()
        submitted = dst/"submission"/name
        submitted.parent.mkdir(parents=True,exist_ok=True)
        submitted.write_bytes(raw)
        if prefix:
            raw = raw[:prefix]+b'        raise NotImplementedError\n'
        if hashlib.sha256(raw[:prefix] if prefix else raw).hexdigest()!=digest:
            raise ValueError('Changed fixed code: '+name)
        file = dst/name
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(raw)
    sys.path.insert(0,str(dst))


def predict(worker,z,h,r):
    worker.stdin.write(len(r).to_bytes(4,'little')+z.tobytes()+h.tobytes()+r.astype('<f8').tobytes())
    worker.stdin.flush()
    d,x = np.frombuffer(worker.stdout.read(48000),'<f8').reshape(2,1000,3)
    if not np.isfinite([d,x]).all() or np.max(np.abs([d,x]))>8:
        raise ValueError('Invalid vector')
    return d,x


def evaluate(worker):
    from probe import measure,frozen
    import torch
    torch.manual_seed(123)
    torch.use_deterministic_algorithms(True)
    net = frozen()
    stats=[]
    slew=0.
    residual=0.
    for k in range(len(profiles)):
        g = np.random.default_rng([SEED,k])
        losses=[]
        for start in range(0,N,16):
            signals=[]
            group=[]
            for i in range(start,min(start+16,N)):
                z,h,r,y,d = sample(g,k)
                dhat,x = predict(worker,z,h,r)
                out=x@h.T
                slew=max(slew,np.abs(np.diff(dhat,axis=0)).max())
                residual=max(residual,np.nanmedian(abs(z-out-dhat@h.T)))
                err=np.abs(out-y)
                lag=np.arange(1000)[:,None]-r
                q=(abs(lag)<=7).any(axis=1)
                rep=((lag>=8)&(lag<=40)).any(axis=1)
                group.append([np.mean(abs(dhat-d)),err[q].mean(),err[rep].mean(),err[np.isnan(z)].mean()])
                signals.extend([y,out])
            pred=measure(net,signals).astype(float)
            drift=np.mean(abs(pred[::2]-pred[1::2]),axis=1)
            losses.extend(np.column_stack([group,drift]))
        row=np.mean(losses,axis=0)
        print(k,row.tolist(),flush=True)
        stats.append(row)
    pooled=np.mean(stats,axis=0)
    print('pooled',pooled.tolist(),flush=True)
    print('worst',np.max(stats,axis=0).tolist(),flush=True)
    print('max slew and residual',float(slew),float(residual))
    return slew<=0.0345 and residual<=0.063 and np.all(pooled<=POOLED) and np.all(np.array(stats)<=WORST)


if __name__=='__main__':
    begin=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        install(Path(tmp))
        worker=subprocess.Popen([sys.executable,'-IB',str(HERE/'worker.py'),str(Path(tmp)/'submission')],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='/workspace')
        try:
            ok=evaluate(worker)
            worker.stdin.close()
            ok=worker.wait(timeout=10)==0 and not worker.stdout.read(1) and ok
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    print('elapsed',time.monotonic()-begin)
    sys.exit(0 if ok else 1)
