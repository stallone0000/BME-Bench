import hashlib
import io
import json
import resource
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, '/tests')
from suite import phantom, REGIMES

ROOT = Path('/workspace')
REWARD = Path('/logs/verifier/reward.txt')
CORE = {
    "helpers": (3951, "9763bd467ccd0f0a5d2568e11e80107c299b40092fb53215b9c073ed4f1a69bf"),
    "pipeline": (871, "744b2574e6908044aa3255a36fc3bb1da69d65ddf63db0c53fcf727bf4eddf6e"),
    "get_slopes": (834, "e9206155aa2ce74444b1a21671a17dc29b4bf65d69c9aa5503a175ed3c48fa5f"),
    "worker": (583, "3f39b3a222cbaa4747d0babbc28d76ca41e09153dcedb79455a058c61912048a"),
}


def load_fixed():
    for name, (n, digest) in CORE.items():
        src = (ROOT / (name + '.py')).read_bytes()
        if name == 'helpers':
            src = src[:n]
        if hashlib.sha256(src).hexdigest() != digest:
            raise ValueError(f'{name} core changed')
        module = types.ModuleType(name)
        if name != 'worker':
            sys.modules[name] = module
            exec(src, module.__dict__)


def estimate(worker, c):
    buf = io.BytesIO()
    np.savez(buf, **c)
    worker.stdin.write(buf.tell().to_bytes(8, 'little'))
    worker.stdin.write(buf.getbuffer())
    worker.stdin.flush()
    shape = c['hu'].shape[:-1]
    data = worker.stdout.read(8*int(np.prod(shape)))
    r = np.frombuffer(data, dtype='<f8').reshape(shape)
    return sys.modules['pipeline'].validate(r, c)


POOL=np.array([.2,.1,.2,.25,.3,.4])
CAP=POOL*1.5
HARD=np.array([5.,4.])

def evaluate(worker,c,y):
    r = estimate(worker, c)
    features = sys.modules["pipeline"].features
    f = features(r,c)
    ref = features(y,c)
    d = r-y
    grad = np.mean(abs(np.roll(d,1,2)-d))
    scores = [np.mean(abs(d)),grad]+[np.mean(abs(x-t)) for x,t in zip(f,ref)]
    hard = [abs(d).max(),(np.minimum(f[0],0)-np.minimum(ref[0],0)).max()]
    return np.array(scores+hard)

def main(worker, seed, count):
    start=time.monotonic()
    groups=[]
    worst=np.zeros(2)
    for g in range(len(REGIMES)):
        batch=np.array([evaluate(worker,*phantom(seed,g,i)) for i in range(count)])
        groups.append(batch[:,:6].mean(0))
        worst=np.maximum(worst,batch[:,6:].max(0))
        print(g,np.round(groups[-1],5),np.round(batch[:,6:].max(0),4),round(time.monotonic()-start,2),flush=True)
    pooled=np.mean(groups,0)
    passed=np.all(pooled<=POOL) and np.all(groups<=CAP) and np.all(worst<=HARD)
    print(json.dumps(dict(seed=seed,count=count,pooled=pooled.tolist(),
        groups=np.array(groups).tolist(),hard=worst.tolist(),reward=float(passed),
        sec=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak=peak_memory())))
    return passed


def peak_memory():
    p = Path('/sys/fs/cgroup/memory.peak')
    return p.read_text().strip() if p.exists() else None


if __name__ == '__main__':
    load_fixed()
    with subprocess.Popen([sys.executable, '-B', 'worker.py'], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            success = main(child, 31071, 12)
        finally:
            child.stdin.close()
            child.terminate()
    if success:
        REWARD.write_text('1.0\n')
