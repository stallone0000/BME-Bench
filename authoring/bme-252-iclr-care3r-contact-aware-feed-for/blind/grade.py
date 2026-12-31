import hashlib
import io
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from phantom import N, MODES, plane, scene

POOL = np.array([.079,.071,.048,.650,.061])
WORST = np.array([.099,.089,.063,.710,.077])
CLIPS = 14
PREFIX = 'b3ae0b135e0e13d53250564b04ebab4b4547a9434497c735e3ebc8212316941d'
SEED = 94173063


def measure(c, truth, out):
    gap, normal, blade = truth
    b, z = out[:,:6], out[:,6:]
    if not (np.isfinite(out).all() and (abs(b[:,1:])<=10).all() and
            ((b[:,0]>=15)&(b[:,0]<=60)).all() and ((z>=10)&(z<=65)).all()):
        raise ValueError("Out of physical domain")
    depth, h, k = plane(c,b)
    g = (depth-z[:,0])*k
    diff = g-gap
    p = z-blade
    checks = [k.min(),g.min(),g.max(),abs(np.diff(z,axis=1)).max(),
              g[gap==0].max(),g[gap>=1.5].min()]
    near = gap<=.5
    def rms(x):
        return np.sqrt(np.mean(x*x))
    return np.array([rms(diff[near]),rms(diff[~near]),
                     np.mean(abs(p[:,:3]-p[:,3:].mean(1,keepdims=True))),
                     np.mean(np.degrees(np.arccos(np.clip((normal*h).sum(1),-1,1)))),
                     rms(np.diff(diff))]), checks


def evaluate(worker):
    scores, invariants = [], []
    for m in range(len(MODES)):
        batch = []
        for i in range(CLIPS):
            c,truth = scene([SEED,m,i],m)
            buf = io.BytesIO()
            np.savez(buf,**c)
            worker.stdin.write(struct.pack('<I',buf.tell())+buf.getvalue())
            worker.stdin.flush()
            out = np.frombuffer(worker.stdout.read(N*12*8),'<f8').reshape(N,12)
            metrics,checks = measure(c,truth,out)
            batch.append(metrics)
            invariants.append(checks)
        scores.append(np.mean(batch,axis=0))
        print('regime',m,*scores[-1],flush=True)
    lo = np.min(invariants,axis=0)
    hi = np.max(invariants,axis=0)
    pooled = np.mean(scores,axis=0)
    worst = np.max(scores,axis=0)
    print('pooled',*pooled)
    print('worst',*worst)
    print('physical',lo[0],lo[1],hi[2],hi[3],hi[4],lo[5])
    print('misses',*((np.array(scores)>WORST).sum(1)))
    return (np.all(pooled<=POOL) and np.all(worst<=WORST)
            and lo[0]>=.35 and lo[1]>=-1e-7 and hi[2]<=6 and hi[3]<=4
            and hi[4]<=1.04 and lo[5]>.5)


if __name__ == '__main__':
    start = time.monotonic()
    src = Path('/workspace/prepare.py').read_bytes().split(b'# Editable section\n')[0]
    if hashlib.sha256(src).hexdigest() != PREFIX:
        sys.exit('Changed fixed geometry')
    with subprocess.Popen([sys.executable,'-I','-B',str(root/'worker.py')],
                          cwd='/workspace',stdin=subprocess.PIPE,stdout=subprocess.PIPE) as w:
        try:
            passed = evaluate(w)
        finally:
            w.kill()
    print('seconds',time.monotonic()-start)
    sys.exit(0 if passed else 1)
