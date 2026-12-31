from pathlib import Path
import hashlib
import itertools
import json
import subprocess
import sys
import time

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
from phantom import PROFILES, sample

ROOT = Path('/workspace')
sys.path.insert(0, str(ROOT))
N = 384
POOLED = np.array([.0468, .107, .244, .164, .0172])
WORST = np.tile([.053, .126, .273, .22, .027], (12,1))
WORST[4, :2] = [.095, .230]
WORST[[9,11]] = [.120, .272, .300, .22, .030]
STATES = np.array(list(itertools.permutations(range(4))))
BASIS = np.eye(4)[STATES].reshape(24,16)


def check_source():
    fixed = json.loads(Path(__file__).with_name('fixed.json').read_text())
    for name, digest in fixed.items():
        data = (ROOT/name).read_bytes().split(b'    # Extension boundary')[0]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'changed frozen component {name}')


def hard(a):
    n, s = a.shape[:2]
    return STATES[(a.reshape(n,s,16) @ BASIS.T).argmax(-1)]


def order(arr, perm):
    b, s = perm.shape[:2]
    return np.ascontiguousarray(arr[np.arange(b)[:,None,None],np.arange(s)[None,:,None],perm]
                                .swapaxes(1,2).reshape(b*4,s,*arr.shape[3:]))


@torch.inference_mode()
def read(model, x, t, drop, perm):
    t = t.copy()
    t[drop] = np.nan
    h, logits = model(torch.from_numpy(order(x,perm)), torch.from_numpy(order(t,perm)))
    return np.concatenate((h.numpy(), logits.numpy()/4),axis=-1)


def score(model, x,t,bad,gold,trust,p):
    if not np.isfinite(trust).all() or not np.isfinite(p).all():
        raise ValueError('nonfinite')
    if min(p.min(),trust.min()) < -1e-6 or max(p.max(),trust.max()) > 1+1e-6:
        raise ValueError('probability outside [0,1]')
    if any(abs(p.sum(k)-1).max()>1e-5 for k in (-1,-2)):
        raise ValueError('assignment mass')
    seen = ~np.isnan(t).all(-1)
    if np.any(trust[~seen]!=0):
        raise ValueError('trust on empty header')
    perm = hard(p)
    out = read(model,x,t,trust<.5,perm)
    target = read(model,x,t,bad,gold)
    return np.array([np.sqrt(((p-np.eye(4)[gold])**2).sum(-1).mean((1,2))).mean(),
                     (perm!=gold).any((1,2)).mean(),
                     np.sqrt((trust[seen & bad]**2).mean()),
                     np.sqrt(((1-trust[seen & ~bad])**2).mean()),
                     np.sqrt(((out.astype(float)-target)**2).mean(-1)).mean()])


def predict(proc,x,t):
    n,s = x.shape[:2]
    proc.stdin.write(bytes([s]))
    proc.stdin.write(x.tobytes())
    proc.stdin.write(t.tobytes())
    proc.stdin.flush()
    data = np.frombuffer(proc.stdout.read(8*n*s*20),dtype='<f8')
    if data.size != n*s*20:
        raise ValueError('incomplete recovery')
    return data[:n*s*4].reshape(n,s,4), data[n*s*4:].reshape(n,s,4,4)


def main(seed):
    check_source()
    from scanner import load
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = load()
    start = time.monotonic()
    rows = []
    with subprocess.Popen([sys.executable,'-IB',str(ROOT/'worker.py'),str(N)],
                          stdout=subprocess.PIPE,stdin=subprocess.PIPE) as proc:
        try:
            for i, profile in enumerate(PROFILES):
                s = [9,10,11,12][i%4]
                blocks = []
                for origin in (seed,seed-351754):
                    x,t,bad,gold = sample(origin+97*i,profile,N,s)
                    blocks.append(score(model,x,t,bad,gold,*predict(proc,x,t)))
                row = np.mean(blocks,axis=0)
                rows.append(row)
                print(i, *np.round(row,7), 'over',np.flatnonzero(row>WORST[i]).tolist(),flush=True)
        finally:
            proc.stdin.close()
            if proc.wait()!=0:
                raise ValueError('recovery failed')
    pooled = np.mean(rows,0)
    print('mean',*pooled,'max',*np.max(rows,0),'seconds',time.monotonic()-start,flush=True)
    print("pooled over",np.flatnonzero(pooled>POOLED).tolist())
    return bool((pooled<=POOLED).all() and (rows<=WORST).all())


if __name__=='__main__':
    raise SystemExit(0 if main(18021964 if len(sys.argv)==1 else int(sys.argv[1])) else 1)
