import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
sys.path.insert(0,'/tests')
from locked import frozen, length, digest, starter
from evaluate import measure
from phantom import draw, profiles, N

SEEDS = [4928671,8190257]
POOLED = np.array([3.12,2.53,4.75,.00335,.0142,.0596])
LIMIT = np.array([3.70,3.18,5.95,.00430,.022,.081])

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def locked_model():
    for name,value in frozen.items():
        if sha(Path(name).read_bytes())!=value:
            raise ValueError('frozen file changed')
    submission = Path('networks.py').read_bytes()
    if sha(submission[:length])!=digest:
        raise ValueError('frozen registration code changed')
    if sha(submission)==starter:
        raise ValueError('no integration in networks.py')
    # The scoring process never imports submission code.
    sys.path.append('/workspace')
    scope = {'__file__':'/workspace/networks.py'}
    exec(compile(submission[:length], 'networks.py', 'exec'), scope)
    return scope['Registration']((N,)*3).eval()

@torch.no_grad()
def main():
    start = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = locked_model()
    records = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for k in range(len(profiles)):
            for seed in SEEDS:
                data, truth = draw(seed,k)
                x = torch.from_numpy(data)[None]
                f,b = model(x)
                np.save(root / f'{len(records)}.npy',torch.cat([x,f,b],1).numpy())
                records.append((data,truth,f,b))
        subprocess.run([sys.executable,'-IB','/tests/worker.py',folder,str(len(records))],check=True)
        scores = []
        safety = []
        for i,(data,truth,f,b) in enumerate(records):
            path = root / f'{i}.raw'
            if path.stat().st_size!=24*N**3:
                raise ValueError('wrong output size')
            pair = np.fromfile(path,np.float32,count=6*N**3).reshape(2,1,3,N,N,N)
            if not np.isfinite(pair).all() or abs(pair).max()>10:
                raise ValueError('invalid velocity')
            for v in torch.from_numpy(pair):
                f,b = model.advance(f,b,v)
            metrics,limits = measure(data,truth,f[0].numpy().astype(float),b[0].numpy().astype(float))
            scores.append(metrics)
            safety.append(limits)
    scores = np.array(scores).reshape(len(profiles),len(SEEDS),-1)
    regimes = scores.mean(1)
    pooled = regimes.mean(0)
    lower,upper,dice,strain = np.array(safety).T
    hard = (lower>=.15)&(upper<=3.2)&(dice>=.80)&(strain<=.045)
    passed = (hard.all() and (pooled<=POOLED).all() and (regimes<=LIMIT).all())
    print(json.dumps(dict(pooled=pooled.tolist(),regimes=regimes.tolist(),safety=safety_to_list(safety),
                          passed=bool(passed),seconds=time.monotonic()-start)))
    return 0 if passed else 1

def safety_to_list(values):
    return np.array(values).tolist()

if __name__=='__main__':
    sys.exit(main())
