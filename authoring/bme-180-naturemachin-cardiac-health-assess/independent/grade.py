import io
import hashlib
import subprocess
import time
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phantom

ROOT = Path("/workspace/network")
LIMITS = np.array([11.85, 5.12, 37.35, 15.75, 7.20])
WORST = np.array([16.0, 8.45, 39.30, 18.35, 8.40])
SEED = 921674023

def load():
    expected = {
        'backbone.py': 'ea17d5fabfae61cdf44b169cba4eb6d690827b5782e25ee5f91978cc3be27de6',
        'receiver.npy': '2e3130e0bcda473a4b2f4c978454f788be0ecebec1289bfc58a3f3c9bfa05ae0',
        '__init__.py': hashlib.sha256(b'').hexdigest()
    }
    for file, digest in expected.items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest() != digest:
            raise ValueError("receiver modified")
    model = (ROOT/'model.py').read_bytes()
    prefix = b''.join(model.splitlines(keepends=True)[:35])
    if hashlib.sha256(prefix).hexdigest() != 'f09ce13334241542d3cc7443290fe024c9368911ca471d49615bf3a6a8d3bf73':
        raise ValueError("fixed channel projection modified")
    scope = {'__file__':str(ROOT/'backbone.py')}
    exec((ROOT/'backbone.py').read_text(),scope)
    return *scope['load_receiver'](), scope['encode']

def metrics(pred, truth):
    if not np.all(np.isfinite(pred)) or np.max(np.abs(pred)) > 4.0:
        raise ValueError("out of range")
    i, ii = pred[:,0], pred[:,1]
    check = np.stack([ii-i, -(i+ii)/2, i-.5*ii, ii-.5*i], axis=1)
    if np.max(np.abs(pred[:,2:6]-check)) > 1e-5:
        raise ValueError("inconsistent limb potentials")
    def excursion(x):
        return np.ptp(x[...,40:106], axis=-1)
    e = pred-truth
    return 1000*np.array([
        np.abs(e).mean(),
        np.abs(np.diff(e[...,40:106], axis=-1)).mean(),
        np.abs(excursion(pred)-excursion(truth)).mean(),
        np.abs(e[...,102:116].mean(-1)-e[...,4:14].mean(-1)).mean(),
        np.abs(e[...,116:188].mean(-1)-e[...,4:14].mean(-1)).mean()
    ])

def send(f, x):
    buf = io.BytesIO()
    np.save(buf, np.asarray(x), allow_pickle=False)
    f.write(len(buf.getbuffer()).to_bytes(8, "little"))
    f.write(buf.getbuffer())

@torch.no_grad()
def run(seed):
    torch.manual_seed(29)
    torch.use_deterministic_algorithms(True)
    encoder, params, encode = load()
    scores = [[] for _ in phantom.PROFILES]
    n = len(scores)*phantom.PATIENTS
    cmd = [sys.executable, '-IB', str(HERE/'worker.py'), str(n)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd='/workspace')
    try:
        send(p.stdin, params['weight'])
        send(p.stdin, params['bias'])
        for j,(ids,ref,x,lost,y) in phantom.suite(seed):
            z = encode(encoder, torch.tensor(x, dtype=torch.float32),
                       torch.from_numpy(ids), torch.from_numpy(lost))
            for a in (z,ids,lost,ref):
                send(p.stdin,a)
            p.stdin.flush()
            raw = p.stdout.read(y.size*8)
            if len(raw) != y.size*8:
                raise ValueError("incomplete dense output")
            pred = np.frombuffer(raw, dtype=np.float64).reshape(y.shape)
            scores[j].append(metrics(pred,y))
        p.stdin.close()
        if p.stdout.read(1) or p.wait() != 0:
            raise ValueError("invalid worker exit or extra output")
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
    return np.mean(scores,axis=1)

if __name__ == '__main__':
    start = time.monotonic()
    scores = run(SEED)
    pooled = scores.mean(0)
    print('regime     wave     slope     swing        ST         T')
    for j,row in enumerate(scores):
        print(f'{j+1:02}', *[f'{v:10.5f}' for v in row])
    print("pooled", pooled)
    print("worst", scores.max(0))
    print("failed regimes", (1+np.where((scores>WORST).any(1))[0]).tolist())
    print("elapsed",round(time.monotonic()-start,2))
    sys.exit(0 if (pooled<=LIMITS).all() and (scores<=WORST).all() else 1)
