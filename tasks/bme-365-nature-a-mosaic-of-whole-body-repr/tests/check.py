import hashlib
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phantom import sample, REGIMES

LIMIT = np.array([.197,3.00,.38,.62,.74,.222])
WORST = np.array([.29,3.64,.62,.78,.96,.28])
PREFIX = '17d782927398467c99692ef5bb28a14d0b6d0d3ef2b030f7379e8de1591e5a93'
REPS = 12

def core():
    text = Path('/workspace/population.py').read_bytes().split(b'    # Extension point')[0]
    if hashlib.sha256(text).hexdigest() != PREFIX:
        raise ValueError('Keep the population library prefix intact')
    env = {}
    exec(compile(text,'population.py','exec'),env)
    return env['Population']()


def predict(child, obs):
    for a in obs:
        child.stdin.write(a.tobytes())
    child.stdin.flush()
    def read(shape):
        data = child.stdout.read(int(np.prod(shape))*8)
        return np.frombuffer(data, '<f8').reshape(shape)
    p, lag, x = read((256,16)),read((256,)),read((2,2,8,40,64))
    if not all(np.isfinite(a).all() for a in (p,lag,x)):
        raise ValueError('Nonfinite estimate')
    if p.min()<0 or p.max()>1 or abs(p.sum(axis=1)-1).max()>1e-6:
        raise ValueError('Invalid probability')
    if lag.min()<8 or lag.max()>30 or abs(x).max()>65 or abs(x.mean((1,2))).max()>1e-5:
        raise ValueError('Estimate outside physical domain')
    return p,lag,x


def geometry(parts):
    power = (parts[0]*parts[1]).mean((1,2,3,4))
    a = parts[:,1:].sum(1).mean(3)
    a -= a.mean(-1,keepdims=True)
    g = (a[0,0] @ a[1,1].T + a[1,0] @ a[0,1].T)/128
    return np.r_[power, g.flatten()/4]


def score(lib, pred, truth):
    p, lag, x = pred
    y, tau, z = truth
    q = np.eye(16)[y]
    u, v = lib.components(x),lib.components(z)
    axes = (0,2,3,4,5)
    err = ((u-v)**2).sum(axes) / (v*v).sum(axes)
    h, k = geometry(u),geometry(v)
    return np.r_[((p-q)**2).sum()/len(p), ((lag-tau)**2).mean(),
                 err, ((h-k)**2).sum()/(k*k).sum()]


def run(seed):
    lib = core()
    rows = []
    path = Path(__file__).with_name('runner.py')
    with subprocess.Popen([sys.executable,'-IB',str(path)],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        try:
            for i in range(len(REGIMES)):
                scores = []
                for j in range(REPS):
                    obs, truth = sample(i,[seed,i,j])
                    scores.append(score(lib,predict(child,obs),truth))
                row = np.sqrt(np.mean(scores,0))
                print('regime',i,*row,flush=True)
                rows.append(row)
        finally:
            child.stdin.close()
            if len(rows) != len(REGIMES):
                child.kill()
        if child.wait(timeout=10):
            raise RuntimeError('Worker failed')
    result = np.sqrt(np.mean(np.square(rows),0))
    print('pooled',*result)
    return bool((result<=LIMIT).all() and (rows<=WORST).all())


if __name__ == '__main__':
    passed = run(193207)
    print('reward',float(passed))
    sys.exit(0 if passed else 1)
