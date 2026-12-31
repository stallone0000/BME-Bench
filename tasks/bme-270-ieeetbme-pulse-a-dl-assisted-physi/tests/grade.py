import hashlib
import json
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.signal import savgol_filter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cases import DEV, N, cases, PROFILES
threadpool_limits(limits=1)

POOL = np.array([0.197, 0.188, 0.479, 0.978, 0.0263])
WORST = np.array([0.2395, 0.231, 0.554, 1.253, 0.0359])
ROOT = Path('/workspace')


def score(est, true, A, clean):
    if est.dtype != np.float64 or est.shape != true.shape or not np.isfinite(est).all():
        raise ValueError('invalid result')
    if np.max(np.abs(est)) > 100 or np.max(np.abs(est.mean(0))) > 1e-8:
        raise ValueError('voltage or reference violation')
    norm = np.linalg.norm
    def at(x):
        v = savgol_filter(x,11,3,axis=1,mode='interp')
        return np.argmin(np.gradient(v,axis=1)[:,6:-6],axis=1)+6
    def slope(x):
        return np.diff(x,axis=1)
    active = norm(true,axis=0) >= .2*norm(true,axis=0).max()
    def unit(x):
        v = x[:,active]-x[:,active].mean(0)
        return v/np.maximum(norm(v,axis=0),1e-12)
    return np.array([np.mean(norm(est-true,axis=1)/norm(true,axis=1)),
                     np.mean(norm(unit(est)-unit(true),axis=0)),
                     norm(slope(est-true))/norm(slope(true)),
                     np.mean(np.abs(at(est)-at(true))),
                     norm(A@est-clean)/norm(clean)])


def evaluate(seed):
    for line in Path(__file__).with_name('frozen').read_text().splitlines():
        digest,name = line.split()
        src = (ROOT/name).read_bytes()
        if name != 'engine.py':
            src = src.split(b'# Extension boundary')[0]
        if hashlib.sha256(src).hexdigest()!=digest:
            raise ValueError('changed fixed code in '+name)
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen([sys.executable,'-B','engine.py',tmp],cwd=ROOT,
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            for i,(k,inputs,true,clean) in enumerate(cases(seed)):
                folder = Path(tmp)/str(i)
                folder.mkdir()
                for key,v in zip(('A','y','reference','points'),inputs):
                    np.save(folder/(key+'.npy'),v,allow_pickle=False)
                print(i,file=proc.stdin,flush=True)
                if proc.stdout.readline()!='done\n':
                    raise RuntimeError('worker did not finish')
                out = folder/'out.npy'
                if out.stat().st_size > 2_000_000:
                    raise ValueError('oversize')
                est = np.load(out, allow_pickle=False)
                scores.append(score(est,true,inputs[0],clean))
                for path in folder.iterdir():
                    path.unlink()
                folder.rmdir()
                if (i+1)%N==0:
                    print('Regime',k+1,np.mean(scores[-N:],axis=0),flush=True)
        finally:
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError('worker failed')
    regimes = np.array(scores).reshape(len(PROFILES),N,5).mean(1)
    pooled = regimes.mean(0)
    ok = bool(np.all(regimes<=WORST) and np.all(pooled<=POOL))
    print(json.dumps(dict(regimes=regimes.tolist(), pooled=pooled.tolist(),
                          worst=regimes.max(0).tolist(),reward=float(ok))))
    return ok


if __name__=='__main__':
    sys.exit(0 if evaluate(DEV) else 1)
