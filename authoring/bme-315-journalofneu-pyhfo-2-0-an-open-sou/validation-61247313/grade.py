import sys, time, json, subprocess, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from integration import install
install()
from phantom import suite

def score(out,real,spk,edges,target):
    assert type(out) is np.ndarray and out.dtype==np.float64
    assert out.shape==(len(real),516) and np.isfinite(out).all()
    p,q,l,r = out[:,:4].T
    assert np.all((0<=p)&(p<=1)&(0<=q)&(q<=1))
    assert np.all((l==l.round())&(r==r.round())&(l>=0)&(r<=512)&(r-l>=20)&(r-l<=300))
    assert np.max(np.abs(out[:,4:]))<=250
    boundary = np.abs(out[:,2:4]-edges).sum(axis=1)/(edges[:,1]-edges[:,0])
    rel = np.linalg.norm(out[:,4:]-target,axis=1)/np.linalg.norm(target,axis=1)
    return [1-p[real],p[~real],(q-spk)[real],np.minimum(1,boundary[real]),
            np.minimum(1.5,rel[real]), p[real]<.5, p[~real]>=.5]

def aggregate(rows):
    return np.array([np.sqrt(np.mean(x*x)) if i<3 else np.mean(x)
                     for i,col in enumerate(zip(*rows)) for x in [np.concatenate(col)]])

POOL = np.array([.282,.199,.355,.154,.288])
STANDARD = np.array([.425,.185,.347,.164,.314])
STRESS = np.array([.425,.281,.519,.199,.362])
LOCAL = np.array([STRESS if i in (3,4,7,8,9,11) else STANDARD for i in range(12)])
BALANCED = .122

def run(seed):
    start = time.monotonic()
    rows = []
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        for i,(raw,band,*truth) in enumerate(suite(seed)):
            np.savez(root/'input.npz',raw=raw,band=band)
            dest = root/'result.npy'
            subprocess.run([sys.executable,'-B','/workspace/pipeline.py',str(root)],
                           check=True,timeout=90)
            assert dest.stat().st_size < len(raw)*516*8+1024
            out = np.load(dest,allow_pickle=False)
            dest.unlink()
            rows.append(score(out,*truth))
            print(i,len(raw),truth[0].sum(),aggregate(rows[-1:]).round(5),flush=True)
    pooled = aggregate(rows)[:5]
    local = np.array([aggregate([row]) for row in rows])
    ok = bool((pooled<=POOL).all() and (local[:,:5]<=LOCAL).all()
              and (local[:,5:].mean(axis=1)<=BALANCED).all())
    print(json.dumps(dict(pool=pooled.tolist(),local=local.tolist(),passed=ok,
         seconds=time.monotonic()-start)),flush=True)
    return ok

if __name__=='__main__':
    sys.exit(0 if run(61247313) else 1)
