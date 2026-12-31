from pathlib import Path
import hashlib
import subprocess
import sys
import time
import tempfile
import cv2
import numpy as np

here = Path(__file__).resolve().parent
workspace = Path('/workspace')
assert hashlib.sha256((workspace/'operators.py').read_bytes()).hexdigest() == '4371e090c27833a419261fc976a0830899c249a6404337c1916ef20444bbe4b7'
sys.path.extend([str(here), str(workspace)])
from phantom import cine
from score import metrics,bounds,safe

SEED = 12608842
LIMIT = np.array([1.15,.185,.122,1.80,.815,2.68])
WORST = np.array([1.42,.255,.140,1.,1.])


def verify():
    cv2.setNumThreads(1)
    truth = []
    with tempfile.TemporaryFile() as data:
        for i in range(12):
            for j in range(4):
                v,y,q = cine(i, SEED+4*i+j, j)
                truth.append((y,q))
                for a in (v,y[q],q):
                    np.save(data, a, allow_pickle=False)
        data.seek(0)
        raw = subprocess.check_output([sys.executable,'-IB',str(here/'worker.py')],
                                      stdin=data,timeout=560)
    assert len(raw)==sum(y.nbytes for y,q in truth)
    all_scores = []
    physical = []
    offset = 0
    for y,q in truth:
        p = np.frombuffer(raw,'<f8',y.size,offset).reshape(y.shape)
        offset += y.nbytes
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=127
        assert abs(p[q]-y[q]).max()<=1e-5
        physical.append(bounds(p,q))
        all_scores.append(metrics(p,y,q))
    means = np.array(all_scores).reshape(12,4,-1).mean(1)
    locks = means[:,:5].copy()
    v, regional, function, rate = means[:,2:].T
    locks[:,3] = np.sqrt((regional/3.80)**2 + (function/2.75)**2 + (v/.22)**2)
    locks[:,4] = np.sqrt(.65*(v/.14)**2 + .35*(rate/3.80)**2)
    passed = True
    for i,row in enumerate(means):
        ok = all(map(safe,physical[4*i:4*i+4]))
        passed &= ok and bool(np.all(locks[i]<=WORST))
        print('regime',i+1,row.round(7).tolist(),'failed',np.flatnonzero(locks[i]>WORST)+1,'safe',ok)
    print('pooled',means.mean(0).round(9).tolist(),'max',locks.max(0).round(9).tolist())
    print('physical minima',np.min(physical,0),'maxima',np.max(physical,0))
    return passed and np.all(means.mean(0)<=LIMIT)


if __name__=='__main__':
    start=time.monotonic()
    success = verify()
    print('verification seconds',round(time.monotonic()-start,2))
    sys.exit(0 if success else 1)
