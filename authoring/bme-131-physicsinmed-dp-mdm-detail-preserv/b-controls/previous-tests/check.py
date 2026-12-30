"""Evaluate from raw acquisitions. Only the parent owns the reference arrays."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

sys.path.insert(0,'/tests')
from suite import CASES, make, metrics

POOL = np.array([.0256,.0724,.0858,.0167,.00082,.0152])
WORST = np.array([.0382,.103,.137,.0233,.00133,.0200])
LABELS = ['magnitude','detail','unseen','ramp','air','inlier']
BOUNDARY = b'# Editable implementation below\n'
DIGESTS = {
    "engine.py": "528b7c70ca07d028d07b6f621fae8c7c187d223981e89172cc1601ffc8ffa0db",
    "physics.py": "8aaa66f0c16c7fbf76d80e262f5a5391459b8d86efd1d0be86fafd73a064f8e1",
    "sampling.py": "4a2fb60bc2f6917c2ba0f867c331ff28103ba2abc16cd5a323a60e8cd697066e",
    "SAKE.py": "f375e7512e2d97b04b5e7fcb21201b46182672327b207565969c9cd69f86e4c6",
}

WORKER = """
import sys
import numpy as np
sys.path.insert(0,'.')
import engine
with np.load('scan.npz',allow_pickle=False) as d:
    scan = dict(d)
scan['nav_noise'] = float(scan['nav_noise'])
x,p = engine.reconstruct(scan)
if x.shape != scan['shot'].shape or p.shape != (len(scan['nav']),3):
    raise ValueError('invalid output dimensions')
sys.stdout.buffer.write(np.asarray(x,dtype='<c8').tobytes())
sys.stdout.buffer.write(np.asarray(p,dtype='<f8').tobytes())
"""


def stage(folder):
    for name,digest in DIGESTS.items():
        source = Path('/workspace')/name
        if source.is_symlink() or not source.is_file() or source.stat().st_size>1048576:
            raise ValueError('invalid module '+name)
        content = source.read_bytes()
        head,marker,_ = content.partition(BOUNDARY)
        if hashlib.sha256(head+marker).hexdigest()!=digest:
            raise ValueError('modified fixed code in '+name)
        path = folder/name
        path.write_bytes(content)
        path.chmod(0o444)
    folder.chmod(0o755)


def infer(folder, scan):
    path = folder/'scan.npz'
    np.savez(path,**scan)
    path.chmod(0o444)
    # A fresh interpreter for each scan. No candidate imports in the scorer.
    result = subprocess.run(['/usr/bin/python3','-IB','-c',WORKER],
                            cwd=folder, user=65534, group=65534, extra_groups=[],
                            env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                                     MKL_NUM_THREADS='1',PATH='/usr/bin:/bin'),
                            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,check=True)
    n = scan['shot'].size
    raw = result.stdout
    if len(raw)!=8*(n+3*len(scan['nav'])):
        raise ValueError('unexpected worker output')
    x = np.frombuffer(raw,dtype='<c8',count=n).reshape(scan['shot'].shape)
    p = np.frombuffer(raw,dtype='<f8',offset=8*n).reshape(-1,3)
    if not (np.isfinite(x).all() and np.isfinite(p).all() and
            (p[0]==0).all() and (abs(p)<=[1.5,2,2]).all()):
        raise ValueError('invalid physical output')
    return x.astype('D'),p,hashlib.sha256(raw).hexdigest()


def main():
    start = time.monotonic()
    values,peaks,hashes = [],[],[]
    with TemporaryDirectory(dir='/tmp') as tmp:
        folder = Path(tmp)
        stage(folder)
        for i in range(len(CASES)):
            scan,truth = make(i)
            x,p,digest = infer(folder,scan)
            values.append(metrics(scan,truth,x,p))
            peaks.append(float(abs(x).max()))
            hashes.append(digest)
        _,_,repeat = infer(folder,make(0)[0])
    a = np.stack(values)
    if not np.isfinite(a).all():
        raise ValueError('invalid metrics')
    totals = np.mean(a,axis=0)
    failed = [[name for name,v,cap in zip(LABELS,row,WORST) if v>cap] for row in a]
    ok = (np.all(totals<=POOL) and not any(failed) and max(peaks)<=1.14
          and repeat==hashes[0])
    stats = dict(labels=LABELS, pooled=totals.tolist(), worst=a.max(axis=0).tolist(),
                 cases=a.tolist(), peaks=peaks, hashes=hashes, repeat=repeat==hashes[0],
                 failed=failed, passed=bool(ok), seconds=time.monotonic()-start)
    Path('/logs/verifier/results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('pooled',totals,'worst',a.max(axis=0),'failed limits',failed,flush=True)
    return 0 if ok else 1


if __name__=='__main__':
    sys.exit(main())
