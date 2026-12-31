"""Reference-side evaluator. Only observations go to the persistent worker."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phantom import sample, CASES
from metrics import score

ROOT = Path('/workspace')
SEED = 137
REPEATS = 12
MEAN = np.array([.300,.158,.0635,.042,.138])
WORST = np.array([.605,.3745,.069,.200,.156])
FROZEN = {'smoke.py': 'a555f2d0e008d13d9b6ef7c3bca11bd169dcf0ac7e47e9feffe834c4a0adf05f', 'embeddings.py': 'f3d058aea3e18e8932f3b96938e3f0d097abf525deee1989192aa5737a2ffbbc', 'pipeline.py': '82e79891ddc6421fae474029273613ce262e7e6ce1130e676fdd4093a4bff8c9', 'worker.py': '8936ae34ab42256842e37fec0363923ad77acc1e7c031413a36640df5d6eba08', 'graph_model.py': 'fb11eb3250326e5e6b218700cf564a48a3dca538d5f8345041d909d0cb3890dd'}
STARTER = {'embeddings.py': '6d43e7f4281826553dbfe241b32457d86f2f4518687f6079f11ce4ce8a2b5d03', 'graph_model.py': 'b0e448a9b44ed79c1b890b984301f8e7355b30098801eebe03f8ff4ef4c34c50'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def integrity():
    for file, sha in FROZEN.items():
        raw = (ROOT/file).read_bytes()
        if file in STARTER:
            if digest(raw)==STARTER[file]:
                raise ValueError('unimplemented '+file)
            raw = raw.split(b'# Extension boundary')[0]
        if digest(raw)!=sha:
            raise ValueError('modified frozen source '+file)


def collect(worker, seed, case):
    data, truth = sample(seed, case)
    stream = io.BytesIO()
    np.savez(stream, **data)
    worker.stdin.write(stream.tell().to_bytes(8,'little'))
    worker.stdin.write(stream.getbuffer())
    worker.stdin.flush()
    pins = data['pins']
    p = np.frombuffer(worker.stdout.read(pins.size*80), dtype='<f8').reshape(*pins.shape,10)
    fixed = pins>=0
    if not np.isfinite(p).all() or p.min()<0 or p.max()>1 or abs(p.sum(2)-1).max()>1e-7:
        raise ValueError('bad probability')
    i,j = np.where(fixed)
    if (p[i,j]!=np.eye(10)[pins[i,j]]).any() or (p[i,:,pins[i,j]].sum(1)!=1).any():
        raise ValueError('anchor conflict')
    if (p[i,:,pins[i,j]]*(~fixed[i])).any():
        raise ValueError('reused anchor')
    return score(data, truth, p, data['ref_x']),p


def aggregate(values):
    arr = np.mean(values,axis=0)
    arr[-1] = np.sqrt(arr[-1])
    return arr


def safety(g):
    n,b,d,s,r = aggregate(g)
    return np.array([n,np.hypot(b,3*d),s,r,d+s])


def evaluate(seed):
    integrity()
    values = []
    fingerprint = hashlib.sha256()
    with subprocess.Popen([sys.executable,'-B','worker.py'],cwd=ROOT,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            for case in range(len(CASES)):
                group = []
                for index in range(REPEATS):
                    metrics,p = collect(worker,seed+index,case)
                    group.append(metrics)
                    fingerprint.update(p.tobytes())
                values.append(group)
                result = aggregate(group)
                print('regime',case,*result,'failed',int((safety(group)>WORST).sum()),flush=True)
            worker.stdin.close()
            if worker.stdout.read(1) or worker.wait()!=0:
                raise RuntimeError('worker did not finish cleanly')
        finally:
            if worker.poll() is None:
                worker.kill()
    pooled = aggregate(np.concatenate(values))
    worst = np.max([safety(g) for g in values],axis=0)
    print('pooled',*pooled)
    print('worst',*worst)
    print('digest',fingerprint.hexdigest())
    return bool((pooled<=MEAN).all() and (worst<=WORST).all())


if __name__ == '__main__':
    start = time.monotonic()
    try:
        success = evaluate(SEED)
    finally:
        print('seconds',time.monotonic()-start)
    sys.exit(0 if success else 1)
