import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

tests = Path(__file__).resolve().parent
work = Path('/workspace')
sys.path.insert(0,str(tests))
from metrics import metrics
from pins import fixed

for name,digest in fixed.items():
    if hashlib.sha256((work/name).read_bytes()).hexdigest()!=digest:
        raise ValueError(f'{name} must remain unchanged')

sys.path.insert(1,str(work))
from phantom import phantom

SEED = 345
CASES = 60
POOL = np.array([.164,.194,2.26,.0219,.0256,.005])
WORST = np.array([.182,.220,2.58,.0265,.0363,.014])


def evaluate(proc,reply):
    regimes = []
    for i in range(12):
        rows = []
        for j in range(CASES):
            scan,p,c = phantom(np.random.default_rng([SEED,i,j]),i)
            proc.stdin.write((json.dumps({k:(a.shape,a.dtype.str) for k,a in scan.items()})+'\n').encode())
            for data in scan.values():
                proc.stdin.write(data.tobytes())
            proc.stdin.flush()
            def read(shape):
                data = reply.read(int(np.prod(shape))*8)
                return np.frombuffer(data,dtype='<f8').reshape(shape)
            out = read((len(p),len(p))),read(c.shape)
            rows.append(metrics(out,p,c))
        regimes.append(np.mean(rows,axis=0))
        print('family',i,*regimes[-1],flush=True)
    pooled = np.mean(regimes,axis=0)
    worst = np.max(regimes,axis=0)
    print('pooled',*pooled)
    print('worst',*worst)
    return bool(np.all(pooled<=POOL) and np.all(worst<=WORST))


def run():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        for path in work.glob('*.py'):
            shutil.copyfile(path,Path(directory)/path.name)
        r,w = os.pipe()
        with os.fdopen(r,'rb') as reply, subprocess.Popen(
            [sys.executable,'-IB',str(tests/'worker.py'),directory,str(w)],
            stdin=subprocess.PIPE,pass_fds=(w,),cwd=directory) as worker:
            os.close(w)
            try:
                passed = evaluate(worker,reply)
                worker.stdin.close()
                assert worker.wait(timeout=10)==0
            finally:
                if worker.poll() is None:
                    worker.kill()
    print('seconds',time.monotonic()-start)
    return passed

if __name__ == '__main__':
    sys.exit(0 if run() else 1)
