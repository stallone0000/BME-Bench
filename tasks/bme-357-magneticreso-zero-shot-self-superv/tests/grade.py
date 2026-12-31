"""Only the fixed reconstruction path runs in the scoring process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.append(str(here))
from scans import scan, CONFIG
from measure import measures
sys.path.append(str(Path.cwd()))
from recon.pipeline import reconstruct

POOLED = np.array([.111,.39,.036,.059,1.04])
WORST = np.array([.132,.449,.041,.074,1.10])


def grade(seed):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    # Keep the validation targets and scoring state separate from plug-ins.
    child = subprocess.Popen([sys.executable,'-IB',"-c",(here/"worker.py").read_text()],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                             user=65534,group=65534,extra_groups=[],env={
                             **os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HOME':'/tmp','PYTHONHASHSEED':'0'})
    def compute(*arrays):
        child.stdin.write(b'X'+b''.join(np.asarray(a).tobytes() for a in arrays))
        child.stdin.flush()
        p = np.frombuffer(child.stdout.read(96),dtype='float64').reshape(4,3)
        bank = np.frombuffer(child.stdout.read(3*8*36*36*8),dtype='complex64').reshape(3,8,36,36).copy()
        if not np.isfinite(p).all() or p[0].any() or (abs(p)>[3,3,1.5]).any() or not np.isfinite(bank).all():
            raise ValueError("nonphysical features")
        return p,bank
    scores = []
    try:
        for i in range(len(CONFIG)):
            group = []
            for repeat in range(2):
                inputs, truth = scan(i,seed+repeat)
                result = reconstruct(*inputs,compute=compute)
                if not np.isfinite(result[0]).all() or np.max(abs(result[0])) > 1.6:
                    raise ValueError('image range')
                group.append(measures(result,inputs,truth))
            scores.append(np.mean(group,0))
            print('regime',i+1,json.dumps(scores[-1].tolist()),flush=True)
        child.stdin.close()
        if child.wait(timeout=15) or child.stdout.read(1):
            raise ValueError("worker exit")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    pooled = np.mean(scores,0)
    worst = np.max(scores,0)
    print('pooled', json.dumps(pooled.tolist()))
    print('worst', json.dumps(worst.tolist()))
    print('seconds',round(time.monotonic()-start,3))
    return (pooled<=POOLED).all() and (worst<=WORST).all()


if __name__ == '__main__':
    sys.exit(0 if grade(1357) else 1)
