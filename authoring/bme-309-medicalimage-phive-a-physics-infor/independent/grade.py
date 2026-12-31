from pathlib import Path
import sys
import shutil
import hashlib
import subprocess
import tempfile
import time
import os
import signal

import numpy as np

sys.path[:0] = ['/tests','/workspace']
base = Path('/workspace')
FIXED = {'core.py': '619db86ab006e582a82bcdbe5c68701690dcff8dc5c0573ad15fe3413f02fd99', 'interface.py': '3591f9a69fb950dd63d69182485b62b5fdb7eef40370d493d268aff2fba945ed'}
for name, digest in FIXED.items():
    path = base/name
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('changed fixed file '+name)

from phantom import PANELS, regime
from metrics import metrics
import torch
torch.set_num_threads(1)

SEED = 116755172607286
POOLED = np.array([0.0487, 0.06, 0.258, 0.295, 0.329, 0.026])
WORST = np.array([0.053, 0.066, 0.288, 0.358, 0.381, 0.0284])


def evaluate(worker):
    scores = []
    for i in range(len(PANELS)):
        patches = []
        for args, truth in regime(SEED,i):
            n = len(args[0])
            worker.stdin.write(n.to_bytes(4,'little'))
            for x in args:
                worker.stdin.write(x.astype('<f8',copy=False).tobytes())
            worker.stdin.flush()
            count = int.from_bytes(worker.stdout.read(1),'little')
            if not 1 <= count <= 5:
                raise ValueError('missing or invalid prediction')
            buf = worker.stdout.read(count*n*32*8)
            pred = np.frombuffer(buf,'<f8').reshape(count,n,32)
            patches.append(metrics(pred,truth,args[-1]))
        scores.append(np.mean(patches,axis=0))
        print('panel',i+1,*scores[-1].tolist(),flush=True)
    worker.stdin.close()
    if worker.wait(timeout=10):
        raise RuntimeError('worker did not exit cleanly')
    pooled, worst = np.mean(scores,axis=0),np.max(scores,axis=0)
    print('pooled',*pooled.tolist())
    print('worst',*worst.tolist())
    return (pooled <= POOLED).all() and (worst <= WORST).all()


def main():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in ('core.py','interface.py','Model.py','engine.py'):
            src = base/name
            if src.is_symlink() or not src.is_file():
                raise ValueError(name)
            shutil.copyfile(src,root/name)
            (root/name).chmod(0o644)
        shutil.copyfile('/tests/worker.py',root/'worker.py')
        (root/'worker.py').chmod(0o644)
        root.chmod(0o755)
        p = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                             user=65534,group=65534,extra_groups=[],start_new_session=True,
                             env={**os.environ,'HOME':'/tmp'})
        try:
            return evaluate(p)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()


if __name__ == '__main__':
    start = time.monotonic()
    ok = main()
    print('elapsed',time.monotonic()-start)
    raise SystemExit(0 if ok else 1)
