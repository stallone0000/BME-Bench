import hashlib
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from metrics import errors, fc_matrix, f1_edges
from phantom import subject, REGIMES

DIGESTS = {
    'model':'c6ad96e7f7261600d09ee9682f0d3be651726e3cdca0b6a9d70978eb2ce3ad49',
    'spectral':'06d4091a11bb52f72e3976db50ae3faff90f8364b581e48ac9910c54d2ddf5ba'
}
SEED = 64372991
REPEATS = 5
POOL = np.array([.107,.01335,.0139,.024,.0625])
WORST = np.array([.126,.01725,.01825,.0275,.073])


def atlas():
    for name,h in DIGESTS.items():
        frozen = Path('/workspace',name+'.py').read_bytes().split(b'    # EDIT BELOW\n')[0]
        if hashlib.sha256(frozen).hexdigest()!=h:
            raise ValueError('fixed code changed: '+name)
        if name=='model':
            ns = {}
            exec(frozen,ns)
    return ns['Decoder']()


def verify(proc):
    start = time.monotonic()
    torch.set_num_threads(2)
    decoder = atlas()
    rows = []
    digest = hashlib.sha256()
    for i,regime in enumerate(REGIMES):
        scores = []
        f1 = []
        for j in range(REPEATS):
            args = subject(np.random.default_rng([SEED,i,j]),regime,decoder)
            proc.stdin.write(b'X')
            for a in args[:-1]:
                proc.stdin.write(a.tobytes())
            proc.stdin.flush()
            raw = proc.stdout.read(420*16*4)
            digest.update(raw)
            x = np.frombuffer(raw,np.float32).reshape(420,2,8).copy()
            if not np.isfinite(x).all() or np.max(np.abs(x))>6:
                raise ValueError('invalid latent drive')
            y = decoder(*torch.from_numpy(x).unbind(1)).numpy()
            if not np.isfinite(y).all() or np.abs(y).max()>12:
                raise ValueError('invalid BOLD')
            if min(y.std(1).min(),y.reshape(7,60,32).std(1).min())<1e-6:
                raise ValueError('degenerate BOLD')
            row = errors(y,args[-1])
            if not np.isfinite(row).all():
                raise ValueError('undefined metric')
            scores.append(row)
            f1.append(f1_edges(fc_matrix(y),fc_matrix(args[-1]),.25))
        rows.append(np.mean(scores,0))
        print(regime,*rows[-1], 'fail', *(rows[-1]>WORST).astype(int),
              'F1',np.mean(f1),flush=True)
    pooled, worst = np.mean(rows,0), np.max(rows,0)
    print('pooled',*pooled)
    print('worst',*worst)
    print('digest',digest.hexdigest(),'elapsed',round(time.monotonic()-start,2))
    return bool((pooled<=POOL).all() and (worst<=WORST).all())


if __name__=='__main__':
    with subprocess.Popen([sys.executable,'-I','-B',str(HERE/'worker.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
        try:
            ok = verify(worker)
        finally:
            worker.stdin.close()
            worker.wait(timeout=12)
    sys.exit(0 if ok and worker.returncode==0 else 1)
