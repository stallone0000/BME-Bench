import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from phantom import trial

ROOT = Path(__file__).parent
W = Path('/workspace')
REPS = 12
POOL = np.array([.95,1.73,1.89,5.52,.622])
CAP = np.array([1.343,2.27,2.49,8.15,.89])
SEED = 390612701

def metrics(times,p,true,y):
    err = p-y
    transfer = y.min(axis=1) >= .04
    share = p[:,0]/p.sum(1).clip(.01)-y[:,0]/y.sum(1)
    return np.array([np.mean(abs(times-true)),np.mean(abs(err))*100,
                     np.sqrt(np.mean(err.sum(1)**2))*100,
                     np.sqrt(np.mean(share[transfer]**2))*100,
                     np.mean(abs(np.diff(err,axis=0)))*100])


def grade():
    start = time.monotonic()
    manifest = json.loads((ROOT/'manifest.json').read_text())
    with tempfile.TemporaryDirectory() as path:
        dest = Path(path)
        for name, digest in manifest.items():
            data = (W/name).read_bytes()
            fixed = data
            if name in ('frames.py','gait.py'):
                marker = b'def synchronize(' if name=='frames.py' else b'def reconstruct('
                fixed, sep, rest = data.partition(marker)
                if not sep or hashlib.sha256(rest).hexdigest() == manifest[name]['starter']:
                    raise ValueError('Missing implementation in '+name)
                digest = digest['fixed']
            if hashlib.sha256(fixed).hexdigest() != digest:
                raise ValueError('Modified instrument '+name)
            (dest/name).write_bytes(data)
        (dest/'worker.py').write_bytes((ROOT/'worker.py').read_bytes())
        cases = [trial(SEED,i,j) for i in range(12) for j in range(REPS)]
        with open(dest/'inputs','wb') as f:
            for inputs,_ in cases:
                for a in inputs:
                    f.write(a.astype('<f8').tobytes())
        os.chmod(path,0o755)
        os.chmod(dest/'inputs',0o644)
        for f in dest.glob('*.py'):
            f.chmod(0o644)
        (dest/'source.npy').chmod(0o644)
        env = dict(PATH=os.defpath, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', TORCH_NUM_THREADS='2', HOME='/tmp')
        with open(dest/'output','wb') as stream:
            subprocess.run([sys.executable,'-I','worker.py',str(len(cases))], cwd=dest,
                           check=True, stdout=stream, timeout=530, env=env,
                           user=65534,group=65534,extra_groups=[])
        size = len(cases)*2*2048*2
        if (dest/'output').stat().st_size != size*8:
            raise ValueError('Output length')
        output = np.fromfile(dest/'output','<f8').reshape(len(cases),2,2048,2)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite output')
    times = output[:,0]
    speed = np.diff(times,axis=1)
    if abs(times-np.arange(2048)[:,None]).max()>25 or speed.min()<.75 or speed.max()>1.25:
        raise ValueError("Invalid time map")
    p = output[:,1]
    total = p.sum(-1)
    valid = p.min() >= -1e-7 and total.min() >= .45 and total.max() <= 1.65
    scores = np.array([metrics(*result,*labels) for result,(_,labels) in zip(output,cases)])
    regimes = scores.reshape(12,REPS,5).mean(1)
    pooled = regimes.mean(0)
    print(json.dumps(dict(metrics=regimes.tolist(), pooled=pooled.tolist(), valid=bool(valid),
                         bounds=[p.min(),total.min(),total.max()],
                         digest=hashlib.sha256(output.tobytes()).hexdigest(),
                         elapsed=time.monotonic()-start,
                         peak=open('/sys/fs/cgroup/memory.peak').read().strip() if os.path.exists('/sys/fs/cgroup/memory.peak') else None)))
    return valid and (pooled<=POOL).all() and (regimes<=CAP).all()

if __name__ == '__main__':
    sys.exit(0 if grade() else 1)
