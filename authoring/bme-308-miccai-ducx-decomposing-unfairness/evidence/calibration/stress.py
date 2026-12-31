import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np

workspace = Path('/workspace')
assert hashlib.sha256((workspace/'trajectory.py').read_bytes()).hexdigest() == '1137563f21bf84faa7038e97c55b81b24a1bd0a7ddd4d40162dd42af04a7d31d'
sys.path.extend(['/tests','/workspace'])
from cohort import cohort,SITES
from scoring import losses

SEED = 410729353
POOL = np.array([.410, .330, .0377, .0675, .043, .034])
WORST = np.array([.472, .365, .0436, .0785, .054, .0417])

def main():
    start = time.monotonic()
    digest = hashlib.sha256()
    rows = []
    for i in range(len(SITES)):
        pilot,target,keys = cohort(SEED,i)
        with tempfile.TemporaryDirectory() as tmp:
            a,b,c = (Path(tmp)/s for s in ('cal.npz','batch.npz','result.npz'))
            np.savez(a,**pilot)
            np.savez(b,**target)
            subprocess.run([sys.executable,'-I','-B','/tests/worker.py',a,b,c],
                           check=True,cwd=workspace)
            with np.load(c,allow_pickle=False) as data:
                out = dict(data)
            for key in sorted(out):
                digest.update(out[key].tobytes())
            values = losses(target,keys,out.pop('weights'),out)
            rows.append(values)
            print('regime',i,*values,flush=True)
    pooled = np.mean(rows,0)
    worst = np.max(rows,0)
    print('mean',*pooled)
    print('max',*worst)
    print('digest',digest.hexdigest())
    print('elapsed',round(time.monotonic()-start,3))
    return bool((pooled<=POOL).all() and (worst<=WORST).all())

if __name__ == '__main__':
    sys.exit(0 if main() else 1)
