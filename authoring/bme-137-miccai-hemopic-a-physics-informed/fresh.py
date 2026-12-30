import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import score, NAMES
from phantom import make
from limits import POOL, CAPS

SEED = 465219721
BATCHES = 5
WORK = Path('/workspace')
FIXED = {
    'models/models_tracer.py': '9b7b6b03fd8f3c492637d4ce62d7b4294ecfcd564d8ecb592ab16663b05c29f7',
    'models/models_windkessel.py': 'decb2abea31600962f2e9c85984ba5a88820cf66d2c0bd4c65dd6cf152572cd2',
    'pipeline.py': '057ddd9dde9640bae7dff22ba8705dc4489bc093d1cab32d0b6493e91ef2493d',
}
EDIT = {
    'core/preprocessing.py': '640908a7b02eeb10a4cbf78b869c53eb704ee4983acf3d6839eb3d1768a477bf',
    'core/roi_fit.py': '3a63b2826597bf154115ac359bfb4cbd85c796eb529b5bdc06cacd7f72fe0498',
}

WORKER = """
import sys, numpy as np
sys.path.insert(0,'.')
from pipeline import report
with np.load('inputs.npz', allow_pickle=False) as f:
    output = report(dict(f))
with open('out/arrays','wb') as f:
    for name,shape in zip(['arterial','parameters','states','maps'],shapes):
        x = output[name]
        if x.dtype != np.float64 or x.shape != shape:
            raise ValueError(name)
        f.write(x.tobytes())
"""


def case(i):
    group, j = divmod(i, BATCHES)
    data, truth = make(SEED+j,group)
    sizes = [v.shape for v in truth]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key in [*FIXED,*EDIT]:
            dst = root/key
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(WORK/key,dst)
            dst.chmod(0o644)
        np.savez(root/'inputs.npz',**data)
        (root/'inputs.npz').chmod(0o644)
        (root/'out').mkdir()
        os.chown(root/'out',65534,65534)
        root.chmod(0o755)
        subprocess.run(['/usr/bin/python3','-IB','-c',f'shapes={sizes!r}\n'+WORKER],
                       cwd=tmp, check=True, user=65534, group=65534, extra_groups=[],
                       env={'PATH':'/usr/bin:/bin','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                            'HOME':str(root/'out'),'MKL_NUM_THREADS':'1'})
        path = root/'out/arrays'
        if path.is_symlink() or not path.is_file() or path.stat().st_size != sum(v.nbytes for v in truth):
            raise ValueError('output size')
        with path.open('rb') as f:
            out = {name: np.fromfile(f,dtype=np.float64,count=v.size).reshape(v.shape)
                   for name,v in zip(['arterial','parameters','states','maps'],truth)}
        result = score(data,truth,out)
        if not np.isfinite(result).all():
            raise ValueError('invalid scores')
        return result, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    for name,digest in {**FIXED,**EDIT}.items():
        path = WORK/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('missing regular source '+name)
        same = hashlib.sha256(path.read_bytes()).hexdigest()==digest
        if same != (name in FIXED):
            print('module contract failed',name)
            return False
    print('axes',*NAMES,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows = []
        batches = pool.map(case,range(12*BATCHES))
        for i in range(12):
            scores, hashes = zip(*(next(batches) for _ in range(BATCHES)))
            values = np.mean(scores,axis=0)
            digest = hashlib.sha256(''.join(hashes).encode()).hexdigest()
            print('case',i+1,*values,digest,flush=True)
            rows.append(values)
    values = np.stack(rows)
    pooled = values.mean(0)
    print('pooled',*pooled)
    print('failed pooled',np.flatnonzero(pooled>POOL).tolist())
    print('failed cases',np.argwhere(values>CAPS).tolist())
    print('elapsed',time.monotonic()-start)
    return np.all(pooled<=POOL) and np.all(values<=CAPS)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
