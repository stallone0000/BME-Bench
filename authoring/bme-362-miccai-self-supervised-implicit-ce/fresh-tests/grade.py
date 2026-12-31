import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

here = Path(__file__).resolve().parent
ws = Path('/workspace')
sys.path.insert(0, str(here))
from phantom import case, REGIMES

# Load only the two frozen physical operators from the workspace.
for name, digest in {
    'modules': '2a2431029856ebd72fe201323b5b1282c1e61b2cd926f9440f8108b27ef1829d',
    'interpolate': '4408e2c89f33edfea5f93817af999bca22dc82fcba74fc5e373dfc037f5b100f',
}.items():
    from types import ModuleType
    source = (ws/(name+'.py')).read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise RuntimeError('changed physical operator')
    mod = ModuleType(name)
    mod.__file__ = str(ws/(name+'.py'))
    sys.modules[name] = mod
    exec(compile(source,mod.__file__,'exec'),mod.__dict__)
from metric import assess

REPEATS = 3
POOL = np.array([3.09,3.70,4.50,3.54,3.84,2.41])
CAP = np.array([3.71,4.41,6.25,4.28,5.06,2.98])
KEYS = ('raw','valid','m0','offsets','navigator','calibration','sigma')


def evaluate(seed):
    scores = []
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for i in range(len(REGIMES)):
            for j in range(REPEATS):
                scan,_ = case(seed,i,j)
                np.savez(folder/f'in-{i:02}-{j}.npz', **dict(zip(KEYS,scan)))
        subprocess.run([sys.executable,'-I','-B',str(here/'worker.py'),temp],
                       cwd=ws,check=True)
        fingerprint = hashlib.sha256()
        for i in range(len(REGIMES)):
            row = []
            for j in range(REPEATS):
                scan,truth = case(seed,i,j)
                out = []
                for key, ref in zip('pt',truth):
                    path = folder/f'{key}in-{i:02}-{j}'
                    if path.stat().st_size != ref.size*8:
                        raise ValueError('output size')
                    buf = path.read_bytes()
                    fingerprint.update(buf)
                    out.append(np.frombuffer(buf,np.float64).reshape(ref.shape))
                row.append(assess(scan,truth,out))
            scores.append(np.mean(row,axis=0))
    print('digest',fingerprint.hexdigest())
    scores = np.array(scores)
    pooled = scores.mean(0)
    print('scores', np.array2string(scores,precision=8))
    print('pooled',pooled)
    print('worst',scores.max(0))
    print('failures', (scores > CAP).sum(1))
    return bool((pooled <= POOL).all() and (scores <= CAP).all())


if __name__ == '__main__':
    sys.exit(0 if evaluate(4004893560) else 1)
