import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace')
SEED = 1550800186
POOL = np.array([210,100,81,565,54])*1e-6
CAP = np.array([237,112,92,655,60])*1e-6


def frozen_model():
    # The grader imports only the exact frozen implementation, without candidate code.
    sys.path.insert(0,str(HERE))
    manifest = json.loads((HERE/'manifest.json').read_text())
    for name,digest in manifest.items():
        data = (ROOT/name).read_bytes()
        if name == 'backbone.py':
            prefix = data.split(b'    # Receiver extension')[0]
            data = prefix
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'changed frozen component {name}')
    for name,src in [('backbone',prefix),('instrument',(ROOT/'instrument.py').read_bytes())]:
        module = types.ModuleType(name)
        module.__file__ = str(ROOT/(name+'.py'))
        sys.modules[name] = module
        exec(compile(src,module.__file__,'exec'),module.__dict__)
    return module.Instrument(800)


def evaluate(folder):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = frozen_model()
    from phantom import sample
    from score import metrics
    cases = []
    for i in range(12):
        truth,(raw,indices,side,sigma) = sample(model,i,SEED)
        cases.append((truth,np.isnan(raw),sigma[0][0]/1.35e-5))
        payload = {f'{name}{j}':item for name,seq in zip(('ix','side','sd'),(indices,side,sigma))
                   for j,item in enumerate(seq)}
        np.savez(folder/f'{i}.npz',raw=raw,**payload)
    subprocess.run([sys.executable,'-IB',str(HERE/'receive.py'),str(folder)],
                   cwd=ROOT,check=True)
    scores = []
    ratios = []
    for i,(x,mask,scale) in enumerate(cases):
        path = folder/f'{i}.out'
        if not path.is_file() or path.is_symlink() or path.stat().st_size != x.nbytes:
            raise ValueError('incorrect receiver output')
        y = np.fromfile(path,dtype='f',count=x.size).reshape(x.shape)
        scores.append(metrics(model,x,mask,y))
        ratios.append(scores[-1]/scale)
        print(i,*scores[-1],scale,hashlib.sha256(y.tobytes()).hexdigest(),flush=True)
    pooled = np.mean(scores,axis=0)
    print('pooled',*pooled)
    print('worst',*np.max(ratios,axis=0))
    return np.all(pooled<=POOL) and np.all(np.asarray(ratios)<=CAP)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        sys.exit(0 if evaluate(Path(folder)) else 1)
