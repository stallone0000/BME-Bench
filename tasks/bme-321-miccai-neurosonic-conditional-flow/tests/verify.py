import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

sys.path.insert(0, '/tests')
import numpy as np
from phantom import record
from score import errors
from limits import HASHES, POOL, WORST

SEED = 8193
N = 3072
ROOT = Path('/workspace')
MARKER = b'    # EDIT BELOW\n'
WORKER = """
import sys
sys.path.append('/workspace')
import numpy as np
import torch
import bank
torch.set_num_threads(1)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
net = bank.load()
for i in range(12):
    with np.load(f'input{i}.npz', allow_pickle=False) as data:
        p = dict(data)
    w, d = net.model.separate(p)
    x = net.align(p, w, d)
    n = p['eeg'].shape[1]
    with open(f'out{i}', 'wb') as stream:
        for v,shape,lo,hi in [(w,(4,n),-4,4),(d,(n,),-1,1),(x,(4,n),0,1.3)]:
            if (not isinstance(v,np.ndarray) or v.dtype!=np.float64 or
                v.shape!=shape or not np.all((v>=lo)&(v<=hi))):
                raise ValueError('invalid estimate')
            stream.write(v.tobytes())
"""


def trusted():
    # Execute only the published, hashed inference code in the scoring process.
    for name, expected in HASHES.items():
        file = ROOT/name
        content = file.read_bytes()
        if name in ('model.py','transport.py'):
            prefix, marker, rest = content.partition(MARKER)
            content = prefix+marker
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError('frozen asset changed: '+name)
        if name.endswith('.py'):
            key = file.stem
            mod = types.ModuleType(key)
            mod.__file__ = str(file)
            sys.modules[key] = mod
            exec(compile(content,str(file),'exec'),mod.__dict__)
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    import bank
    return bank,bank.load()


def main():
    start = time.monotonic()
    cases = [record(SEED,i,N) for i in range(12)]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i,(p,_,_) in enumerate(cases):
            np.savez(folder/f'input{i}.npz',**p)
        os.chown(tmp,65534,65534)
        subprocess.run([sys.executable,'-IB','-c',WORKER],cwd=tmp,check=True,
                       user=65534,group=65534,extra_groups=[],env={
                           'PATH':'/usr/bin:/bin','HOME':tmp,
                           'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2',
                           'MKL_NUM_THREADS':'2','TORCH_NUM_THREADS':'2'})
        bank,net = trusted()
        rows=[]
        for i,(p,g,d) in enumerate(cases):
            path = folder/f'out{i}'
            if not path.is_file() or path.is_symlink() or path.stat().st_size!=9*N*8:
                raise ValueError('missing or malformed result')
            data=np.fromfile(path,dtype=np.float64).reshape(9,N)
            w,m,x=data[:4],data[4],data[5:]
            if not (np.isfinite(data).all() and abs(w).max()<=4 and
                    abs(m).max()<=1 and x.min()>=0 and x.max()<=1.3):
                raise ValueError('invalid signal range')
            y = bank.render(net,x,p['noise'])
            rows.append(errors(g,y,d,m))
            print('case',i,*rows[-1],flush=True)
    pool = np.mean(rows,0)
    worst = np.max(rows,0)
    print('pool',*pool)
    print('worst',*worst)
    print('elapsed',time.monotonic()-start)
    return int(not (np.all(pool<=POOL) and np.all(worst<=WORST)))


if __name__=='__main__':
    sys.exit(main())
