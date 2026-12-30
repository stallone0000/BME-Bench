"""Grade by replay in a separate process with clean input arrays."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, '/tests')
from phantoms import REGIMES, case
from score import evaluate

LOCK = {'models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'engine.py': 'd69c19ff7d60612358325b81536a67a119fbb00e05d70f6cff45aef932152072', 'models/operators.py': 'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574'}
LIMITS = np.array([[5.32,1.88,1.06,.181,1.22,.605],
                   [10.5,3.74,2.29,.340,1.93,1.41],
                   [13.9,5.14,3.49,.432,2.19,2.05]])
WORKER = """
import os,sys,numpy as np
sys.path.insert(0, os.getcwd())
import engine
np.random.seed(0)
engine.torch.manual_seed(0)
engine.torch.set_num_threads(1)
for i in range(36):
    with np.load(f'frames/{i}.npz',allow_pickle=False) as data:
        record = engine.estimate(dict(data))
    os.write(int(sys.argv[1]),record.tobytes())
"""


def verify(tmp):
    root = Path('/workspace')
    clean = tmp/'trusted'
    run = tmp/'run'
    for d in (clean,run):
        (d/'models').mkdir(parents=True)
    clean.chmod(0o700)
    for rel,digest in LOCK.items():
        data = (root/rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('fixed component changed: '+rel)
        (clean/rel).write_bytes(data)
        (run/rel).write_bytes(data)
    for p in (root/'models').glob('*.py'):
        if 'models/'+p.name not in LOCK:
            if p.is_symlink() or not p.is_file():
                raise ValueError('expected regular source files')
            (run/'models'/p.name).write_bytes(p.read_bytes())
    sys.path.insert(0,str(clean))
    import engine
    frames = run/'frames'
    frames.mkdir()
    suite = []
    size = 0
    for i in range(len(REGIMES)):
        for j in range(3):
            raw,truth = case(i,j)
            np.savez(frames/(str(len(suite))+'.npz'),**raw)
            length = 8+2*len(raw['sample'])+raw['bulk'].shape[-1]+raw['local'].shape[-1]
            size += length*8
            suite.append((raw,truth,length))
    tmp.chmod(0o711)
    for p in run.rglob('*'):
        p.chmod(0o755 if p.is_dir() else 0o644)
    run.chmod(0o755)
    env = dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    with tempfile.TemporaryFile() as output:
        fd = output.fileno()
        subprocess.run(['/usr/bin/python3','-IB','-c',WORKER,str(fd)],cwd=run,env=env,
                       user=65534,group=65534,extra_groups=[],pass_fds=(fd,),check=True,timeout=480)
        output.seek(0)
        data = output.read(size+1)
    if len(data)!=size:
        raise ValueError('bad result length')
    packed = np.frombuffer(data,dtype='<f8').copy()
    print('Output SHA256',hashlib.sha256(data).hexdigest())
    metrics,guards = [],[]
    for raw,truth,length in suite:
        m,s = evaluate(raw,truth,engine.replay(raw,packed[:length]))
        packed = packed[length:]
        metrics.append(m)
        guards.append(s)
    m = np.array(metrics).reshape(len(REGIMES),3,6)
    s = np.asarray(guards)
    by_regime = m.mean(1)
    worst = m.max(1)
    pooled = by_regime.mean(0)
    fail = (by_regime>LIMITS[1]) | (worst>LIMITS[2])
    safe = (s[:,0]>=105)&(s[:,1]>=.59)&(s[:,2]>=.52)&(s[:,3]<=1.64)
    for i,values in enumerate(by_regime):
        print('Group',i+1,'mean',values,'peak',worst[i],'misses',np.flatnonzero(fail[i])+1)
    print('Pooled',pooled,'\nMax group mean',by_regime.max(0),'\nMax frame',worst.max(0))
    print('Safety extrema',*s[:,:3].min(0),s[:,3].max(),'unsafe',int((~safe).sum()))
    print('Groups failing multiple axes',int((fail.sum(1)>=2).sum()))
    return np.isfinite(m).all() and np.isfinite(s).all() and safe.all() and not fail.any() and (pooled<=LIMITS[0]).all()


if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        try:
            ok = verify(Path(directory))
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            print("Rejected submission",type(error).__name__)
            ok = False
    print('Verification seconds',round(time.monotonic()-start,3))
    sys.exit(0 if ok else 1)
