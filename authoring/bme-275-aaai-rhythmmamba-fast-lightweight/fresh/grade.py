"""Grade complete recordings. Run the two extensions in separate interpreters."""
import hashlib
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from metrics import score
from phantom import PROFILES, T, sample

MARK = b'# --- editable extension ---\n'
FROZEN = {'stem': 'f7a8ba8494d1633fe21b022132647dd20e918987a35328bbb7ccddb4659e891c', 'predictor': 'c99d69e57d92b822de5f5ae6909d093825067970cc29086e23fe535eafdbed8c'}
POOL = np.array([.265,.340,.103,2.10,3.18])
LIMIT = np.array([.328,.421,.126,2.71,4.04])
SEED = 381590271
REPS = 56

WORKER = """
import sys, numpy as np, runpy
function = runpy.run_path(sys.argv[1])[sys.argv[2]]
shape = tuple(map(int,sys.argv[3].split(',')))
target = tuple(map(int,sys.argv[4].split(',')))
size = int(np.prod(shape))*8
pipe = sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    chunk = sys.stdin.buffer.read(size)
    if not chunk:
        break
    x = np.frombuffer(chunk,dtype='<f8').reshape(shape).copy()
    ans = function(x)
    if not isinstance(ans,np.ndarray) or ans.shape != target or ans.dtype.kind != 'f':
        raise ValueError('expected real floating array '+str(target))
    pipe.write(ans.astype('<f8',copy=False).tobytes())
    pipe.flush()
"""


class Stage:
    def __init__(self, name, entry, shape, target):
        path = Path('/workspace')/(name+'.py')
        head,mark,tail = path.read_bytes().partition(MARK)
        assert mark and hashlib.sha256(head+mark).hexdigest() == FROZEN[name], name+' core changed'
        self.core = {}
        exec(compile(head,str(path),'exec'),self.core)
        arg = lambda s: ','.join(map(str,s))
        self.target = target
        self.p = subprocess.Popen([sys.executable,'-IB', '-c',WORKER,str(path),entry,
                                   arg(shape),arg(target)],stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,cwd='/workspace')

    def call(self, x):
        self.p.stdin.write(x.astype('<f8',copy=False).tobytes())
        self.p.stdin.flush()
        data = self.p.stdout.read(int(np.prod(self.target))*8)
        a = np.frombuffer(data,dtype='<f8').reshape(self.target)
        assert np.isfinite(a).all()
        return a

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
        self.p.wait()


def verify(seed):
    workers = []
    start = time.monotonic()
    digest = hashlib.sha256()
    scores = []
    try:
        front = Stage('stem','calibrate',(T,6,4,3),(T,4,4,2))
        workers.append(front)
        head = Stage('predictor','predict',(T,4),(T,2))
        workers.append(head)
        for k in range(len(PROFILES)):
            clips = []
            for j in range(REPS):
                raw, pulse, hr = sample(k,seed,j)
                field = front.call(front.core['encode'](raw))
                assert abs(field[...,0]).max() <= 80
                assert field[...,1].min() >= .001 and field[...,1].max() <= 1
                channels = head.core['process'](*front.core['pool'](field))
                pred = head.call(channels)
                digest.update(field)
                digest.update(pred)
                clips.append(score(pred,pulse,hr))
            scores.append(np.mean(clips,0))
            print("regime",k,*scores[-1],flush=True)
    finally:
        for stage in workers:
            stage.close()
    pooled = np.mean(scores,0)
    print('pooled',*pooled)
    print('worst',*np.max(scores,0))
    print('output_sha256',digest.hexdigest())
    print('seconds',time.monotonic()-start)
    return (pooled<=POOL).all() and (np.array(scores)<=LIMIT).all()


if __name__ == '__main__':
    passed = verify(SEED)
    print('reward',float(passed))
    sys.exit(0 if passed else 1)
