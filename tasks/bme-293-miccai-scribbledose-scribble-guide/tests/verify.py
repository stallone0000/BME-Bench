import hashlib
import math
from pathlib import Path
import pickle
import subprocess
import sys
import time
import types

import numpy as np

root = Path(__file__).resolve().parent
sys.path.append(str(root))
from phantom import make, profiles
from metrics import score

digests = {'prototype': 'd359f72cf2dc48bff67db669c797f27877245fe97b3da583dd0c2889670d9f8d', 'guidance': 'a265a8daa8b195866f786129bf2214cc1e0ff121eac0c370f6abbf8ebed804cc', 'boundary': '1dd459e00661a60b73aeb3d2e3174d3da1bc43308dffa6bfebd75de861e459a9', 'engine': 'b4b2ef150770df1e8f027a45ab078ade66516459b5247b30332daaf112a7a31d'}
pooled = np.array([.073,.035,.0318,.151,.67])
local = np.array([.101,.051,.038,.248,.725])
seed = 47382
count = 16


def frozen(name):
    raw = Path('/workspace', name+'.py').read_bytes()
    fixed = raw.split(b'# Editable extension\n')[0] if name in ('prototype','guidance') else raw
    if hashlib.sha256(fixed).hexdigest()!=digests[name]:
        raise ValueError('Modified fixed source '+name)
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(fixed,name+'.py','exec'),module.__dict__)
    return module


def evaluate(child):
    def remote(fn):
        def call(*args):
            pickle.dump((fn,args),child.stdin,protocol=5)
            child.stdin.flush()
            def receive():
                line=child.stdout.readline(100)
                if not line.endswith(b'\n'):
                    raise ValueError('Worker stopped in '+fn)
                shape=tuple(map(int,line.split()))
                if len(shape) not in (3,4) or min(shape)<1 or math.prod(shape)>32*args[0].size:
                    raise ValueError('Output dimensions')
                data=child.stdout.read(math.prod(shape)*4)
                return np.frombuffer(data,np.float32).reshape(shape)
            return (receive(),receive()) if fn=='decode' else receive()
        return call

    proto=frozen('prototype')
    proto.encode=remote('encode')
    proto.refine=remote('refine')
    frozen('guidance').decode=remote('decode')
    frozen('boundary')
    predict=frozen('engine').predict
    results=[]
    stats=[]
    for i in range(len(profiles)):
        row=[]
        for j in range(count):
            inputs,truth=make(seed,i,j)
            p,d=predict(*inputs)
            row.append(score(p,d,truth,inputs[1]))
            t,o=truth
            stats.append([d.max(),d[o].mean(),np.percentile(d[t].astype(float),5),
                          d[t].mean(dtype=float)-d[o].mean(dtype=float)])
        results.append(np.mean(row,axis=0))
        print('regime',i,results[-1],np.flatnonzero(results[-1]>local),flush=True)
    data=np.array(results)
    mean=data.mean(0)
    print('pooled', mean,'worst',data.max(0))
    print('pooled margins',1-mean/pooled,'worst margins',1-data.max(0)/local)
    print('case extremes',np.max(stats,0)[:2],np.min(stats,0)[2:])
    print('fail counts',np.sum(data>local,0),'regimes',np.sum(np.any(data>local,1)))
    print('digest',hashlib.sha256(np.array([*np.ravel(data),*np.ravel(stats)]).tobytes()).hexdigest())
    return np.all(mean<=pooled) and np.all(data<=local)


if __name__=='__main__':
    start=time.monotonic()
    proc=subprocess.Popen([sys.executable,'-I','-B',str(root/'worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='/workspace')
    try:
        ok=evaluate(proc)
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait()
    print('elapsed',time.monotonic()-start)
    sys.exit(0 if ok else 1)
