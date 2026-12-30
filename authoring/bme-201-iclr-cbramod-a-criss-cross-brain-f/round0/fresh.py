import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
# The truth path imports only the frozen source, never extension code.
for module, digest in json.loads((root/'frozen.json').read_text()).items():
    path = Path('/workspace')/(module+'.py')
    source = path.read_bytes()
    if module!='bench':
        top,mark,rest = source.partition(b'    # EXTENSION\n')
        source = top+mark
    if hashlib.sha256(source).hexdigest()!=digest:
        raise ValueError('protected source changed')
    obj = types.ModuleType(module)
    sys.modules[module] = obj
    exec(compile(source, str(path), 'exec'),obj.__dict__)

from phantom import CASES, sensor, stimulus, calibrate, record
from metrics import POOL, LIMIT, score


def receive(worker, shape, dtype):
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    payload = worker.stdout.read(size)
    if len(payload)!=size:
        raise ValueError("extension did not complete")
    val = np.frombuffer(payload,dtype=dtype).reshape(shape)
    if not np.isfinite(val).all():
        raise ValueError('nonfinite result')
    return val


def run(worker, index, case):
    rng = np.random.default_rng([1545404190,index])
    seed = int(rng.integers(2**31))
    model = sensor(seed)
    inputs = stimulus(rng,case)
    pilot,mask,readout,basis = inputs
    z, ref = calibrate(model,*inputs)
    a = ref.numpy()
    y,sigma,x,h,bad = record(rng,case,a)
    c,p,_,_,m,s,r,*_ = case
    g,k = len(x)//3,x.shape[1]
    header = [seed,c,p,m,g,len(h),k,s,r,sigma]
    worker.stdin.write(json.dumps(header).encode()+b'\n')
    for arr in [*(t.numpy() for t in inputs),y]:
        worker.stdin.write(arr.tobytes())
    worker.stdin.flush()
    cal = []
    for truth, dtype in [(z.numpy(),'f4'),(a,'f8')]:
        out = receive(worker,truth.shape,dtype)
        ratio = np.linalg.norm(out-truth)/np.linalg.norm(truth)
        if not (ratio<=3e-5):
            raise ValueError('failed sensitivity check')
        cal.append(float(ratio))
    pred = receive(worker,x.shape,'f8')
    nuis = receive(worker,h.shape,'f8')
    values,safe = score(a,basis.numpy(),mask.numpy(),y,sigma,x,h,bad,pred,nuis)
    okay = bool(safe and (values<=LIMIT).all())
    print(json.dumps(dict(case=index,values=values.tolist(),safe=safe,cal=cal,ok=okay)),flush=True)
    return values, okay


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    worker = subprocess.Popen([sys.executable,'-IB',str(root/'worker.py')],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        results = [run(worker,i,case) for i,case in enumerate(CASES)]
        worker.stdin.close()
        if worker.wait(timeout=30):
            raise ValueError('extension failed')
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    mean = np.mean([v for v,_ in results],axis=0)
    passed = all(ok for _,ok in results) and bool((mean<=POOL).all())
    print(json.dumps(dict(pooled=mean.tolist(),passed=passed,seconds=time.monotonic()-start)))
    return int(not passed)


if __name__=='__main__':
    sys.exit(main())
