from pathlib import Path
import hashlib
import io
import json
import subprocess
import sys
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from phantom import phantom, REGIMES
from grade import metrics
from limits import CAPS

root = Path('/workspace')
bound = {
    "acquisition.py": "b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5",
    "experts.py": "f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6",
}


def read_array(pipe,shape):
    return np.frombuffer(pipe.read(8*int(np.prod(shape))),dtype=np.float64).reshape(shape)


def evaluate():
    for filename, target in bound.items():
        if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=target:
            raise ValueError('fixed instrument modified')
    sys.path.append(str(root))
    from acquisition import calibrate
    torch.manual_seed(42)
    torch.set_num_threads(1)
    scores=[]
    with subprocess.Popen([sys.executable,'-I','-B',str(here/'worker.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=root) as child:
        try:
            for i in range(len(REGIMES)):
                results=[]
                for j in range(2):
                    y,s,x,reference=phantom(i,j,calibrate)
                    payload=io.BytesIO()
                    np.savez(payload,signal=y,**s)
                    child.stdin.write(payload.tell().to_bytes(8,'little'))
                    child.stdin.write(payload.getbuffer())
                    child.stdin.flush()
                    z=read_array(child.stdout,(200,160))
                    raw=read_array(child.stdout,(6,160,160))
                    c=read_array(child.stdout,(6,160,160))
                    repeat=read_array(child.stdout,(6,160,160))
                    results.append(metrics(x,s,z,raw,c,repeat,reference))
                scores.append(np.sqrt(np.mean(np.square(results),axis=0)))
            child.stdin.close()
            if child.wait(timeout=10)!=0:
                raise RuntimeError('model exited unsuccessfully')
        finally:
            if child.poll() is None:
                child.kill()
    scores.append(np.sqrt(np.mean(np.square(scores),axis=0)))
    return np.array(scores)


if __name__=='__main__':
    start=time.monotonic()
    scores=evaluate()
    passed=scores<=np.asarray(CAPS)
    print(json.dumps(dict(scores=scores.tolist(),passed=passed.tolist(),
                          seconds=round(time.monotonic()-start,3))),flush=True)
    if not passed.all():
        sys.exit(1)
