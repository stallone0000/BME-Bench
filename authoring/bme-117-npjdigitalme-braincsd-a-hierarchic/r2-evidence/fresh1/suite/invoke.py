import os, sys, pickle, functools, hashlib
from pathlib import Path
import numpy as np
import torch

out = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
sys.path.insert(0,'/workspace')
import acquisition
from Connect_gen import Conn_gen
from Connect_gen_f import generator

def trace(cls, name):
    original = getattr(cls,name)
    @functools.wraps(original)
    def measured(self,*args,**kwargs):
        calls.append(name)
        return original(self,*args,**kwargs)
    setattr(cls,name,measured)

assert issubclass(generator,torch.nn.Module)
for cls,name in [(Conn_gen,'coff'),(Conn_gen,'batch_corrcoef'),(generator,'forward')]:
    trace(cls,name)

def digest():
    return hashlib.sha256(pickle.dumps((signal,scan),protocol=5)).digest()

while True:
    try:
        signal,scan = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    for arr in [signal,*scan.values()]:
        arr.flags.writeable = False
    before = digest()
    calls = []
    results = acquisition.reconstruct(signal,scan)
    assert digest()==before, 'modified scan'
    assert 'coff' in calls and calls.count('batch_corrcoef')>=2 and 'forward' in calls, 'missing stages'
    for j,a in enumerate(results):
        assert isinstance(a,np.ndarray) and a.dtype==np.float64 and a.shape==((6,160,160) if j else (200,160)), 'schema'
        out.write(np.asarray(a).tobytes())
    out.flush()
