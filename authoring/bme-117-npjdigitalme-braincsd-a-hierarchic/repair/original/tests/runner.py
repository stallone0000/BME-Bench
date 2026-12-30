import os, sys, hashlib, functools
from pathlib import Path
import numpy as np
import torch
root=Path('/workspace')
sys.path.insert(0,str(root))
import acquisition, Connect_gen, Connect_gen_f
from Connect_gen import Conn_gen
from Connect_gen_f import generator
assert issubclass(generator,torch.nn.Module)
for module in (Connect_gen,Connect_gen_f):
    assert Path(module.__file__).resolve()==root/(module.__name__+'.py')
calls=[]
def watch(cls,name):
    method=getattr(cls,name)
    @functools.wraps(method)
    def record(*args,**kwargs):
        calls.append(name)
        return method(*args,**kwargs)
    setattr(cls,name,record)
for cls,name in [(Conn_gen,'coff'),(Conn_gen,'batch_corrcoef'),(generator,'forward')]:
    watch(cls,name)
def fingerprint(data):
    return [(k,a.shape,a.dtype,hashlib.sha256(a.tobytes()).digest()) for k,a in data.items()]
folder=Path(sys.argv[1])
for line in sys.stdin:
    with np.load(folder/'in.npz',allow_pickle=False) as f:
        scan=dict(f)
    y=scan.pop('signal')
    before=fingerprint(scan)+fingerprint({'signal':y})
    calls.clear()
    out=acquisition.reconstruct(y,scan)
    assert calls.count('coff') and calls.count('batch_corrcoef')>=2 and calls.count('forward')
    assert before==fingerprint(scan)+fingerprint({'signal':y}), 'modified inputs'
    for a,shape in zip(out,[(200,160)]+[(6,160,160)]*3):
        assert isinstance(a,np.ndarray) and a.dtype==np.float64 and a.shape==shape,'schema'
    np.savez(folder/'out.npz',*out)
    os.write(int(sys.argv[2]),b'1')
