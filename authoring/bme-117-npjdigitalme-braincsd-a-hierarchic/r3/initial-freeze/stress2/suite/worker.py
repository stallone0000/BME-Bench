import os
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from torch import nn

# Keep model logging separate from the fixed-format response channel.
reply = os.fdopen(os.dup(1), 'wb')
os.dup2(2,1)
sys.path.insert(0,'/workspace')
locked = {'acquisition':'b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5',
          'experts':'f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6'}
def integrity():
    for name,digest in locked.items():
        path = Path('/workspace',name+'.py')
        assert not path.is_symlink() and sha256(path.read_bytes()).hexdigest()==digest
integrity()
import acquisition, experts
for mod in (acquisition,experts):
    assert Path(mod.__file__)==Path('/workspace',mod.__name__+'.py')
calibrate = acquisition.calibrate
reconstruct = acquisition.reconstruct

def snapshot(scan,signal):
    return {k:(v.shape,v.dtype,sha256(v.tobytes()).digest()) for k,v in
            list(scan.items())+[('signal',signal)]}

def run():
    with np.load(sys.argv[1],allow_pickle=False) as data:
        raw = tuple(data['echo'+str(i)] for i in range(5))
        scan = {key:data[key] for key in data if not key.startswith('echo')}
    signal = np.where(scan['valid'],calibrate(raw,scan['network']),0.)
    reply.write(signal.tobytes())
    reply.flush()
    if sys.stdin.buffer.read(1)!=b'!':
        return
    before = snapshot(scan,signal)
    import Connect_gen, Connect_gen_f
    for mod in (Connect_gen,Connect_gen_f):
        assert Path(mod.__file__)==Path('/workspace',mod.__name__+'.py')
    engine,refiner = Connect_gen.Conn_gen,Connect_gen_f.generator
    assert issubclass(refiner,nn.Module)
    calls = []
    def observe(cls,name):
        original = getattr(cls,name)
        def tracked(self,*args,**kw):
            calls.append(name)
            return original(self,*args,**kw)
        setattr(cls,name,tracked)
        return original
    hooks = [(engine,'coff'),(engine,'batch_corrcoef'),(refiner,'forward')]
    methods = [observe(*pair) for pair in hooks]
    try:
        outputs = reconstruct(signal,scan)
    finally:
        for (cls,name),method in zip(hooks,methods):
            setattr(cls,name,method)
    for name in ('coff','batch_corrcoef','batch_corrcoef','forward'):
        calls = calls[calls.index(name)+1:]
    assert snapshot(scan,signal)==before, 'modified inputs'
    integrity()
    for value,shape in zip(outputs,[(200,160)]+[(6,160,160)]*3,strict=True):
        assert isinstance(value,np.ndarray) and value.dtype==np.float64 and value.shape==shape
        reply.write(np.asarray(value).tobytes())
    reply.flush()

while sys.stdin.buffer.read(1)==b'+':
    run()
