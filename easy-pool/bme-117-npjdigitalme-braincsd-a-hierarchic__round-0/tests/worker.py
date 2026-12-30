import sys
import tempfile
sys.pycache_prefix = tempfile.mkdtemp()
import numpy as np
import torch
import io
import hashlib
from pathlib import Path

sys.path.insert(0,'/workspace')
def integrity():
    for name,h in [('experts','f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6'),
                   ('acquisition','b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5')]:
        assert hashlib.sha256(Path('/workspace',name+'.py').read_bytes()).hexdigest()==h

integrity()
import acquisition
from Connect_gen import Conn_gen
from Connect_gen_f import generator
assert issubclass(generator,torch.nn.Module)
from unittest.mock import patch

out = sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    n = sys.stdin.buffer.readline()
    if not n:
        break
    with np.load(io.BytesIO(sys.stdin.buffer.read(int(n))),allow_pickle=False) as z:
        scan = {k:z[k] for k in z.files if not k.startswith('_')}
        raw = tuple(z['_'+str(j)] for j in range(5))
    signal = acquisition.calibrate(raw,scan['network'])
    signal[~scan['valid']] = 0.
    inputs = dict(scan,signal=signal)
    saved = {k:a.copy() for k,a in inputs.items()}
    for a in inputs.values():
        a.flags.writeable=False
    calls=[]
    def track(fn,tag):
        def traced(*args,**kwargs):
            calls.append(tag)
            return fn(*args,**kwargs)
        return traced
    with patch.object(Conn_gen,'coff',track(Conn_gen.coff,'extract')), \
         patch.object(Conn_gen,'batch_corrcoef',track(Conn_gen.batch_corrcoef,'corr')), \
         patch.object(generator,'forward',track(generator.forward,'refine')):
        result = acquisition.reconstruct(signal,scan)
    assert calls.count('corr')>=2 and 'extract' in calls and 'refine' in calls
    assert scan.keys()==saved.keys()-{'signal'}
    for k,a in saved.items():
        assert np.array_equal(a,signal if k=='signal' else scan[k])
    integrity()
    for j,a in enumerate(result):
        assert isinstance(a,np.ndarray) and a.dtype==np.float64
        assert a.shape==((200,160) if j==0 else (6,160,160))
    for a in (signal,*result):
        out.write(a.tobytes())
    out.flush()
