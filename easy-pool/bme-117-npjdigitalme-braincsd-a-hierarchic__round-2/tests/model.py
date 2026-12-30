import io
import functools
import hashlib
import json
import socket
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace')
from acquisition import reconstruct
from Connect_gen import Conn_gen
from Connect_gen_f import generator

assert issubclass(generator, torch.nn.Module)
events = []


def instrument(cls, name):
    fn = getattr(cls,name)

    @functools.wraps(fn)
    def checked(self,*args,**kwargs):
        events.append(name)
        if name == 'forward':
            original = args[0].copy()
            series = args[2].copy()
        result = fn(self,*args,**kwargs)
        if name == 'forward':
            assert np.array_equal(original,args[0]) and np.array_equal(series,args[2])
        return result
    setattr(cls,name,checked)


instrument(Conn_gen,'coff')
instrument(Conn_gen,'batch_corrcoef')
instrument(generator,'forward')
conn = socket.socket(fileno=int(sys.argv[1]))
stream = conn.makefile('rb')
shapes = [(200,160)]+[(6,160,160)]*3
while line := stream.readline():
    inputs = {k:np.load(io.BytesIO(stream.read(int.from_bytes(stream.read(8),"little"))),allow_pickle=False) for k in json.loads(line)}
    signal = inputs.pop('signal')
    def digest():
        return [(k,x.shape,x.dtype,hashlib.sha256(x.tobytes()).digest())
                for k,x in [('signal',signal),*inputs.items()]]
    before = digest()
    events.clear()
    outputs = reconstruct(signal,inputs)
    assert before == digest(), 'input mutation'
    calls = iter(events)
    assert all(key in calls for key in ['coff','batch_corrcoef','batch_corrcoef','forward'])
    assert len(outputs)==4
    for a,shape in zip(outputs,shapes):
        if not isinstance(a,np.ndarray) or a.shape!=shape or a.dtype!=np.float64:
            raise ValueError('output schema')
        conn.sendall(a.tobytes())
    del outputs, inputs, signal
