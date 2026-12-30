import os, sys, random
out = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import numpy as np
import torch
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
sys.path.insert(0,'/workspace')
for module in ('pulse','spatial','bench'):
    import types
    obj = types.ModuleType(module)
    sys.modules[module] = obj
    obj.__file__ = '/workspace/'+module+'.py'
    with open(obj.__file__,'rb') as file:
        exec(compile(file.read(),obj.__file__,'exec'),obj.__dict__)
import bench
codec = bench.instrument()
def take(shape,dtype):
    return np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*np.dtype(dtype).itemsize),dtype).reshape(shape)
while sys.stdin.buffer.read(1):
    front = bench.WeightMapGenerator().eval()
    weights = [p for m in (front,codec) for p in m.parameters()]
    original = [p.detach().clone() for p in weights]
    for e in range(3):
        rgb = take((300,8,8,3),'f')
        ref = take((8,8),'?')
        s = take((3,),'d')
        lag = take((300,),'d')
        front.epoch = e
        front.command = take((300,),'d')
        front.hold = take((300,),'d')
        front.blur = take((300,),'d')
        traces, logits = front.measure(rgb,ref,s,lag)
        traces = bench.checked(traces,(300,8,8))
        logits = bench.checked(logits,(8,8))
        gain = bench.read_map(front,logits,ref)
        traces.flags.writeable = gain.flags.writeable = False
        x = bench.checked(codec.estimate(traces,gain,lag),(300,))
        if any(not torch.equal(a,b) for a,b in zip(original,weights)):
            raise ValueError('calibration')
        out.write(logits.tobytes()+gain.tobytes()+x.tobytes())
        out.flush()
