import sys, os, random
import numpy as np
import torch

sys.path.insert(0,'/workspace')
import bench
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
front,codec = bench.WeightMapGenerator().eval(),bench.instrument()
state = [x.clone() for m in (front,codec) for x in m.parameters()]

def read(shape,dtype):
    b = sys.stdin.buffer.read(int(np.prod(shape))*np.dtype(dtype).itemsize)
    return np.frombuffer(b,dtype).reshape(shape)

def run():
    rgb = read((300,8,8,3),'f')
    ref = read((8,8),'?')
    response = read(3,'d')
    lag = read(300,'d')
    pair = front.measure(rgb,ref,response,lag)
    traces, logits = pair
    traces = bench.checked(traces,(300,8,8))
    logits = bench.checked(logits,(8,8))
    gain = bench.read_map(front,logits,ref)
    traces.flags.writeable = gain.flags.writeable = False
    x = bench.checked(codec.estimate(traces,gain,lag),(300,))
    if any(not torch.equal(a,b) for a,b in zip(state,list(front.parameters())+list(codec.parameters()),strict=True)):
        raise ValueError('modified calibration')
    sys.stdout.buffer.write(logits.tobytes()+gain.tobytes()+x.tobytes())
    sys.stdout.buffer.flush()

for _ in range(36):
    run()
