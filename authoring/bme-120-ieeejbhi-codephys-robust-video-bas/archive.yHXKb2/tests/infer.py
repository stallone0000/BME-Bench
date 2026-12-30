import os
import sys
import random
import numpy as np
import torch

out = os.fdopen(os.dup(1), 'wb')
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
sys.path.insert(0, '/workspace')
import bench

random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
np.random.seed(0)
front, codec = bench.WeightMapGenerator().eval(), bench.instrument()
weights = [v for m in (front,codec) for v in m.state_dict().values()]
original = [v.clone() for v in weights]

def take(dtype, shape):
    n = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.frombuffer(sys.stdin.buffer.read(n),dtype).reshape(shape)

for _ in range(36):
    rgb = take('f',(300,8,8,3))
    ref = take('?',(8,8))
    response = take('d',(3,))
    lag = take('d',(300,))
    traces, logits = front.measure(rgb, ref, response, lag)
    traces = bench.checked(traces,(300,8,8))
    logits = bench.checked(logits,(8,8))
    gain = bench.read_map(front,logits,ref)
    traces.flags.writeable = gain.flags.writeable = False
    signal = bench.checked(codec.estimate(traces,gain,lag),(300,))
    current = [v for m in (front,codec) for v in m.state_dict().values()]
    if len(current)!=len(original) or any(not torch.equal(a,b) for a,b in zip(current,original)):
        raise ValueError('changed calibration')
    out.write(logits.tobytes()+gain.tobytes()+signal.tobytes())
    out.flush()
