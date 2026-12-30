import os, random, sys
import numpy as np
import torch

send = os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
torch.set_num_threads(1)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
sys.path.insert(0,'/workspace')
import bench

codec = bench.instrument()
initial = [p.clone() for p in codec.parameters()]
def receive(shape,dtype):
    n = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.frombuffer(sys.stdin.buffer.read(n),dtype).reshape(shape)

for run in range(36):
    front = bench.WeightMapGenerator().eval()
    fixed = [p.detach().clone() for p in front.parameters()]
    for e in range(3):
        rgb = receive((300,8,8,3),'f')
        ref = receive((8,8),'?')
        s = receive((3,),'d')
        lag,u,h,b = [receive((300,),'d') for _ in range(4)]
        front.epoch,front.command,front.hold,front.blur = e,u,h,b
        traces,logits = front.measure(rgb,ref,s,lag)
        traces = bench.checked(traces,(300,8,8))
        logits = bench.checked(logits,(8,8))
        gain = bench.read_map(front,logits,ref)
        gain.flags.writeable = False
        x = bench.checked(codec.estimate(traces,gain,lag),(300,))
        for module,params in [(codec,initial),(front,fixed)]:
            if not all(torch.equal(a,b) for a,b in zip(module.parameters(),params,strict=True)):
                raise ValueError('instrument changed')
        send.write(logits.tobytes()+gain.tobytes()+x.tobytes())
