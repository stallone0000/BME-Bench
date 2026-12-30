import os, sys, random, resource
import numpy as np
import torch
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
sys.path.insert(0,'/workspace')
from bench import WeightMapGenerator,instrument,checked,read_map
front,codec = WeightMapGenerator().eval(),instrument()
pipe = os.fdopen(int(sys.argv[1]),'r+b',buffering=0)
def take(dtype,shape):
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    data = bytearray()
    while len(data)<size:
        chunk = pipe.read(size-len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return np.frombuffer(bytes(data),dtype).reshape(shape)
for _ in range(36):
    args = take('f',(300,8,8,3)),take('?',(8,8)),take('d',3),take('d',300)
    pair = front.measure(*args)
    if not isinstance(pair,tuple) or len(pair)!=2:
        raise ValueError('measure result')
    traces = checked(pair[0],(300,8,8))
    logits = checked(pair[1],(8,8))
    gain = read_map(front,logits,args[1])
    traces.flags.writeable = gain.flags.writeable = False
    x = checked(codec.estimate(traces,gain,args[-1]),(300,))
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>3*1024**2:
        raise MemoryError
    pipe.write(logits.tobytes()+x.tobytes())
