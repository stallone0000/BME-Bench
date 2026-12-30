import sys
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import camera
import utils

original=camera.instrument
run=camera.run
measure=utils.measure
def instrument():
    block=original()
    for module in [block.linear,*block.gates,*block.experts,block]:
        module.register_forward_hook(lambda mod,args,out: calls.append(mod))
    return block

def heads(*args):
    result=measure(*args)
    if not isinstance(result,tuple) or len(result)!=4:
        raise ValueError('measurement tuple')
    calls.append(measure)
    return result

camera.instrument=instrument
utils.measure=heads
def read(shape,dtype='d'):
    return np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*8),dtype).reshape(shape).copy()

for _ in range(61):
    calls=[]
    out=run(read((25,1800,6)),read((25,1800,6)),read((25,3)),read((25,2)),read(2),read(21,'i8'))
    if len(calls)!=9 or len(set(calls))!=9 or calls[-1] is not measure:
        raise ValueError('inactive projection or heads')
    for x,shape in zip(out,[(3,1800),None,(21,),(21,),(21,)]):
        if not isinstance(x,np.ndarray) or x.dtype!=np.float64 or (
                x.shape!=shape if shape else x.ndim!=1 or not 2<=x.size<=225):
            raise ValueError('invalid output')
    sys.stdout.buffer.write(bytes([len(out[1])])+b''.join(x.tobytes() for x in out))
    sys.stdout.buffer.flush()
