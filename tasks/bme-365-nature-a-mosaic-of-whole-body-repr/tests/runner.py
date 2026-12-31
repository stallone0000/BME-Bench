"""Only observations cross the process boundary."""
import sys
import numpy as np
sys.path.insert(0, '/workspace')
from population import Population

def receive(shape, dtype):
    data = sys.stdin.buffer.read(int(np.prod(shape))*np.dtype(dtype).itemsize)
    if not data:
        raise EOFError
    return np.frombuffer(data,dtype).reshape(shape)

stream = sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    try:
        tx = receive((256,87,64),'<i2')
    except EOFError:
        break
    b = receive((256,),'<i8')
    cue = receive((256,),'<i8')
    p, lag, x = Population().analyze(tx,b,cue)
    for a, shape in zip((p,lag,x), ((256,16),(256,),(2,2,8,40,64))):
        a = np.asarray(a)
        if a.shape != shape or a.dtype.kind != 'f':
            raise ValueError(f'Expected real floating array {shape}')
        stream.write(a.astype('<f8').tobytes())
    stream.flush()
