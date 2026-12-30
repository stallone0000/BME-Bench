"""Only numerical inputs and candidate code enter this process."""
import sys
import random
import numpy as np

sys.path.insert(0, '.')
random.seed(0)
np.random.seed(0)
stage = sys.argv[1]
if stage == 'optical':
    from model import forward
else:
    from post_process import track


def receive(shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer(sys.stdin.buffer.read(count),dtype=dtype).reshape(shape).copy()


while header := sys.stdin.buffer.read(1):
    fs = header[0]
    n = fs * 60
    if stage == 'optical':
        dc = receive((16,40),'f4')
        video = receive((n,16,40),'f4')
        space = receive((16,40),'f4')
        time = receive((n,),'f4')
        acc = receive((n,3),'f8')
        result = forward(dc,video,space,time,acc,fs)
        shape = (n,)
    else:
        result = track(receive((n,),'f8'),fs)
        shape = (27,)
    if not isinstance(result,np.ndarray) or result.dtype.kind != 'f' or result.shape != shape:
        raise ValueError(f'{stage} requires a floating ndarray of shape {shape}')
    sys.stdout.buffer.write(np.ascontiguousarray(result,dtype='f8').tobytes())
    sys.stdout.buffer.flush()
