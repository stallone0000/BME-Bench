import sys
import numpy as np
import os
sys.path.insert(0,os.getcwd())
first = sys.argv[1]=='model'
out = os.fdopen(os.dup(1),"wb",buffering=0)
fd = int(os.environ.pop("PRINT_FD"))
os.dup2(fd,1)
os.close(fd)
if first:
    from model import forward
else:
    from post_process import track
def read(shape,dtype='d'):
    dt = np.dtype(dtype)
    return np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*dt.itemsize),dt).reshape(shape).copy()
while key := sys.stdin.buffer.read(1):
    fs = key[0]
    n = fs*60
    if first:
        result = forward(read((16,40),'f'),read((n,16,40),'f'),read((16,40),'f'),
                         read(n,'f'),read((n,3)),fs)
    else:
        result = track(read(n),fs)
    if not isinstance(result,np.ndarray) or result.dtype.kind!='f' or result.shape!=((n if first else 27),):
        raise ValueError('invalid array')
    out.write(np.asarray(result,dtype='d').tobytes())
