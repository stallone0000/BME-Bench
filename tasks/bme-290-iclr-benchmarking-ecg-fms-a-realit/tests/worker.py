import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from pipeline import restore

def vector(n):
    return np.frombuffer(sys.stdin.buffer.read(n*8), dtype='<f8')

while size := sys.stdin.buffer.read(4):
    count = int.from_bytes(size,'little')
    z,h,r = vector(12000).reshape(1000,12), vector(36).reshape(12,3), vector(count).astype(np.int64)
    r.flags.writeable=False
    results = restore(z,h,r)
    sys.stdout.buffer.write(np.stack(results).astype('<f8').tobytes())
    sys.stdout.buffer.flush()
