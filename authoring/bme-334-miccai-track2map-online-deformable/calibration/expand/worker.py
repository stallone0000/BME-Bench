import sys
import numpy as np
from session import Session

def read(n):
    return np.frombuffer(sys.stdin.buffer.read(n*8), dtype='<f8').copy()

while True:
    shape = tuple(read(2).astype(int))
    if not shape:
        break
    n = int(np.prod(shape))
    s = Session(read(n*3).reshape(n,3), shape, read(5))
    while True:
        present = read(1)[0]
        if present < 0:
            break
        prior = read(16).reshape(4,4) if present else None
        xi, d = s.step(read(4*n).reshape(n,4), prior)
        sys.stdout.buffer.write(xi.tobytes()+d.tobytes())
        sys.stdout.buffer.flush()
