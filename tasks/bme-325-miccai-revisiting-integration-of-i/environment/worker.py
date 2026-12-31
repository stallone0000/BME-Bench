"""Stream batches without targets to the installed recovery methods."""
import contextlib
import sys

import numpy as np
import torch

sys.path.insert(0,'/workspace')
from scanner import recover, load


def run():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = load()
    n = int(sys.argv[1])
    pipe = sys.stdin.buffer
    output = sys.stdout.buffer
    while chunk := pipe.read(1):
        s = chunk[0]
        def read(*shape):
            return np.frombuffer(pipe.read(4*n*s*4*int(np.prod(shape))),'<f4').reshape(n,s,4,*shape).copy()
        with contextlib.redirect_stdout(sys.stderr):
            h,p = recover(model,read(5,5,5),read(3))
        for value, shape in [(h,(n,s,4)), (p,(n,s,4,4))]:
            if not isinstance(value,np.ndarray) or value.shape != shape or value.dtype.kind!='f':
                raise ValueError('expected floating array of shape '+str(shape))
            output.write(value.astype('<f8').tobytes())
        output.flush()


if __name__ == '__main__':
    run()
