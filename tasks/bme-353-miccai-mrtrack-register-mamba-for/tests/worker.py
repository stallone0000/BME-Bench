import sys
import numpy as np

sys.path.append('/workspace')
from model_builder import ModelBuilder
from transhead import TransHead

source, sink = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr


def read(shape, dtype):
    count = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.frombuffer(source.read(count),dtype=dtype).reshape(shape).copy()


b, n, groups = map(int,sys.argv[1:])
for _ in range(groups):
    model = ModelBuilder(read((b,2),'d'))
    if not isinstance(model.head,TransHead):
        raise TypeError("Missing tracking head")
    for t in range(n):
        evidence = model.head.forward(read((b,24,112),'f'),read((b,6,28),'f'))
        p = np.asarray(model.track(evidence),dtype='d')
        if p.shape != (b,4):
            raise ValueError("Expected B x 4")
        sink.write(p.tobytes())
        sink.flush()
