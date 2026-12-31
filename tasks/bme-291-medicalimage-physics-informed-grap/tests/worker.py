import io
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, '/workspace')
from main import estimate

source = sys.stdin.buffer
sink = sys.stdout.buffer
while header := source.readline():
    buf = io.BytesIO(source.read(int(header)))
    with np.load(buf, allow_pickle=False) as f:
        data = SimpleNamespace(**{k:(f[k].item() if not f[k].ndim else f[k]) for k in f})
    n = len(data.pos)
    shapes = ((n,3),(n,),(n,3),(int(data.wall.sum()),3))
    for a,shape in zip(estimate(data),shapes,strict=True):
        assert isinstance(a,np.ndarray) and a.dtype == np.float64 and a.shape == shape
        sink.write(a.tobytes())
    sink.flush()
