import io
import sys, struct
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

s = spec_from_file_location("simulation", "/workspace/utils/simulation.py")
m = module_from_spec(s)
stream = sys.stdout.buffer
sys.stdout = sys.stderr
s.loader.exec_module(m)
from threadpoolctl import threadpool_limits

threadpool_limits(limits=1)
while sys.stdin.buffer.read(1):
    args = [
        np.load(
            io.BytesIO(
                sys.stdin.buffer.read(struct.unpack("<I", sys.stdin.buffer.read(4))[0])
            ),
            allow_pickle=False,
        )
        for _ in range(5)
    ]
    c, t = args[0].shape
    y, w, f = m.prepare_sim_data(*args)
    rows = args[3].size
    assert type(f) is np.ndarray and f.ndim == 2 and 1 <= f.shape[1] <= rows
    stream.write(struct.pack("<I", f.shape[1]))
    for a, shape in zip((y, w, f), ((c, t // 2), (c, c), (rows, f.shape[1]))):
        assert type(a) is np.ndarray and a.shape == shape and a.dtype == np.float64
        stream.write(a.tobytes(order="C"))
    stream.flush()
