"""Only observations cross the pipe into the solver process."""

import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
sys.path.insert(0, "/workspace")
from converter import convert

shapes = dict(
    observed=(80, 96), bank=(160, 2, 96), cal=(160, 96), rr=(80,), cal_rr=(160,)
)
with threadpool_limits(limits=1):
    while True:
        record = {}
        for key, dims in shapes.items():
            buf = sys.stdin.buffer.read(8 * int(np.prod(dims)))
            if not buf and not record:
                sys.exit(0)
            record[key] = np.frombuffer(buf, "<f8").reshape(dims)
        prediction = convert(record)
        for v, dims in zip(
            prediction, [(80, 160), (80, 2), (80, 96), (80, 96)], strict=True
        ):
            if v.shape != dims or v.dtype != torch.float64 or v.device.type != "cpu":
                raise ValueError("wrong tensor format")
            sys.stdout.buffer.write(v.detach().numpy().astype("<f8").tobytes())
        sys.stdout.buffer.flush()
