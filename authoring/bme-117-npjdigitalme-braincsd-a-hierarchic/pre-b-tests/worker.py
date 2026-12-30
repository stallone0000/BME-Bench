"""Fresh numerical inputs only. No target data in this interpreter."""
import contextlib
import io
import sys

import numpy as np
import torch

sys.path.insert(0, '/workspace')
from acquisition import reconstruct


def run():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    np.random.seed(42)
    while True:
        header = sys.stdin.buffer.read(8)
        if not header:
            return
        n = int.from_bytes(header,'little')
        with np.load(io.BytesIO(sys.stdin.buffer.read(n)),allow_pickle=False) as archive:
            data = dict(archive)
        with contextlib.redirect_stdout(sys.stderr):
            z,c,d,r = reconstruct(data.pop('signal'),data)
        for a, shape in ((z,(200,160)),(c,(6,160,160)),(d,(6,160,160)),(r,(6,160,160))):
            if type(a)!=np.ndarray or a.dtype!=np.float64 or a.shape!=shape:
                raise ValueError('model output shape/type')
            sys.stdout.buffer.write(a.tobytes())
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    run()
