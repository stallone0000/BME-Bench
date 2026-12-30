import contextlib
import io
import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace")
with contextlib.redirect_stdout(sys.stderr):
    from bench import WeightMapGenerator, apply, instrument

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    front, codec = WeightMapGenerator().eval(), instrument()
    data = np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False)
    arrays = [data[k] for k in ("rgb", "reference", "response", "lag")]
    rows = []
    for clip in zip(*arrays):
        logits, x = apply(front, codec, *clip)
        rows.append(np.r_[logits.ravel(), x])
sys.stdout.buffer.write(np.asarray(rows, dtype="<f8").tobytes())
