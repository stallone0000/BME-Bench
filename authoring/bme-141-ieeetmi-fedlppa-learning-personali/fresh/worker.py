"""Keep candidate code outside the scoring process."""
import io
import random
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace')
out = sys.stdout.buffer
sys.stdout = sys.stderr
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
import decoder

while sys.stdin.buffer.read(1) == b'+':
    fp = io.BytesIO(sys.stdin.buffer.read(int.from_bytes(sys.stdin.buffer.read(8),"little")))
    case = {key: np.lib.format.read_array(fp, allow_pickle=False)
            for key in ('image','sigma','mixing','x','base','local','remote','labels')}
    for v in case.values():
        v.flags.writeable = False
    w = decoder.calibrate(case)
    if type(w) is not np.ndarray or w.shape != case['local'].shape or w.dtype != np.float64:
        raise ValueError('calibrate schema')
    w.flags.writeable = False
    d = decoder.refine(case, w)
    if type(d) is not np.ndarray or d.shape != case['base'].shape or d.dtype != np.float64:
        raise ValueError('refine schema')
    out.write(w.tobytes() + d.tobytes())
    out.flush()
