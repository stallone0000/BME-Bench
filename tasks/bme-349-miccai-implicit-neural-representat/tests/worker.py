import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)

sys.path.insert(0,'/workspace')
from motion import Tracker
from field import D

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
for name in sys.stdin:
    path = name.strip()
    case = dict(np.load(path,allow_pickle=False))
    tracker = Tracker()
    src,tgt = tracker._prep_images(case['images'][None])
    threadpool_limits(limits=1)
    z = tracker._encode(src[0],tgt[0],case)
    if not (isinstance(z,np.ndarray) and z.dtype==np.float64 and
            z.shape==(6,D) and np.isfinite(z).all()):
        raise ValueError('invalid codes')
    sys.stdout.buffer.write(np.ascontiguousarray(z).tobytes())
    sys.stdout.buffer.flush()
