"""Run only the submitted library on unlabeled inputs."""
import sys
from pathlib import Path

import numpy as np
import torch

torch.manual_seed(123)
torch.set_num_threads(1)
sys.path.insert(0, '/workspace')
from engine import Engine

model = Engine().eval()
with torch.inference_mode():
    for i in range(12):
        root = Path(sys.argv[1])/str(i)
        with np.load(root/'input.npz', allow_pickle=False) as f:
            a = {k:f[k] for k in f.files}
        a['target'] = int(a['target'])
        mass, paths = model.reconstruct(a)
        for name, out in [('mass', mass), ('paths', paths)]:
            if type(out) != np.ndarray or out.dtype not in (np.float32, np.float64):
                raise TypeError(name)
            np.save(root/(name+'.npy'), out.astype('<f8'), allow_pickle=False)
