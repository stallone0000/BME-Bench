"""Only the damaged traces and feature measurements enter this process."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,'/workspace')
from instrument import Instrument

torch.manual_seed(0)
torch.set_num_threads(1)
model = Instrument(800)
folder = Path(sys.argv[1])
for i in range(12):
    with np.load(folder/f'{i}.npz',allow_pickle=False) as data:
        x = data['raw']
        args = [tuple(data[f'{k}{j}'] for j in range(3)) for k in ('ix','side','sd')]
    y = model.patch_embed.recover(x,*args)
    if type(y) is not np.ndarray or y.dtype != np.float32 or y.shape != (3,19,800):
        raise ValueError('expected float32 receiver array [3,19,800]')
    y.tofile(folder/f'{i}.out')
