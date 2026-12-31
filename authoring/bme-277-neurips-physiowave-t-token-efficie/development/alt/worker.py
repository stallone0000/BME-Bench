import sys
import numpy as np
import torch
sys.path.insert(0, '/workspace')
from frontend import Mixer

torch.manual_seed(0)
torch.set_num_threads(2)
with torch.no_grad():
    for j in range(int(sys.argv[1])):
        with np.load(f'input{j}.npz') as f:
            rate, x, mask = int(f['rate']), f['x'], f['missing']
        y, q, h = Mixer(rate).eval().restore(x, mask)
        for key, value, shape in [('y',y,x.shape),('q',q,mask.shape),('h',h,x.shape[:2])]:
            if not (isinstance(value,np.ndarray) and value.dtype in (np.float32,np.float64)
                    and value.shape == shape and np.isfinite(value).all()):
                raise ValueError('invalid '+key)
            np.save(f'{key}{j}.npy', value, allow_pickle=False)
