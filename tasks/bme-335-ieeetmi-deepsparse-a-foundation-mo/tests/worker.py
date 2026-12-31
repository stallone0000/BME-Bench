import sys
import numpy as np
from pathlib import Path

sys.path.insert(0,sys.argv[1])
from system_cbct import Scan, run

import torch
import random

torch.manual_seed(0)
torch.set_num_threads(1)
np.random.seed(0)
random.seed(0)
root = Path(sys.argv[2])
for i in range(int(sys.argv[3])):
    with np.load(root/f'{i}.npz',allow_pickle=False) as f:
        scan = Scan(**{k:(v.item() if v.ndim==0 else v) for k,v in f.items()})
    views, x = run(scan)
    np.save(root/f'views{i}.npy',views,allow_pickle=False)
    np.save(root/f'field{i}.npy',x,allow_pickle=False)
