import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, '/workspace')
from networks import Registration

torch.manual_seed(0)
torch.set_num_threads(1)
net = Registration((32,)*3).eval()
root = Path(sys.argv[1])
for i in range(int(sys.argv[2])):
    obs = torch.from_numpy(np.load(root / f'{i}.npy', allow_pickle=False))
    x,f,b = obs.split([4,3,3], dim=1)
    pair = net.refine(x,f,b)
    if not isinstance(pair,tuple) or len(pair)!=2:
        raise TypeError('expected a pair')
    for a in pair:
        if not isinstance(a,torch.Tensor) or a.dtype!=torch.float32 or a.shape!=(1,3,32,32,32) or a.device.type!='cpu':
            raise TypeError('velocity type or shape')
    torch.cat(pair).detach().numpy().tofile(root / f'{i}.raw')
