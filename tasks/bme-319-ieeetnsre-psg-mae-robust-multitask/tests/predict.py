import sys
import random
import time
import numpy as np
import torch
sys.path.insert(0,'/workspace')
from model.PSG_Encoder import PSG_Encoder

folder,n,count = sys.argv[1:]
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
torch.use_deterministic_algorithms(True)
model = PSG_Encoder().eval()
start = time.monotonic()
with torch.no_grad():
    for i in range(int(count)):
        with np.load(f'{folder}/x{i}.npz') as d:
            x,m,w = (torch.from_numpy(d[key]) for key in ('x','m','w'))
        z = model(x.flatten(0,1),m.flatten(0,1),w.flatten(0,1))
        assert z.dtype == torch.float32 and z.shape == (2*int(n),5,2400)
        np.save(f'{folder}/z{i}.npy',z.numpy())
        print('encoded',i,time.monotonic()-start,flush=True)
