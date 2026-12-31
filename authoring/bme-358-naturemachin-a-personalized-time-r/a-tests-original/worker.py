import sys
import numpy as np
sys.path.insert(0,'/workspace')
import model
import torch
from threadpoolctl import threadpool_limits
blas=threadpool_limits(1,user_api="blas")
torch.set_num_threads(1)
net=model.load()
for row in np.load(sys.argv[1],allow_pickle=False):
    c,y=row[:4],row[4:].reshape(24,260,3)
    z,d=net.recover(c,y)
    for a,shape in [(z,(7,)),(d,y.shape)]:
        if not isinstance(a,np.ndarray) or a.shape!=shape or a.dtype not in (np.float32,np.float64):
            raise ValueError('bad inverse output')
        sys.stdout.buffer.write(a.astype('<f8').tobytes())
