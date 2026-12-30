import sys
sys.path[:0] = ['/tests/fixed','/tests','/solution']
import numpy as np
import torch, bench,phantom,reconstruction
torch.manual_seed(0)
torch.set_num_threads(1)
model = bench.instrument()
front = bench.WeightMapGenerator().eval()
for n in range(3):
    args,p,j,G = phantom.make('light',n,lambda x:bench.read_signal(model,x))
    _,l = reconstruction.measure(*args)
    g = bench.read_map(front,l,args[1])
    xy = np.unravel_index(abs(g-G).argmax(),G.shape)
    print(n,tuple(map(int,xy)),float(G[xy]),float(g[xy]),float(abs(g-G).max()),flush=True)
    if n:
        ij = (7, 0 if n==1 else 7)
        print('reported',n,ij,float(G[ij]),float(g[ij]),float(abs(g-G)[ij]))
