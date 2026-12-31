from interface import reconstruct
from phantoms import batch
from metrics import measure
import sys,time,torch,numpy as np
t=time.time()
torch.set_num_threads(2)
np.set_printoptions(precision=6)
for seed in map(int,sys.argv[1:]):
    vals = []
    for k in range(12):
        args,truth=batch(seed,k)
        vals.append(measure(reconstruct(*args),args,truth))
        print(k,vals[-1],round(time.time()-t,1),flush=True)
    print('pool',np.mean(vals,0),'max',np.max(vals,0))
