import sys
sys.path.insert(0, '/tests')
from verify import *
for seed in [180914,83167301]:
    ext=[]
    for i in range(len(CASES)):
        for j in range(REPS):
            pair,s,u=make(i,seed+103*i+j)
            assert np.isfinite(pair).all() and pair.min()>=0
            assert np.linalg.det(tensor(u,s)).min()>0
            ext.append(check_cells(u))
    print(seed,len(ext),np.min(ext),np.max(ext),flush=True)
