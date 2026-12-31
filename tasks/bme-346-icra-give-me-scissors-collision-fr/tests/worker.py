import sys
import numpy as np
sys.path.insert(0,'/workspace')
from functions.env_closest_point import reconstruct
from functions.collision_optimizer import CollisionOptimizeSolver

def checked(x,shape):
    if not isinstance(x,np.ndarray) or x.shape!=shape or x.dtype!=np.float64 or not np.isfinite(x).all():
        raise ValueError("invalid array")
    return np.array(x,dtype='<f8',order='C',copy=True)

with np.load(sys.argv[1],allow_pickle=False) as batch,open(sys.argv[2],'wb') as output:
    for ref,clouds,anchor in zip(batch['reference'],batch['clouds'],batch['anchor']):
        n=len(ref)
        c=checked(reconstruct(ref.copy(),clouds,anchor),(n,2,3))
        q=checked(CollisionOptimizeSolver().solve(ref.copy(),c.copy()),(n,14))
        c.tofile(output)
        q.tofile(output)
