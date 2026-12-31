"""Interface check only."""
import numpy as np
from functions.env_closest_point import reconstruct
from functions.collision_optimizer import CollisionOptimizeSolver
from functions.arm import BALL

n=9
ref=np.tile([0.,-.55,0.,-2.25,0.,1.7,.7],(n,2))
d=np.random.default_rng(14).normal(size=(n,2,3,15,3))
clouds=np.array([[.40,.19,.41],[.27,-.79,.43]])[:,None,None]+BALL*d/np.linalg.norm(d,axis=-1,keepdims=True)
c=reconstruct(ref.copy(),clouds,np.zeros((n,3,3)))
q=CollisionOptimizeSolver().solve(ref.copy(),c.copy())
for out,shape in [(c,(n,2,3)),(q,(n,14))]:
    assert isinstance(out,np.ndarray) and out.shape==shape
    assert out.dtype==np.float64 and np.isfinite(out).all()
print('Interface OK')
