"""One import/interface probe. No accuracy checks."""
import numpy as np
import torch
from predict import ModelInference
from integral_transform import project

points = torch.tensor([[0.,0.,0.],[3.,0.,0.],[0.,4.,0.],[0.,0.,5.]],dtype=torch.float64)
fibers = torch.eye(3,dtype=torch.float64)[[0,1,2,1]]
fractions = torch.full((4,6),1/6,dtype=torch.float64)
Q,F = project(points,points,fibers,fractions,torch.arange(4).repeat(2,1),1.)
c = dict(xyz=points.numpy(), edges=np.stack(np.triu_indices(4,1),1),
         moment=Q, fractions=F, foci=np.array([0,1]), leads=np.array([2,3]),
         delay=np.array([2.,1.]), probes=np.array([1,0]), contacts=np.arange(4),
         picks=np.broadcast_to([4.,9.,15.],(4,3,3)).copy())
c.update(route=np.zeros((4,6),dtype=int),train=np.array([0,1,2,3,1,2]), gaps=np.full(6,315.),
         apd=np.full(4,235.), telemetry=np.full((4,6),9.),
         modes=np.zeros((1,5),dtype=int), cycle=np.full(5,320.),
         cost=np.ones(2), budget=np.array([5.,4.,.005]))
out = ModelInference(c).run()
for key,shape in dict(coeff=(6,6), maps=(3,4), d=(6,), focus=(), lead=(), picks=(4,3)).items():
    v = np.asarray(out[key])
    assert v.shape == shape and np.isfinite(v).all(), key
print("Interface OK")
