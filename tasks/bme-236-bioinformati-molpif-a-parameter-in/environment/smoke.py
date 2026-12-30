import numpy as np
from core.models.model import ScoreModel

x = np.array([[[0.,0.,0.],[1.51,0.,0.],[2.,1.32,0.]]])
case = dict(xyz=x, kinds=np.array([1,1,5]), prior=np.ones(1),
            graph=np.array([[0,1,0],[1,0,1],[0,1,0]]),
            pocket=np.array([[1.,3.,3.]]), scale=np.array(2.),
            time=np.array(0.2), obs=x[0,:2]/3, simplex=np.full((2,13),1/13))
case.update(history=np.repeat(x[:,None],3,axis=1), dwell=np.full(4,.25),
            restraint=np.array([1.5]),sd=np.array([1.]),readout=np.array([0,4]))
case.update(load=np.empty((2,0)), standard=np.empty((2,0,16)), noise=np.empty((2,0,16)))
out = ScoreModel().reconstruct(case)
assert out["mass"].shape == (1,2,2) and out["bonds"].shape == (2,2)
assert out["poses"].shape == (8,) and out["labels"].shape == (8,2)
print("interface OK")
