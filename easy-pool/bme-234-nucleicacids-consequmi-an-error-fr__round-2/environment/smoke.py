import numpy as np
from pipeline import evaluate

obs = np.array([[4,-1,5,6],[0,1,1,2],[4,-1,9,6],[0,-1,1,2]],np.int8)
pos = np.array([[0,0],[0,1],[1,0],[2,0]],np.int32)
paths = np.array([[0,1,2,3],[1,3,0,2],[3,2,1,0]])
g,c,z,ids=evaluate(obs,pos,paths,np.array([2,3]),2)
assert g.shape==c.shape==(7,4) and z.shape==(3,4,2,2)
assert ids.shape==(2,) and ids.dtype.kind in 'iu'
print("Interface OK")
