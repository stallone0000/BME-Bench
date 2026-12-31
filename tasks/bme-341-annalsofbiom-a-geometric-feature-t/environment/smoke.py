import numpy as np
from pipeline import track

uv = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
md = np.c_[uv*8,np.zeros(4)]
faces = np.array([[0,1,2],[1,3,2]])
target = md + [0.,0.,1.]
track(md, faces, uv, np.repeat(target[:,None],4,axis=1),
      np.tile(.04*np.eye(3),(4,1,1)), np.arange(4), target,
      np.repeat(target,16,axis=0))
print("interface OK")
