from registration import VecInt
from anatomy import pair
from scores import direction
import numpy as np,torch,sys
for i in (0,):
 s,x,r,sc=pair(i)
 model=VecInt(x.shape[1:],7)
 v=model.estimate(*(torch.from_numpy(a[0])[None,None] for a in sc),tuple(s))/torch.Tensor(s)[None,:,None,None,None]
 u=model(torch.cat([v,-v])).numpy().astype(float)
 print(i,np.mean([direction(s,x,r[j],r[1-j],sc[j],sc[1-j],u[j],u[1-j])[0] for j in range(2)],0),flush=True)
 from scores import jac
 from scipy.ndimage import distance_transform_edt
 j,_=jac(x+u[0]); jr,_=jac(x+r[0])
 d=distance_transform_edt(sc[0][1]>0)[1:-1,1:-1,1:-1]
 for l,h in [(0,2),(2,5),(5,50),(0,50)]:
  q=(d>l)&(d<=h)
  print(l,h,q.sum(),np.std(jr[q]),np.std(j[q]),np.mean((j-jr)[q]**2)**.5,np.corrcoef(jr[q],j[q])[0,1],flush=True)
