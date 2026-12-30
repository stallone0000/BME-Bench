from fields import generate, observe
import numpy as np,time
from engine.course import schedule
for i in range(12):
 c,A,v=generate(i)
 now=time.time()
 D=np.zeros(len(A))
 bed=D.copy()
 r=c['region'];q=r==0
 ds=[]
 for t in range(5):
  T=observe(i,t,c,v)
  x=schedule(dict(c,step=t,transfer=T,delivered=D),A)[0]
  d=A@(T@x)
  D+=d
  a=np.array([10,*c['ab'],4])[r]
  u=c['rx']/5
  bed+=d*(a+u*d)/(a+u)
  ds.append(d)
 print(i,round(time.time()-now,2),np.round(np.array(ds)[:,q].mean(1),3),np.round([D[q].min()/5,np.mean(D[q]>=4.5),np.std(D[q]/5),*[(D[r==k]/5).max() for k in range(4)],*[(D[r==k]/5).mean() for k in (1,2)],*[np.sort(bed[r==k]/5)[-13:].mean() for k in (1,2)]],4))
