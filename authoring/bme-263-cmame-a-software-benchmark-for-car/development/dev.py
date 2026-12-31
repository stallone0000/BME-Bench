import numpy as np, time, sys
from phantom import *
from solid_kinematics_constitutive import kinematics
start=time.monotonic()
for i in map(int,sys.argv[1:]):
 x,h,p=fixture(332567,i)
 m=kinematics()
 a=m.identify(*x)
 g,v,w,dt=h
 M=m.material(g,v)
 b=M.response(p,w,dt)
 if i==0: print("ref",np.max(abs(reference(g,v,w,p)-b)))
 z=M.response(a,w,dt)
 e=abs(p-a)
 e[:,2:4]=abs(np.log(p[:,2:4]/a[:,2:4]))
 l=np.column_stack((e[:,:8].reshape(-1,4,2).mean(-1),e[:,8]*1000,np.sqrt(((b-z)**2).mean((1,2)))))
 print(i,np.round(l.mean(0),4),np.round(l.max(0),3),round(time.monotonic()-start,2),flush=True)
