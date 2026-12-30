import sys,time
from fixtures import *
from physics import *
from arm.traj_optimizer import TrajOptimizer
from arm.tracking import Linearization
np.set_printoptions(precision=4,suppress=True)
out=[]
for i in range(12):
 c,x=case_at(i,int(sys.argv[1]),True)
 t=time.monotonic()
 planner=TrajOptimizer(c)
 if i==0:
    model=Linearization(c)
    y=x+.01*np.sin(np.arange(x.size).reshape(x.shape))
    e,h,g=model.system(y,20.,.6)
    f=np.random.default_rng(0).normal(size=y.shape)
    f[[0,-1]]=0
    print('grad',g@f[1:-1].ravel(),(model.system(y+f*1e-6,20.,.6,with_jac=False)-model.system(y-f*1e-6,20.,.6,with_jac=False))/4.e-6)
 z=planner.optimize_tip_traj_follow()
 m, hard =measure(z,c)
 print('%2d %.2fs'%(i,time.monotonic()-t),m,hard)
 out.append([*m,*hard])
out=np.array(out)
print('pooled',np.mean(out[:,:5]**[4,4,2,2,2],axis=0)**[.25,.25,.5,.5,.5],'max',out.max(0),'min',out.min(0))
