from predict import *
from integral_transform import project
from phantom import heart,REGIMES
for i in [6,9,14]:
 c,(f,d,z,b,t)=heart(list(REGIMES)[i//2],813062+i,project)
 wave=Field(c,b)
 ids=np.r_[f,c['probes']]
 g,a,labels=recover(wave)
 print(i,f,g,d,a,np.sum(labels!=z))
 s=1/np.sqrt(a)
 y=np.take_along_axis(c['picks'],z[:,:,None],2)[:,:,0]
 def cost(u):
    r=(y-wave.obs(u,ids))*(z>=0)
    return ((r**2).sum()-(r.sum(1)**2/np.maximum(1,(z>=0).sum(1))).sum())
 print([round(cost(s+k*(1/np.sqrt(d)-s)),3) for k in np.arange(0,1.1,.1)])
