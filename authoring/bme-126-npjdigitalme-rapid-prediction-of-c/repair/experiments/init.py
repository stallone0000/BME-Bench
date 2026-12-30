from predict import *
from integral_transform import project
from phantom import heart,REGIMES
for i in [9,6]:
 c,(f,d,z,b,t)=heart(list(REGIMES)[i//2],813062+i,project)
 wave=Field(c,b)
 s=refine(wave,c['probes'],np.full(6,1.32),[12]*5+[5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55])
 print('start',s**-2,'true',d)
 print('sites',c['xyz'][np.r_[f,c['probes']]])
 times=wave.obs(s,c['foci']).T
 probes=wave.obs(s,c['probes'])
 r=c['picks'][:,1:]-probes[:,:,None]
 y,w=match(r,1.4,np.clip(.5+r.mean()/22,.16,.84))
 offset=(y*w).sum(1)/(w.sum(1)+.05)
 dist=np.abs(times[:,:,None]+offset[None,:,None]-c['picks'][None,:,0,:]).min(2)
 h=c['picks'].mean(2)
 diff=times-h[:,0]+(h[:,1:]-probes).mean(1)
 for score in [np.log1p((dist/2)**2).sum(1),abs(diff).sum(1),np.std(diff,1),np.std(times-h[:,0],1)]:
    print('rank',list(c['foci'][score.argsort()]).index(f),c['foci'][score.argsort()[:5]])
