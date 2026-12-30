from phantom import case
import src.train as tr
from src.utils.ultrasound_flow import register
import numpy as np
from scipy.special import expit
original=tr._capsule
for i in [32,33,34,35,0,6,11,20,24,28,37,41,46]:
 (im,t,r,f,z,_),_=case(i)
 flow=register(im)
 def check(images,rough,B):
    take=np.abs(z)<3
    b=B[:,take].astype(float)
    w=np.linalg.lstsq(b.T,(z-rough)[take],rcond=None)[0]
    print(i,'base',round(np.std((rough-z)[take]),3),'norm',round(np.linalg.norm(w),3),'fit',round(np.std(w@b+(rough-z)[take]),3))
    a=original(images,rough,B)
    err=a@b+(rough-z)[take]
    print("err",err.mean(),err.std())
    return a
 tr._capsule=check
 print('score',abs(tr.repair(im,t,r,f,flow)-expit(z))[abs(z)<=3].mean())
