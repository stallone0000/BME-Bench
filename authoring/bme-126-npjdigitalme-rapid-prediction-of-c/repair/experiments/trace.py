from predict import *
from integral_transform import project
from phantom import heart
c,(f,d,z,b,t)=heart('early',704620,project)
wave=Field(c,b)
s=refine(wave,c['probes'],np.full(6,1.32),[12]*5+[5,4,3,2.5,2,1.5,1.2,1,.85,.7,.6,.55])
for k in range(6):
 s=refine(wave,np.r_[f,c['probes']],s,[2,1.5,1.1,.9,.7,.6,.55,.5,.5])
 print(1/s**2)
