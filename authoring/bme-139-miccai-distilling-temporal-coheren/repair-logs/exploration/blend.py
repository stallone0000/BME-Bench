from verify import case,evaluate
from src.pipeline import calibrate
import numpy as np
from scipy.special import expit,logit
for i in [24,25,26,27,33,35,37,9,8,12,4,16]:
 cal,dep=case(i)
 im,t,r,f,z,truth=cal
 flow,soft=calibrate(im,t,r[:,:,::-1],f)
 l=logit(soft.clip(1e-6,1-1e-6))
 print(i)
 for shift,scale,slope in [(0,1,1),(-.1,1,1),(.1,1,1),(0,1.2,1),(0,.8,1),(0,1,.9),(0,1,1.1),(0,1,1.2),(0,1,.8)]:
    a=expit((t+scale*(l-t)+shift)*slope)
    print(shift,scale,slope,np.round(evaluate(cal,dep,flow,a)[0][[1,2,4]],5))
