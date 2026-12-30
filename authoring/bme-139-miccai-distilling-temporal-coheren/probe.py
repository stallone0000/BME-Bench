import time
import sys
import numpy as np
import torch,cv2
from scipy.special import expit
import phantom,measure
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
from src.pipeline import calibrate
for i,name in enumerate(phantom.REGIMES):
    begin=time.perf_counter()
    out=[]
    saf=[]
    for j in range(int(sys.argv[1])):
        sample=phantom.case(int(sys.argv[2]),i,j)
        (im,L,R,F),z,motion=sample[0]
        if len(sys.argv)>3:
            pred=motion,expit(z)
        else:
            pred=calibrate(im,L,R[:,:,::-1],F)
        m,s=measure.evaluate(sample,*pred)
        out.append(m)
        saf.append(s)
    print(name, np.round(np.mean(out,0),5),np.round([np.min(saf,0)[0],*np.max(saf,0)[1:]],3),round(time.perf_counter()-begin,2),flush=True)
