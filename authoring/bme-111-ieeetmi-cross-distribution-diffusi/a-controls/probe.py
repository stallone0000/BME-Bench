import numpy as np,time,sys
from sampler import Sampler
from leapCT import CTReconstructor
from scans import generate
from metrics import scores
sampler=Sampler()
t=time.time()
for i in map(int,sys.argv[1:]):
    data,truth=generate(i)
    recon=CTReconstructor(data)
    z=np.zeros_like(truth[0])
    for stage in range(4):
        x,d,b,token,scale=recon.apply_data_consistency(z,stage)
        z=sampler.advance(x,data['mask'],stage,token,scale)
        print(i,stage,round(time.time()-t,2),np.round(scores(data,truth,(z,d,b)),5),flush=True)
