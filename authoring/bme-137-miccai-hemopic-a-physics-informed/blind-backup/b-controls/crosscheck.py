import numpy as np
import pipeline
from experiment import batch,replay
stats=np.zeros(4)
bounds=[]
for i in range(12):
    for j in range(5):
        d,(a,p,c,m)=batch(i,j)
        assert np.all((p>=[3,.18,2,.25,0,0,0])&(p<=[140,13,40,2.5,7,1,.4]))
        assert np.all(np.linalg.norm(c[:,:,2]-c[:,:,0],axis=-1)>0)
        assert np.all(np.linalg.norm(c[:,:,:2],axis=-1)>0)
        pipeline.recover_input=lambda d:a
        pipeline.fit_scan=lambda d,a:p
        out=pipeline.report(d)
        stats[:2]=np.maximum(stats[:2],[abs(c-out['states']).max(),abs(m-out['maps']).max()])
        p[:,::2]=[3,13,2,.25,7,0,0]
        p[:,1::2]=[140,.18,40,2.5,0,1,.4]
        c,m,_=replay(d,a,p)
        out=pipeline.report(d)
        stats[2:]=np.maximum(stats[2:],[abs(c-out['states']).max(),abs(m-out['maps']).max()])
print(stats)
assert max(stats)<1e-8
