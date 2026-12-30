import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np
import camera,phantom,metrics
start=time.monotonic()
np.set_printoptions(precision=6,suppress=True)
allv=[]
for d in phantom.DOMAINS:
    vals=[]
    for k in range(int(sys.argv[1])):
        args,truth=phantom.make(d,k)
        result=camera.run(*args)
        m,g=metrics.evaluate(result,truth)
        vals.append(np.r_[m,g])
    v=np.r_[np.mean(vals,0)[:6],np.max(vals,0)[6:]]
    print(d,v,round(time.monotonic()-start,2),flush=True)
    allv.append(v)
print('mean',np.mean(allv,0),'max',np.max(allv,0))
