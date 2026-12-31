import sys,time
sys.path[:0] = ['/workspace','/tests']
import pipeline,phantom,metrics
import numpy as np
start=time.time()
out=[]
for i in range(12):
    r=[]
    for j in range(int(sys.argv[1])):
        scan,p,c=phantom.phantom(np.random.default_rng([int(sys.argv[2]),i,j]),i)
        r.append(metrics.metrics(pipeline.reconstruct(scan),p,c))
    out.append(np.mean(r,0))
    print(i,out[-1].round(6),flush=True)
print("mean",np.mean(out,0),"max",np.max(out,0),time.time()-start)
