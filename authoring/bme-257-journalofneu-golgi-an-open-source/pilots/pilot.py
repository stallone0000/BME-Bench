import time,sys,os
sys.path[:0]=['/workspace','/tests']
import numpy as np, steering, selectivity, grade, phantom, pipeline
start = time.monotonic()
scores=[]
for j in range(int(sys.argv[2])):
    i=j%12
    d, truth = phantom.phantom([int(sys.argv[1]),j],i,steering,selectivity)
    result = pipeline.run(d)
    s=grade.grade(truth,result,d['branch'],steering,selectivity)
    scores.append(s)
    print(i,s,round(time.monotonic()-start,2),flush=True)
print('mean',np.mean(scores,0),'max',np.max(scores,0))
