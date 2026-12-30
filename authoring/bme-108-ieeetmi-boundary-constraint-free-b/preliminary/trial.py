from phantoms import *
from grade import score
import subprocess,time
start=time.perf_counter()
result=[]
for i in range(len(CASES)):
    data,truth=create(i)
    pred=subprocess.run(['./register'],input=data,stdout=subprocess.PIPE,check=True).stdout
    metrics,safety=score(pred,truth)
    print(i,metrics.round(5),np.round(safety,3),round(time.perf_counter()-start,2),flush=True)
    result.append(metrics)
print('mean',np.mean(result,axis=0),'worst',np.max(result,axis=0))
