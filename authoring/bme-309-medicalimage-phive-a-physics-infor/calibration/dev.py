from phantom import *
from metrics import metrics
from interface import pack
from engine import Engine
import time,sys
start=time.time()
results=[]
for i,spec in enumerate(PANELS[:int(sys.argv[1])]):
    scores=[]
    for args,target in regime(int(sys.argv[2]),i):
        members=Engine().predict_ensembles(*args)
        scores.append(metrics(pack(members,len(args[0])),target,args[-1]))
    result = np.mean(scores,0)
    print(i,result.round(6), round(time.time()-start,2),flush=True)
    results.append(result)
print(np.mean(results,0),np.max(results,0))
