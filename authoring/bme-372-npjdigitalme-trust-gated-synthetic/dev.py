import sys,time
import numpy as np
from phantom import make,REGIMES
from score import evaluate
from importlib.machinery import SourceFileLoader
mods=[SourceFileLoader('m'+str(i),key).load_module() for i,key in enumerate(sys.argv[1:])]
start=time.monotonic()
scores=[]
for j in range(len(REGIMES)):
 row=[]
 for k in range(8):
    inputs, truth = make(7719+100*k,j)
    multi=[]
    for m in mods:
        x=m.recover(*inputs[:3])
        p=m.confidence(*inputs[3:],x)
        multi.append(evaluate(inputs,truth,x,p))
    row.append(multi)
 scores.append(np.mean(row,axis=0))
 print(j,np.round(scores[-1],4),flush=True)
print('MEAN',np.mean(scores,axis=0),'MAX',np.max(scores,axis=0),time.monotonic()-start)
