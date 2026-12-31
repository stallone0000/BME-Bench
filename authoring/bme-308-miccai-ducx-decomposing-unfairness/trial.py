import os,sys,time
sys.path[:0]=['/workspace','/tests','/solution']
from cohort import *
from scoring import *
sys.path.insert(0,"/controls")
from importlib import import_module
link=import_module(sys.argv[3] if len(sys.argv)>3 else "estimate").link
from audit import run_single
result=[]
start=time.monotonic()
for index in range(int(sys.argv[2])):
    pilot,t,k=cohort(int(sys.argv[1]),index)
    p=link(pilot,t)
    v=losses(t,k,p,run_single(t,p))
    result.append(v)
    print(index,v,round(time.monotonic()-start,2),flush=True)
print('mean',np.mean(result,0),'max',np.max(result,0))
