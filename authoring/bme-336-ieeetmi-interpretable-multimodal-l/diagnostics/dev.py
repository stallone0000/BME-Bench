import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np
from phantom import suite,COUNT
from grade import errors
from preprocess_reg import process
t=time.monotonic()
res=[]
for f,(data,label) in suite(int(sys.argv[1])):
    y=errors(data,label,*process(data))
    res.append(y)
    if len(res)%COUNT==0:
        print(f,np.mean(res[-COUNT:],axis=0), 'max TRE',max(v[0] for v in res[-COUNT:]), time.monotonic()-t,flush=True)
print('mean',np.mean(res,0),'max',np.max(np.array(res).reshape(10,COUNT,5).mean(1),0))
