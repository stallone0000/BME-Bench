import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np
from phantom import make
from grade import errors
from preprocess_reg import process
t=time.monotonic()
res=[]
for f in range(10):
    row=[]
    for i in range(int(sys.argv[1])):
        data,label=make(97324+100*f+i,f)
        row.append(errors(data,label,*process(data)))
    res.append(np.mean(row,0))
    print(f,res[-1],time.monotonic()-t,flush=True)
print('mean',np.mean(res,0),'max',np.max(res,0))
