import sys, time
sys.path[:0]=['/workspace','/tests']
from phantom import *
from acquisition import *
from grade import metrics
for i in map(int,sys.argv[1:]):
    t=time.time()
    y,s,x=phantom(i,0,calibrate)
    z,raw,c=reconstruct(y,s)
    print(i, np.round(metrics(x,s,z,raw,c),5),round(time.time()-t,2),flush=True)
