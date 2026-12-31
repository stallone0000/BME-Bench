from phantom import *
import time, sys, resource
from system_cbct import run
start=time.monotonic()
for k in range(12):
    vals = []
    for i in range(int(sys.argv[2])):
        s,y,x,d = case(int(sys.argv[1]),k,i)
        v,w=run(s)
        vals.append(metrics(y,x,d,v,w))
    print(k,np.mean(vals,0).round(5),round(time.monotonic()-start,2),flush=True)
print('peak',resource.getrusage(0).ru_maxrss)
