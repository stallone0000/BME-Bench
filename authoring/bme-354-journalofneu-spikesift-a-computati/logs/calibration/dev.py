from phantom import *
from score import *
from arraycore.pipeline import sort_epoch
import sys,time
start=time.monotonic()
allrows=[]
for i in range(12):
    part=[]
    for k,(x,w,y,d,truth) in enumerate(synthesize(int(sys.argv[1]),i)):
        shift,events=sort_epoch(x,w,y)
        v=counts(d,truth,shift,events)
        if 'detail' in sys.argv: print(i,k,round(d,2),round(shift,2),v[:5],metrics(v).round(4))
        part.append(v)
        if k+1==int(sys.argv[2]):break
    allrows.append(np.sum(part,0))
    print(i,metrics(allrows[-1]).round(5), round(time.monotonic()-start,2),flush=True)
print(np.sum(allrows,0),metrics(np.sum(allrows,0)))
