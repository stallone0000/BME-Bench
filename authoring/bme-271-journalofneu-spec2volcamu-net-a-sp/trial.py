from phantom import *
from score import metrics
from model import Reconstruction
from time import monotonic
import sys
start=monotonic()
out=[]
for i in range(12):
    res=[]
    for j in range(int(sys.argv[2])):
        d,truth=generate(int(sys.argv[1]),i,j)
        a,b,v=Reconstruction()(**d)
        res.append(metrics(truth,(a[M:],b,v),d['mask']))
    out.append(np.mean(res,axis=0))
    print(i,np.round(out[-1],6),round(monotonic()-start,2),flush=True)
print('mean',np.mean(out,axis=0),'max',np.max(out,axis=0))
