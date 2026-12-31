from phantom import make,profiles
from metrics import score
from engine import predict
import numpy as np,sys,time
start=time.time()
all=[]
for i in range(len(profiles)):
    row=[]
    for j in range(int(sys.argv[2])):
        inputs,truth=make(int(sys.argv[1]),i,j)
        p,d=predict(*inputs)
        s=score(p,d,truth,inputs[1])
        t,o=truth
        row.append([*s,d.max(),np.percentile(d[t],5),d[o].mean(),*[1-2*(p[k]*m).sum()/(p[k].sum()+m.sum()) for k,m in enumerate(truth)]])
    all.append(row)
    print(i,np.mean(row,0).round(4),flush=True)
print('mean',np.mean(all,(0,1)),'max',np.max(all,(0,1)),'min',np.min(all,(0,1)),time.time()-start)
