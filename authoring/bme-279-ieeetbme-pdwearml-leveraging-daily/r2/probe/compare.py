from verify import MetricAccumulator,_window_view
from runner import process
from workloads import generate_triplet
import numpy as np
for i in range(4):
 acc=MetricAccumulator()
 rows=[]
 for k in range(64):
    fs=100+100*(k%2)
    raw,ref=generate_triplet(i,k,fs)
    pred=process(raw,fs)
    acc.update(ref,pred,fs)
    x,y=_window_view(ref,fs),_window_view(pred,fs)
    r=lambda a: np.sqrt(np.mean(np.sum(a*a,-1),-1))
    rx=r(x)
    ry=r(y)
    diff=r(y-x)
    rows.append(np.stack([rx,ry,diff],axis=1))
 x,y,d=np.vstack(rows).T
 print(i,{k:round(v,5) for k,v in acc.means().items()})
 for m in [.025,.04,.06,.08]:
    a=x<=m
    print(m,'leak,error,overshoot,undershoot',np.round([y[a].mean(),d[a].mean(),np.maximum(y[a]-x[a],0).mean(),np.maximum(x[a]-y[a],0).mean()],5))
 print('active bias',np.mean((y-x)[x>=.18]),flush=True)
