import numpy as np,sys,time,os
from phantom import generate
from cal import *
def cov(a):
    f=a.reshape(-1,8,8,8,8).transpose(0,1,3,2,4).reshape(-1,64,64)
    f=f-f.mean(-1,keepdims=True)
    return (f@f.transpose(0,2,1))[:,*np.triu_indices(64,1)]
def ratio(a,b):return np.sqrt(np.sum((a-b)**2)/np.sum(b**2))
for i in range(12):
    ts=time.time()
    a,r,q,x,z,h,t=generate(398,i)
    model=calibrate(a,r)
    pred=synthesize(predict(q,model)).sum(1)
    met=[ratio(cov(pred),cov(h))]
    if len(sys.argv)>1:
        from infer import infer
        fields,prob=infer(x,predict(z,model))
        pos=t.sum((2,3))>0
        met.extend([np.sqrt(np.mean((prob[pos]-1)**2)),np.sqrt(np.mean(prob[~pos]**2)),ratio((fields*prob[...,None,None]).sum(1),t.sum(1)),np.abs(fields[pos]/fields[pos].sum((1,2),keepdims=True)-t[pos]/t[pos].sum((1,2),keepdims=True)).sum((1,2)).mean()/2])
    print(i,np.round(met,4),round(time.time()-ts,2),flush=True)
