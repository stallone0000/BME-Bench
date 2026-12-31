import numpy as np,sys,time,os
from phantom import generate
from cal import *
from infer import *
exec(open("a-controls/strong_competent_baseline/matched.py").read())
exec(open('bench.py').read().split('for i in range(12):')[0])
def run(seed):
    scores=[]
    for i in range(12):
        a,r,q,x,z,h,t=generate(seed,i,m=256)
        model=calibrate(a,r)
        pred=synthesize(predict(q,model)).sum(1)
        res=[]
        for impl in [infer,matched][:1 if len(sys.argv)>2 else 2]:
            fv,prob=impl(x,predict(z,model))
            fields=synthesize(fv)
            pos=t.sum((2,3))>0
            met=[ratio(cov(pred),cov(h)),np.sqrt(np.mean((prob[pos]-1)**2)),np.sqrt(np.mean(prob[~pos]**2)),np.mean(np.sqrt(np.sum((fields[pos]-t[pos])**2,(1,2))/np.sum(t[pos]**2,(1,2)))),np.abs(fields[pos]/fields[pos].sum((1,2),keepdims=True)-t[pos]/t[pos].sum((1,2),keepdims=True)).sum((1,2)).mean()/2]
            res.append(met)
        print(i,np.round(np.array(res).ravel(),4),flush=True)
        scores.append(res)
    print('mean',np.round(np.mean(scores,axis=0),5),'max',np.round(np.max(scores,axis=0),5))
run(int(sys.argv[1]))
