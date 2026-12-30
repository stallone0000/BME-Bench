import sys,time
sys.path[:0]=['/workspace','/tests']
from phantom import *
from predict import ModelInference
s=time.monotonic()
res=[]
for i in range(12):
 for rep in range(2):
    c,(f,d,B,t,truth)=make(i,rep)
    out=ModelInference(c).run()
    a=out['maps']
    assert np.allclose(out['coeff'],B)
    assert np.allclose(a,simulate(c,B,out['d'],out['focus']))
    err=np.abs(a-t)
    x,y=c['edges'].T
    k=np.flatnonzero(c['leads']==out['lead'])[0]+1
    row=[np.linalg.norm(c['xyz'][out['focus']]-c['xyz'][f]),np.sqrt(np.mean(np.log(d/out['d'])**2))*100,100*err[0].sum()/t[0].sum(),100*err[k].sum()/t[k].sum(),np.abs((a[k,x]-a[k,y])-(t[k,x]-t[k,y])).mean(),np.mean((a[1:].max(1)-t[1:].max(1))**2)**.5,t[k].max()-t[1:].max(1).min()]
    picks=out["picks"]; ok=(truth==picks)&(truth>=0)
    row.extend([100*(1-ok.sum()/max(1,(picks>=0).sum())),100*(1-ok.sum()/(truth>=0).sum())])
    print(i,rep,' '.join('%.4f'%v for v in row), flush=True)
    res.append(row)
print('mean',np.mean(res,axis=0),'max',np.max(res,axis=0),'seconds',time.monotonic()-s)
