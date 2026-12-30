"""Post-freeze differential checks. No scored fixtures are changed on disk."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
from scans import profiles,generate
from judge import score,rms
from acquisition import reconstruct,calibrate
for row,field,values in [(1,1,[0,3,5,7,9]),(3,2,[0,.01,.02,.035])]:
    original=profiles[row]
    for value in values:
        variant=list(original)
        variant[field]=value
        profiles[row]=tuple(variant)
        errors=[]
        for i in [row*2,row*2+1]:
            s,truth,Y,raw=generate(i)
            m=s['valid']
            signal=np.where(m,calibrate(raw,s['network']),0.)
            assert np.max(abs(signal-np.where(m,Y,0.)))<1e-10
            out=reconstruct(signal,s)
            errors.append(score(s,truth,out))
            x,c,d,e=out
            for est,group in [(c,x[None]),(d,truth[:1]),(e,truth[1:])]:
                ref=[]
                for g in [group,*np.split(group,5,axis=1)]:
                    a=g-g.mean(1,keepdims=True)
                    ref.append(np.corrcoef(a.reshape(-1,160).T))
                if est is c: assert np.max(abs(est-ref))<1e-7
                if est is e:
                    residual=(est-ref)[:,np.triu(np.ones((160,160),bool),1)]
                    assert abs(rms(residual)-errors[-1][-1])<1e-12
                if est is d:
                    residual=(est-ref)[0][np.triu(np.ones((160,160),bool),1)]
                    assert abs(rms(residual)-errors[-1][2])<1e-12
        print(row+1,value,*rms(np.array(errors),0),flush=True)
    profiles[row]=original
