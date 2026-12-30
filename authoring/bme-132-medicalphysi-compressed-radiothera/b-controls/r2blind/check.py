import numpy as np
import json
from courses import course
from engine.factors import calibrate,split
from engine.optimization import Optimization
saved=json.load(open('/audit/oracle.json'))
for i in range(12):
    c,A,Ts=course(i)
    S,H,W=split(A,c['threshold_perc'],c['rank'])
    S.data,H,W=calibrate(c,S,H,W,A-S.toarray()-H@W)
    B=S.toarray()+H@W
    nums=[]
    dens=[]
    F=c['fractions']
    u=c['rx']/F
    for j in range(4):
        idx=c['region']==j
        v=c['cc'][idx]
        for coord in [None,*c['xyz'][idx].T]:
            mode=v if coord is None else v*(coord-np.average(coord,weights=v))
            ref=np.average(A[idx],axis=0,weights=v) if coord is None else mode@A[idx]/v.sum()
            est=mode@B[idx]/v.sum()
            factor=v.sum()**2/(mode@mode)
            nums.append(factor*np.sum((est-ref)**2))
            dens.append(factor*np.sum(ref**2))
    sens=(sum(nums)/sum(dens))**.5
    ledger={k:np.zeros(len(A)) for k in ['delivered','predicted','squares','predicted_squares']}
    cost=0.
    for t,T in enumerate(Ts):
        x=Optimization(dict(c,**ledger,step=t,transfer=T)).plan(S,H,W)
        z=T@x
        d=A@z/u
        e=(S@z+H@(W@z))/u
        for k,y in zip(ledger,[d,e,d*d,e*e]): ledger[k]+=y
        for j,weight in enumerate([.4,.32,.28],1):
            a=d[c['region']==j]
            cost+=weight*(a@a)/len(a)
        q=x.reshape(c['shape'])/u
        cost+=1.2*np.mean((q[:,:,1:]-q[:,:,:-1])**2)+.8*np.mean((q[:,1:]-q[:,:-1])**2)
    burden=(cost/F)**.5
    expected=saved['cases'][i]['metrics']
    print(i,sens,burden,flush=True)
    np.testing.assert_allclose([sens,burden],[expected['Sensitivity'],expected['Burden']],rtol=1e-9)
