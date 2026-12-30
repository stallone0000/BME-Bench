"""Private differential, adjoint and moment checks, independent of the grading code."""
import sys
sys.path[:0]=['/workspace','/tests']
from phantom import generate
from acquisition import calibrate
import numpy as np
from Connect_gen import Inversion,Conn_gen
from Connect_gen_f import generator
rng=np.random.default_rng(3204)
adj=[]; deriv=[]; cohort=[]; rms=[]
for i in range(0,24,2):
    raw,s,clean,y=generate(i)
    op=Inversion(s)
    x=rng.normal(size=op.n)*.1
    u=rng.normal(size=op.n)
    v=rng.normal(size=y.shape)
    op.reset(x)
    J=op.forward(u)
    lhs=np.vdot(J,v)
    rhs=np.vdot(op.adjoint(v),u)
    adj.append(abs(lhs-rhs)/max(1,abs(lhs),abs(rhs)))
    num=(op.reset(x+1e-6*u)-op.reset(x-1e-6*u))/2e-6
    deriv.append(np.linalg.norm(num-J)/np.linalg.norm(J))
    signal=calibrate(raw,s['network'])
    signal[~s['valid']]=0
    model=Conn_gen()
    series,ctx=model.coff(signal,s)
    diff=series-clean[0]
    rms.append(np.sqrt(np.mean(diff**2)))
    corr=np.concatenate([model.batch_corrcoef(series[None]),model.batch_corrcoef(series.reshape(5,40,160))])
    subject,group=generator()(corr,s,series,ctx)
    # Direct impulse simulation, separate from the reference's backward recurrence.
    patterns=ctx[0]
    events=np.zeros((60,60,6))
    for j,h in enumerate(s['memory']):
        events[j]=events[j-1]*h
        events[j,j]=np.sqrt(1-h*h)
    profiles=np.einsum('tj,jlg->tgl',s['basis'],events)
    for ind,k in enumerate([slice(None),*np.split(np.arange(200),5)]):
        b=profiles[k]-profiles[k].mean(0)
        cov=np.zeros((160,160))
        for j in range(60):
            p=b[:,:,j][:,s['network']]
            cov+=p.T@p*patterns[s['block'][j]]
        exact=cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal()))
        cohort.append(np.max(abs(exact-group[ind])))
    print(i,adj[-1],deriv[-1],max(cohort),rms[-1],flush=True)
assert max(adj)<1e-10 and max(deriv)<1e-7 and max(cohort)<1e-10
