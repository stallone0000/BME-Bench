import numpy as np
from scans import exam,linear,replay
rng=np.random.default_rng(21491)
for i in range(12):
    prev=None
    for q,x,d,c,H in exam(i):
        if prev is None:
            prev=np.ones((2,len(c)))
        assert np.all(x>=0) and np.all(x<=2.5) and not np.any(x[:,~q['mask']])
        assert np.all(q['encoder'][~q['valid'].any(2)]==d[~q['valid'].any(2)])
        assert np.all(q['sigma']==.0038+.0016*np.clip(q['y']/q['n'],0,1))
        f,g=rng.normal(size=x.shape),rng.normal(size=H.shape)
        dot=abs(np.vdot(linear(q,d,f),g)-np.vdot(f,linear(q,d,g,True)))
        assert dot<1.e-8
        a,b,ds=replay(q,x,d,c,prev)
        assert np.array_equal(a,H)
        # Independent pulse recursion and binwise triangular response
        state=prev.copy()
        alt=np.zeros_like(H)
        for v,k in np.ndindex(d.shape[1],2):
            P=(q['rays'][k][v*len(c):(v+1)*len(c)]@x[k].ravel())
            u=np.convolve(P,[.22+.5*d[k,v],.56,.22-.5*d[k,v]],'same')
            I=q['fluence'][k,v]
            s=q['soft'][k,v]
            photon=I*(s*np.exp(-.036*u)+(1-s)*np.exp(-.018*u))
            flux=photon.copy()
            for j in range(2):
                flux+=q['fraction'][j]*(state[j]-photon)
                state[j]+=(1-q['retention'][j])*(photon-state[j])
            alt[k,v]=c/I-np.log(flux/I)/.026
        err=np.max(abs(alt-H))
        assert err<1.e-10 and np.max(abs(state-b))<1.e-12
        prev=b
        ordinary=q['valid'] & (abs(q['y']-H)<.1)
        unlocked=ordinary.any(2)
        info=np.linalg.norm(ordinary*ds/(.0038+.0016*np.clip(H/q['n'],0,1)),axis=2)
        print(i,q['epoch'],dot,err,ordinary.mean(1).min(),ordinary.mean(2)[unlocked].min(),info[unlocked].min())
