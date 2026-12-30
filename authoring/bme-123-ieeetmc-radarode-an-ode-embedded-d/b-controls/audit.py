import numpy as np
from signals import session
total=0
worst=0
for k in range(160):
    gen=session(k)
    def capture():
        source=open('/tests/signals.py').read().replace('rows=[]','rows=[]; history=[]').replace('rows.append','history.append((p,g,A,B,c,L,U)); rows.append').replace('yield radar,quiet,K,np.array(rows)','yield radar,quiet,K,np.array(rows),history')
        env={}
        exec(source,env)
        return env['session'](k)
    L=U=0
    for x,q,h,y,history in capture():
        n=x.shape[1]
        assert all(a.dtype==float and np.isfinite(a).all() for a in [x,q,h,y])
        assert h.shape==(2,2,50,65) and q.shape==(50,1600) and x.shape==(50,n)
        assert not h[..., [0,-1]].any()
        assert np.all((np.linalg.norm(h[:,0],axis=(1,2))>=71)&(np.linalg.norm(h[:,0],axis=(1,2))<=76))
        r=y[:,0]
        assert 90<=r[0]<=135 and 125<=n-r[-1]<=160 and np.min(np.diff(r))>=108-1e-10 and np.max(np.diff(r))<=235+1e-10
        p=np.array(history)[:,0]
        worst=max(worst,abs(np.diff(p)).max())
        assert np.max(abs(p))<=1 and worst<=.29
        for (r,s,d),(p,g,A,B,c,l,u) in zip(y,history):
            assert .85<=g<=1.22 and abs(s)<=1 and abs(d)<=1
            assert l==L and u==U
            assert abs(A-.6*s-.3*l-.1*u)<1e-12 and abs(B-.65*d-.23*u+.12*l)<1e-12
            assert abs(c-r-15+5*s-2*d-4*l+3*u)<1e-10
            L=.78*l+.22*s
            U=.61*u+.39*d
            total+=1
print(total,worst)
