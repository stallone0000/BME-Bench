import sys
sys.path.insert(0,'/source')
from trains import *
for i in range(24):
    d,t=scan(i)
    X,K,P,B,I=t
    H,W,C=d['sens'].shape
    assert np.max(abs(X))<=1 and np.all(abs(P)<=[1.5,2,2])
    assert np.all(P[:,0]==0) and np.allclose(np.sum(abs(d['sens'])**2,-1),1,atol=1e-6)
    assert np.all((d['shot']==0).sum((1,2))==81)
    assert np.all(d['y'][d['shot']<0]==0)
    assert np.allclose(np.linalg.norm(X),np.linalg.norm(K),rtol=1e-6)
    v=metrics(d,t,X,P)
    assert np.all(v[:4]==0) and v[-1]<limits[i//6+1,-1]
    assert np.allclose(np.diff(P,axis=0)/np.diff(d['times'])[:,None,None],(P[3]-P[0])/d['times'][-1])
    print(i,H,W,C,round((d['shot']>=0).mean(),4),v[-1])
