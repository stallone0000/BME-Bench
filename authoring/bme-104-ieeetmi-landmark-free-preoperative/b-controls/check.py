import sys
sys.path.extend(['/tests','/public'])
from phantom import *
import engine
from hashlib import sha256
rng=np.random.default_rng(905)
rows=[]
for g in range(12):
 for j in range(3):
    raw,T=acquisition(g,j)
    rigid,P,s,z=T
    V,F,K=map(raw.get,['V','F','K'])
    assert len(F)==2*len(V)-4
    assert np.all(np.unique(np.sort(np.vstack([F[:,[i,i-1]] for i in range(3)]),1),axis=0,return_counts=True)[1]==2)
    r=Rotation.align_vectors(rigid-rigid.mean(0),V)[0].as_matrix()
    t=rigid.mean(0)
    # Recover the in-span clean motion, leaving the out-of-span residual.
    B=np.concatenate([raw['bulk'],raw['local']*raw['gate'][:,None,None]],axis=2)
    coef=np.linalg.lstsq(B.reshape(-1,22),((P-t)@r-V).ravel(),rcond=None)[0]
    assert abs(coef).max()<4
    init=(s,r,t)
    pred=engine.reconstruct(raw,init,(s,np.zeros(3),np.zeros(3),coef[:6],coef[6:]))
    rows.append(score(raw,T,init,pred))
    assert max(score(raw,T,init,(s,r,P)))<1e-9
    A,B,C=P[F].transpose(1,0,2)
    inv=np.linalg.inv(np.stack([A,B,C],2))
    for y,x in zip(rng.integers(H,size=64),rng.integers(W,size=64)):
        w=inv@np.linalg.solve(K,[x,y,1])
        depth=w[(w>=0).all(1)].sum(1)
        assert abs((1/depth.max() if depth.size else 0)-z[y,x])<1e-7
    if g+j==0:
        for bad in [np.full(1630,np.nan),np.zeros(1630),np.ones(1629),np.ones(1630)]:
            try: engine.replay(raw,bad)
            except ValueError: continue
            raise AssertionError('malformed replay')
print('projection pooled',np.mean(rows,axis=0),'worst group',np.array(rows).reshape(12,3,6).mean(1).max(0),'worst frame',np.max(rows,axis=0))
