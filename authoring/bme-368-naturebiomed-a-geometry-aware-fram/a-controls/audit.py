"""Cross-check the fixed engine and metric normalization without any candidate."""
import numpy as np
import sys
sys.path[:0]=['/workspace','/tests']
from scipy.linalg import block_diag
from types import SimpleNamespace
from utils.inverse import process_evoked_sim
from metrics import losses
from phantom import epoch
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
rng=np.random.default_rng(217)
np.random.seed(217)
errs=[]
for regime in range(12):
    sample,x=epoch(rng,regime)
    y,K,pos,l,m=sample
    c=len(K)
    W=rng.standard_normal((c,c))*.2
    F=rng.standard_normal((l.size,16))*.2
    H=process_evoked_sim(SimpleNamespace(nave=1,data=y[:,80:]), W,F,*l,*m,[dict(vertno=range(96))]*2,K)[0]
    v=l.copy()
    v[:,0]=v[:,1]
    B=block_diag(*m)@(F*np.sqrt(-np.log(v.ravel()[:,None])))
    coeff=np.linalg.lstsq(np.vstack((W@K@B,np.eye(16))),np.vstack((W@y[:,80:],np.zeros((16,80)))),rcond=None)[0]
    errs.append(np.max(np.abs(H-B@coeff)))
    assert np.allclose(losses(sample,x,x),[0,0,losses(sample,x,x)[2],0,0],atol=1e-10)
    assert np.allclose(losses(sample,x,-x)[[0,1,3,4]],[2,2,2,0])
    assert np.allclose(losses(sample,x,np.zeros_like(x))[:4],[1,1,0,1])
    assert np.allclose(K.mean(0),0) and np.allclose(y.mean(0),0)
    assert np.allclose(m.transpose(0,2,1)@m,np.eye(72))
    assert np.all(l[:,0]==0) and np.all((l[:,1:]>0)&(l[:,1:]<1))
    A=block_diag(*m)
    assert np.allclose(x,A@(A.T@x))
assert max(errs)<1e-9
print('12 independent cases verified, max engine vs augmented SVD error', max(errs))
