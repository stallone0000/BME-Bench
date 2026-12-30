import sys
sys.path[:0]=['/tests','/workspace']
from scans import generate
import numpy as np
import acquisition
from judge import fc
peak=0.
for i in range(24):
    s,X,Y,raw=generate(i)
    assert np.all(np.bincount(s['network'])==[18,32,34,22,21,33])
    assert np.array_equal(s['block'],np.arange(60)//5)
    assert np.all(s['memory'][0]==0)
    assert np.linalg.matrix_rank(s['basis'])==60
    assert np.all(np.diagonal(s['library'],axis1=1,axis2=2)>0)
    np.testing.assert_allclose(s['library'].diagonal(axis1=1,axis2=2),1,atol=1e-14)
    np.linalg.cholesky(s['library'])
    assert np.all((s['index']>=0)&(s['index']<160))
    assert np.any(s['index'][:,:,0]==s['index'][:,:,2])
    assert np.all(s['sigma']>0) and np.all((s['shift']>=0)&(s['shift']<1))
    assert (s['valid'].sum(1)==0).sum()==3
    for sign in [-1,1]:
        w=s['mix']+sign*s['slope'][...,None]*np.array([-1.,1.,0.])
        assert w.min()>=0
        np.testing.assert_allclose(w.sum(2),1,rtol=0,atol=5e-16)
    cal=np.max(abs(acquisition.calibrate(raw,s['network'])-Y))
    peak=max(peak,cal)
    assert cal<1e-10
    for runs in [X[:1],X[1:]]:
        for C,part in zip(fc(runs),[runs,*np.split(runs,5,axis=1)]):
            Z=part-part.mean(1,keepdims=True)
            gram=sum(z.T@z for z in Z)
            norm=np.sqrt(np.diag(gram))
            np.testing.assert_allclose(C,gram/np.outer(norm,norm),rtol=0,atol=1e-12)
    print(i,cal,np.max(abs(X[0])),np.mean(~s['valid']),flush=True)
print('max calibration error',peak)
