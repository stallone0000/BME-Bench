from pathlib import Path
import io
import sys
import numpy as np

sys.path[:0]=['/workspace','/tests']
import check
from population import Population

lib = check.core()
rng = np.random.default_rng(198)
a = rng.normal(size=(2,2,8,40,64))
def direct(a):
    v = a-a.mean((1,2),keepdims=True)
    s = np.broadcast_to(v.mean(2,keepdims=True),v.shape)
    m = np.broadcast_to(v.mean(1,keepdims=True),v.shape)
    return np.stack([s,m,v-s-m],axis=1)
u = direct(a)
print('max factor discrepancy',np.abs(u-lib.components(a)).max())
np.testing.assert_allclose(u,lib.components(a),atol=2e-14)
for regime in range(12):
    (tx,b,cue),(y,lag,z) = check.sample(regime,[421,regime])
    assert np.all((y%8==cue%8) | (y//8==cue//8))
    assert np.all((tx==-1)==(tx[:,0:1]==-1))
    assert np.all(np.bincount(cue+16*b)==2)
    assert np.max(np.abs(z.mean((1,2))))<1e-10 and abs(z).max()<=65
    np.testing.assert_allclose(check.score(lib,(np.eye(16)[y],lag,z),(y,lag,z)),0)
    w = direct(z)
    v = (z-z.mean(2,keepdims=True)).mean(axis=3)
    v -= v.mean(axis=-1,keepdims=True)
    gram = np.array([[np.mean([np.mean(v[f,0,i]*v[1-f,1,j]) for f in range(2)]) for j in range(8)] for i in range(8)])
    h = [np.vdot(t,q)/t.size for t,q in zip(w[0],w[1])]
    np.testing.assert_allclose(check.geometry(w),np.r_[h,gram.flatten()/4],atol=1e-11)
for fault in range(6):
    p=np.eye(16)[y]
    l=lag.astype(float)
    x=z.copy()
    if fault==0: p[0,0]=np.nan
    if fault==1: p[0,:]=0
    if fault==2: l[6]=31
    if fault==3: x[0,0,0,1,1]=66
    if fault==4: x+=1.
    if fault==5: p[1,1]=-.0001
    obj=type('Pipe',(),dict(stdin=io.BytesIO(),stdout=io.BytesIO(p.tobytes()+l.tobytes()+x.tobytes())))
    try:
        check.predict(obj,[])
    except ValueError:
        continue
    raise AssertionError(fault)
print('Independent operator, summary, perfect-score and six invalid-output tests passed')
