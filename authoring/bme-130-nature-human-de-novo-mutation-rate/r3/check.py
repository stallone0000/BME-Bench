from generate import chromosome
from score import contribution,losses
import numpy as np
from collections import Counter
count=Counter()
size=0
for s in range(32):
    for i in range(60):
        p,y,e=chromosome(s,i%20,i//20)
        t,n=e.shape
        count[n]+=1
        size+=136*t*n
        assert np.array_equal(p.valid,(p.depth[:,:2]>=10).all(1)[:,None]&(p.depth[:,2:]>=10))
        assert np.all(p.calls[:,:,:,0]<=p.calls[:,:,:,1])
        assert np.all(p.support<=p.reads)
        assert np.all((p.peer!=np.arange(n)[:,None])&(p.peer<n))
        assert (p.calls%p.unit[:,None,None,None]==0).all()
        assert np.all(p.alt<=1) and np.all(p.alt>=-1)
        assert not (p.bridge>=np.arange(t)[:,None]).any()
        for j in range(2):
            ends=np.where(p.bridge[:,j]>=0)[0]
            assert np.all(p.bridge[ends[1:],j]>=ends[:-1])
        d=np.zeros_like(y,float)
        d[1:]=np.abs(np.diff(y,axis=0))
        q=np.eye(13)[e*p.valid]
        assert np.all(contribution(p,y,e,y,d,q)[:6]==0)
print(count,size)
if p.valid.all():
    p.valid[0,0]=False
    q[0,0]=np.eye(13)[0]
for bad in ('nan','interval','simplex','bounds','initial','mask'):
    a,h,v=y.astype(float),d.copy(),q.copy()
    if bad=='nan': a[0]=np.nan
    if bad=='interval': h[1]=1-h[1]
    if bad=='simplex': v[0]=0
    if bad=='bounds': a[0]=1.01
    if bad=='initial': h[0]=1
    if bad=="mask": v[~p.valid]=np.eye(13)[1]
    try: contribution(p,y,e,a,h,v)
    except AssertionError: continue
    raise AssertionError(bad)
print('Six malformed outputs rejected')
# A tied nonzero maximum of 0.5 chooses class one. One wrong signed call counts twice.
p.valid[:]=False
p.valid[0,0]=True
e[0,0]=2
q[:]=np.eye(13)[0]
q[0,0]=0
q[0,0,1:3]=.5
assert contribution(p,y,e,y,d,q)[3]==2
e[0,0]=1
assert contribution(p,y,e,y,d,q)[3]==0
print('Tie and double penalty checked')
