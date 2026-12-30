from generate import *
from score import *
size=0
for c in range(4):
    for j in range(180):
        r,y,z=draw(c,j)
        size+=z.size
        assert np.array_equal(r.valid,(r.depth[:,:2].min(1)>=10)[:,None]&(r.depth[:,2:]>=10))
        assert np.all(r.support<=r.reads)
        for k in range(2):
            ends=np.where(r.bridge[:,k]>=0)[0]
            left=r.bridge[ends,k]
            assert (left<ends).all() and (left[1:]>=ends[:-1]).all()
        o=y.astype(float)
        d=np.abs(np.diff(o,axis=0,prepend=o[:1]))
        e=np.eye(13)[z*r.valid]
        assert not score(r,y,z,np.concatenate([x.ravel() for x in (o,d,e)]))[:5].any()
print(size,'child rows',size*136,'bytes')
assert size*136<=33554432
r,y,z=draw(0,0)
r.valid[:]=True
z[:]=1
o=np.zeros(y.shape)
d=o.copy()
e=np.zeros((*z.shape,13))
e[...,1:3]=.5
x=np.concatenate([a.ravel() for a in (o,d,e)])
assert score(r,y,z,x)[3]==0
r.valid[0,0]=False
for index,value in [(0,np.nan),(0,np.inf),(0,-1),(0,.7),(o.size,.4),(-1,.2),(-1,0)]:
    w=x.copy()
    w[index]=value
    r.valid[0,0]=value!=0
    try: score(r,y,z,w)
    except ValueError: continue
    raise AssertionError(index)
print('tie and seven invalid predictions checked')
