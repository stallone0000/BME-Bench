"""Raw panel invariants, scoring boundary cases and hard rejection."""
import numpy as np
from cohort import REGIMES, REPS, generate
from metrics import evaluate,summary
total=0
for name in REGIMES:
    for j in range(REPS):
        p,(y,z,c)=generate(name,j)
        t,n=p['valid'].shape
        total+=t*n
        assert (np.diff(p['pos'])>0).all()
        assert (p['valid']==((p['depth'][:,:2].min(1)>=10)[:,None] & (p['depth'][:,2:]>=10))).all()
        assert np.array_equal(z[1:],np.diff(y,axis=0)!=0)
        assert not z[0].any() and c.min()>=0 and c.max()<=12
        assert len(set(p['tracked']))==2
        assert (p['support']<=p['reads']).all() and (p['support']>=0).all()
        assert (p['reads']<=20).all() and (p['reads']>=0).all()
        assert ((p['calls']%p['unit'][:,None,None,None])==0).all()
        assert ((p['parents']%p['unit'][:,None,None])==0).all()
        assert (np.diff(p['calls'],axis=-1)>=0).all() and (np.diff(p['parents'],axis=-1)>=0).all()
        for side in [0,1]:
            prev=-1
            for i,u in enumerate(p['bridge'][:,side]):
                if u<0:
                    assert p['parity'][i,side]==-1
                else:
                    assert prev<=u<i and p['parity'][i,side] in [0,1]
                    prev=i
        actual=p['calls'][:,:,0]
        parent=p['parents'].reshape(t,1,1,4)
        ix=abs(actual[...,None]-parent).min(-1).argmax(-1)
        assert (np.take_along_axis(actual,ix[...,None],-1)[...,0]==p['probe']).all()
assert total*136<32*1024**2
print('panels',REPS*len(REGIMES),'child rows',total,'output bytes',total*136)
v=np.array([[True,True],[True,False]])
p={'valid':v,'unit':np.array([1,3])}
u=np.full((2,2,2),.25)
u[1]=.75
x=np.zeros_like(u)
x[1]=.5
q=np.zeros((2,2,13))
q[...,0]=1
q[0,0,:3]=[0,.5,.5]
q[0,1,:2]=[.5,.5]
truth=np.zeros_like(u,dtype=int),np.zeros_like(x,dtype=bool),np.array([[1,0],[2,5]])
pred=[u,x,q]
a=evaluate(p,truth,pred)
np.testing.assert_allclose(a,[[3.5,4],[1,4],[3,3],[2,3],[.3125,3]])
assert len(summary([a],'pooled'))==5
bad=0
for i,key,value in [(0,(0,0,0),np.nan),(0,(0,0,0),1.01),(1,(0,0,0),1e-10),
                    (1,(1,0,0),.4999998),(2,(0,0,1),.51),(2,(1,1,0),.99999999),
                    (2,(1,1,1),1e-10)]:
    arr=[x.copy() for x in pred]
    arr[i][key]=value
    try:
        evaluate(p,truth,arr)
    except AssertionError:
        bad+=1
assert bad==7
print('boundary fixture passed, rejections',bad)
