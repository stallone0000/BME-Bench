"""Check both complete simulated suites and metric conventions."""
import numpy as np
import generate, score
from types import SimpleNamespace
for seed in [generate.SEED,int(open('/audit/fresh.seed').read())]:
    generate.SEED=seed
    rows=valid=windows=count=0
    for c in range(4):
        for j in range(generate.REPS):
            p,y,z=generate.draw(c,j)
            T,N=z.shape
            assert (2<=T<=144 and 2<=N<=5 and ((y==0)|(y==1)).all() and ((z>=0)&(z<=12)).all())
            assert np.all(np.diff(p.pos)>0) and (p.unit>=1).all() and (p.unit<=10).all()
            assert np.array_equal(p.valid,(p.depth[:,2:]>=10)&(p.depth[:,:2].min(1)>=10)[:,None])
            assert (p.peer!=np.arange(N)[None,:,None]).all() and (p.contrast[0]==-1).all()
            assert np.all((p.peer>=0)&(p.peer<N))
            assert np.all((p.candidate>=1)&(p.candidate<=12))
            assert (p.calls%p.unit[:,None,None,None]==0).all() and (np.diff(p.calls,axis=-1)>=0).all()
            assert (p.parents%p.unit[:,None,None]==0).all() and (np.diff(p.parents,axis=-1)>=0).all()
            assert (p.desc%p.unit[:,None]==0).all() and (p.desc>=0).all()
            assert ((p.calls[:,:,1,0]==0)==(p.calls[:,:,1,1]==0)).all()
            assert (p.support<=p.reads).all() and (p.reads<=20).all()
            a,b=p.calls[:,:,0,:].transpose(2,0,1)
            def gap(x): return abs(x[:,:,None]-p.parents.reshape(T,1,4)).min(-1)
            assert np.array_equal(np.where(gap(a)>=gap(b),a,b),p.probe)
            assert len(set(p.tracked))==2
            assert np.all(p.switch[0]==0) and np.all(p.relay[0]==0)
            assert np.array_equal(p.bridge<0,p.parity<0)
            for side in range(2):
                ends=np.flatnonzero(p.bridge[:,side]>=0)
                begin=p.bridge[ends,side]
                assert (begin<ends).all() and (begin[1:]>=ends[:-1]).all()
            spans=np.flatnonzero(np.diff(np.r_[False,p.focus>=0,False])).reshape(-1,2)
            assert np.all(p.start[p.focus<0]==0)
            for i,end in spans:
                assert end>=i+2 and (p.focus[i:end]==p.focus[i]).all() and p.start[end-1]==0
            rows+=z.size
            valid+=p.valid.sum()
            windows+=len(spans)
            count+=(z[p.valid]>0).sum()
    assert rows*136<=33554432
    print(seed, 'child rows',rows,'valid',valid,'windows',windows,'valid events',count,'bytes',rows*136)
p=SimpleNamespace(focus=np.array([-1,-1]),valid=np.ones((2,2),bool),candidate=np.array([1,2]),unit=np.array([2,3]))
y=np.ones((2,2,2),int)
z=np.array([[1,2],[0,2]])
o=np.ones_like(y,float)
d=np.zeros_like(o)
e=np.eye(13)[z]
e[0,:,:]=0
e[0,:,1:3]=.5
e[1,1,0]=.6
e[1,1,2]=.4
def data():return np.concatenate([a.ravel() for a in (o,d,e)])
# A hit, a wrong positive class and a missed event. Recurrence errors
# cancel in row zero, and the other row's error is shared across two children.
np.testing.assert_allclose(score.score(p,y,z,data()),[0,0,1.72,3,.09,.18,4,4])
for arr,loc,v in [(d,(0,1,0),.1),(d,(1,0,1),.1),(e,(1,1,2),.45),(p.valid,(1,1),False)]:
    old=arr[loc]
    arr[loc]=v
    try: score.score(p,y,z,data())
    except ValueError: pass
    else: raise AssertionError()
    arr[loc]=old
print('Tie, threshold, group denominators, joint, sentinel and simplex checks passed')
p.focus[:]=0
o[0,0,0]=0
d[1,0,0]=1
weighted=score.score(p,y,z,data())
np.testing.assert_allclose(weighted[[0,1,6]],[16.,8.,18.])
np.testing.assert_allclose(score.metrics(weighted)[[0,1,5]],np.sqrt([16/18,8/18,.18/4]))
print('Focal edge weight, normalization and RMS recurrence checked')
