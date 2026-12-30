import sys
sys.path.insert(0,'/tests')
from grade import *
for r in range(12):
    for v in range(8):
        g,(frames,spacing,b)=build(r,v)
        losses,counts=score(g,g,spacing[0],b)
        assert counts==[6,0,0] and all(np.allclose(x,0) for x in losses)
        assert all(len(anchors)<=40 for _,_,anchors in frames)
g=np.array([[1,0,3,3,7,7],[1,1,3,3,7,7]],float)
p=g.copy()
p[1,[2,4]]+=1
ls,c=score(g,p,.8,1.25)
assert np.allclose([np.mean(x) for x in ls],[.125,.125,.4,0,.4,.8])
print('96 exact volumes and known single-step displacement passed')
# No overlap and no match, then identical predictions plus a false positive.
q=g.copy()
q[:,2:]+=30
ls,c=score(g,q,.8,1.)
assert c==[1,1,1] and ls[:2]==[[1.,1.],[1.,1.]] and all(not x for x in ls[2:])
q[:,0]=2
ls,c=score(g,np.vstack((q,g)),.8,1.)
assert c==[1,0,1] and np.mean(ls[1])==.5 and np.mean(ls[0])==0
for invalid in (g[:1],g[[0,0]],g*np.nan,np.vstack((g,g+[1,0,0,0,0,0])),g+[0,0,-4,0,0,0]):
    try:tracks(invalid)
    except AssertionError:continue
    raise RuntimeError('invalid output accepted')
print('Miss, false positive, support, duplicate, NaN, overlap and field tests passed')
