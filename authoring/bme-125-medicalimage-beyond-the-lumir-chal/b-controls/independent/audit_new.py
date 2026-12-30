from phantom import *
from metrics import *
p = np.indices((7,8,9),dtype=float)
assert orientation(p)[1]==1
for f in (0,-1):
    try:
        orientation(p*np.array([f,1,1])[:,None,None,None])
    except ValueError: pass
    else: raise AssertionError
a=np.arange(1,9).reshape(2,2,2)
assert nearest(a,np.array([[.5,-.01,1.01,1],[.5,0,0,1],[.5,0,0,1]]).reshape(3,2,2,1).repeat(2,axis=3)).ravel().tolist()==[8,8,0,0,0,0,8,8]
for i in range(12):
    imgs,s,r,l=make(i)
    for k in range(2):
        x=np.indices(l[k].shape)
        a,b=imgs[k],imgs[1-k]
        err=[np.mean((a-nd.map_coordinates(b,x+sg*r[k],order=1,mode='nearest'))**2) for sg in (1,0,-1)]
        assert err[0]<err[1]<err[2]
        vals,low=score(r[k],r[1-k],r[k],r[1-k],l[k],l[1-k],s,745+2*i+k)
        assert max(vals)<1e-12
        print(i,k,low,*err)
