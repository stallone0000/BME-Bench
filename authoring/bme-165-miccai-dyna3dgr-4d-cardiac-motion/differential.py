import numpy as np
from phantom import generate,geometry,draw
import native
lib=native.compile_grid()
rng=np.random.default_rng(1234)
shape=(8,13,12)
pitch=np.array([3.1,1.2,1.6])
# Truncation, off-FOV centers, clipped and overlapping anisotropic elements.
rec=rng.uniform(.2,.8,(6,16))
rec[:,:3]=rng.uniform(-.1,.9,(6,3))*pitch*shape
prec=np.eye(3)[None]*.4+rng.normal(0,.03,(6,3,3))
rec[:,4:13]=prec.reshape(-1,9)
rec[:,13:]=6.1
cot=rng.normal(size=shape)
adj=native.backward(lib,pitch,rec,cot)
fd=np.empty_like(adj)
for i,j in np.ndindex(adj.shape):
    l=rec.copy()
    r=rec.copy()
    l[i,j]-=1e-6
    r[i,j]+=1e-6
    fd[i,j]=np.sum((native.render(lib,shape,pitch,r)-native.render(lib,shape,pitch,l))*cot)/2e-6
err=np.max(abs(fd-adj)/(1+abs(adj)))
print("finite-difference record error",err)
assert err<1e-8
c,y=generate(5,1234)
for axis in range(3):
    step=np.eye(3)[axis]*1e-5
    right=geometry(dict(c,center=c['center']+step))[0]
    left=geometry(dict(c,center=c['center']-step))[0]
    err=np.max(abs((right-left)/2e-5-c['spatial'][:,:,axis]))
    print("response derivative",axis,err)
    assert err<1e-9
for seed in [194350,3788756796,64182873]:
    result=[]
    for i in range(12):
        c,(u,f,j,img,v)=generate(i,seed)
        assert np.allclose(c['mix'].sum(2),1)
        assert np.allclose(c['weights'].sum(1),1)
        assert np.allclose(c['basis'].transpose(0,2,1)@c['basis'],np.eye(3))
        assert np.allclose(u[0],0) and np.allclose(f[0],1)
        assert np.all(c['cine'][~c['valid']]==0.)
        result.append((j.min(),j.max(),c['valid'].mean()))
    result=np.array(result)
    print(seed,"truth Jacobian",result[:,0].min(),result[:,1].max(),"valid",result[:,2].min(),result[:,2].max())
    assert result[:,0].min()>=.4 and result[:,1].max()<=1.6
