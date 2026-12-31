import sys
sys.path[:0] = ['/workspace','/tests','/controls']
from phantom import patient
from renderer import lift, render
import numpy as np
from verify import evaluate
import standalone
from scipy.spatial.transform import Rotation

for seed in (272450, int(sys.argv[1])):
    lo, hi, support = 1e3, 0, 1.
    for group in range(12):
        for index in range(7):
            frames, K, prior, truth, surface, q = patient(seed,group,index)
            assert np.isfinite(frames).all() and frames[...,0].min()>=0.
            assert np.array_equal(prior[0],np.eye(4)) and np.array_equal(truth[0],np.eye(4))
            assert (frames[...,1:]>=0).all() and (frames[...,1:]<=1).all()
            z, rgb = surface[...,0], surface[...,1:]
            lo, hi = min(lo,z.min()), max(hi,z.max())
            assert z.min()>18 and z.max()<65
            cloud,n,s2 = lift(z,rgb,K)
            y,x = np.indices(z.shape)
            a = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T*z[...,None]
            assert np.abs(a-cloud[...,:3]).max()<1e-5
            b = np.cross(a[2:,1:-1]-a[:-2,1:-1],a[1:-1,2:]-a[1:-1,:-2])
            assert np.abs(b/np.linalg.norm(b,axis=-1,keepdims=True)-n[1:-1,1:-1]).max()<2e-5
            assert np.allclose(s2,(z/K.diagonal()[:2].mean())**2,rtol=2e-6)
            assert np.rad2deg(Rotation.from_quat(q[:4],scalar_first=True).magnitude())<3
            out,mass=render(z,rgb,K,q)
            support=min(support,mass[6:-6,6:-6].min())
            if index==group==0:
                encoded=b''.join(v.astype('<f8').tobytes() for v in (truth,z,rgb))
                result=evaluate(encoded,truth,K,surface,q)
                assert max(result)<1e-4
                print('self score',result)
                packet=standalone.reconstruct(frames[...,0],frames[...,1:],K,prior)
                assert all(np.isfinite(v).all() for v in packet)
                print('standalone produces',*[v.shape for v in packet])
    assert support>.1
    print('seed',seed,'range',lo,hi,'min mass (clamped at one)',support)
