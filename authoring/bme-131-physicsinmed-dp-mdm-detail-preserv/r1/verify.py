import subprocess,sys
sys.path.insert(0,'/tests')
from scans import *
from physics import fft2c,ifft2c,im2row,row2im
from engine import grid
from pathlib import Path
for g in GROUPS:
    for j in range(REPLICAS):
        scan,(x,k,p,b,outliers)=acquire(g,j)
        assert np.allclose(b,grid(b.shape[:2]))
        assert np.allclose(np.sum(abs(scan['sens'])**2,axis=-1),1)
        assert np.allclose(p,p[0]+(scan['times']/scan['times'][-1])[:,None,None]*(p[-1]-p[0]))
        assert (abs(p)<=[1.5,2,2]).all()
        assert (scan['y'][scan['shot']==-1]==0).all()
        assert not np.any(outliers & (scan['shot'][...,None]<=0))
        for e,y in enumerate(k):
            data=scan['sens']*x[e,...,None]
            assert np.allclose(fft2c(data),y,atol=1e-6)
            assert np.allclose(ifft2c(y),data,atol=1e-6)
            assert np.allclose(row2im(im2row(y,(3,3)),y.shape,(3,3)),y,atol=1e-6)
        er=errors(scan,(x,k,p,b,outliers),x,p)
        assert er[:4]==[0.]*4 and er[-1]>0
        np.savez('/tmp/data.npz',**scan)
        subprocess.run([sys.executable,'reconstruct.py','/tmp/data.npz','/tmp/est.npz'],check=True)
        with np.load('/tmp/est.npz') as result:
            z,q=result['image'],result['p']
            assert z.shape==x.shape and q.shape==p.shape
            assert np.isfinite(z).all() and np.isfinite(q).all()
            print(g,j,er[-1],np.linalg.norm(z-x)/np.linalg.norm(x))
