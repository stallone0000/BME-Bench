#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run --rm -i --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/authoring/$id/a-controls/standalone_bypass:/bypass:ro" -e PYTHONPATH=/tests:/bypass bmebench-a-$id:dev python3 - <<'PY'
from scans import *
from engine import grid
from physics import fft2c,ifft2c,im2row,row2im
from reconstruct import reconstruct
for i in range(24):
    train,truth=make(i)
    x,k,p,b,bad=truth
    assert np.allclose(grid(x.shape[1:]),b)
    assert np.allclose((abs(train['sens'])**2).sum(-1),1)
    assert np.allclose(p,p[0]+(train['times']/train['times'][-1])[:,None,None]*(p[-1]-p[0]))
    assert (abs(p)<=[1.5,2,2]).all() and not p[:,0].any()
    assert not train['y'][train['shot']==-1].any()
    assert not np.any(bad & (train['shot'][...,None]<=0))
    for e,y in enumerate(k):
        data=train['sens']*x[e,...,None]
        assert np.allclose(fft2c(data),y,atol=1e-6)
        assert np.allclose(ifft2c(y),data,atol=1e-6)
        assert np.allclose(row2im(im2row(y,(3,3)),y.shape,(3,3)),y,atol=1e-6)
    result=metrics(train,truth,x,p)
    assert (result[:4]==0).all() and result[4]>0
    z,q=map(np.stack,zip(*(reconstruct(train['y'][e],train['sens'],train['shot'][e],train['nav'][e],train['noise'][e],train['nav_noise'][e]) for e in range(4))))
    assert z.shape==x.shape and p.shape==q.shape and np.isfinite(z).all() and np.isfinite(q).all()
    print(i,result[-1],np.linalg.norm(z-x)/np.linalg.norm(x))
PY
