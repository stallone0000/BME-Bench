import numpy as np
import sheet
r=np.random.default_rng(17)
for n in (8,16):
    labels=sheet.groups(n)
    assert np.all(np.bincount(labels)==16)
    m,a=sheet.operators(n,.7,.06)
    k=a-m
    assert np.max(abs(k-k.T).toarray())<1e-14
    assert np.max(abs(k@np.ones(4*n*n)))<1e-14
    assert np.max(abs(m@np.ones(4*n*n)-.25))<1e-14
    np.linalg.cholesky(a.toarray())
    # Test discontinuous data against direct volume and face quadrature.
    f=r.standard_normal((n,n,2,2))
    total=0
    for p in [.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)]:
        v=np.array([1-p,p])
        for d,t in ((.7,f),( .06,f.transpose(1,0,3,2))):
            b=np.einsum('yxji,j->yxi',t,v)
            g=b[:,:,1]-b[:,:,0]
            jump=b[:,:-1,1]-b[:,1:,0]
            total+=.5*d*((g*g).sum()+(2*jump**2-jump*(g[:,1:]+g[:,:-1])).sum())
    assert abs(f.ravel()@(k@f.ravel())-total)<1e-9
    u,w=r.random((2,n*n,10))
    dt=.0002
    q,ion=sheet.reaction(u,w,dt)
    assert np.max(abs(q-w-40*dt*(u-.1*q)))<1e-14
    assert np.max(abs(ion-q-19.5*u*(u-.013)*(u-1)))<1e-14
    assert np.allclose(sheet.camera(n,.8).sum(1),1)
    print(n, 'OK', total)
