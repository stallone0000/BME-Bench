from pathlib import Path
import numpy as np
path=Path('/task/tests/data')
mins=np.full(9,np.inf)
maxs=-mins
for i in range(12):
    for ext in ['fit','move']:
        values=np.fromstring((path/f'{i}.{ext}').read_text(),sep=' ')
        n,m,k=map(int,values[:3])
        h,dt,tau=values[3:6]
        offset=6+6*n+m
        particles=values[6:6+6*n].reshape(n,6)
        assert set(particles[:,-1])=={0,1,2,3}
        f=values[offset:offset+44*k].reshape(k,44)
        b=f[:,:26].reshape(2*k,13)
        q=[n,m,k,h,dt,tau,b[:,3].min(),b[:,4:7].min(),0]
        mins=np.minimum(mins,q)
        maxs=np.maximum(maxs,[*q[:6],b[:,3].max(),b[:,4:7].max(),np.linalg.norm(b[:,7:10],axis=1).max()])
        assert np.linalg.norm(b[:,10:],axis=1).max()<.3
        if ext=='fit':
            rest=values[offset+44*k:].reshape(k+1,12+3*m)
            assert (rest[0]>0).all()
            for chunks in [rest[1:,:12].reshape(-1,6),rest[1:,12:].reshape(-1,3)]:
                assert ((chunks==-999).all(1)|(chunks!=-999).all(1)).all()
        else:
            assert offset+44*k==len(values)
            truth=np.load(path/f'{i}.npy')
            assert len(truth)==10+2*(2+k*(12+3*m)+12*n)
            assert np.isfinite(truth).all()
            print(i, 'particles',n,'steps',k,'grid',h,'tau',tau,'tool masses',b[:2,3],'J',truth[10:12])
print('domain',mins,maxs)
assert (mins[:8]>=[400,12,36,1,.04,.2,5,5]).all()
assert (maxs<=[900,36,80,1.6,.08,1.5,60,1000,1]).all()
