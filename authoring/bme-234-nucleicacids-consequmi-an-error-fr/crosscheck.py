import ctypes as ct, numpy as np
lib=ct.CDLL('/tmp/check.so')
rng=np.random.default_rng(8311)
for width in [1,7,30,111,211]:
 for _ in range(80):
    r=rng.integers(0,5,(6,width),dtype='u1')
    r[rng.random(r.shape)<rng.random()]=0
    a=np.frombuffer(b'*ACGT',dtype='u1')[r]
    y=np.empty((5,3),'i4')
    z=y.copy()
    lib.score(6,width,5,ct.c_void_p(a.ctypes.data),ct.c_void_p(z.ctypes.data))
    lib.audit(6,width,5,ct.c_void_p(r.ctypes.data),ct.c_void_p(y.ctypes.data))
    assert np.array_equal(y[:,:2],z[:,:2]) and np.array_equal(y[1:,2],z[:-1,2])
    if width<=30:
        for s,d in zip(r[:-1],z[:,0]):
            v=list(range(np.count_nonzero(r[-1])+1))
            for c in s[s!=0]:
                w=[v[0]+1]
                for j,b in enumerate(r[-1][r[-1]!=0]):
                    w.append(min(w[-1]+1,v[j+1]+1,v[j]+int(c!=b)))
                v=w
            assert v[-1]==d
print('distance tests passed')
