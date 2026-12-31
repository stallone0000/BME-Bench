import sys
sys.path.insert(0, '/tests')
import numpy as np
from phantom import case
from hashlib import sha256
seen = set()
for seed in (2718,756291843):
    lo = 1000
    hi = 0
    for i in range(12):
        for j in range(40 if i == 11 else 20):
            d,h,b = case(seed,i,j)
            R,T,V = d['bold'].shape
            lo = min(T,lo)
            hi = max(T,hi)
            assert T<=320 and (R,V)==(3,96)
            assert np.array_equal(np.bincount(d['label']),np.full(320,3))
            assert np.array_equal(np.bincount(d['parcel']),np.full(4,24))
            assert np.all(np.sort(d['event'],1)==np.arange(-16,40))
            assert d['onset'].max()+29<T and d['onset'].min()>=0
            gap=np.diff(d['onset'])
            assert gap.min()>=2 and gap.max()<=5
            assert abs(h[:,:,0]).max()==0 and h.min()>=-.85 and h.max()<=1.65
            assert h.max(-1).min()>=.45 and np.abs(b).max()<=8
            assert h.argmax(-1).min()>=2 and h.argmax(-1).max()<=10
            assert all(np.isfinite(x).all() for x in d.values())
            for ids in d['event']:
                rows=np.vstack((b,d['anchor'][::-1]))[ids]
                expected=np.array([d['anchor'][-k-1] if k<0 else b[k] for k in ids])
                assert np.array_equal(rows,expected)
            key=sha256(b.tobytes()).digest()
            assert key not in seen
            seen.add(key)
    print(seed,'frames',lo,hi,'pass')
print('distinct subjects',len(seen))
